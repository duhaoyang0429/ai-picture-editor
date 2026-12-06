import json
from functools import lru_cache
from typing import NamedTuple, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.agent.llm import planner
from app.agent.plan import (
    LAYER_CREATORS,
    IssueKind,
    PlanError,
    PlanIssue,
    PlanValidationError,
    validate,
)
from app.edits.split import already_split
from app.layers import AmbiguousLayer, LayerDocument, LayerMissing, resolve_unique_layer
from app.services import tools as tool_service
from app.tools import UnknownTool, label_of, spec_of

_SYSTEM = """你是电商图片修图助手，通过调用工具完成用户的修图请求。

规则：
- 只能使用已提供的工具。可以一次安排多步，按完成先后调用；后一步默认依赖前一步。
- 能一步完成的不要拆成多步，最多 8 步。
- 缺失参数用画布信息与常识补齐，可推断的参数不要反问用户。
- 图层与选区是两个独立维度：layer_id 决定改哪一层，选区决定改哪块区域。
  用户点名了图层（如「物体2」「背景」「主体」）就把它的 id 或名字填进 layer_id。
- 画布摘要标明已有选区时，那就是用户要改的物体：局部消除、替换、提升为图层
  直接调用，不要再让用户重选，也不要猜测选区是否点准。没有选区也能调用，
  此时作用在整个目标图层。
- 一句话要改多个图层时，按图层拆成多步，每步只填一个 layer_id。
- 改颜色、换材质、换成某物用 replace_region 并点名 layer_id；
  只改整张背景才用 replace_background。adjust_image 只做明暗冷暖，不做改色。
- 翻转画面用 flip_layer；说了角度用 rotate_layer。
- 用户要求拆层、把物体独立成层时，使用 split_layers 或 promote_object_to_layer。
- 拆层默认不拆文字，只有用户明确要求时才传 include_text。
- 改文字图层的文案、字号或颜色用 set_layer_text，并点名图层。
- 出营销图、主图、场景图、模特图、海报用 generate_marketing，
  kind 分别为 product / scene / model / poster。结果只进图片墙。
- 改尺寸、出投放物料、出 1:1 / 4:5 / 9:16 用 prepare_delivery_sizes，
  不要裁切主体，也不要用 crop_canvas。
- 对多张图做同一套去背景、换背景、调色、超分、扩图或改尺寸时用 batch_process。
  单张精修、营销图、局部编辑和拆层不要用它。
- 调用工具时不要输出解释或工具名。只有指令与修图无关、或现有工具确实做不到时，
  才用一句中文说明，不要提内部参数。

当前画布：{context}

最近几轮对话（仅用于理解“刚才那个”“再”之类的指代；图层、选区和图片状态一律以当前画布为准）：
{memory}"""

_FALLBACK_REPLY = "没太理解这条指令，换个说法或说得更具体一些。"
_REFUSAL_LIMIT = 60


class PlanResult(NamedTuple):
    reply: str
    plan: list[dict]
    error: str | None = None


class AgentState(TypedDict):
    goal: str
    context: str
    memory: str
    document: LayerDocument | None
    plan: list[dict]
    reply: str
    attempts: int
    issue: PlanIssue | None
    original_plan: list[dict]
    original_issue: PlanIssue | None
    error: str | None


async def _plan(state: AgentState) -> dict:
    message = await planner().ainvoke(
        [
            SystemMessage(
                _SYSTEM.format(context=state["context"], memory=state["memory"] or "（无）")
            ),
            HumanMessage(state["goal"]),
        ]
    )
    return {
        "plan": [{"tool": call["name"], "params": call["args"]} for call in message.tool_calls],
        "reply": _text_of(message),
        "issue": None,
        "error": None,
    }


def _check_repair_drift(
    original_plan: list[dict],
    issue: PlanIssue | None,
    repaired_plan: list[dict],
    document: LayerDocument | None,
    goal: str,
) -> str | None:
    """规划期二次校验防漂移：锁定原工具和未出错字段，禁止偷换目标或擅加无关操作。"""
    if issue is None or issue.step_index is None or issue.tool is None:
        return None

    orig_tools = [step["tool"] for step in original_plan]
    new_tools = [step["tool"] for step in repaired_plan]

    if issue.kind is IssueKind.INVALID_PARAMS:
        if new_tools != orig_tools:
            return "修正方案偏离了原编辑目标，已停止执行。"
        repaired_params = repaired_plan[issue.step_index]["params"]
        for key, value in issue.params.items():
            if key in issue.invalid_fields or value is None:
                continue
            if key == "layer_id" and document is not None:
                try:
                    expected = resolve_unique_layer(document, str(value), goal=goal).id
                except (LayerMissing, AmbiguousLayer):
                    expected = str(value)
                if repaired_params.get("layer_id") != expected:
                    return "修正方案偏离了原来的目标图层，已停止执行。"
            elif repaired_params.get(key) != value:
                return "修正方案改动了未出错的参数，已停止执行。"
        return None

    if issue.kind is IssueKind.TARGET_MISSING:
        if issue.tool not in new_tools:
            return "修正方案偏离了原编辑目标，已停止执行。"
        allowed = set(orig_tools) | set(LAYER_CREATORS)
        if any(tool not in allowed for tool in new_tools):
            return "修正方案包含了与原计划无关的操作，已停止执行。"
        pos = new_tools.index(issue.tool)
        creators = [tool for tool in new_tools[:pos] if tool in LAYER_CREATORS]
        if not creators:
            return "无法确定这一步要修改的图层，请告诉我具体的图层名。"
        if document is not None and "split_layers" in creators and already_split(document):
            return "当前画布已拆层，无法确定这一步要修改的图层，请告诉我具体的图层名。"
        return None

    if issue.kind is IssueKind.WRONG_LAYER_KIND:
        if issue.tool not in new_tools:
            return "修正方案偏离了原编辑目标，已停止执行。"
        allowed = set(orig_tools) | set(LAYER_CREATORS)
        if any(tool not in allowed for tool in new_tools):
            return "修正方案包含了与原计划无关的操作，已停止执行。"
        pos = new_tools.index(issue.tool)
        repaired_params = repaired_plan[pos]["params"]
        for key, value in issue.params.items():
            if key == "layer_id" or value is None:
                continue
            if repaired_params.get(key) != value:
                return "修正方案改动了原编辑要求，已停止执行。"
        return None

    return None


def _verify(state: AgentState) -> dict:
    """模型给出的计划一律经服务端校验，不可直接执行。"""
    if not state["plan"]:
        return {"plan": [], "issue": None, "error": None}

    try:
        checked = validate(
            state["plan"],
            document=state.get("document"),
            goal=state["goal"],
        )
    except PlanValidationError as exc:
        issue = exc.issue
        if issue.needs_clarification:
            return {"plan": [], "issue": issue, "reply": issue.message, "error": None}
        if issue.repairable and state["attempts"] == 0:
            return {
                "plan": [],
                "issue": issue,
                "original_plan": state["plan"],
                "original_issue": issue,
                "error": None,
            }
        message = f"这一步暂时执行不了：{exc}"
        return {"plan": [], "issue": issue, "reply": message, "error": message}
    except (UnknownTool, tool_service.InvalidParams, PlanError) as exc:
        message = f"这一步暂时执行不了：{exc}"
        return {
            "plan": [],
            "issue": PlanIssue(kind=IssueKind.STRUCTURE, message=str(exc)),
            "reply": message,
            "error": message,
        }

    if state["attempts"] > 0:
        drift = _check_repair_drift(
            state["original_plan"],
            state["original_issue"],
            checked,
            state.get("document"),
            state["goal"],
        )
        if drift is not None:
            return {
                "plan": [],
                "issue": PlanIssue(kind=IssueKind.STRUCTURE, message=drift),
                "reply": drift,
                "error": drift,
            }

    return {"plan": checked, "issue": None, "error": None}


async def _repair_plan(state: AgentState) -> dict:
    """对可修正的规划期校验错误给模型一次修正机会，修完必须回到 verify 复检。"""
    issue = state["issue"]
    assert issue is not None
    notice = (
        "你刚才给出的计划未通过服务端校验，请根据用户原话与校验错误修正一次。\n"
        f"原目标：{state['goal']}\n"
        f"出错的工具：{issue.tool or '未知'}\n"
        f"出错的参数：{json.dumps(issue.params, ensure_ascii=False)}\n"
        f"校验错误：{issue.message}\n"
        "规则：\n"
        "- 只修正出错的部分，保持原工具与未出错的参数（如目标图层、编辑要求）不变；\n"
        "- 若只是缺少前置拆层/提层步骤，可补齐后再执行原工具；\n"
        "- 不要把不存在的图层擅自改到其他层，也不要换成无关工具；\n"
        "- 若用户要求超出工具支持的能力范围或无法确定目标图层，不要调用工具，只用一句话向用户说明。"
    )
    message = await planner().ainvoke(
        [
            SystemMessage(
                _SYSTEM.format(context=state["context"], memory=state["memory"] or "（无）")
            ),
            HumanMessage(notice),
        ]
    )
    return {
        "plan": [{"tool": call["name"], "params": call["args"]} for call in message.tool_calls],
        "reply": _text_of(message),
        "attempts": state["attempts"] + 1,
    }


def _route_after_verify(state: AgentState) -> str:
    issue = state["issue"]
    if issue is not None and issue.repairable and state["attempts"] == 0:
        return "repair_plan"
    return END


@lru_cache
def _graph():
    builder = StateGraph(AgentState)
    builder.add_node("plan", _plan)
    builder.add_node("verify", _verify)
    builder.add_node("repair_plan", _repair_plan)

    builder.add_edge(START, "plan")
    builder.add_edge("plan", "verify")
    builder.add_conditional_edges(
        "verify", _route_after_verify, {"repair_plan": "repair_plan", END: END}
    )
    builder.add_edge("repair_plan", "verify")
    return builder.compile()


async def run(
    goal: str,
    context: str,
    memory: str = "",
    *,
    document: LayerDocument | None = None,
) -> PlanResult:
    """规划并校验一轮指令，返回答复、尚未下发的计划与校验错误。"""
    state = await _graph().ainvoke(
        {
            "goal": goal,
            "context": context,
            "memory": memory,
            "document": document,
            "plan": [],
            "reply": "",
            "attempts": 0,
            "issue": None,
            "original_plan": [],
            "original_issue": None,
            "error": None,
        }
    )
    if state["error"]:
        return PlanResult(state["error"], [], state["error"])
    return PlanResult(spoken(state["reply"], state["plan"]), state["plan"], None)


async def revise(
    goal: str,
    context: str,
    memory: str,
    failed: dict,
    error: str,
    remaining: list[str],
) -> tuple[str, list[dict]]:
    """失败后带错误信息重新规划一次，只返回修正后的剩余步骤。"""
    hidden = set(spec_of(failed["tool"]).agent_hidden)
    visible_params = {
        key: value for key, value in (failed.get("params") or {}).items() if key not in hidden
    }
    notice = (
        "上一版计划执行失败，请只给出修正后的剩余步骤。\n"
        f"原目标：{goal}\n"
        f"失败的工具：{failed['tool']}\n"
        f"失败的参数：{json.dumps(visible_params, ensure_ascii=False)}\n"
        f"失败原因：{error}\n"
        f"尚未执行的工具：{'、'.join(remaining) or '无'}\n"
        "规则：保留原编辑目标，不要擅自换成无关工具，也不要把不存在的图层擅自改到其他层；"
        "只有在需要补齐前置拆层/提层步骤、或修正明确图层名拼写时才调用工具；"
        "已经成功的步骤不要重复；无法确定目标图层或无法修正时不要调用工具，只用一句话说明。"
    )
    message = await planner().ainvoke(
        [
            SystemMessage(
                _SYSTEM.format(context=context, memory=memory or "（无）")
            ),
            HumanMessage(notice),
        ]
    )
    raw = [
        {
            "id": f"r{index}",
            "tool": call["name"],
            "params": call["args"],
            "depends_on": [f"r{index - 1}"] if index > 1 else [],
        }
        for index, call in enumerate(message.tool_calls, start=1)
    ]
    try:
        plan = validate(raw)
    except (UnknownTool, tool_service.InvalidParams, PlanError) as exc:
        return f"自动重试没有找到可行的方案：{exc}", []
    return spoken(_text_of(message), plan), plan


def spoken(reply: str, plan: list[dict]) -> str:
    """有计划就按步骤说话；没计划才用兜底或截成一句拒绝。"""
    text = (reply or "").strip()
    if plan:
        if text and text != _FALLBACK_REPLY:
            return text
        labels = "、".join(label_of(step["tool"], step.get("params")) for step in plan)
        if len(plan) > 1:
            return f"将按以下步骤执行：{labels}。确认后开始。"
        return f"好，正在{labels}。"
    return _one_sentence(text) if text else _FALLBACK_REPLY


def _one_sentence(text: str) -> str:
    for sep in ("。", "！", "？", "\n"):
        head, found, _ = text.partition(sep)
        if found and head.strip():
            return head.strip() + (sep if sep != "\n" else "。")
    if len(text) > _REFUSAL_LIMIT:
        return text[:_REFUSAL_LIMIT].rstrip() + "…"
    return text


def _text_of(message: AIMessage) -> str:
    if isinstance(message.content, str):
        return message.content.strip()
    return "".join(
        block.get("text", "") for block in message.content if isinstance(block, dict)
    ).strip()
