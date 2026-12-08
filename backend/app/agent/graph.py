import re
from collections.abc import Sequence
from functools import lru_cache
from typing import NamedTuple, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.agent import reflection
from app.agent.llm import planner
from app.agent.plan import IssueKind, PlanError, PlanIssue, PlanValidationError, validate
from app.layers import LayerDocument
from app.prompts import PLANNER_SYSTEM
from app.services import tools as tool_service
from app.tools import UnknownTool, label_of

_SYSTEM = PLANNER_SYSTEM.template

_FALLBACK_REPLY = "没太理解这条指令，换个说法或说得更具体一些。"
_REFUSAL_LIMIT = 60

HistoryTurn = tuple[str, str]


def _wrap_data(tag: str, content: str) -> str:
    """用 XML 标签隔离外部数据，并转义同名开闭标签，防止逃逸数据边界。"""
    safe = re.sub(
        rf"<(/?\s*{re.escape(tag)}\b[^>]*)>",
        r"&lt;\1&gt;",
        content,
        flags=re.IGNORECASE,
    )
    return f"<{tag}>\n{safe}\n</{tag}>"


def _build_messages(
    context: str,
    memory: Sequence[HistoryTurn],
    body: str,
) -> list[BaseMessage]:
    """三层消息隔离：纯静态 System → 多轮历史消息 → 尾部动态画布状态与当前输入。"""
    messages: list[BaseMessage] = [SystemMessage(_SYSTEM)]
    for user_text, assistant_text in memory:
        messages.append(HumanMessage(user_text))
        messages.append(AIMessage(assistant_text or "（无回复）"))
    messages.append(HumanMessage(f"{_wrap_data('canvas_state', context)}\n\n{body}"))
    return messages


class PlanResult(NamedTuple):
    reply: str
    plan: list[dict]
    error: str | None = None


class AgentState(TypedDict):
    goal: str
    context: str
    memory: list[HistoryTurn]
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
        _build_messages(
            state["context"],
            state["memory"],
            _wrap_data("user_goal", state["goal"]),
        )
    )
    return {
        "plan": [{"tool": call["name"], "params": call["args"]} for call in message.tool_calls],
        "reply": _text_of(message),
        "issue": None,
        "error": None,
    }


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
        drift = reflection.check_plan_repair(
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
    message = await planner().ainvoke(
        _build_messages(
            state["context"],
            state["memory"],
            reflection.repair_notice(state["goal"], issue),
        )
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
    memory: Sequence[HistoryTurn] = (),
    *,
    document: LayerDocument | None = None,
) -> PlanResult:
    """规划并校验一轮指令，返回答复、尚未下发的计划与校验错误。"""
    state = await _graph().ainvoke(
        {
            "goal": goal,
            "context": context,
            "memory": list(memory),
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
    memory: Sequence[HistoryTurn],
    failed: dict,
    error: str,
    remaining: list[str],
) -> tuple[str, list[dict]]:
    """失败后带错误信息重新规划一次，只返回修正后的剩余步骤。"""
    message = await planner().ainvoke(
        _build_messages(
            context,
            memory,
            reflection.revise_notice(goal, failed, error, remaining),
        )
    )
    raw = reflection.build_revised_steps(message.tool_calls)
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
