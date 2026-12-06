"""Reflection 策略模块：集中管理规划期自修正与执行期重规划的提示词与防漂移护栏。"""

import json

from app.agent.plan import LAYER_CREATORS, IssueKind, PlanIssue
from app.edits.split import already_split
from app.layers import AmbiguousLayer, Layer, LayerDocument, LayerMissing, resolve_unique_layer
from app.tools import spec_of
from app.tools.context import FailureKind

# 执行期默认停止（fail-closed），只有明确可由计划修复的失败类别才允许重规划
REPLAN_KINDS = frozenset({FailureKind.TARGET_MISSING})


def repair_notice(goal: str, issue: PlanIssue) -> str:
    """构造规划期一次自修正的提示词。"""
    return (
        "你刚才给出的计划未通过服务端校验，请根据用户原话与校验错误修正一次。\n"
        f"原目标：{goal}\n"
        f"出错的工具：{issue.tool or '未知'}\n"
        f"出错的参数：{json.dumps(issue.params, ensure_ascii=False)}\n"
        f"校验错误：{issue.message}\n"
        "规则：\n"
        "- 只修正出错的部分，保持原工具与未出错的参数（如目标图层、编辑要求）不变；\n"
        "- 若只是缺少前置拆层/提层步骤，可补齐后再执行原工具；\n"
        "- 不要把不存在的图层擅自改到其他层，也不要换成无关工具；\n"
        "- 若用户要求超出工具支持的能力范围或无法确定目标图层，不要调用工具，只用一句话向用户说明。"
    )


def check_plan_repair(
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


def revise_notice(goal: str, failed: dict, error: str, remaining: list[str]) -> str:
    """构造执行期失败重规划的提示词（自动过滤服务端隐藏参数）。"""
    hidden = set(spec_of(failed["tool"]).agent_hidden)
    visible_params = {
        key: value for key, value in (failed.get("params") or {}).items() if key not in hidden
    }
    return (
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


def build_revised_steps(tool_calls: list[dict]) -> list[dict]:
    return [
        {
            "id": f"r{index}",
            "tool": call["name"],
            "params": call["args"],
            "depends_on": [f"r{index - 1}"] if index > 1 else [],
        }
        for index, call in enumerate(tool_calls, start=1)
    ]


def _unique_layer_match(reference: str, document: LayerDocument) -> Layer | None:
    """仅当失败参数本身经去后缀/大小写归一化后在画布上唯一匹配某个图层时返回它。"""
    raw = reference.strip().strip("「」“”\"'")
    if not raw:
        return None
    candidates = {raw.removesuffix(suffix).strip().lower() for suffix in ("", "层", "图层")} - {""}
    matches = [
        layer
        for layer in document.layers
        if layer.id.lower() in candidates or layer.name.lower() in candidates
    ]
    return matches[0] if len(matches) == 1 else None


def check_runtime_replan(
    failed: dict,
    revised: list[dict],
    remaining: list[str],
    document: LayerDocument,
) -> str | None:
    """执行期重规划防漂移：拒绝换无关工具，也禁止无依据偷换目标图层。"""
    repaired_index = next(
        (idx for idx, step in enumerate(revised) if step["tool"] == failed["tool"]),
        None,
    )
    if repaired_index is None:
        return "修正方案偏离了原编辑目标，已停止执行。"

    prefix = revised[:repaired_index]
    repaired = revised[repaired_index]
    tail = revised[repaired_index + 1 :]

    if any(step["tool"] not in LAYER_CREATORS for step in prefix):
        return "修正方案偏离了原编辑目标，已停止执行。"
    if any(step["tool"] == "split_layers" for step in prefix) and already_split(document):
        return "当前画布已拆层，无法确定这一步要修改的图层，请告诉我具体的图层名。"
    if len(tail) > len(remaining) or any(step["tool"] not in remaining for step in tail):
        return "修正方案包含了与原计划无关的操作，已停止执行。"

    if not prefix:
        old_layer = (failed["params"].get("layer_id") or "").strip()
        new_layer = (repaired["params"].get("layer_id") or "").strip()
        if old_layer:
            matched = _unique_layer_match(old_layer, document)
            if matched is None or not new_layer:
                return "无法确定这一步要修改的图层，请告诉我具体的图层名。"
            if new_layer.lower() not in {matched.id.lower(), matched.name.lower()}:
                return "修正方案偏离了原来的目标图层，已停止执行。"
            repaired["params"] = {**repaired["params"], "layer_id": matched.id}
    return None
