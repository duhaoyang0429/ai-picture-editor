"""Reflection 策略模块：集中管理规划期自修正、确定性快路径重规划与受控语义确认卡通道。"""

import json

from app.agent.plan import LAYER_CREATORS, MAX_STEPS, IssueKind, PlanError, PlanIssue, validate
from app.edits.split import already_split, split_document
from app.layers import (
    BASE_LAYER_ID,
    AmbiguousLayer,
    LayerDocument,
    LayerKind,
    LayerMissing,
    resolve_unique_layer,
)
from app.prompts import PLANNER_REPAIR, PLANNER_REVISE
from app.services import tools as tool_service
from app.tools import UnknownTool, label_of, spec_of
from app.tools.context import FailureKind

# 执行期确定性快路径：仅对明确可由静态文档预演修复的失败类别自动放行
REPLAN_KINDS = frozenset({FailureKind.TARGET_MISSING})

# 受控语义确认卡通道总开关（默认开启，仅在离线对照基准的纯确定性臂中显式关闭）
SEMANTIC_CONFIRM_ENABLED = True

# 允许在满足可操作性前置条件时进入受控语义确认卡的失败类别
SEMANTIC_REPLAN_KINDS = frozenset(
    {
        FailureKind.TARGET_MISSING,
        FailureKind.NON_RECOVERABLE,
        FailureKind.INFRA,
    }
)

# 依赖云端图像供应商的工具集合：INFRA 降级方案不得再次选择云端工具
_CLOUD_IMAGE_TOOLS = frozenset(
    {
        "generate_image",
        "replace_background",
        "expand_canvas",
        "upscale_image",
        "erase_region",
        "replace_region",
        "split_layers",
        "promote_object_to_layer",
        "generate_marketing",
        "prepare_delivery_sizes",
        "batch_process",
    }
)

# NON_RECOVERABLE 中具备明确参数/目标修订空间的编辑工具
_ACTIONABLE_NON_RECOVERABLE_TOOLS = frozenset(
    {
        "crop_canvas",
        "set_layer_text",
        "flip_layer",
        "rotate_layer",
        "scale_layer",
        "move_layer",
        "set_layer_opacity",
        "set_layer_visible",
        "reorder_layer",
        "adjust_image",
        "remove_background",
        "replace_region",
        "erase_region",
    }
)

# 无任何计划修正空间的底层/状态错误特征，一律保持 fail-closed
_HARD_FAIL_CLOSED_ERROR_MARKERS = (
    "会话不存在",
    "编辑会话中使用",
    "图层素材不存在",
    "没有可处理的图像",
    "全部处理失败",
    "未注册的工具",
    "选区没有覆盖到该图层",
)

# 本地调色工具 adjust_image 可覆盖的明暗/冷暖/色彩语义关键词（不含换色/换物体/换材质）
_TONE_ADJUST_KEYWORDS = (
    "调亮",
    "变亮",
    "提亮",
    "增亮",
    "亮度",
    "调暗",
    "变暗",
    "压暗",
    "明暗",
    "曝光",
    "对比度",
    "高光",
    "阴影",
    "色温",
    "暖色",
    "冷色",
    "偏暖",
    "偏冷",
    "色调",
    "饱和度",
    "鲜艳",
    "去饱和",
    "锐化",
    "清晰度",
    "晕影",
    "暗角",
    "调色",
    "brightness",
    "contrast",
    "exposure",
    "saturation",
    "temperature",
    "sharpness",
)

# 常见前置准备型工具
_PREREQ_TOOLS = frozenset({"split_layers", "promote_object_to_layer", "set_layer_visible"})


def repair_notice(goal: str, issue: PlanIssue) -> str:
    """构造规划期一次自修正的提示词。"""
    return PLANNER_REPAIR.render(
        goal=goal,
        tool=issue.tool or "未知",
        params_json=json.dumps(issue.params, ensure_ascii=False),
        error=issue.message,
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
    return PLANNER_REVISE.render(
        goal=goal,
        tool=failed["tool"],
        params_json=json.dumps(visible_params, ensure_ascii=False),
        error=error,
        remaining="、".join(remaining) or "无",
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


def check_runtime_replan(
    failed: dict,
    revised: list[dict],
    remaining: list[dict],
    document: LayerDocument,
    *,
    goal: str = "",
) -> str | None:
    """只采纳有依据的目标解析。通过后原地换成服务端重建的完整串行计划。"""
    clarify = "无法确定这一步要修改的图层，请告诉我具体的图层名。"
    index = next((i for i, step in enumerate(revised) if step["tool"] == failed["tool"]), None)
    if index is None:
        return "修正方案偏离了原编辑目标，已停止执行。"

    prefix = revised[:index]
    reference = (failed["params"].get("layer_id") or "").strip()
    if not reference:
        return clarify
    if prefix:
        # 拆层会替换整份文档。只有单底图、默认拆层能确定地得到主体和背景。
        # 提层依赖具体遮罩，不能仅凭“建了一层”证明它会产出原目标。
        if (
            len(prefix) != 1
            or prefix[0]["tool"] != "split_layers"
            or prefix[0]["params"].get("include_text")
            or len(document.layers) != 1
            or document.layers[0].id != BASE_LAYER_ID
            or document.layers[0].kind is not LayerKind.IMAGE
        ):
            return clarify
        document = split_document(document, background_id=None, subject_id=None, texts=[])
    try:
        target = resolve_unique_layer(document, reference, goal=goal)
    except (LayerMissing, AmbiguousLayer):
        return clarify
    if not prefix and target.id == reference:
        return "目标图层没有可核验的修正，已停止重复执行。"

    # 重新校验动态层、别名、参数默认值。旧 id / run_id / 审批不能进入新计划。
    original = [{"tool": s["tool"], "params": s["params"]} for s in [failed, *remaining]]
    if len(revised) - index > len(original):
        return "修正方案增加了原计划之外的操作，已停止执行。"
    try:
        expected = validate(original, document=document, goal=goal)
        proposed = validate(
            [{"tool": s["tool"], "params": s["params"]} for s in revised[index:]],
            document=document,
            goal=goal,
        )
        for pos, step in enumerate(proposed):
            wanted = expected[pos]
            if step["tool"] != wanted["tool"]:
                return "修正方案改变了剩余步骤的顺序或工具，已停止执行。"
            params = step["params"]
            if params.get("layer_id") != wanted["params"].get("layer_id"):
                return "修正方案偏离了原来的目标图层，已停止执行。"
            for key in spec_of(step["tool"]).agent_hidden:
                if params.get(key) is None:
                    params[key] = wanted["params"].get(key)
                elif params[key] != wanted["params"].get(key):
                    return "修正方案改动了服务端保存的参数，已停止执行。"
            # 失败原因仅是缺层，模型无权重写该操作的编辑要求。后续没有失败，
            # 如模型也给出了尾步，它们必须是原待办序列的等参前缀。
            if pos and params != wanted["params"]:
                return "修正方案改动了剩余步骤的参数，已停止执行。"

        calls = [{"name": s["tool"], "args": s["params"]} for s in [*prefix, *expected]]
        complete = validate(build_revised_steps(calls))
    except PlanError as exc:
        return f"无法安全恢复完整计划：{exc}"
    revised[:] = complete
    return None


def _visible_params(tool_name: str, params: dict | None) -> dict:
    """过滤服务端隐藏参数，仅保留对模型与用户可见的字段。"""
    hidden = set(spec_of(tool_name).agent_hidden)
    return {key: value for key, value in (params or {}).items() if key not in hidden}


def _canonical_visible_params(tool_name: str, params: dict | None) -> dict:
    """使用工具 Pydantic 模型补齐默认值后再过滤隐藏参数，避免默认值差异产生假 diff。"""
    try:
        validated = tool_service.validate(tool_name, dict(params or {}))
    except (UnknownTool, tool_service.InvalidParams):
        validated = dict(params or {})
    return _visible_params(tool_name, validated)


def _compact_visible_params(tool_name: str, params: dict | None) -> dict:
    """只保留显式非空/非默认的关键可见字段，用于简洁展示。"""
    raw = _visible_params(tool_name, params)
    try:
        defaults = spec_of(tool_name).params.model_fields
    except UnknownTool:
        return {k: v for k, v in raw.items() if v is not None}
    compact: dict = {}
    for key, value in raw.items():
        if value is None:
            continue
        field_info = defaults.get(key)
        if field_info is not None and value == field_info.default:
            continue
        compact[key] = value
    return compact


def has_non_commutative_geometry_hazard(steps: list[dict]) -> bool:
    """检测待办序列中是否存在先绝对坐标定位、后画布裁剪的非交换几何风险。"""
    seen_placement = False
    for step in steps:
        tool = step.get("tool")
        params = step.get("params") or {}
        if tool == "move_layer" and (params.get("x") is not None or params.get("y") is not None):
            seen_placement = True
        elif tool == "scale_layer" and (
            params.get("x") is not None or params.get("y") is not None
        ):
            seen_placement = True
        elif tool == "crop_canvas" and seen_placement:
            return True
    return False


def is_deterministically_solvable(
    failed: dict,
    remaining: list[dict],
    document: LayerDocument,
    *,
    goal: str = "",
) -> bool:
    """判断 TARGET_MISSING 故障是否完全落在确定性快路径可解域内。"""
    reference = ((failed.get("params") or {}).get("layer_id") or "").strip()
    if not reference:
        return False

    original = [
        {"tool": s["tool"], "params": dict(s.get("params") or {})} for s in [failed, *remaining]
    ]
    # 通路 1：当前画布无前置唯一别名归一化
    try:
        target = resolve_unique_layer(document, reference, goal=goal)
    except (LayerMissing, AmbiguousLayer):
        target = None
    if target is not None and target.id != reference:
        try:
            validate(original, document=document, goal=goal)
            return True
        except PlanError:
            return False

    # 通路 2：单底图默认拆层（include_text=False）
    if (
        len(document.layers) == 1
        and document.layers[0].id == BASE_LAYER_ID
        and document.layers[0].kind is LayerKind.IMAGE
    ):
        sim = split_document(document, background_id=None, subject_id=None, texts=[])
        try:
            resolve_unique_layer(sim, reference, goal=goal)
            validate(original, document=sim, goal=goal)
            return True
        except (LayerMissing, AmbiguousLayer, PlanError):
            return False
    return False


def can_enter_semantic_channel(
    failure_kind: FailureKind | None,
    failed: dict,
    remaining: list[dict],
    document: LayerDocument,
    *,
    error: str = "",
    goal: str = "",
) -> bool:
    """判定故障是否允许进入受控语义确认卡通道；无操作空间或高风险不可判定失败保持 fail-closed。"""
    if not SEMANTIC_CONFIRM_ENABLED or failure_kind not in SEMANTIC_REPLAN_KINDS:
        return False

    if failure_kind is FailureKind.TARGET_MISSING:
        if has_non_commutative_geometry_hazard([failed, *remaining]):
            return True
        return not is_deterministically_solvable(failed, remaining, document, goal=goal)

    if failure_kind is FailureKind.NON_RECOVERABLE:
        if failed.get("tool") not in _ACTIONABLE_NON_RECOVERABLE_TOOLS:
            return False
        return not any(marker in error for marker in _HARD_FAIL_CLOSED_ERROR_MARKERS)

    if failure_kind is FailureKind.INFRA:
        # 仅当无遮罩的 replace_region 失败且编辑意图属于本地调色（adjust_image）能力域时，
        # 才存在无云端依赖的等价降级空间；有选区遮罩或内容换色/换物体保持 fail-closed 以便 /retry。
        params = failed.get("params") or {}
        if failed.get("tool") != "replace_region" or params.get("mask_asset_id"):
            return False
        haystack = f"{goal} {params.get('prompt') or ''}".lower()
        return any(keyword in haystack for keyword in _TONE_ADJUST_KEYWORDS)

    return False


def semantic_revise_notice(
    goal: str,
    failed: dict,
    error: str,
    remaining: list[dict],
    *,
    failure_kind: FailureKind | None = None,
) -> str:
    """构造受控语义确认卡通道的修订提示词（含原待办完整可见参数，不泄露服务端隐藏字段）。"""
    failed_visible = _visible_params(failed["tool"], failed.get("params"))
    remaining_payload = [
        {"tool": step["tool"], "params": _visible_params(step["tool"], step.get("params"))}
        for step in remaining
    ]
    kind_text = str(failure_kind) if failure_kind is not None else "unknown"
    return (
        "上一版计划执行失败且超出了自动确定性恢复范围。请结合用户原话与当前画布状态，"
        "给出修正后的完整剩余步骤；该修订方案不会自动执行，而是先生成「差异确认卡」"
        "交用户二次确认后才执行。\n"
        f"原目标：{goal}\n"
        f"失败类别：{kind_text}\n"
        f"失败的步骤：{failed['tool']}({json.dumps(failed_visible, ensure_ascii=False)})\n"
        f"失败原因：{error}\n"
        f"尚未执行的原待办步骤：{json.dumps(remaining_payload, ensure_ascii=False)}\n"
        "规则：\n"
        "- 服务端是一次性执行器，不会在执行前置步骤后再次回调你；必须在本次 tool_calls 中"
        "按正确顺序一次性给出前置步骤与全部未完成的编辑步骤（最多 8 步），"
        "绝不能只发拆层/提层前置就停下来；\n"
        "- 已经执行成功的步骤不要重复；不要填写服务端隐藏参数；\n"
        "- 按需可做以下语义修订：补齐必要前置步骤（如 split_layers(include_text=True)、"
        "promote_object_to_layer、set_layer_visible 恢复显示）、"
        "将失效图层名重映射到当前画布正确图层、"
        "修正非交换顺序（如先 crop_canvas 再按目标坐标 move_layer）、"
        "修正报错的非法参数（如过小裁剪框改用合法 ratio）、"
        "或在云端生图故障(infra)且仅需调亮/调色时改用本地工具 adjust_image 替代；\n"
        "- 若无法安全满足用户原话或必须由用户重新框选选区，不要调用工具，只用一句中文说明。"
    )


def validate_semantic_replan(
    failed: dict,
    revised: list[dict],
    remaining: list[dict],
    document: LayerDocument,
    *,
    failure_kind: FailureKind | None,
    goal: str = "",
    succeeded_count: int = 0,
) -> str | None:
    """语义确认卡通道的 Schema + 安全护栏校验（不做确定性闭包等价校验）。

    校验：非空、工具存在、参数类型合法、总活跃步骤 ≤ MAX_STEPS、
    不篡改服务端隐藏参数、不重复原失败调用、INFRA 降级不得再选云端工具。
    通过后原地规范化为全新的串行步骤列表。
    """
    if not revised:
        return "没有生成可执行的修订方案，已停止执行。"
    if len(revised) > MAX_STEPS or succeeded_count + len(revised) > MAX_STEPS:
        return f"计划超过 {MAX_STEPS} 步，请拆成多次说明"

    original_pending = [failed, *remaining]
    # 收集原待办按工具保存的服务端隐藏参数，防止模型篡改并在模型省略时继承
    saved_hidden_by_tool: dict[str, list[dict]] = {}
    for orig in original_pending:
        orig_spec = spec_of(orig["tool"])
        if not orig_spec.agent_hidden:
            continue
        orig_params = orig.get("params") or {}
        saved = {
            key: orig_params.get(key)
            for key in orig_spec.agent_hidden
            if orig_params.get(key) is not None
        }
        saved_hidden_by_tool.setdefault(orig["tool"], []).append(saved)

    used_hidden_index: dict[str, int] = {}
    normalized_calls: list[dict] = []
    for step in revised:
        tool_name = step.get("tool")
        if not isinstance(tool_name, str):
            return "修订方案缺少工具名称，已停止执行。"
        try:
            spec = spec_of(tool_name)
        except UnknownTool as exc:
            return f"修订方案包含未注册的工具：{exc}"

        raw_params = dict(step.get("params") or {})
        saved_list = saved_hidden_by_tool.get(spec.name) or []
        idx = used_hidden_index.get(spec.name, 0)
        expected_hidden = saved_list[idx] if idx < len(saved_list) else {}
        if idx < len(saved_list):
            used_hidden_index[spec.name] = idx + 1

        for hidden_key in spec.agent_hidden:
            supplied = raw_params.get(hidden_key)
            wanted = expected_hidden.get(hidden_key)
            if supplied is not None and supplied != wanted:
                return "修订方案改动了服务端保存的参数，已停止执行。"
            if supplied is None and wanted is not None:
                raw_params[hidden_key] = wanted

        try:
            checked_params = tool_service.validate(spec.name, raw_params)
        except tool_service.InvalidParams as exc:
            return f"修订方案参数不合法：{exc}"

        normalized_calls.append({"name": spec.name, "args": checked_params})

    # 阻止与失败步骤完全一致的无意义重复（未补任何前置且首步工具/参数相同）
    first_call = normalized_calls[0]
    failed_canon = _canonical_visible_params(failed["tool"], failed.get("params"))
    first_canon = _canonical_visible_params(first_call["name"], first_call["args"])
    if first_call["name"] == failed["tool"] and first_canon == failed_canon:
        return "修订方案与原失败步骤完全相同，已停止重复执行。"

    # INFRA 降级护栏：不得在有选区遮罩时降级为整层工具，且首步替代不得仍是云端供应商工具
    if failure_kind is FailureKind.INFRA:
        if (failed.get("params") or {}).get("mask_asset_id"):
            return "原步骤绑定了选区遮罩，无法安全降级为整层操作。"
        if first_call["name"] in _CLOUD_IMAGE_TOOLS:
            return "上游图像服务故障期间，修订方案不能继续调用云端图像工具。"

    try:
        complete = validate(build_revised_steps(normalized_calls))
    except PlanError as exc:
        return f"无法安全构建修订计划：{exc}"

    revised[:] = complete
    return None


def _layer_display(layer_id: str | None, document: LayerDocument | None) -> str:
    if not layer_id:
        return "(默认图层)"
    if document is not None:
        for layer in document.layers:
            if layer.id == layer_id and layer.name and layer.name != layer.id:
                return f"{layer.id}（{layer.name}）"
            if layer.name == layer_id and layer.id != layer.name:
                return f"{layer.name}（{layer.id}）"
    return str(layer_id)


def _format_params_brief(params: dict) -> str:
    if not params:
        return "默认参数"
    parts = [f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in params.items()]
    return "，".join(parts)


def _match_pending_steps(
    original_pending: list[dict], revised: list[dict]
) -> list[tuple[int, int]]:
    """按相同工具优先（其次参数重叠与位置邻近）对齐原待办与修订步骤。"""
    used_rev: set[int] = set()
    matches: list[tuple[int, int]] = []
    for orig_idx, orig in enumerate(original_pending):
        orig_params = _canonical_visible_params(orig["tool"], orig.get("params"))
        best_rev: int | None = None
        best_score = -1
        for rev_idx, rev in enumerate(revised):
            if rev_idx in used_rev or rev["tool"] != orig["tool"]:
                continue
            rev_params = _canonical_visible_params(rev["tool"], rev.get("params"))
            score = 10
            if orig_params.get("layer_id") == rev_params.get("layer_id"):
                score += 5
            shared = sum(
                1
                for k in set(orig_params) & set(rev_params) - {"layer_id"}
                if orig_params[k] == rev_params[k]
            )
            score += shared
            if score > best_score:
                best_score = score
                best_rev = rev_idx
        if best_rev is not None:
            used_rev.add(best_rev)
            matches.append((orig_idx, best_rev))
    return matches


def build_revision_diff(
    original_pending: list[dict],
    revised: list[dict],
    *,
    mode: str,
    document: LayerDocument | None = None,
    failure_kind: FailureKind | str | None = None,
    failure_reason: str = "",
) -> dict:
    """将修订方案与原待办 [failed, *remaining] 做结构化 diff，生成确认卡差异摘要。"""
    matches = _match_pending_steps(original_pending, revised)
    matched_orig = {o for o, _ in matches}
    matched_rev = {r for _, r in matches}

    unmatched_orig = [i for i in range(len(original_pending)) if i not in matched_orig]
    unmatched_rev = [j for j in range(len(revised)) if j not in matched_rev]
    first_matched_rev = min(matched_rev) if matched_rev else len(revised)

    added_prereqs: list[dict] = []
    tool_replacements: list[dict] = []
    dropped_steps: list[dict] = []
    replacement_links: list[tuple[int, int]] = []

    # 先识别前置准备步骤（拆层/提层/恢复显隐等），剩余未匹配项配对为工具替换
    prereq_indices: set[int] = set()
    for rev_idx in unmatched_rev:
        step = revised[rev_idx]
        if step["tool"] in _PREREQ_TOOLS and rev_idx <= first_matched_rev:
            prereq_indices.add(rev_idx)
            added_prereqs.append(
                {
                    "step_id": step.get("id", f"r{rev_idx + 1}"),
                    "tool": step["tool"],
                    "label": label_of(step["tool"], step.get("params")),
                    "params": _compact_visible_params(step["tool"], step.get("params")),
                }
            )

    remaining_unmatched_rev = [j for j in unmatched_rev if j not in prereq_indices]
    pair_count = min(len(unmatched_orig), len(remaining_unmatched_rev))
    for k in range(pair_count):
        orig_idx = unmatched_orig[k]
        rev_idx = remaining_unmatched_rev[k]
        orig = original_pending[orig_idx]
        rev = revised[rev_idx]
        replacement_links.append((orig_idx, rev_idx))
        tool_replacements.append(
            {
                "orig_index": orig_idx,
                "rev_index": rev_idx,
                "from_tool": orig["tool"],
                "from_label": label_of(orig["tool"], orig.get("params")),
                "from_params": _compact_visible_params(orig["tool"], orig.get("params")),
                "to_tool": rev["tool"],
                "to_label": label_of(rev["tool"], rev.get("params")),
                "to_params": _compact_visible_params(rev["tool"], rev.get("params")),
            }
        )

    for rev_idx in remaining_unmatched_rev[pair_count:]:
        step = revised[rev_idx]
        added_prereqs.append(
            {
                "step_id": step.get("id", f"r{rev_idx + 1}"),
                "tool": step["tool"],
                "label": label_of(step["tool"], step.get("params")),
                "params": _compact_visible_params(step["tool"], step.get("params")),
            }
        )

    for orig_idx in unmatched_orig[pair_count:]:
        orig = original_pending[orig_idx]
        dropped_steps.append(
            {
                "orig_index": orig_idx,
                "tool": orig["tool"],
                "label": label_of(orig["tool"], orig.get("params")),
                "params": _compact_visible_params(orig["tool"], orig.get("params")),
            }
        )

    target_remaps: list[dict] = []
    param_changes: list[dict] = []
    for orig_idx, rev_idx in matches:
        orig = original_pending[orig_idx]
        rev = revised[rev_idx]
        orig_canon = _canonical_visible_params(orig["tool"], orig.get("params"))
        rev_canon = _canonical_visible_params(rev["tool"], rev.get("params"))

        if orig_canon.get("layer_id") != rev_canon.get("layer_id"):
            target_remaps.append(
                {
                    "orig_index": orig_idx,
                    "rev_index": rev_idx,
                    "tool": rev["tool"],
                    "label": label_of(rev["tool"], rev.get("params")),
                    "from_layer": _layer_display(orig_canon.get("layer_id"), None),
                    "to_layer": _layer_display(rev_canon.get("layer_id"), document),
                }
            )

        field_diffs: list[dict] = []
        for field in sorted((set(orig_canon) | set(rev_canon)) - {"layer_id"}):
            if orig_canon.get(field) != rev_canon.get(field):
                field_diffs.append(
                    {
                        "field": field,
                        "before": orig_canon.get(field),
                        "after": rev_canon.get(field),
                    }
                )
        if field_diffs:
            param_changes.append(
                {
                    "orig_index": orig_idx,
                    "rev_index": rev_idx,
                    "tool": rev["tool"],
                    "label": label_of(rev["tool"], rev.get("params")),
                    "changes": field_diffs,
                }
            )

    # 顺序变更检测：对所有对齐的锚点检查逆序对 (orig_a < orig_b 但 rev_a > rev_b)
    anchors = sorted(matches + replacement_links, key=lambda pair: pair[0])
    order_changes: list[dict] = []
    for i in range(len(anchors)):
        orig_a, rev_a = anchors[i]
        for j in range(i + 1, len(anchors)):
            orig_b, rev_b = anchors[j]
            if rev_a > rev_b:
                step_a = revised[rev_a]
                step_b = revised[rev_b]
                label_a = label_of(step_a["tool"], step_a.get("params"))
                label_b = label_of(step_b["tool"], step_b.get("params"))
                order_changes.append(
                    {
                        "moved_tool": step_b["tool"],
                        "moved_label": label_b,
                        "relative_to_tool": step_a["tool"],
                        "relative_to_label": label_a,
                        "direction": "before",
                        "orig_order": [step_a["tool"], step_b["tool"]],
                        "new_order": [step_b["tool"], step_a["tool"]],
                        "description": (
                            f"将「{label_b}({step_b['tool']})」移至「{label_a}({step_a['tool']})」之前"
                            f"（原顺序：{label_a} → {label_b}；修订顺序：{label_b} → {label_a}）"
                        ),
                    }
                )

    warnings: list[str] = []
    if has_non_commutative_geometry_hazard(revised):
        warnings.append(
            "顺序风险：修订计划仍为先「移动/缩放绝对坐标」后「裁剪(crop_canvas)」，"
            "裁剪会平移画布坐标系导致绝对坐标偏移，请谨慎核对顺序。"
        )
    if dropped_steps:
        dropped_names = "、".join(f"{s['label']}({s['tool']})" for s in dropped_steps)
        warnings.append(f"原待办中有步骤未出现在修订方案中（{dropped_names}），请确认是否省略。")

    summary_lines: list[str] = []
    for item in added_prereqs:
        summary_lines.append(
            f"新增前置：{item['label']}({item['tool']}，{_format_params_brief(item['params'])})"
        )
    for item in target_remaps:
        summary_lines.append(
            f"目标重映射：{item['label']}({item['tool']})："
            f"{item['from_layer']} → {item['to_layer']}"
        )
    for item in order_changes:
        summary_lines.append(f"顺序变更：{item['description']}")
    for item in param_changes:
        parts = [
            f"{c['field']}: {json.dumps(c['before'], ensure_ascii=False)}"
            f" → {json.dumps(c['after'], ensure_ascii=False)}"
            for c in item["changes"]
        ]
        summary_lines.append(f"参数变更：{item['label']}({item['tool']})：{'；'.join(parts)}")
    for item in tool_replacements:
        summary_lines.append(
            f"工具替换：{item['from_label']}({item['from_tool']}) → "
            f"{item['to_label']}({item['to_tool']}，{_format_params_brief(item['to_params'])})"
        )
    for warn in warnings:
        summary_lines.append(f"提示：{warn}")

    return {
        "mode": mode,
        "failure_kind": str(failure_kind) if failure_kind is not None else None,
        "failure_reason": failure_reason,
        "original_steps": [
            {
                "tool": s["tool"],
                "label": label_of(s["tool"], s.get("params")),
                "params": _compact_visible_params(s["tool"], s.get("params")),
            }
            for s in original_pending
        ],
        "proposed_steps": [
            {
                "id": s.get("id", f"r{i + 1}"),
                "tool": s["tool"],
                "label": label_of(s["tool"], s.get("params")),
                "params": _compact_visible_params(s["tool"], s.get("params")),
            }
            for i, s in enumerate(revised)
        ],
        "added_prereqs": added_prereqs,
        "target_remaps": target_remaps,
        "order_changes": order_changes,
        "param_changes": param_changes,
        "tool_replacements": tool_replacements,
        "dropped_steps": dropped_steps,
        "warnings": warnings,
        "summary_lines": summary_lines,
    }


def format_revision_reply(diff: dict, revised: list[dict]) -> str:
    """将结构化差异摘要格式化为面向用户的确认卡回复文本。"""
    step_labels = " → ".join(label_of(s["tool"], s.get("params")) for s in revised)
    lines = diff.get("summary_lines") or []
    if lines:
        detail = "；".join(lines)
        return (
            f"上一步执行失败，已生成语义修订确认卡（待确认）：{detail}。"
            f"修订后顺序：{step_labels}。请确认后执行。"
        )
    return f"上一步执行失败，已生成语义修订确认卡（待确认）：{step_labels}。请确认后执行。"
