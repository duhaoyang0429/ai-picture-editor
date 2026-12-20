"""Phase 2.2C 多批次动态步骤调整、稳定 deliverable_id 与产物引用重映射。

核心不变量：
1. 追加式历史：已完成（succeeded）步骤完整保留；未执行尾步标为 superseded=True；
   新批次使用全局唯一 ID（r{plan_version}_1, r{plan_version}_2...）。
2. 显式跨批次依赖：凡引用前序批次已完成步骤产物（step:<prev_id>[:idx]），必须显式写入
   depends_on，运行期 artifacts.py 保持全部 6 项零信任归属/依赖/持久化核验不放宽。
3. 目标防漂移：不得删除已授权的 deliverable_id，不得丢弃或篡改已声明的目标比例 ratio，
   不得残留指向已取代（superseded）步骤的悬空交付物引用。
4. 双层预算红线：落在用户授权内且未超修订上限时可直接应用；仅超出用户授权但在系统硬上限内时
   转为 awaiting_reconfirm；触碰系统硬上限或目标漂移时 fail-closed 拒绝。
"""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from app.agent import plan as plan_mod
from app.agent.budget import check_revision_budget
from app.agent.goal_state import DeliverableState, GoalState, estimate_step_image_calls
from app.agent.multimodal_observer import ObservationResult
from app.agent.multimodal_planner import (
    _known_canvas_output_ratio,
    _known_step_output_ratio,
    _plan_can_mutate_canvas,
    _resolve_allowed_specs,
)
from app.layers import LayerDocument
from app.services import tools as tool_service
from app.tools import UnknownTool, spec_of
from app.tools.artifacts import parse_artifact_ref

_SHORT_NEW_STEP_RE = re.compile(r"^(?:new:|r)(\d+)$")


@dataclass(frozen=True)
class RevisionOutcome:
    status: Literal[
        "apply",
        "needs_reconfirm",
        "rejected_drift",
        "rejected_hard_limit",
        "invalid",
    ]
    reason: str = ""
    next_plan_version: int = 1
    new_steps: list[dict[str, Any]] = field(default_factory=list)
    updated_deliverables: list[dict[str, Any]] = field(default_factory=list)
    ref_remap: dict[str, str] = field(default_factory=dict)
    extra_tool_calls: int = 0
    extra_image_calls: int = 0
    extra_revisions: int = 0


def _resolve_batch_step_id(
    raw_step_id: str,
    *,
    succeeded_by_id: dict[str, dict[str, Any]],
    new_by_id: dict[str, dict[str, Any]],
    next_version: int,
) -> str | None:
    if raw_step_id in new_by_id or raw_step_id in succeeded_by_id:
        return raw_step_id
    if raw_step_id.isdigit():
        s_id = f"s{raw_step_id}"
        if s_id in succeeded_by_id:
            return s_id
        r_id = f"r{next_version}_{raw_step_id}"
        if r_id in new_by_id:
            return r_id
    m = _SHORT_NEW_STEP_RE.match(raw_step_id)
    if m:
        candidate = f"r{next_version}_{m.group(1)}"
        if candidate in new_by_id:
            return candidate
    return None


def _normalize_step_ref(
    raw_ref: str,
    *,
    succeeded_by_id: dict[str, dict[str, Any]],
    new_by_id: dict[str, dict[str, Any]],
    next_version: int,
    allow_canvas: bool,
    allow_original: bool,
    allow_pre_step: bool = False,
) -> tuple[str | None, str | None, dict[str, Any] | None, int | None]:
    """解析并规范化引用，返回 (canonical_ref, error, target_step, resolved_index)。"""
    try:
        parsed = parse_artifact_ref(raw_ref)
    except ValueError as exc:
        return None, str(exc), None, None

    if parsed.kind == "original":
        if not allow_original:
            return None, "不能以未修改的 original 作为最终交付物。", None, None
        return "original", None, None, None

    if parsed.kind == "canvas":
        if not allow_canvas:
            return None, "当前有效计划未修改画布，不允许以 canvas 作为最终交付物。", None, None
        return "canvas", None, None, None

    if parsed.kind == "pre_step":
        if not allow_pre_step:
            return None, "不能以执行前快照 pre_step 作为最终交付物。", None, None
        assert parsed.step_id is not None
        target_id = _resolve_batch_step_id(
            parsed.step_id,
            succeeded_by_id=succeeded_by_id,
            new_by_id={},
            next_version=next_version,
        )
        if target_id is None or target_id not in succeeded_by_id:
            return None, f"找不到已完成步骤 {parsed.step_id} 的执行前快照。", None, None
        return f"pre_step:{target_id}", None, succeeded_by_id[target_id], None

    assert parsed.step_id is not None
    target_id = _resolve_batch_step_id(
        parsed.step_id,
        succeeded_by_id=succeeded_by_id,
        new_by_id=new_by_id,
        next_version=next_version,
    )
    if target_id is None:
        return (
            None,
            f"引用了不存在或已被取代的步骤 {parsed.step_id}。",
            None,
            None,
        )

    target = new_by_id.get(target_id) or succeeded_by_id[target_id]
    if target["tool"] not in plan_mod._ARTIFACT_PRODUCERS:
        return None, f"步骤 {target_id}（{target['tool']}）不产出可引用的图片资产。", None, None

    expected = plan_mod._expected_artifact_count(target)
    if expected == 1:
        if parsed.index is not None and parsed.index >= 1:
            return None, f"步骤 {target_id} 仅产出 1 张图，索引 {parsed.index} 越界。", None, None
        return f"step:{target_id}", None, target, 0
    if parsed.index is None:
        return (
            None,
            f"步骤 {target_id} 预期产出 {expected} 张图，必须带索引（如 step:{target_id}:0）。",
            None,
            None,
        )
    if parsed.index >= expected:
        return (
            None,
            f"步骤 {target_id} 预期产出 {expected} 张图，索引 {parsed.index} 越界。",
            None,
            None,
        )
    return f"step:{target_id}:{parsed.index}", None, target, parsed.index


def validate_and_build_revision(
    existing_steps: list[dict[str, Any]],
    state: GoalState,
    obs_result: ObservationResult,
    *,
    document: LayerDocument,
    goal: str,
    allowed_tools: Sequence[str] | None = None,
    completed_step_id: str | None = None,
    completed_step_receipt: dict[str, Any] | None = None,
    trigger: str | None = None,
) -> RevisionOutcome:
    """校验多批次动态修订方案、构建显式跨批次 depends_on、完成交付物重映射与防漂移核查。"""
    raw_new_steps = list(obs_result.revised_steps or [])
    if not raw_new_steps:
        return RevisionOutcome(
            status="invalid",
            reason="观察模型选择 revise，但未给出替换剩余步骤的 revised_steps。",
        )
    if len(raw_new_steps) > plan_mod.MAX_STEPS:
        return RevisionOutcome(
            status="invalid",
            reason=f"修订步骤数量超过上限（{plan_mod.MAX_STEPS} 步）。",
        )

    specs = _resolve_allowed_specs(allowed_tools)
    allowed_names = frozenset(spec.name for spec in specs)
    next_version = state.plan_version + 1

    succeeded_steps = [
        dict(s)
        for s in existing_steps
        if not s.get("superseded") and s.get("status") == plan_mod.SUCCEEDED
    ]
    succeeded_by_id = {s["id"]: s for s in succeeded_steps}
    last_succeeded_id = succeeded_steps[-1]["id"] if succeeded_steps else None

    # 1) 校验新批次每一步的工具白名单、隐藏参数禁令、工具参数、图层与显式跨批次 depends_on
    new_steps: list[dict[str, Any]] = []
    new_by_id: dict[str, dict[str, Any]] = {}
    dynamic_layers = False
    last_idx = len(raw_new_steps) - 1

    corrupted_canvas_step = (
        completed_step_id
        if trigger == "receipt_warning"
        and bool((completed_step_receipt or {}).get("canvas_mutated"))
        else None
    )

    for idx, raw_step in enumerate(raw_new_steps):
        tool_name = str(raw_step.get("tool") or "")
        raw_params = dict(raw_step.get("params") or {})
        if tool_name not in allowed_names:
            return RevisionOutcome(
                status="invalid",
                reason=f"修订步骤包含不允许的工具 {tool_name}。",
            )
        try:
            spec = spec_of(tool_name)
        except UnknownTool as exc:
            return RevisionOutcome(status="invalid", reason=str(exc))

        for hidden_key in spec.agent_hidden:
            if hidden_key in raw_params and raw_params[hidden_key] is not None:
                return RevisionOutcome(
                    status="invalid",
                    reason=f"修订步骤非法传入服务端隐藏参数 {hidden_key}。",
                )

        try:
            params = tool_service.validate(spec.name, raw_params)
        except tool_service.InvalidParams as exc:
            return RevisionOutcome(status="invalid", reason=f"修订步骤参数无效：{exc}")

        if not dynamic_layers:
            try:
                params = plan_mod._validate_layer(spec.name, params, document, goal, idx)
            except plan_mod.PlanValidationError as exc:
                return RevisionOutcome(status="invalid", reason=f"修订步骤图层校验失败：{exc}")
        if spec.name in plan_mod.LAYER_CREATORS:
            dynamic_layers = True

        step_id = f"r{next_version}_{idx + 1}"
        deps: list[str] = []
        if idx > 0:
            deps.append(new_steps[-1]["id"])
        elif last_succeeded_id is not None:
            deps.append(last_succeeded_id)

        artifact_ref = params.get("artifact_ref")
        if artifact_ref:
            canonical_ref, err, target_step, _ = _normalize_step_ref(
                str(artifact_ref),
                succeeded_by_id=succeeded_by_id,
                new_by_id=new_by_id,
                next_version=next_version,
                allow_canvas=True,
                allow_original=True,
                allow_pre_step=True,
            )
            if err is not None or canonical_ref is None:
                return RevisionOutcome(
                    status="invalid",
                    reason=f"修订步骤 {step_id} 的 artifact_ref 校验失败：{err}",
                )
            params["artifact_ref"] = canonical_ref
            if target_step is not None and target_step["id"] not in deps:
                deps.append(target_step["id"])

        # 若上一步触发了回执告警且已写回画布，严禁修复首步在已损坏画布或损坏产物上叠加修改
        if corrupted_canvas_step is not None and idx == 0:
            eff_ref = params.get("artifact_ref") or "canvas"
            if eff_ref == "canvas" or eff_ref == f"step:{corrupted_canvas_step}":
                return RevisionOutcome(
                    status="rejected_drift",
                    reason=(
                        f"步骤 {corrupted_canvas_step} 触发回执告警且已写回画布，"
                        "当前画布已包含损坏结果；修复步骤必须显式使用 "
                        f"artifact_ref='pre_step:{corrupted_canvas_step}' 或 'original' "
                        "基于未损坏快照重新编辑。"
                    ),
                )

        is_last = idx == last_idx
        observe_after = False if is_last else bool(raw_step.get("observe_after"))
        raw_reason = str(raw_step.get("observe_reason") or "").strip()
        observe_reason = raw_reason or None if observe_after else None

        built = {
            "id": step_id,
            "tool": spec.name,
            "params": params,
            "depends_on": deps,
            "run_id": None,
            "status": plan_mod.PENDING,
            "approved": True,
            "observe_after": observe_after,
            "observe_reason": observe_reason,
            "plan_version": next_version,
        }
        new_steps.append(built)
        new_by_id[step_id] = built

    # 2) 按稳定 deliverable_id 重映射并校验目标防漂移
    combined_active = [*succeeded_steps, *new_steps]
    can_mutate_canvas = _plan_can_mutate_canvas(combined_active, document)
    updated_deliverables: list[DeliverableState] = [
        DeliverableState.model_validate(copy.deepcopy(d.model_dump(mode="json")))
        for d in state.deliverables
    ]
    by_deliv_id = {d.deliverable_id: d for d in updated_deliverables}

    updates_by_id: dict[str, dict[str, Any]] = {}
    for upd in obs_result.deliverable_updates or []:
        did = str(upd.get("deliverable_id") or "")
        if did not in by_deliv_id:
            return RevisionOutcome(
                status="rejected_drift",
                reason=f"修订尝试写入未授权的交付物编号 {did}，已拒绝。",
            )
        updates_by_id[did] = upd

    raw_remap = {str(k): str(v) for k, v in (obs_result.ref_remap or {}).items()}
    applied_remap: dict[str, str] = {}

    for deliv in updated_deliverables:
        old_ref = deliv.artifact_ref
        upd = updates_by_id.get(deliv.deliverable_id)
        candidate_ref: str | None = None

        if upd is not None:
            upd_ratio = upd.get("ratio")
            if deliv.ratio is not None and upd_ratio is not None and str(upd_ratio) != deliv.ratio:
                return RevisionOutcome(
                    status="rejected_drift",
                    reason=(
                        f"修订不得擅自改变交付物 {deliv.deliverable_id} "
                        f"原定比例 {deliv.ratio} -> {upd_ratio}。"
                    ),
                )
            candidate_ref = str(upd["artifact_ref"])
            if upd.get("description"):
                deliv.description = str(upd["description"]).strip()
        elif old_ref in raw_remap:
            candidate_ref = raw_remap[old_ref]
        else:
            candidate_ref = old_ref

        canonical_ref, err, target_step, resolved_idx = _normalize_step_ref(
            candidate_ref,
            succeeded_by_id=succeeded_by_id,
            new_by_id=new_by_id,
            next_version=next_version,
            allow_canvas=can_mutate_canvas,
            allow_original=False,
        )
        if err is not None or canonical_ref is None:
            return RevisionOutcome(
                status="rejected_drift",
                reason=f"交付物 {deliv.deliverable_id} 重映射无效：{err}",
            )

        known_ratio = (
            _known_step_output_ratio(target_step, resolved_idx)
            if target_step is not None
            else _known_canvas_output_ratio(combined_active)
        )
        if deliv.ratio is not None and known_ratio is not None and deliv.ratio != known_ratio:
            return RevisionOutcome(
                status="rejected_drift",
                reason=(
                    f"交付物 {deliv.deliverable_id} 声明比例 {deliv.ratio} "
                    f"与修订后步骤实际产出比例 {known_ratio} 冲突。"
                ),
            )

        if canonical_ref != old_ref:
            if old_ref not in deliv.history_refs:
                deliv.history_refs.append(old_ref)
            deliv.artifact_ref = canonical_ref
            applied_remap[old_ref] = canonical_ref
            # 若重映射到尚未执行的新步骤，重置就绪状态
            if target_step is not None and target_step["id"] in new_by_id:
                deliv.status = "pending"
                deliv.resolved_asset_id = None

    # 校验全部已授权 deliverable_id 均保留且引用不重复
    present_ids = {d.deliverable_id for d in updated_deliverables}
    missing_ids = [
        did for did in state.authorization.approved_deliverable_ids if did not in present_ids
    ]
    if missing_ids:
        return RevisionOutcome(
            status="rejected_drift",
            reason=f"修订丢失了已授权的交付目标（{'、'.join(missing_ids)}）。",
        )
    seen_refs: set[str] = set()
    for deliv in updated_deliverables:
        if deliv.artifact_ref in seen_refs:
            return RevisionOutcome(
                status="rejected_drift",
                reason=f"修订后多个交付物指向重复引用 {deliv.artifact_ref}。",
            )
        seen_refs.add(deliv.artifact_ref)

    # 3) 双层预算与修订上限预检
    additional_tools = len(new_steps)
    additional_images = sum(estimate_step_image_calls(step) for step in new_steps)
    budget_decision = check_revision_budget(
        state,
        additional_tool_calls=additional_tools,
        additional_image_calls=additional_images,
    )
    serialized_deliverables = [d.model_dump(mode="json") for d in updated_deliverables]
    if budget_decision.hard_exceeded:
        return RevisionOutcome(
            status="rejected_hard_limit",
            reason=budget_decision.reason,
            next_plan_version=next_version,
        )
    if budget_decision.needs_reconfirm:
        shortfall_revs = max(
            0, (state.budget.used_revisions + 1) - state.budget.user_approved_revisions
        )
        return RevisionOutcome(
            status="needs_reconfirm",
            reason=budget_decision.reason,
            next_plan_version=next_version,
            new_steps=new_steps,
            updated_deliverables=serialized_deliverables,
            ref_remap=applied_remap,
            extra_tool_calls=budget_decision.shortfall_tool_calls,
            extra_image_calls=budget_decision.shortfall_image_calls,
            extra_revisions=shortfall_revs,
        )

    return RevisionOutcome(
        status="apply",
        reason=obs_result.reason,
        next_plan_version=next_version,
        new_steps=new_steps,
        updated_deliverables=serialized_deliverables,
        ref_remap=applied_remap,
    )
