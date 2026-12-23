"""Phase 2.2 目标驱动执行状态模型（持久化于 AgentRun.goal_state JSONB）。

设计原则：
- 旧轮次保持 `AgentRun.goal_state is None`，完全走原链路，零侵入、零退化。
- 新模式所有嵌套状态均通过本模块 Pydantic 模型校验与深拷贝序列化，配合
  `state_version` / `plan_version` 递增与 SQLAlchemy `flag_modified`，保证可靠落库。
- 明确分离用户授权上限与系统硬上限，不静默放大一次生图授权；等待用户确认不计入执行超时。
"""

from __future__ import annotations

import copy
import hashlib
import secrets
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.agent.multimodal_planner import (
    _CLOUD_IMAGE_TOOLS,
    AcceptanceCriterion,
    ExecutionScopePreview,
)

GOAL_STATE_SCHEMA_VERSION = "1.1"

GoalPhase = Literal[
    "awaiting_confirm",
    "running",
    "observing",
    "verifying",
    "awaiting_reconfirm",
    "needs_human_review",
    "completed",
    "failed",
    "canceled",
]

ReconfirmKind = Literal[
    "canvas_changed",
    "budget_exceeded",
    "observer_reconfirm",
    "verification_reconfirm",
    "selection_incompatible",
    "goal_change",
    "observation_recovery_exhausted",
    "verification_recovery_exhausted",
]


def new_confirm_token() -> str:
    return secrets.token_urlsafe(18)


def _fallback_confirm_token(*parts: Any) -> str:
    raw = "|".join(str(part) for part in parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def utcnow_iso(now: datetime | None = None) -> str:
    dt = now or datetime.now(UTC)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def estimate_step_image_calls(step: dict[str, Any]) -> int:
    tool = str(step.get("tool") or "")
    if tool not in _CLOUD_IMAGE_TOOLS:
        return 0
    params = step.get("params") or {}
    if tool in {"generate_image", "generate_marketing", "replace_background"}:
        return max(1, int(params.get("count") or 1))
    return 1


class DeliverableState(BaseModel):
    deliverable_id: str = Field(pattern=r"^d\d+$")
    artifact_ref: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=120)
    ratio: str | None = None
    expected_width: int | None = Field(default=None, ge=16, le=16384)
    expected_height: int | None = Field(default=None, ge=16, le=16384)
    background: Literal["transparent", "white", "full_bleed", "unspecified"] | None = None
    required_texts: list[str] = Field(default_factory=list, max_length=12)
    forbidden_texts: list[str] = Field(default_factory=list, max_length=12)
    status: Literal["pending", "ready", "superseded"] = "pending"
    resolved_asset_id: str | None = None
    history_refs: list[str] = Field(default_factory=list)


class AuthorizationScope(BaseModel):
    confirmed: bool = False
    confirmed_at: str | None = None
    confirmed_plan_version: int | None = None
    canvas_key: str
    canvas_revision: int
    canvas_asset_id: str | None = None
    expected_canvas_key: str
    expected_canvas_revision: int
    expected_guard: dict[str, str | int | None] | None = None
    approved_deliverable_ids: list[str] = Field(default_factory=list)
    approved_required_acceptance_ids: list[str] = Field(default_factory=list)
    approved_tool_calls: int = Field(ge=0)
    approved_image_calls: int = Field(ge=0)
    approved_extra_tool_calls: int = Field(default=0, ge=0)
    approved_extra_image_calls: int = Field(default=0, ge=0)
    approved_revisions: int = Field(default=0, ge=0)


class BudgetReservation(BaseModel):
    reservation_id: str
    kind: Literal["tool", "vlm"]
    purpose: str = "step"
    tool_calls: int = Field(default=0, ge=0)
    image_calls: int = Field(default=0, ge=0)
    vlm_calls: int = Field(default=0, ge=0)
    status: Literal["reserved", "settled", "released"] = "reserved"
    created_at: str


class BudgetState(BaseModel):
    # 用户授权上限：默认严格按当前计划核定，绝不将 1 次生图授权自动放大至 3 次
    user_approved_tool_calls: int = Field(ge=0)
    user_approved_image_calls: int = Field(ge=0)
    user_approved_revisions: int = Field(default=0, ge=0)

    # 系统硬上限：即便用户再次授权也不可突破，防止失控循环
    system_hard_tool_calls: int = Field(default=12, ge=1)
    system_hard_image_calls: int = Field(default=6, ge=1)
    system_hard_vlm_calls: int = Field(default=7, ge=2)
    system_hard_revisions: int = Field(default=2, ge=0)
    reserved_final_verify_vlm_calls: int = Field(default=1, ge=1)
    system_execution_timeout_seconds: float = Field(default=300.0, gt=0)

    # 原子预占与已消耗计数
    reserved_tool_calls: int = Field(default=0, ge=0)
    spent_tool_calls: int = Field(default=0, ge=0)
    reserved_image_calls: int = Field(default=0, ge=0)
    spent_image_calls: int = Field(default=0, ge=0)
    reserved_vlm_calls: int = Field(default=0, ge=0)
    spent_vlm_calls: int = Field(default=0, ge=0)
    used_revisions: int = Field(default=0, ge=0)

    # 幂等预占账本（按 step_id 或 checkpoint_token 索引）
    reservations: dict[str, BudgetReservation] = Field(default_factory=dict)

    # 执行时钟：仅累计 running/observing 阶段耗时，awaiting_confirm / awaiting_reconfirm 期间暂停
    active_elapsed_seconds: float = Field(default=0.0, ge=0.0)
    active_started_at: str | None = None


class ObservationCheckpoint(BaseModel):
    token: str = Field(min_length=8)
    kind: Literal["observe", "verify"] = "observe"
    step_id: str = ""
    run_id: str = ""
    plan_version: int = Field(ge=1)
    state_version: int = Field(ge=1)
    trigger: Literal["observe_after", "receipt_warning", "tool_failure", "final_verify"]
    post_auth_replan: bool = False
    verification_round: int = Field(default=0, ge=0)
    started_at: str
    lease_expires_at: str
    attempts: int = Field(default=1, ge=1)


class PendingPostAuthReplan(BaseModel):
    kind: Literal["observe", "verify"] = "observe"
    step_id: str = ""
    source_run_id: str = ""
    trigger: Literal["observe_after", "receipt_warning", "tool_failure", "final_verify"] = (
        "receipt_warning"
    )
    verification_round: int = Field(default=1, ge=1)
    created_at: str


class VerificationState(BaseModel):
    rounds_completed: int = Field(default=0, ge=0)
    repair_rounds_used: int = Field(default=0, ge=0)
    max_repair_rounds: int = Field(default=1, ge=0)
    latest_verdict: Literal["pass", "repair", "reconfirm", "uncertain"] | None = None
    goal_achieved: bool | None = None
    summary: str = ""
    goal_direct_assessment: str = ""
    criteria_results: list[dict[str, Any]] = Field(default_factory=list)
    deliverable_assessments: list[dict[str, Any]] = Field(default_factory=list)
    deterministic_checks: list[dict[str, Any]] = Field(default_factory=list)
    ocr_evidence: list[dict[str, Any]] = Field(default_factory=list)
    uncertain_points: list[str] = Field(default_factory=list)
    guardrail_notes: list[str] = Field(default_factory=list)
    initial_deliverables_snapshot: list[dict[str, Any]] = Field(default_factory=list)
    repaired_deliverables_snapshot: list[dict[str, Any]] = Field(default_factory=list)
    selected_version: Literal["initial", "repaired"] | None = None
    recommended_version: Literal["initial", "repaired"] | None = None
    selection_reason: str = ""
    history: list[dict[str, Any]] = Field(default_factory=list)


class PendingReconfirm(BaseModel):
    kind: ReconfirmKind
    reason: str
    reconfirm_mode: Literal["resume", "apply_proposed_steps", "replan_after_auth"] = "resume"
    step_id: str | None = None
    source_run_id: str | None = None
    source_trigger: (
        Literal["observe_after", "receipt_warning", "tool_failure", "final_verify"] | None
    ) = None
    from_verification: bool = False
    verification_round: int = Field(default=0, ge=0)
    canvas_key_at_pause: str | None = None
    canvas_conflict: Literal["before_execution", "before_apply"] | None = None
    guard_at_pause: dict[str, str | int | None] | None = None
    proposed_extra_tool_calls: int = Field(default=0, ge=0)
    proposed_extra_image_calls: int = Field(default=0, ge=0)
    proposed_extra_revisions: int = Field(default=0, ge=0)
    proposed_steps: list[dict[str, Any]] = Field(default_factory=list)
    proposed_deliverables: list[dict[str, Any]] = Field(default_factory=list)
    ref_remap: dict[str, str] = Field(default_factory=dict)
    created_at: str
    # 一次性确认标识：每次进入新的待确认状态都会轮换，旧确认请求无法批准新出现的核对卡
    confirm_token: str | None = Field(default_factory=new_confirm_token)

    @model_validator(mode="after")
    def _fallback_token(self) -> PendingReconfirm:
        if self.confirm_token is None:
            # 兼容升级前已持久化、缺少标识的旧状态：按内容确定性地回退，避免每次加载漂移
            self.confirm_token = _fallback_confirm_token(
                "reconfirm",
                self.kind,
                self.reconfirm_mode,
                self.reason,
                self.created_at,
                self.step_id,
                self.verification_round,
                self.canvas_key_at_pause,
                self.proposed_extra_tool_calls,
                self.proposed_extra_image_calls,
                self.proposed_extra_revisions,
            )
        return self


class SelectionSnapshot(BaseModel):
    mask_asset_id: str
    canvas_width: int = Field(ge=1)
    canvas_height: int = Field(ge=1)
    layer_ids: list[str] = Field(default_factory=list)


class GoalState(BaseModel):
    schema_version: str = GOAL_STATE_SCHEMA_VERSION
    mode: Literal["multimodal_goal"] = "multimodal_goal"
    phase: GoalPhase = "awaiting_confirm"
    plan_version: int = Field(default=1, ge=1)
    state_version: int = Field(default=1, ge=1)
    # 首次确认的一次性标识；离开 awaiting_confirm 后清除
    confirm_token: str | None = Field(default_factory=new_confirm_token)
    visual_observation: str = ""
    deliverables: list[DeliverableState] = Field(default_factory=list)
    acceptance: list[AcceptanceCriterion] = Field(default_factory=list)
    authorization: AuthorizationScope
    budget: BudgetState
    checkpoint: ObservationCheckpoint | None = None
    pending_post_auth_replan: PendingPostAuthReplan | None = None
    pending_reconfirm: PendingReconfirm | None = None
    ref_remap: dict[str, str] = Field(default_factory=dict)
    observations: list[dict[str, Any]] = Field(default_factory=list)
    selection_snapshot: SelectionSnapshot | None = None
    scope: dict[str, Any] | None = None
    verification: VerificationState = Field(default_factory=VerificationState)
    # 严格独立于 RunStatus.SUCCEEDED：仅当最终业务验收 verdict=="pass" 时为 True
    goal_achieved: bool | None = None
    enable_final_verification: bool = True
    last_progress_at: str | None = None

    @model_validator(mode="after")
    def _fallback_token(self) -> GoalState:
        if self.confirm_token is None and self.phase == "awaiting_confirm":
            self.confirm_token = _fallback_confirm_token(
                "first_confirm",
                self.plan_version,
                self.visual_observation,
                self.authorization.canvas_key,
                self.authorization.canvas_revision,
                self.last_progress_at,
            )
        return self


def initial_goal_state(
    *,
    steps: list[dict[str, Any]],
    deliverables: list[dict[str, Any]],
    acceptance: list[dict[str, Any]],
    visual_observation: str,
    scope: ExecutionScopePreview | None,
    canvas_key: str,
    canvas_revision: int,
    canvas_asset_id: str | None,
    planning_llm_calls: int = 1,
    selection_snapshot: SelectionSnapshot | None = None,
    approved_extra_tool_calls: int = 0,
    approved_extra_image_calls: int = 0,
    approved_revisions: int = 0,
    system_hard_tool_calls: int = 12,
    system_hard_image_calls: int = 6,
    system_hard_vlm_calls: int = 7,
    system_hard_revisions: int = 2,
    reserved_final_verify_vlm_calls: int = 1,
    system_execution_timeout_seconds: float = 300.0,
    enable_final_verification: bool = True,
) -> GoalState:
    """根据 Phase 2.1 多模态规划结果构建首版 GoalState（一律待用户首次确认）。"""
    planned_tools = len(steps)
    planned_images = sum(estimate_step_image_calls(step) for step in steps)
    deliv_models = [DeliverableState.model_validate(item) for item in deliverables]
    acc_models = [AcceptanceCriterion.model_validate(item) for item in acceptance]

    hard_tools = max(system_hard_tool_calls, planned_tools)
    hard_images = max(system_hard_image_calls, planned_images)
    hard_vlm = max(
        system_hard_vlm_calls,
        max(1, planning_llm_calls) + reserved_final_verify_vlm_calls + 1,
    )

    user_tools = min(hard_tools, planned_tools + max(0, approved_extra_tool_calls))
    user_images = min(hard_images, planned_images + max(0, approved_extra_image_calls))
    user_revisions = min(system_hard_revisions, max(0, approved_revisions))

    auth = AuthorizationScope(
        confirmed=False,
        confirmed_at=None,
        confirmed_plan_version=None,
        canvas_key=canvas_key,
        canvas_revision=canvas_revision,
        canvas_asset_id=canvas_asset_id,
        expected_canvas_key=canvas_key,
        expected_canvas_revision=canvas_revision,
        approved_deliverable_ids=[d.deliverable_id for d in deliv_models],
        approved_required_acceptance_ids=[a.id for a in acc_models if a.required],
        approved_tool_calls=planned_tools,
        approved_image_calls=planned_images,
        approved_extra_tool_calls=max(0, approved_extra_tool_calls),
        approved_extra_image_calls=max(0, approved_extra_image_calls),
        approved_revisions=user_revisions,
    )

    budget = BudgetState(
        user_approved_tool_calls=user_tools,
        user_approved_image_calls=user_images,
        user_approved_revisions=user_revisions,
        system_hard_tool_calls=hard_tools,
        system_hard_image_calls=hard_images,
        system_hard_vlm_calls=hard_vlm,
        system_hard_revisions=system_hard_revisions,
        reserved_final_verify_vlm_calls=reserved_final_verify_vlm_calls,
        system_execution_timeout_seconds=system_execution_timeout_seconds,
        spent_vlm_calls=max(1, planning_llm_calls),
        active_elapsed_seconds=0.0,
        active_started_at=None,
    )

    scope_dict = (
        {
            "tool_call_count": scope.tool_call_count,
            "estimated_image_calls": scope.estimated_image_calls,
            "estimated_deliverable_count": scope.estimated_deliverable_count,
            "mid_checkpoints": scope.mid_checkpoints,
            "final_verification": scope.final_verification,
            "max_auto_revisions": user_revisions,
        }
        if scope is not None
        else None
    )

    return GoalState(
        schema_version=GOAL_STATE_SCHEMA_VERSION,
        phase="awaiting_confirm",
        plan_version=1,
        state_version=1,
        visual_observation=visual_observation,
        deliverables=deliv_models,
        acceptance=acc_models,
        authorization=auth,
        budget=budget,
        selection_snapshot=selection_snapshot,
        scope=scope_dict,
        enable_final_verification=enable_final_verification,
        last_progress_at=utcnow_iso(),
    )


def load_goal_state(raw: dict[str, Any] | None) -> GoalState | None:
    if raw is None:
        return None
    return GoalState.model_validate(copy.deepcopy(raw))


def dump_goal_state(state: GoalState, *, bump_version: bool = True) -> dict[str, Any]:
    dumped = state.model_dump(mode="json")
    if bump_version:
        dumped["state_version"] = int(dumped.get("state_version") or 1) + 1
    return dumped
