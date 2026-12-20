import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.agent.budget import budget_summary
from app.agent.goal_state import load_goal_state
from app.models import AgentRun
from app.models.tool_run import RunStatus
from app.tools import label_of

MAX_MESSAGE = 1000


class MessageIn(BaseModel):
    text: Annotated[str, Field(min_length=1, max_length=MAX_MESSAGE)]
    mode: Literal["legacy", "multimodal"] | None = None

    @field_validator("text")
    @classmethod
    def _require_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("指令不能为空")
        return value


class ConfirmIn(BaseModel):
    extra_tool_calls: int = Field(default=0, ge=0, le=8)
    extra_image_calls: int = Field(default=0, ge=0, le=6)
    extra_revisions: int = Field(default=0, ge=0, le=2)
    # 服务端一次性确认标识：旧请求/过期请求无法批准新出现的核对卡
    confirm_token: str | None = Field(default=None, max_length=128)


class PlanStepOut(BaseModel):
    id: str
    tool: str
    label: str
    params: dict[str, Any] = {}
    depends_on: list[str] = []
    observe_after: bool = False
    run_id: uuid.UUID | None = None
    status: str = "pending"

    @classmethod
    def of(cls, step: dict) -> "PlanStepOut":
        run_id = step.get("run_id")
        return cls(
            id=step.get("id") or step["tool"],
            tool=step["tool"],
            label=label_of(step["tool"], step.get("params")),
            params=dict(step.get("params") or {}),
            depends_on=list(step.get("depends_on") or []),
            observe_after=bool(step.get("observe_after")),
            run_id=uuid.UUID(run_id) if run_id else None,
            status=step.get("status") or ("succeeded" if run_id else "pending"),
        )


class RevisionDiffOut(BaseModel):
    mode: Literal["deterministic", "semantic_confirm"]
    failure_kind: str | None = None
    failure_reason: str = ""
    original_steps: list[dict[str, Any]] = []
    proposed_steps: list[dict[str, Any]] = []
    added_prereqs: list[dict[str, Any]] = []
    target_remaps: list[dict[str, Any]] = []
    order_changes: list[dict[str, Any]] = []
    param_changes: list[dict[str, Any]] = []
    tool_replacements: list[dict[str, Any]] = []
    dropped_steps: list[dict[str, Any]] = []
    warnings: list[str] = []
    summary_lines: list[str] = []


class TurnOut(BaseModel):
    id: uuid.UUID
    revision: int
    goal: str
    reply: str
    status: RunStatus
    error: str | None
    created_at: datetime
    steps: list[PlanStepOut] = []
    revision_card: RevisionDiffOut | None = None
    # Phase 2.2 / 2.3 向后兼容可选字段：旧轮次（goal_state is None）全部保持 None
    goal_phase: str | None = None
    goal_achieved: bool | None = None
    plan_version: int | None = None
    deliverables: list[dict[str, Any]] | None = None
    acceptance: list[dict[str, Any]] | None = None
    scope: dict[str, Any] | None = None
    budget: dict[str, Any] | None = None
    pending_reconfirm: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    observations: list[dict[str, Any]] | None = None
    confirm_token: str | None = None
    can_retry: bool = False

    @classmethod
    def of(cls, turn: AgentRun, *, can_retry: bool = False) -> "TurnOut":
        active_steps = [step for step in turn.plan if not step.get("superseded")]
        raw_diff = next(
            (step.get("recovery_diff") for step in active_steps if step.get("recovery_diff")),
            None,
        )
        goal_state = load_goal_state(getattr(turn, "goal_state", None))
        pending_reconfirm: dict[str, Any] | None = None
        confirm_token: str | None = None
        if goal_state is not None:
            if goal_state.phase == "awaiting_confirm":
                confirm_token = goal_state.confirm_token
            elif (
                goal_state.phase == "awaiting_reconfirm"
                and goal_state.pending_reconfirm is not None
            ):
                confirm_token = goal_state.pending_reconfirm.confirm_token
        if goal_state is not None and goal_state.pending_reconfirm is not None:
            pending_reconfirm = goal_state.pending_reconfirm.model_dump(mode="json")
            pending_reconfirm["proposed_step_labels"] = [
                label_of(str(step.get("tool") or ""), step.get("params"))
                for step in (pending_reconfirm.get("proposed_steps") or [])
                if isinstance(step, dict) and step.get("tool")
            ]
        return cls(
            id=turn.id,
            revision=turn.revision,
            goal=turn.goal,
            reply=turn.reply,
            status=turn.status,
            error=turn.error,
            created_at=turn.created_at,
            steps=[PlanStepOut.of(step) for step in active_steps],
            revision_card=RevisionDiffOut.model_validate(raw_diff) if raw_diff else None,
            goal_phase=goal_state.phase if goal_state is not None else None,
            goal_achieved=goal_state.goal_achieved if goal_state is not None else None,
            plan_version=goal_state.plan_version if goal_state is not None else None,
            deliverables=(
                [d.model_dump(mode="json") for d in goal_state.deliverables]
                if goal_state is not None
                else None
            ),
            acceptance=(
                [a.model_dump(mode="json") for a in goal_state.acceptance]
                if goal_state is not None
                else None
            ),
            scope=dict(goal_state.scope) if goal_state and goal_state.scope else None,
            budget=budget_summary(goal_state) if goal_state is not None else None,
            pending_reconfirm=pending_reconfirm,
            verification=(
                goal_state.verification.model_dump(mode="json")
                if goal_state is not None and goal_state.verification.rounds_completed > 0
                else None
            ),
            observations=(
                [dict(item) for item in goal_state.observations]
                if goal_state is not None
                else None
            ),
            confirm_token=confirm_token,
            can_retry=can_retry,
        )
