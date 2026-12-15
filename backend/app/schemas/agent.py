import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.models import AgentRun
from app.models.tool_run import RunStatus
from app.tools import label_of

MAX_MESSAGE = 1000


class MessageIn(BaseModel):
    text: Annotated[str, Field(min_length=1, max_length=MAX_MESSAGE)]

    @field_validator("text")
    @classmethod
    def _require_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("指令不能为空")
        return value


class PlanStepOut(BaseModel):
    id: str
    tool: str
    label: str
    depends_on: list[str] = []
    run_id: uuid.UUID | None = None
    status: str = "pending"

    @classmethod
    def of(cls, step: dict) -> "PlanStepOut":
        run_id = step.get("run_id")
        return cls(
            id=step.get("id") or step["tool"],
            tool=step["tool"],
            label=label_of(step["tool"], step.get("params")),
            depends_on=list(step.get("depends_on") or []),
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

    @classmethod
    def of(cls, turn: AgentRun) -> "TurnOut":
        active_steps = [step for step in turn.plan if not step.get("superseded")]
        raw_diff = next(
            (step.get("recovery_diff") for step in active_steps if step.get("recovery_diff")),
            None,
        )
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
        )
