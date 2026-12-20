"""Phase 2.2 原子预算预占、双层上限控制与执行超时时钟。

核心不变量：
1. 用户授权上限（user_approved_*）与系统硬上限（system_hard_*）严格分离：
   - 超过系统硬上限直接拒绝（不可通过二次确认突破）；
   - 仅超过用户授权上限但未超硬上限时，返回 needs_reconfirm=True，交由用户显式确认扩容；
   - 不默认将一次生图授权自动放大至多次。
2. 外部调用前原子预占（reserve -> commit DB），结束后幂等结算（settle consumed=True/False）。
3. 中途 VLM 观察永远无法挤占为最终验收预留的 `reserved_final_verify_vlm_calls` 额度。
4. 执行超时时钟仅在 `running` / `observing` 期间走表，等待用户确认不计入执行超时。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from app.agent.goal_state import (
    BudgetReservation,
    BudgetState,
    GoalState,
    parse_iso,
    utcnow_iso,
)


@dataclass(frozen=True)
class BudgetDecision:
    allowed: bool
    hard_exceeded: bool = False
    needs_reconfirm: bool = False
    timed_out: bool = False
    reason: str = ""
    shortfall_tool_calls: int = 0
    shortfall_image_calls: int = 0


def start_execution_clock(state: GoalState, *, now: datetime | None = None) -> None:
    """进入执行/观察态时启动时钟；已在计时则幂等保持不变。"""
    if state.budget.active_started_at is None:
        state.budget.active_started_at = utcnow_iso(now)


def pause_execution_clock(state: GoalState, *, now: datetime | None = None) -> float:
    """暂停执行时钟并把本段耗时累加进 active_elapsed_seconds（待确认期间不计时）。"""
    started = parse_iso(state.budget.active_started_at)
    if started is None:
        return state.budget.active_elapsed_seconds
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    delta = max(0.0, (current.astimezone(UTC) - started).total_seconds())
    state.budget.active_elapsed_seconds = round(state.budget.active_elapsed_seconds + delta, 3)
    state.budget.active_started_at = None
    return state.budget.active_elapsed_seconds


def active_elapsed_seconds(budget: BudgetState, *, now: datetime | None = None) -> float:
    elapsed = budget.active_elapsed_seconds
    started = parse_iso(budget.active_started_at)
    if started is None:
        return elapsed
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    delta = max(0.0, (current.astimezone(UTC) - started).total_seconds())
    return round(elapsed + delta, 3)


def check_execution_timeout(
    state: GoalState, *, now: datetime | None = None
) -> BudgetDecision | None:
    elapsed = active_elapsed_seconds(state.budget, now=now)
    if elapsed >= state.budget.system_execution_timeout_seconds:
        return BudgetDecision(
            allowed=False,
            hard_exceeded=True,
            timed_out=True,
            reason=(
                f"执行耗时已达系统上限（{int(state.budget.system_execution_timeout_seconds)} 秒），"
                "已停止后续步骤。"
            ),
        )
    return None


def reserve_tool_call(
    state: GoalState,
    *,
    reservation_id: str,
    image_calls: int = 0,
    now: datetime | None = None,
) -> BudgetDecision:
    """在创建 ToolRun 派发前原子预占工具与生图额度（同 reservation_id 幂等）。"""
    timeout_err = check_execution_timeout(state, now=now)
    if timeout_err is not None:
        return timeout_err

    budget = state.budget
    existing = budget.reservations.get(reservation_id)
    if existing is not None:
        if existing.status in {"reserved", "settled"}:
            return BudgetDecision(allowed=True)

    need_tools = 1
    need_images = max(0, int(image_calls))
    projected_tools = budget.spent_tool_calls + budget.reserved_tool_calls + need_tools
    projected_images = budget.spent_image_calls + budget.reserved_image_calls + need_images

    if projected_tools > budget.system_hard_tool_calls:
        return BudgetDecision(
            allowed=False,
            hard_exceeded=True,
            reason=(
                f"工具调用次数将超过系统硬上限（{budget.system_hard_tool_calls} 次），"
                "已停止执行。"
            ),
        )
    if projected_images > budget.system_hard_image_calls:
        return BudgetDecision(
            allowed=False,
            hard_exceeded=True,
            reason=(
                f"图像生成/编辑调用次数将超过系统硬上限（{budget.system_hard_image_calls} 次），"
                "已停止执行。"
            ),
        )

    shortfall_tools = max(0, projected_tools - budget.user_approved_tool_calls)
    shortfall_images = max(0, projected_images - budget.user_approved_image_calls)
    if shortfall_tools > 0 or shortfall_images > 0:
        return BudgetDecision(
            allowed=False,
            needs_reconfirm=True,
            reason=(
                f"继续执行将超出你当前授权额度（需追加 {shortfall_tools} 次工具调用、"
                f"{shortfall_images} 次生图/编辑调用），请确认后再继续。"
            ),
            shortfall_tool_calls=shortfall_tools,
            shortfall_image_calls=shortfall_images,
        )

    budget.reserved_tool_calls += need_tools
    budget.reserved_image_calls += need_images
    budget.reservations[reservation_id] = BudgetReservation(
        reservation_id=reservation_id,
        kind="tool",
        purpose="step",
        tool_calls=need_tools,
        image_calls=need_images,
        status="reserved",
        created_at=utcnow_iso(now),
    )
    return BudgetDecision(allowed=True)


def reserve_vlm_call(
    state: GoalState,
    *,
    reservation_id: str,
    purpose: Literal["observe", "final_verify"] = "observe",
    now: datetime | None = None,
) -> BudgetDecision:
    """在调用多模态模型前原子预占 VLM 额度，严禁中途观察挤占终验预留额度。"""
    timeout_err = check_execution_timeout(state, now=now)
    if timeout_err is not None:
        return timeout_err

    budget = state.budget
    existing = budget.reservations.get(reservation_id)
    if existing is not None and existing.status in {"reserved", "settled"}:
        return BudgetDecision(allowed=True)

    projected = budget.spent_vlm_calls + budget.reserved_vlm_calls + 1
    effective_cap = (
        budget.system_hard_vlm_calls - budget.reserved_final_verify_vlm_calls
        if purpose == "observe"
        else budget.system_hard_vlm_calls
    )
    if projected > effective_cap:
        reason = (
            "中途视觉观察额度已用尽（剩余额度已为最终验收保留）。"
            if purpose == "observe"
            else f"多模态模型调用次数已达系统硬上限（{budget.system_hard_vlm_calls} 次）。"
        )
        return BudgetDecision(allowed=False, hard_exceeded=True, reason=reason)

    budget.reserved_vlm_calls += 1
    budget.reservations[reservation_id] = BudgetReservation(
        reservation_id=reservation_id,
        kind="vlm",
        purpose=purpose,
        vlm_calls=1,
        status="reserved",
        created_at=utcnow_iso(now),
    )
    return BudgetDecision(allowed=True)


def can_guarantee_reverification_vlm(state: GoalState) -> bool:
    """修复启动前校验系统硬 VLM 额度是否足以支撑修复后的第 2 轮复验。"""
    budget = state.budget
    remaining = budget.system_hard_vlm_calls - (budget.spent_vlm_calls + budget.reserved_vlm_calls)
    return remaining >= 1


def settle_reservation(
    state: GoalState,
    reservation_id: str,
    *,
    consumed: bool,
) -> bool:
    """幂等结算预占额度：consumed=True 转为已消耗，False 释放回可用额度。"""
    budget = state.budget
    entry = budget.reservations.get(reservation_id)
    if entry is None or entry.status != "reserved":
        return False

    budget.reserved_tool_calls = max(0, budget.reserved_tool_calls - entry.tool_calls)
    budget.reserved_image_calls = max(0, budget.reserved_image_calls - entry.image_calls)
    budget.reserved_vlm_calls = max(0, budget.reserved_vlm_calls - entry.vlm_calls)
    if consumed:
        budget.spent_tool_calls += entry.tool_calls
        budget.spent_image_calls += entry.image_calls
        budget.spent_vlm_calls += entry.vlm_calls
        entry.status = "settled"
    else:
        entry.status = "released"
    return True


def release_all_pending_reservations(state: GoalState) -> int:
    """取消或异常终止时释放所有未结算的预占额度。"""
    released = 0
    for res_id, entry in list(state.budget.reservations.items()):
        if entry.status == "reserved":
            if settle_reservation(state, res_id, consumed=False):
                released += 1
    return released


def check_revision_budget(
    state: GoalState,
    *,
    additional_tool_calls: int,
    additional_image_calls: int,
) -> BudgetDecision:
    """预检一次动态修订（新增剩余步骤）是否落在用户授权与系统硬上限内。"""
    budget = state.budget
    projected_tools = (
        budget.spent_tool_calls + budget.reserved_tool_calls + max(0, additional_tool_calls)
    )
    projected_images = (
        budget.spent_image_calls + budget.reserved_image_calls + max(0, additional_image_calls)
    )
    projected_revs = budget.used_revisions + 1

    if projected_revs > budget.system_hard_revisions:
        return BudgetDecision(
            allowed=False,
            hard_exceeded=True,
            reason=(
                f"动态修订次数已达系统硬上限（{budget.system_hard_revisions} 次），"
                "不可继续自动重规划。"
            ),
        )
    if projected_tools > budget.system_hard_tool_calls:
        return BudgetDecision(
            allowed=False,
            hard_exceeded=True,
            reason=(
                f"修订后总工具调用次数将超过系统硬上限（{budget.system_hard_tool_calls} 次）。"
            ),
        )
    if projected_images > budget.system_hard_image_calls:
        return BudgetDecision(
            allowed=False,
            hard_exceeded=True,
            reason=(
                "修订后总生图/编辑调用次数将超过系统硬上限"
                f"（{budget.system_hard_image_calls} 次）。"
            ),
        )

    shortfall_tools = max(0, projected_tools - budget.user_approved_tool_calls)
    shortfall_images = max(0, projected_images - budget.user_approved_image_calls)
    shortfall_revs = max(0, projected_revs - budget.user_approved_revisions)
    if shortfall_tools > 0 or shortfall_images > 0 or shortfall_revs > 0:
        return BudgetDecision(
            allowed=False,
            needs_reconfirm=True,
            reason=(
                f"调整方案需超出当前用户授权（需追加 {shortfall_tools} 次工具调用、"
                f"{shortfall_images} 次生图/编辑调用），请确认后再执行。"
            ),
            shortfall_tool_calls=shortfall_tools,
            shortfall_image_calls=shortfall_images,
        )
    return BudgetDecision(allowed=True)


def grant_extra_budget(
    state: GoalState,
    *,
    extra_tool_calls: int = 0,
    extra_image_calls: int = 0,
    extra_revisions: int = 0,
) -> tuple[int, int, int]:
    """在用户显式确认时扩容用户授权上限（严格受系统硬上限封顶）。"""
    budget = state.budget
    auth = state.authorization

    new_tools = min(
        budget.system_hard_tool_calls,
        budget.user_approved_tool_calls + max(0, extra_tool_calls),
    )
    new_images = min(
        budget.system_hard_image_calls,
        budget.user_approved_image_calls + max(0, extra_image_calls),
    )
    new_revs = min(
        budget.system_hard_revisions,
        budget.user_approved_revisions + max(0, extra_revisions),
    )

    granted_tools = new_tools - budget.user_approved_tool_calls
    granted_images = new_images - budget.user_approved_image_calls
    granted_revs = new_revs - budget.user_approved_revisions

    budget.user_approved_tool_calls = new_tools
    budget.user_approved_image_calls = new_images
    budget.user_approved_revisions = new_revs
    auth.approved_extra_tool_calls += granted_tools
    auth.approved_extra_image_calls += granted_images
    auth.approved_revisions = new_revs
    return granted_tools, granted_images, granted_revs


def budget_summary(state: GoalState, *, now: datetime | None = None) -> dict[str, object]:
    b = state.budget
    return {
        "user_approved_tool_calls": b.user_approved_tool_calls,
        "user_approved_image_calls": b.user_approved_image_calls,
        "user_approved_revisions": b.user_approved_revisions,
        "system_hard_tool_calls": b.system_hard_tool_calls,
        "system_hard_image_calls": b.system_hard_image_calls,
        "system_hard_vlm_calls": b.system_hard_vlm_calls,
        "system_hard_revisions": b.system_hard_revisions,
        "reserved_final_verify_vlm_calls": b.reserved_final_verify_vlm_calls,
        "spent_tool_calls": b.spent_tool_calls,
        "reserved_tool_calls": b.reserved_tool_calls,
        "spent_image_calls": b.spent_image_calls,
        "reserved_image_calls": b.reserved_image_calls,
        "spent_vlm_calls": b.spent_vlm_calls,
        "reserved_vlm_calls": b.reserved_vlm_calls,
        "used_revisions": b.used_revisions,
        "active_elapsed_seconds": active_elapsed_seconds(b, now=now),
        "system_execution_timeout_seconds": b.system_execution_timeout_seconds,
    }
