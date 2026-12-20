"""Phase 2.2 多模态目标驱动执行状态机服务。

与 `services/agent.py` 解耦：
- 旧轮次（`AgentRun.goal_state is None`）100% 保持原链路，零退化；
- 新模式（`AgentRun.goal_state is not None`）实行首次方案确认（含单步付费任务）、
  画布变更/超范围暂停核对、用户授权上限与系统硬上限分离的原子预算预占、
  终验额度预留及等待确认不计执行超时。
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.attributes import flag_modified

from app import events
from app.agent import plan as plan_mod
from app.agent.budget import (
    check_execution_timeout,
    grant_extra_budget,
    pause_execution_clock,
    release_all_pending_reservations,
    reserve_tool_call,
    settle_reservation,
    start_execution_clock,
)
from app.agent.goal_state import (
    GoalState,
    PendingReconfirm,
    SelectionSnapshot,
    dump_goal_state,
    estimate_step_image_calls,
    initial_goal_state,
    load_goal_state,
    utcnow_iso,
)
from app.agent.multimodal_planner import (
    MultimodalChatCallable,
    MultimodalPlannerUnavailable,
    MultimodalPlanRequest,
    plan_multimodal,
)
from app.layers import LayerDocument
from app.models import AgentRun, EditSession, ToolRun
from app.models.tool_run import RunStatus
from app.services import runs, selections, sessions, tools
from app.tools import spec_of
from app.tools.artifacts import parse_artifact_ref
from app.tools.context import FailureKind, flatten_session

logger = logging.getLogger(__name__)


def _canvas_key(document: LayerDocument) -> str:
    return hashlib.sha256(document.model_dump_json().encode()).hexdigest()


def _copy_steps(steps: list) -> list[dict]:
    return [dict(step) for step in steps]


def _save_turn(
    turn: AgentRun, steps: list[dict], state: GoalState, *, bump_version: bool = True
) -> None:
    turn.plan = steps
    turn.goal_state = dump_goal_state(state, bump_version=bump_version)
    flag_modified(turn, "plan")
    flag_modified(turn, "goal_state")


async def _lock_turn(session: AsyncSession, turn_id: uuid.UUID) -> AgentRun | None:
    return await session.scalar(
        select(AgentRun)
        .where(AgentRun.id == turn_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )


def _wants_mask(tool: str) -> bool:
    return "mask_asset_id" in spec_of(tool).params.model_fields


def _apply_mask(steps: list[dict], mask_asset_id: str) -> list[dict]:
    for step in steps:
        params = step["params"]
        if _wants_mask(step["tool"]) and not params.get("mask_asset_id"):
            step["params"] = {**params, "mask_asset_id": mask_asset_id}
    return steps


def _sync_deliverables_for_step(
    state: GoalState,
    step: dict[str, Any],
    run: ToolRun,
    record: EditSession | None,
) -> None:
    result = run.result or {}
    receipt = result.get("receipt") or {}
    asset_ids = result.get("asset_ids") or []
    step_id = step["id"]

    for deliv in state.deliverables:
        try:
            parsed = parse_artifact_ref(deliv.artifact_ref)
        except ValueError:
            continue
        if parsed.kind == "step" and parsed.step_id == step_id:
            idx = 0 if parsed.index is None else parsed.index
            if 0 <= idx < len(asset_ids):
                deliv.resolved_asset_id = str(asset_ids[idx])
                deliv.status = "ready"
        elif parsed.kind == "canvas" and receipt.get("canvas_mutated") and record is not None:
            deliv.resolved_asset_id = str(record.current_asset_id)
            deliv.status = "ready"


async def respond_multimodal(
    session: AsyncSession,
    record: EditSession,
    goal: str,
    *,
    model_client: MultimodalChatCallable | None = None,
    provider: str | None = None,
    model: str | None = None,
    allowed_tools: Sequence[str] | None = None,
    approved_extra_tool_calls: int = 0,
    approved_extra_image_calls: int = 0,
    approved_revisions: int = 0,
    system_hard_tool_calls: int = 12,
    system_hard_image_calls: int = 6,
    system_hard_vlm_calls: int = 6,
    system_hard_revisions: int = 2,
    system_execution_timeout_seconds: float = 300.0,
) -> AgentRun:
    """多模态目标驱动模式规划入口：所有 execute 方案（含单步付费任务）均先停在待确认态。"""
    from app.services import agent as agent_service

    revision = record.revision
    reply, steps, error = "", [], None
    goal_state_payload: dict[str, Any] | None = None
    status = RunStatus.FAILED

    try:
        document = LayerDocument.model_validate(record.document)
        canvas_key = _canvas_key(document)
        canvas_asset_id = str(record.current_asset_id) if record.current_asset_id else None
        context = await agent_service.describe(session, record)
        history = await agent_service.memory_of(session, record)
        image_bytes = await flatten_session(session, record)
        stored_sel = await selections.get(record.id, record.revision)
        selection_snapshot: SelectionSnapshot | None = None
        if stored_sel and stored_sel.get("mask_asset_id"):
            selection_snapshot = SelectionSnapshot(
                mask_asset_id=str(stored_sel["mask_asset_id"]),
                canvas_width=document.width,
                canvas_height=document.height,
                layer_ids=[layer.id for layer in document.layers],
            )
        # 释放事务后再发起外部规划模型请求，绝不跨慢调用持锁
        await session.commit()

        result = await plan_multimodal(
            MultimodalPlanRequest(
                goal=goal,
                canvas_summary=context,
                image_bytes=image_bytes,
                history=history,
                document=document,
            ),
            model_client=model_client,
            provider=provider,
            model=model,
            allowed_tools=allowed_tools,
        )
        reply = result.reply
        error = result.error

        if result.action == "execute":
            steps = _copy_steps(result.plan)
            if selection_snapshot is not None:
                steps = _apply_mask(steps, selection_snapshot.mask_asset_id)
            state = initial_goal_state(
                steps=steps,
                deliverables=result.deliverables,
                acceptance=result.acceptance,
                visual_observation=result.visual_observation,
                scope=result.scope,
                canvas_key=canvas_key,
                canvas_revision=revision,
                canvas_asset_id=canvas_asset_id,
                planning_llm_calls=max(1, result.usage.llm_calls),
                selection_snapshot=selection_snapshot,
                approved_extra_tool_calls=approved_extra_tool_calls,
                approved_extra_image_calls=approved_extra_image_calls,
                approved_revisions=approved_revisions,
                system_hard_tool_calls=system_hard_tool_calls,
                system_hard_image_calls=system_hard_image_calls,
                system_hard_vlm_calls=system_hard_vlm_calls,
                system_hard_revisions=system_hard_revisions,
                system_execution_timeout_seconds=system_execution_timeout_seconds,
            )
            goal_state_payload = dump_goal_state(state, bump_version=False)
            # 新模式实行首次方案确认（含单步付费任务），确认前绝不自动派发工具
            status = RunStatus.QUEUED
        elif result.action in {"clarify", "refuse"}:
            status = RunStatus.SUCCEEDED
        else:
            status = RunStatus.FAILED
            error = error or reply or "多模态规划失败，请重试"
    except MultimodalPlannerUnavailable as exc:
        error = str(exc)
        status = RunStatus.FAILED
    except Exception:
        logger.exception("多模态指令规划异常 session_id=%s", record.id)
        await session.rollback()
        error = "规划失败，请重试"
        status = RunStatus.FAILED

    turn = AgentRun(
        user_id=record.user_id,
        session_id=record.id,
        revision=revision,
        goal=goal,
        reply=reply,
        plan=steps,
        goal_state=goal_state_payload,
        status=status,
        error=error,
    )
    session.add(turn)
    await session.commit()
    await session.refresh(turn)
    return turn


async def confirm_goal_turn(
    session: AsyncSession,
    record: EditSession,
    turn: AgentRun,
    *,
    extra_tool_calls: int = 0,
    extra_image_calls: int = 0,
    extra_revisions: int = 0,
    now: datetime | None = None,
) -> AgentRun:
    """确认首次方案或二次核对卡：核验画布一致性、应用显式授权额度并启动执行时钟。"""
    from app.services.agent import CannotConfirm

    state = load_goal_state(turn.goal_state)
    if state is None:
        raise CannotConfirm
    if turn.status is not RunStatus.QUEUED or state.phase not in {
        "awaiting_confirm",
        "awaiting_reconfirm",
    }:
        raise CannotConfirm

    steps = _copy_steps(turn.plan)
    await session.refresh(record)
    current_doc = LayerDocument.model_validate(record.document)
    current_key = _canvas_key(current_doc)

    # 1) 核对画布是否在等待确认期间被用户手动改动
    if state.phase == "awaiting_confirm" and current_key != state.authorization.canvas_key:
        pause_execution_clock(state, now=now)
        state.phase = "awaiting_reconfirm"
        state.pending_reconfirm = PendingReconfirm(
            kind="canvas_changed",
            reason="确认前检测到画布已被修改，请核对当前画布后再确认执行或取消。",
            canvas_key_at_pause=current_key,
            created_at=utcnow_iso(now),
        )
        turn.reply = state.pending_reconfirm.reason
        _save_turn(turn, steps, state)
        await session.commit()
        await session.refresh(turn)
        return turn

    if (
        state.phase == "awaiting_reconfirm"
        and state.pending_reconfirm is not None
        and state.pending_reconfirm.canvas_key_at_pause is not None
        and current_key != state.pending_reconfirm.canvas_key_at_pause
    ):
        state.pending_reconfirm.canvas_key_at_pause = current_key
        state.pending_reconfirm.reason = (
            "等待二次核对期间画布再次变化，请确认是否基于最新画布继续执行。"
        )
        turn.reply = state.pending_reconfirm.reason
        _save_turn(turn, steps, state)
        await session.commit()
        await session.refresh(turn)
        return turn

    # 2) 应用二次核对的扩容授权或待确认修订（严格受系统硬上限封顶）
    pending = state.pending_reconfirm
    if state.phase == "awaiting_reconfirm" and pending is not None:
        req_tools = max(extra_tool_calls, pending.proposed_extra_tool_calls)
        req_images = max(extra_image_calls, pending.proposed_extra_image_calls)
        req_revs = max(extra_revisions, pending.proposed_extra_revisions)
        if req_tools > 0 or req_images > 0 or req_revs > 0:
            grant_extra_budget(
                state,
                extra_tool_calls=req_tools,
                extra_image_calls=req_images,
                extra_revisions=req_revs,
            )
        if pending.proposed_steps:
            # 替换未执行尾步，保留已完成步骤并递增 plan_version
            new_steps: list[dict[str, Any]] = []
            for step in steps:
                if step.get("superseded"):
                    new_steps.append(step)
                elif step["status"] in {plan_mod.PENDING, plan_mod.WAITING}:
                    new_steps.append({**step, "status": plan_mod.CANCELED, "superseded": True})
                else:
                    new_steps.append(step)
            steps = new_steps + _copy_steps(pending.proposed_steps)
            state.plan_version += 1
            if pending.proposed_deliverables:
                from app.agent.goal_state import DeliverableState

                state.deliverables = [
                    DeliverableState.model_validate(d) for d in pending.proposed_deliverables
                ]
            if pending.ref_remap:
                state.ref_remap.update(pending.ref_remap)
            state.budget.used_revisions += 1
        state.pending_reconfirm = None
    elif extra_tool_calls > 0 or extra_image_calls > 0 or extra_revisions > 0:
        grant_extra_budget(
            state,
            extra_tool_calls=extra_tool_calls,
            extra_image_calls=extra_image_calls,
            extra_revisions=extra_revisions,
        )

    # 3) 刷新授权画布快照与执行状态，启动执行时钟（此前等待确认时间不计入超时）
    state.authorization.confirmed = True
    state.authorization.confirmed_at = utcnow_iso(now)
    state.authorization.confirmed_plan_version = state.plan_version
    state.authorization.canvas_key = current_key
    state.authorization.canvas_revision = record.revision
    state.authorization.canvas_asset_id = (
        str(record.current_asset_id) if record.current_asset_id else None
    )
    state.authorization.expected_canvas_key = current_key
    state.authorization.expected_canvas_revision = record.revision

    for step in steps:
        if not step.get("superseded") and step["status"] in {plan_mod.PENDING, plan_mod.WAITING}:
            step["status"] = plan_mod.PENDING
            step["approved"] = True

    state.phase = "running"
    start_execution_clock(state, now=now)
    turn.status = RunStatus.RUNNING
    turn.error = None
    _save_turn(turn, steps, state)
    await session.commit()
    return await advance_goal_turn(session, turn, now=now)


async def cancel_goal_turn(
    session: AsyncSession,
    record: EditSession,
    turn: AgentRun,
    *,
    now: datetime | None = None,
) -> AgentRun:
    """非阻塞取消目标驱动轮次：支持待确认、二次核对、运行中与中途观察中立即取消。"""
    from app.services.agent import CannotCancel, _sync_or_cancel_runs

    if turn.status.is_terminal:
        raise CannotCancel
    state = load_goal_state(turn.goal_state)
    if state is None:
        raise CannotCancel

    steps = plan_mod.cancel_remaining(_copy_steps(turn.plan))
    canceled_runs = await _sync_or_cancel_runs(session, steps)

    was_observing_or_waiting = state.phase in {
        "awaiting_confirm",
        "awaiting_reconfirm",
        "observing",
    }
    has_cancel_effect = was_observing_or_waiting or any(
        not step.get("superseded")
        and (step["status"] == plan_mod.CANCELED or step.get("cancel_requested"))
        for step in steps
    )
    if not has_cancel_effect:
        await session.rollback()
        raise CannotCancel

    pause_execution_clock(state, now=now)
    release_all_pending_reservations(state)
    state.checkpoint = None
    state.pending_reconfirm = None
    state.phase = "canceled"

    has_inflight_running = any(
        not step.get("superseded") and step["status"] == plan_mod.RUNNING for step in steps
    )
    turn.status = RunStatus.RUNNING if has_inflight_running else RunStatus.CANCELED
    _save_turn(turn, steps, state)
    await session.commit()
    for canceled_run in canceled_runs:
        await events.publish(canceled_run.id, runs.snapshot(canceled_run))
    await session.refresh(turn)
    return turn


async def advance_goal_turn(
    session: AsyncSession,
    turn: AgentRun,
    *,
    now: datetime | None = None,
) -> AgentRun:
    """推进目标驱动轮次的下一步执行：核查超时、画布漂移与原子预算预占。"""
    turn_id = turn.id
    while True:
        locked = await _lock_turn(session, turn_id)
        if locked is None:
            return turn
        turn = locked
        state = load_goal_state(turn.goal_state)
        if state is None or turn.status is not RunStatus.RUNNING or state.phase != "running":
            await session.commit()
            await session.refresh(turn)
            return turn

        steps = _copy_steps(turn.plan)

        # 1) 检查纯执行耗时超时（等待用户确认时间已暂停，不计入）
        timeout_decision = check_execution_timeout(state, now=now)
        if timeout_decision is not None:
            pause_execution_clock(state, now=now)
            release_all_pending_reservations(state)
            steps = plan_mod.cancel_remaining(steps)
            state.phase = "failed"
            turn.status = RunStatus.FAILED
            turn.error = timeout_decision.reason
            turn.reply = timeout_decision.reason
            _save_turn(turn, steps, state)
            await session.commit()
            await session.refresh(turn)
            return turn

        # 2) 寻找下一个就绪的活跃步骤
        active_ready = [s for s in plan_mod.ready(steps) if not s.get("superseded")]
        next_step = active_ready[0] if active_ready else None
        if next_step is None:
            has_inflight = any(
                not s.get("superseded") and s["status"] in {plan_mod.QUEUED, plan_mod.RUNNING}
                for s in steps
            )
            if has_inflight:
                await session.commit()
                await session.refresh(turn)
                return turn
            settled = RunStatus(plan_mod.settle(steps))
            pause_execution_clock(state, now=now)
            release_all_pending_reservations(state)
            state.phase = (
                "completed"
                if settled is RunStatus.SUCCEEDED
                else ("canceled" if settled is RunStatus.CANCELED else "failed")
            )
            turn.status = settled
            _save_turn(turn, steps, state)
            await session.commit()
            await session.refresh(turn)
            return turn

        # 3) 派发前核查画布是否被用户手动修改
        try:
            record = await sessions.load_fresh(session, turn.session_id)
        except sessions.SessionNotFound:
            pause_execution_clock(state, now=now)
            release_all_pending_reservations(state)
            steps = plan_mod.cancel_remaining(steps)
            state.phase = "failed"
            turn.status = RunStatus.FAILED
            turn.error = "编辑会话不存在，已停止执行。"
            _save_turn(turn, steps, state)
            await session.commit()
            await session.refresh(turn)
            return turn

        current_key = _canvas_key(LayerDocument.model_validate(record.document))
        if current_key != state.authorization.expected_canvas_key:
            pause_execution_clock(state, now=now)
            state.phase = "awaiting_reconfirm"
            state.pending_reconfirm = PendingReconfirm(
                kind="canvas_changed",
                reason="执行期间检测到画布已被手动修改，已暂停后续步骤，请核对后确认继续或取消。",
                step_id=next_step["id"],
                canvas_key_at_pause=current_key,
                created_at=utcnow_iso(now),
            )
            turn.status = RunStatus.QUEUED
            turn.reply = state.pending_reconfirm.reason
            _save_turn(turn, steps, state)
            await session.commit()
            await session.refresh(turn)
            return turn

        # 4) 外部调用前原子预占预算（用户授权上限 vs 系统硬上限分离）
        img_calls = estimate_step_image_calls(next_step)
        budget_decision = reserve_tool_call(
            state,
            reservation_id=f"step:{next_step['id']}",
            image_calls=img_calls,
            now=now,
        )
        if not budget_decision.allowed:
            pause_execution_clock(state, now=now)
            if budget_decision.hard_exceeded:
                release_all_pending_reservations(state)
                steps = plan_mod.cancel_remaining(steps)
                state.phase = "failed"
                turn.status = RunStatus.FAILED
                turn.error = budget_decision.reason
                turn.reply = budget_decision.reason
            else:
                state.phase = "awaiting_reconfirm"
                state.pending_reconfirm = PendingReconfirm(
                    kind="budget_exceeded",
                    reason=budget_decision.reason,
                    step_id=next_step["id"],
                    canvas_key_at_pause=current_key,
                    proposed_extra_tool_calls=budget_decision.shortfall_tool_calls,
                    proposed_extra_image_calls=budget_decision.shortfall_image_calls,
                    created_at=utcnow_iso(now),
                )
                turn.status = RunStatus.QUEUED
                turn.reply = budget_decision.reason
            _save_turn(turn, steps, state)
            await session.commit()
            await session.refresh(turn)
            return turn

        # 5) 创建 ToolRun 并提交预占记录后释放锁再派发
        run = await tools.create_run(
            session,
            turn.user_id,
            next_step["tool"],
            next_step["params"],
            turn.session_id,
            commit=False,
        )
        run_id_str = str(run.id)
        next_step["run_id"] = run_id_str
        next_step["status"] = run.status.value
        next_step["pre_canvas_key"] = current_key
        next_step["pre_canvas_revision"] = record.revision
        turn.status = RunStatus.RUNNING
        _save_turn(turn, steps, state)
        await session.commit()
        await session.refresh(run)

        is_queued = spec_of(next_step["tool"]).queued
        failure_kind = await tools.dispatch(session, run, notify_plan=False)
        if is_queued:
            await session.refresh(turn)
            return turn

        should_continue = await _handle_goal_step_terminal(
            session,
            turn_id,
            run,
            failure_kind=failure_kind,
            now=now,
        )
        if not should_continue:
            refreshed = await session.get(AgentRun, turn_id, populate_existing=True)
            return refreshed or turn


async def continue_goal_plan(
    session: AsyncSession,
    turn: AgentRun,
    run: ToolRun,
    *,
    failure_kind: FailureKind | None = None,
    now: datetime | None = None,
) -> None:
    """异步 worker 完成步骤后的回调入口（已持有 AgentRun 行锁由调用方传入或重新加锁）。"""
    turn_id = turn.id
    should_continue = await _handle_goal_step_terminal(
        session,
        turn_id,
        run,
        failure_kind=failure_kind,
        now=now,
        already_locked_turn=turn,
    )
    if should_continue:
        refreshed = await session.get(AgentRun, turn_id, populate_existing=True)
        if refreshed is not None:
            await advance_goal_turn(session, refreshed, now=now)


async def _handle_goal_step_terminal(
    session: AsyncSession,
    turn_id: uuid.UUID,
    run: ToolRun,
    *,
    failure_kind: FailureKind | None,
    now: datetime | None = None,
    already_locked_turn: AgentRun | None = None,
) -> bool:
    """处理单个步骤终态：结算预占预算、同步交付物与画布预期状态。"""
    turn = already_locked_turn if already_locked_turn is not None else await _lock_turn(
        session, turn_id
    )
    if turn is None:
        return False
    state = load_goal_state(turn.goal_state)
    if state is None:
        await session.commit()
        return False

    steps = _copy_steps(turn.plan)
    run_id_str = str(run.id)
    current = next((s for s in steps if s.get("run_id") == run_id_str), None)
    if (
        current is None
        or current.get("superseded")
        or current["status"] not in {plan_mod.QUEUED, plan_mod.RUNNING}
    ):
        await session.commit()
        return False

    await session.refresh(run)
    if not run.status.is_terminal or run.tool != current["tool"] or run.user_id != turn.user_id:
        await session.commit()
        return False
    if failure_kind is None and run.failure_kind:
        failure_kind = FailureKind(run.failure_kind)

    res_id = f"step:{current['id']}"

    # 取消态处理（含执行期间到达的并发取消）
    if (
        state.phase == "canceled"
        or current.get("cancel_requested")
        or turn.status is RunStatus.CANCELED
        or run.status is RunStatus.CANCELED
        or any(s["status"] == plan_mod.CANCELED and not s.get("superseded") for s in steps)
    ):
        settle_reservation(state, res_id, consumed=(run.status is RunStatus.SUCCEEDED))
        release_all_pending_reservations(state)
        pause_execution_clock(state, now=now)
        current["status"] = (
            plan_mod.CANCELED
            if (
                run.status is RunStatus.CANCELED
                or (run.status is RunStatus.FAILED and current.get("cancel_requested"))
            )
            else run.status.value
        )
        steps = plan_mod.cancel_remaining(steps)
        state.phase = "canceled"
        turn.status = RunStatus(plan_mod.settle(steps))
        _save_turn(turn, steps, state)
        await session.commit()
        return False

    # 失败态处理（绝不修改 run.result，保障 /retry 与失败核验语义）
    if run.status is RunStatus.FAILED:
        settle_reservation(state, res_id, consumed=False)
        release_all_pending_reservations(state)
        pause_execution_clock(state, now=now)
        current["status"] = plan_mod.FAILED
        current["failure_kind"] = failure_kind
        for step in steps:
            if not step.get("superseded") and step["status"] in {
                plan_mod.PENDING,
                plan_mod.WAITING,
            }:
                step["blocked_by"] = run_id_str
        steps = plan_mod.cancel_remaining(steps)
        state.phase = "failed"
        turn.status = RunStatus.FAILED
        turn.error = run.error or "执行失败，请重试"
        _save_turn(turn, steps, state)
        await session.commit()
        return False

    # 成功态：结算预占预算、同步交付物状态与预期画布指纹
    settle_reservation(state, res_id, consumed=True)
    current["status"] = plan_mod.SUCCEEDED

    record = None
    try:
        record = await sessions.load_fresh(session, turn.session_id)
    except sessions.SessionNotFound:
        record = None

    _sync_deliverables_for_step(state, current, run, record)

    receipt = (run.result or {}).get("receipt") or {}
    if record is not None:
        fresh_key = _canvas_key(LayerDocument.model_validate(record.document))
        pre_key = current.get("pre_canvas_key")
        pre_rev = current.get("pre_canvas_revision")
        if receipt.get("canvas_mutated"):
            # 正常画布写入递增 1 个修订号；若修订号跃迁超过 1 说明有外部手动修改
            if pre_rev is None or record.revision <= int(pre_rev) + 1:
                state.authorization.expected_canvas_key = fresh_key
                state.authorization.expected_canvas_revision = record.revision
        elif pre_key is None or fresh_key == pre_key:
            # 非画布工具未改动画布，且期间未被外部手动修改
            state.authorization.expected_canvas_key = fresh_key
            state.authorization.expected_canvas_revision = record.revision

    _save_turn(turn, steps, state)
    await session.commit()
    return True
