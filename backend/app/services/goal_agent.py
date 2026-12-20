"""Phase 2.2 多模态目标驱动执行状态机服务。

与 `services/agent.py` 解耦：
- 旧轮次（`AgentRun.goal_state is None`）100% 保持原链路，零退化；
- 新模式（`AgentRun.goal_state is not None`）支持：
  - 2.2A：首次方案确认（含单步付费任务）、画布变更/超范围暂停核对、双层预算原子预占、
    终验额度预留与等待确认不计执行超时；
  - 2.2B：三阶段无锁中途视觉观察（continue/revise/reconfirm/stop）、失败类型分流（不盲调 VLM）、
    数据库检查点 token + state_version/plan_version CAS 校验、租约过期恢复触发、重复回调/并发取消/
    迟到响应防护与选区继承兼容性核验；
  - 2.2C（后续挂载）：多批次动态步骤调整与产物引用重映射。
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.attributes import flag_modified

from app import events, storage
from app.agent import plan as plan_mod
from app.agent.budget import (
    budget_summary,
    check_execution_timeout,
    grant_extra_budget,
    pause_execution_clock,
    release_all_pending_reservations,
    reserve_tool_call,
    reserve_vlm_call,
    settle_reservation,
    start_execution_clock,
)
from app.agent.goal_revision import validate_and_build_revision
from app.agent.goal_state import (
    DeliverableState,
    GoalState,
    ObservationCheckpoint,
    PendingReconfirm,
    SelectionSnapshot,
    dump_goal_state,
    estimate_step_image_calls,
    initial_goal_state,
    load_goal_state,
    parse_iso,
    utcnow_iso,
)
from app.agent.multimodal_observer import (
    ObservationRequest,
    ObservationResult,
    check_selection_compatibility,
    classify_failure_route,
    observe_multimodal,
)
from app.agent.multimodal_planner import (
    MultimodalChatCallable,
    MultimodalPlannerUnavailable,
    MultimodalPlanRequest,
    plan_multimodal,
)
from app.layers import LayerDocument
from app.models import AgentRun, EditSession, ToolRun
from app.models.asset import AssetKind
from app.models.tool_run import RunStatus
from app.services import assets, runs, selections, sessions, tools
from app.tools import spec_of
from app.tools.artifacts import parse_artifact_ref
from app.tools.context import FailureKind, flatten_session

logger = logging.getLogger(__name__)

_DEFAULT_OBS_LEASE_TTL_SECONDS = 120
_MAX_OBS_RECOVERY_ATTEMPTS = 2
_RELEASE_LEASE_LUA = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    "return redis.call('del', KEYS[1]) else return 0 end"
)


def _obs_lease_key(turn_id: uuid.UUID) -> str:
    return f"agent:lease:{turn_id}"


async def _acquire_obs_lease(
    turn_id: uuid.UUID,
    token: str,
    ttl_seconds: int = _DEFAULT_OBS_LEASE_TTL_SECONDS,
    *,
    force: bool = False,
) -> bool:
    key = _obs_lease_key(turn_id)
    client = events.redis_client()
    if force:
        return bool(await client.set(key, token, ex=ttl_seconds))
    return bool(await client.set(key, token, nx=True, ex=ttl_seconds))


async def _is_obs_lease_held(turn_id: uuid.UUID, token: str) -> bool:
    key = _obs_lease_key(turn_id)
    raw = await events.redis_client().get(key)
    if raw is None:
        return False
    val = raw.decode() if isinstance(raw, bytes) else str(raw)
    return val == token


async def _release_obs_lease(turn_id: uuid.UUID, token: str) -> None:
    key = _obs_lease_key(turn_id)
    try:
        await asyncio.shield(
            events.redis_client().eval(_RELEASE_LEASE_LUA, 1, key, token)
        )
    except Exception:
        pass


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


def _should_trigger_observation(
    step: dict[str, Any],
    steps: list[dict[str, Any]],
    receipt: dict[str, Any],
) -> Literal["observe_after", "receipt_warning"] | None:
    warnings = receipt.get("warnings") or []
    if warnings:
        return "receipt_warning"
    has_remaining = any(
        not s.get("superseded") and s["status"] in {plan_mod.PENDING, plan_mod.WAITING}
        for s in steps
    )
    if step.get("observe_after") and has_remaining:
        return "observe_after"
    return None


async def _load_observation_images(
    session: AsyncSession,
    record: EditSession | None,
    run: ToolRun,
    step: dict[str, Any],
) -> list[tuple[str, bytes]]:
    """读取本步真实产出图（与原图参考）供多模态视觉观察；无图时返回空列表禁止盲调 VLM。"""
    images: list[tuple[str, bytes]] = []
    result = run.result or {}
    receipt = result.get("receipt") or {}
    asset_ids = result.get("asset_ids") or []
    step_id = step["id"]

    if record is not None and record.original_asset_id is not None:
        orig_asset = await assets.get_for_user(session, run.user_id, record.original_asset_id)
        if orig_asset is not None and orig_asset.kind != AssetKind.MASK:
            try:
                orig_bytes = await storage.get(orig_asset.storage_key)
                images.append(("会话原图参考（original）", orig_bytes))
            except Exception:
                pass

    loaded_artifacts = 0
    for idx, raw_id in enumerate(asset_ids[:3]):
        try:
            asset = await assets.get_for_user(session, run.user_id, uuid.UUID(str(raw_id)))
            if asset is None or asset.kind == AssetKind.MASK:
                continue
            raw_bytes = await storage.get(asset.storage_key)
            label = (
                f"当前步骤 {step_id} 产出图（step:{step_id}）"
                if len(asset_ids) == 1
                else f"当前步骤 {step_id} 产出图 #{idx}（step:{step_id}:{idx}）"
            )
            images.append((label, raw_bytes))
            loaded_artifacts += 1
        except Exception:
            continue

    if loaded_artifacts == 0 and receipt.get("canvas_mutated") and record is not None:
        try:
            flat_bytes = await flatten_session(session, record)
            images.append((f"当前步骤 {step_id} 修改后的画布", flat_bytes))
            loaded_artifacts += 1
        except Exception:
            pass

    if loaded_artifacts == 0:
        return []
    return images


async def _validate_selection_for_steps(
    session: AsyncSession,
    record: EditSession,
    state: GoalState,
    proposed_steps: list[dict[str, Any]],
) -> tuple[bool, str, list[dict[str, Any]]]:
    """修订步骤继承原选区前严格校验画布几何、遮罩资产归属与目标图层兼容性。"""
    snapshot = state.selection_snapshot
    if snapshot is None:
        return True, "", proposed_steps

    mask_valid = False
    try:
        mask_asset = await assets.get_for_user(
            session, record.user_id, uuid.UUID(snapshot.mask_asset_id)
        )
        mask_valid = mask_asset is not None and mask_asset.kind == AssetKind.MASK
    except Exception:
        mask_valid = False

    document = LayerDocument.model_validate(record.document)
    compat = check_selection_compatibility(
        snapshot, document, proposed_steps, mask_exists_and_valid=mask_valid
    )
    if not compat.compatible:
        return False, compat.reason, proposed_steps
    if compat.needs_mask:
        return True, "", _apply_mask(_copy_steps(proposed_steps), snapshot.mask_asset_id)
    return True, "", proposed_steps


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
    observer_client: MultimodalChatCallable | None = None,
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
    return await advance_goal_turn(session, turn, now=now, observer_client=observer_client)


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

    old_token = state.checkpoint.token if state.checkpoint is not None else None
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
    if old_token:
        await _release_obs_lease(turn.id, old_token)
    for canceled_run in canceled_runs:
        await events.publish(canceled_run.id, runs.snapshot(canceled_run))
    await session.refresh(turn)
    return turn


async def advance_goal_turn(
    session: AsyncSession,
    turn: AgentRun,
    *,
    now: datetime | None = None,
    observer_client: MultimodalChatCallable | None = None,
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
            observer_client=observer_client,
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
    observer_client: MultimodalChatCallable | None = None,
) -> None:
    """异步 worker 完成步骤后的回调入口（幂等防重复回调）。"""
    turn_id = turn.id
    should_continue = await _handle_goal_step_terminal(
        session,
        turn_id,
        run,
        failure_kind=failure_kind,
        now=now,
        already_locked_turn=turn,
        observer_client=observer_client,
    )
    if should_continue:
        refreshed = await session.get(AgentRun, turn_id, populate_existing=True)
        if refreshed is not None:
            await advance_goal_turn(session, refreshed, now=now, observer_client=observer_client)


async def _handle_goal_step_terminal(
    session: AsyncSession,
    turn_id: uuid.UUID,
    run: ToolRun,
    *,
    failure_kind: FailureKind | None,
    now: datetime | None = None,
    already_locked_turn: AgentRun | None = None,
    observer_client: MultimodalChatCallable | None = None,
) -> bool:
    """处理单个步骤终态：失败按类型分流（不盲调 VLM），成功结算预算并按需进入中途观察。"""
    turn = (
        already_locked_turn
        if already_locked_turn is not None
        else await _lock_turn(session, turn_id)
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
    # 重复回调幂等保护：非活跃或已终态步骤直接忽略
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

    # 1) 取消态处理（含执行期间到达的并发取消）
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

    # 2) 失败态按失败类型确定性分流（网络/限流/缺层/权限等无视觉产物错误绝不盲目调用 VLM）
    if run.status is RunStatus.FAILED:
        route = classify_failure_route(
            failure_kind, error=run.error, has_visual_artifact=False
        )
        settle_reservation(state, res_id, consumed=False)
        release_all_pending_reservations(state)
        pause_execution_clock(state, now=now)
        current["status"] = plan_mod.FAILED
        current["failure_kind"] = failure_kind
        current["failure_route"] = route.route
        for step in steps:
            if not step.get("superseded") and step["status"] in {
                plan_mod.PENDING,
                plan_mod.WAITING,
            }:
                step["blocked_by"] = run_id_str
        steps = plan_mod.cancel_remaining(steps)
        state.phase = "failed"
        turn.status = RunStatus.FAILED
        turn.error = route.user_message
        _save_turn(turn, steps, state)
        await session.commit()
        return False

    # 3) 成功态：结算预占预算、同步交付物状态与预期画布指纹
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
            if pre_rev is None or record.revision <= int(pre_rev) + 1:
                state.authorization.expected_canvas_key = fresh_key
                state.authorization.expected_canvas_revision = record.revision
        elif pre_key is None or fresh_key == pre_key:
            state.authorization.expected_canvas_key = fresh_key
            state.authorization.expected_canvas_revision = record.revision

    trigger = _should_trigger_observation(current, steps, receipt)
    _save_turn(turn, steps, state)
    await session.commit()

    if trigger is None:
        return True

    return await _run_mid_observation(
        session,
        turn_id,
        current,
        run,
        trigger=trigger,
        attempt=1,
        now=now,
        observer_client=observer_client,
    )


async def _run_mid_observation(
    session: AsyncSession,
    turn_id: uuid.UUID,
    completed_step: dict[str, Any],
    run: ToolRun,
    *,
    trigger: Literal["observe_after", "receipt_warning", "tool_failure"],
    attempt: int = 1,
    obs_lease_ttl_seconds: int = _DEFAULT_OBS_LEASE_TTL_SECONDS,
    force_acquire_lease: bool = False,
    now: datetime | None = None,
    observer_client: MultimodalChatCallable | None = None,
) -> bool:
    """三阶段无锁中途视觉观察协议：
    Phase 1（短事务持锁）写入检查点 token + 预占 VLM 额度 + 获取 Redis 租约 -> 立即释放行锁；
    Phase 2（无锁）加载真实图片并调用多模态观察模型；
    Phase 3（短事务重锁）按 checkpoint_token + plan_version + state_version 做严格 CAS 核验。
    """
    from app.services import agent as agent_service

    # --- Phase 1: 加锁写入检查点并释放数据库行锁 ---
    turn = await _lock_turn(session, turn_id)
    if turn is None or turn.status is not RunStatus.RUNNING:
        await session.commit()
        return False
    state = load_goal_state(turn.goal_state)
    if state is None or state.phase != "running":
        await session.commit()
        return False

    steps = _copy_steps(turn.plan)
    receipt = (run.result or {}).get("receipt") or {}
    checkpoint_token = uuid.uuid4().hex
    obs_res_id = f"obs:{checkpoint_token}"

    vlm_decision = reserve_vlm_call(
        state, reservation_id=obs_res_id, purpose="observe", now=now
    )
    if not vlm_decision.allowed:
        if vlm_decision.timed_out:
            pause_execution_clock(state, now=now)
            release_all_pending_reservations(state)
            steps = plan_mod.cancel_remaining(steps)
            state.phase = "failed"
            turn.status = RunStatus.FAILED
            turn.error = vlm_decision.reason
            turn.reply = vlm_decision.reason
            _save_turn(turn, steps, state)
            await session.commit()
            return False
        if trigger == "receipt_warning":
            warnings = receipt.get("warnings") or []
            pause_execution_clock(state, now=now)
            state.phase = "awaiting_reconfirm"
            state.pending_reconfirm = PendingReconfirm(
                kind="observer_reconfirm",
                reason=(
                    f"步骤回执触发告警（{'、'.join(str(w) for w in warnings)}），"
                    f"但{vlm_decision.reason}请核对当前图片后再决定继续或取消。"
                ),
                step_id=completed_step["id"],
                canvas_key_at_pause=state.authorization.expected_canvas_key,
                created_at=utcnow_iso(now),
            )
            turn.status = RunStatus.QUEUED
            turn.reply = state.pending_reconfirm.reason
            _save_turn(turn, steps, state)
            await session.commit()
            return False
        state.observations.append(
            {
                "step_id": completed_step["id"],
                "trigger": trigger,
                "action": "skipped_vlm_budget",
                "reason": vlm_decision.reason,
                "at": utcnow_iso(now),
            }
        )
        _save_turn(turn, steps, state)
        await session.commit()
        return True

    acquired = await _acquire_obs_lease(
        turn_id, checkpoint_token, obs_lease_ttl_seconds, force=force_acquire_lease
    )
    if not acquired:
        settle_reservation(state, obs_res_id, consumed=False)
        _save_turn(turn, steps, state, bump_version=False)
        await session.commit()
        return False

    current_dt = now or datetime.now(UTC)
    if current_dt.tzinfo is None:
        current_dt = current_dt.replace(tzinfo=UTC)
    expected_plan_version = state.plan_version
    expected_state_version = state.state_version + 1
    state.phase = "observing"
    state.checkpoint = ObservationCheckpoint(
        token=checkpoint_token,
        step_id=completed_step["id"],
        run_id=str(run.id),
        plan_version=expected_plan_version,
        state_version=expected_state_version,
        trigger=trigger,
        started_at=utcnow_iso(current_dt),
        lease_expires_at=utcnow_iso(current_dt + timedelta(seconds=obs_lease_ttl_seconds)),
        attempts=attempt,
    )
    _save_turn(turn, steps, state, bump_version=True)

    goal_text = turn.goal
    session_id = turn.session_id
    remaining_snapshot = [
        dict(s)
        for s in steps
        if not s.get("superseded") and s["status"] in {plan_mod.PENDING, plan_mod.WAITING}
    ]
    deliverables_snapshot = [d.model_dump(mode="json") for d in state.deliverables]
    acceptance_snapshot = [a.model_dump(mode="json") for a in state.acceptance]
    budget_hint = budget_summary(state, now=current_dt)

    # 立即提交并释放 AgentRun 行锁！
    await session.commit()

    # --- Phase 2: 无锁加载图片并调用多模态观察模型 ---
    obs_result: ObservationResult | None = None
    no_visual_image = False
    obs_error: str | None = None
    try:
        try:
            record = await sessions.load_fresh(session, session_id)
        except sessions.SessionNotFound:
            record = None
        canvas_summary = (
            await agent_service.describe(session, record)
            if record is not None
            else "画布摘要不可用"
        )
        images = await _load_observation_images(session, record, run, completed_step)
        # 读取完毕后释放读事务，不在外部 LLM 调用期间占连接
        await session.commit()

        if not images:
            no_visual_image = True
        else:
            obs_result = await observe_multimodal(
                ObservationRequest(
                    goal=goal_text,
                    completed_step=completed_step,
                    receipt=receipt,
                    remaining_steps=remaining_snapshot,
                    deliverables=deliverables_snapshot,
                    acceptance=acceptance_snapshot,
                    canvas_summary=canvas_summary,
                    artifact_images=images,
                    trigger=trigger,
                    budget_hint=budget_hint,
                    next_batch_prefix=f"r{expected_plan_version + 1}_",
                ),
                model_client=observer_client,
            )
    except Exception as exc:
        logger.exception("中途视觉观察调用异常 turn_id=%s token=%s", turn_id, checkpoint_token)
        obs_error = str(exc)

    # --- Phase 3: 重新加锁并严格执行 CAS token + plan_version + state_version 核验 ---
    try:
        locked = await _lock_turn(session, turn_id)
        if locked is None:
            await session.commit()
            return False
        turn = locked
        state = load_goal_state(turn.goal_state)
        if (
            turn.status is not RunStatus.RUNNING
            or state is None
            or state.phase != "observing"
            or state.checkpoint is None
            or state.checkpoint.token != checkpoint_token
            or state.checkpoint.plan_version != expected_plan_version
            or state.state_version != expected_state_version
        ):
            # 并发取消、租约过期已被接管或迟到响应：严格丢弃，绝不覆盖新状态
            logger.info(
                "丢弃过期或并发取消后的中途观察结果 turn_id=%s token=%s",
                turn_id,
                checkpoint_token,
            )
            await session.commit()
            return False

        steps = _copy_steps(turn.plan)
        state.checkpoint = None

        if no_visual_image:
            settle_reservation(state, obs_res_id, consumed=False)
            state.observations.append(
                {
                    "step_id": completed_step["id"],
                    "trigger": trigger,
                    "action": "skipped_no_image",
                    "reason": "当前步骤没有可读取的视觉产物，跳过视觉模型调用。",
                    "at": utcnow_iso(now),
                }
            )
            if trigger == "receipt_warning":
                pause_execution_clock(state, now=now)
                state.phase = "awaiting_reconfirm"
                state.pending_reconfirm = PendingReconfirm(
                    kind="observer_reconfirm",
                    reason="步骤回执出现告警且无法读取视觉产物，请核对后决定继续或取消。",
                    step_id=completed_step["id"],
                    canvas_key_at_pause=state.authorization.expected_canvas_key,
                    created_at=utcnow_iso(now),
                )
                turn.status = RunStatus.QUEUED
                turn.reply = state.pending_reconfirm.reason
                _save_turn(turn, steps, state)
                await session.commit()
                return False
            state.phase = "running"
            _save_turn(turn, steps, state)
            await session.commit()
            return True

        if obs_result is None:
            settle_reservation(state, obs_res_id, consumed=False)
            pause_execution_clock(state, now=now)
            state.phase = "awaiting_reconfirm"
            state.pending_reconfirm = PendingReconfirm(
                kind="observer_reconfirm",
                reason=(
                    f"中途视觉观察调用失败（{obs_error or '服务暂不可用'}），"
                    "请核对当前图片后决定继续或取消。"
                ),
                step_id=completed_step["id"],
                canvas_key_at_pause=state.authorization.expected_canvas_key,
                created_at=utcnow_iso(now),
            )
            turn.status = RunStatus.QUEUED
            turn.reply = state.pending_reconfirm.reason
            _save_turn(turn, steps, state)
            await session.commit()
            return False

        settle_reservation(state, obs_res_id, consumed=True)
        state.observations.append(
            {
                "step_id": completed_step["id"],
                "trigger": trigger,
                "action": obs_result.action,
                "visual_assessment": obs_result.visual_assessment,
                "reason": obs_result.reason,
                "at": utcnow_iso(now),
            }
        )

        if obs_result.action == "continue":
            state.phase = "running"
            _save_turn(turn, steps, state)
            await session.commit()
            return True

        if obs_result.action == "stop":
            pause_execution_clock(state, now=now)
            release_all_pending_reservations(state)
            steps = plan_mod.cancel_remaining(steps)
            state.phase = "failed"
            turn.status = RunStatus.FAILED
            turn.reply = obs_result.user_message or obs_result.reason
            turn.error = obs_result.reason
            _save_turn(turn, steps, state)
            await session.commit()
            return False

        if obs_result.action == "reconfirm":
            pause_execution_clock(state, now=now)
            pending = PendingReconfirm(
                kind="observer_reconfirm",
                reason=obs_result.reason,
                step_id=completed_step["id"],
                canvas_key_at_pause=state.authorization.expected_canvas_key,
                created_at=utcnow_iso(now),
            )
            if obs_result.revised_steps:
                try:
                    rec = await sessions.load_fresh(session, turn.session_id)
                except sessions.SessionNotFound:
                    rec = None
                if rec is not None:
                    doc = LayerDocument.model_validate(rec.document)
                    outcome = validate_and_build_revision(
                        steps, state, obs_result, document=doc, goal=turn.goal
                    )
                    if outcome.status in {"apply", "needs_reconfirm"}:
                        compat_ok, compat_reason, checked_steps = (
                            await _validate_selection_for_steps(
                                session, rec, state, outcome.new_steps
                            )
                        )
                        if not compat_ok:
                            pending.kind = "selection_incompatible"
                            pending.reason = compat_reason
                        else:
                            pending.proposed_steps = checked_steps
                            pending.proposed_deliverables = outcome.updated_deliverables
                            pending.ref_remap = outcome.ref_remap
                            pending.proposed_extra_tool_calls = outcome.extra_tool_calls
                            pending.proposed_extra_image_calls = outcome.extra_image_calls
                            pending.proposed_extra_revisions = outcome.extra_revisions
            state.phase = "awaiting_reconfirm"
            state.pending_reconfirm = pending
            turn.status = RunStatus.QUEUED
            turn.reply = obs_result.user_message or pending.reason
            _save_turn(turn, steps, state)
            await session.commit()
            return False

        # obs_result.action == "revise"
        return await _apply_observer_revision(
            session,
            turn,
            steps,
            state,
            completed_step=completed_step,
            obs_result=obs_result,
            now=now,
        )
    finally:
        await _release_obs_lease(turn_id, checkpoint_token)


async def _apply_observer_revision(
    session: AsyncSession,
    turn: AgentRun,
    steps: list[dict[str, Any]],
    state: GoalState,
    *,
    completed_step: dict[str, Any],
    obs_result: ObservationResult,
    now: datetime | None = None,
) -> bool:
    """应用观察决策的 revise 分支：完整校验多批次步骤、显式依赖、交付物重映射、选区与双层预算。"""
    try:
        record = await sessions.load_fresh(session, turn.session_id)
    except sessions.SessionNotFound:
        pause_execution_clock(state, now=now)
        release_all_pending_reservations(state)
        steps = plan_mod.cancel_remaining(steps)
        state.phase = "failed"
        turn.status = RunStatus.FAILED
        turn.error = "会话不存在，无法应用修订方案。"
        _save_turn(turn, steps, state)
        await session.commit()
        return False

    document = LayerDocument.model_validate(record.document)
    current_key = _canvas_key(document)
    outcome = validate_and_build_revision(
        steps, state, obs_result, document=document, goal=turn.goal
    )

    if outcome.status == "rejected_hard_limit":
        pause_execution_clock(state, now=now)
        release_all_pending_reservations(state)
        steps = plan_mod.cancel_remaining(steps)
        state.phase = "failed"
        turn.status = RunStatus.FAILED
        turn.error = outcome.reason
        turn.reply = outcome.reason
        _save_turn(turn, steps, state)
        await session.commit()
        return False

    if outcome.status in {"rejected_drift", "invalid"}:
        pause_execution_clock(state, now=now)
        state.phase = "awaiting_reconfirm"
        state.pending_reconfirm = PendingReconfirm(
            kind="goal_change" if outcome.status == "rejected_drift" else "observer_reconfirm",
            reason=outcome.reason,
            step_id=completed_step["id"],
            canvas_key_at_pause=current_key,
            created_at=utcnow_iso(now),
        )
        turn.status = RunStatus.QUEUED
        turn.reply = f"中途观察提出的调整未通过目标防漂移校验，已暂停核对：{outcome.reason}"
        _save_turn(turn, steps, state)
        await session.commit()
        return False

    # 继承原选区前严格校验画布几何与目标图层兼容性
    compat_ok, compat_reason, checked_steps = await _validate_selection_for_steps(
        session, record, state, outcome.new_steps
    )
    if not compat_ok:
        pause_execution_clock(state, now=now)
        state.phase = "awaiting_reconfirm"
        state.pending_reconfirm = PendingReconfirm(
            kind="selection_incompatible",
            reason=compat_reason,
            step_id=completed_step["id"],
            canvas_key_at_pause=current_key,
            created_at=utcnow_iso(now),
        )
        turn.status = RunStatus.QUEUED
        turn.reply = compat_reason
        _save_turn(turn, steps, state)
        await session.commit()
        return False

    # 超出用户授权（但未超系统硬上限）：挂起 awaiting_reconfirm 交由用户显式扩容并确认新批次
    if outcome.status == "needs_reconfirm":
        pause_execution_clock(state, now=now)
        state.phase = "awaiting_reconfirm"
        state.pending_reconfirm = PendingReconfirm(
            kind="budget_exceeded",
            reason=outcome.reason,
            step_id=completed_step["id"],
            canvas_key_at_pause=current_key,
            proposed_extra_tool_calls=outcome.extra_tool_calls,
            proposed_extra_image_calls=outcome.extra_image_calls,
            proposed_extra_revisions=outcome.extra_revisions,
            proposed_steps=checked_steps,
            proposed_deliverables=outcome.updated_deliverables,
            ref_remap=outcome.ref_remap,
            created_at=utcnow_iso(now),
        )
        turn.status = RunStatus.QUEUED
        turn.reply = obs_result.user_message or outcome.reason
        _save_turn(turn, steps, state)
        await session.commit()
        return False

    # 落在用户授权内且全部防漂移与选区核验通过：追加新批次、保留已完成步骤、更新重映射
    archived: list[dict[str, Any]] = []
    for step in steps:
        if step.get("superseded"):
            archived.append(step)
        elif step["status"] in {plan_mod.PENDING, plan_mod.WAITING}:
            archived.append({**step, "status": plan_mod.CANCELED, "superseded": True})
        else:
            archived.append(step)

    merged_steps = archived + checked_steps
    state.plan_version = outcome.next_plan_version
    state.deliverables = [
        DeliverableState.model_validate(d) for d in outcome.updated_deliverables
    ]
    if outcome.ref_remap:
        state.ref_remap.update(outcome.ref_remap)
    state.budget.used_revisions += 1
    state.phase = "running"
    _save_turn(turn, merged_steps, state)
    await session.commit()
    return True


async def recover_stale_observation(
    session: AsyncSession,
    turn_id: uuid.UUID,
    *,
    now: datetime | None = None,
    max_attempts: int = _MAX_OBS_RECOVERY_ATTEMPTS,
    observer_client: MultimodalChatCallable | None = None,
) -> bool:
    """显式恢复触发机制：检测租约丢失或过期的 observing 节点，签发新 token 重入或安全挂起。"""
    locked = await _lock_turn(session, turn_id)
    if locked is None or locked.status is not RunStatus.RUNNING:
        await session.commit()
        return False

    state = load_goal_state(locked.goal_state)
    if state is None or state.phase != "observing" or state.checkpoint is None:
        await session.commit()
        return False

    checkpoint = state.checkpoint
    current_dt = now or datetime.now(UTC)
    if current_dt.tzinfo is None:
        current_dt = current_dt.replace(tzinfo=UTC)
    expires_at = parse_iso(checkpoint.lease_expires_at)

    lease_held = await _is_obs_lease_held(turn_id, checkpoint.token)
    if lease_held and expires_at is not None and current_dt < expires_at:
        # 原 worker 仍持有有效租约且未过期，禁止重复恢复
        await session.commit()
        return False

    steps = _copy_steps(locked.plan)
    settle_reservation(state, f"obs:{checkpoint.token}", consumed=False)
    old_token = checkpoint.token
    next_attempt = checkpoint.attempts + 1
    trigger = checkpoint.trigger

    step = next(
        (s for s in steps if s.get("id") == checkpoint.step_id and not s.get("superseded")),
        None,
    )
    run = await session.get(ToolRun, uuid.UUID(checkpoint.run_id))

    if checkpoint.attempts >= max_attempts or step is None or run is None:
        pause_execution_clock(state, now=current_dt)
        state.checkpoint = None
        state.phase = "awaiting_reconfirm"
        state.pending_reconfirm = PendingReconfirm(
            kind="observation_recovery_exhausted",
            reason="中途视觉观察多次超时未能完成，请核对当前图片后决定继续或取消。",
            step_id=checkpoint.step_id,
            canvas_key_at_pause=state.authorization.expected_canvas_key,
            created_at=utcnow_iso(current_dt),
        )
        locked.status = RunStatus.QUEUED
        locked.reply = state.pending_reconfirm.reason
        _save_turn(locked, steps, state)
        await session.commit()
        await _release_obs_lease(turn_id, old_token)
        return True

    # 释放旧检查点并推进 state_version，令旧 worker 的迟到响应必然被 CAS 丢弃
    state.checkpoint = None
    state.phase = "running"
    _save_turn(locked, steps, state)
    await session.commit()
    await _release_obs_lease(turn_id, old_token)

    should_continue = await _run_mid_observation(
        session,
        turn_id,
        step,
        run,
        trigger=trigger,
        attempt=next_attempt,
        force_acquire_lease=True,
        now=current_dt,
        observer_client=observer_client,
    )
    if should_continue:
        refreshed = await session.get(AgentRun, turn_id, populate_existing=True)
        if refreshed is not None:
            await advance_goal_turn(
                session, refreshed, now=current_dt, observer_client=observer_client
            )
    return True
