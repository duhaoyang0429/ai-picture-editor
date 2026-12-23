"""Phase 2.2 多模态目标驱动执行状态机服务。

与 `services/agent.py` 解耦：
- 旧轮次（`AgentRun.goal_state is None`）100% 保持原链路，零退化；
- 新模式（`AgentRun.goal_state is not None`）支持：
  - 2.2A：首次方案确认（含单步付费任务）、画布变更/超范围暂停核对、双层预算原子预占、
    终验额度预留与等待确认不计执行超时；
  - 2.2B：三阶段无锁中途视觉观察（continue/revise/reconfirm/stop）、失败类型分流（不盲调 VLM）、
    工具完成与观察检查点原子同事务落库（消除崩溃窗口）、数据库 checkpoint_token + plan_version +
    state_version CAS 校验、Redis 租约过期自动恢复、重复回调/并发取消/迟到响应防护与选区核验；
  - 2.2C：多批次动态步骤调整（r{v}_k）、显式跨批次 depends_on、稳定 deliverable_id 重映射、
    授权后补规划（replan_after_auth）与画布污染步的干净回退源（pre_step:<id>）校验。
"""

from __future__ import annotations

import asyncio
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
    PendingPostAuthReplan,
    PendingReconfirm,
    SelectionSnapshot,
    dump_goal_state,
    estimate_step_image_calls,
    initial_goal_state,
    load_goal_state,
    new_confirm_token,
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
from app.layers import LayerDocument, LayerKind
from app.models import AgentRun, EditSession, ToolRun
from app.models.asset import AssetKind
from app.models.tool_run import RunStatus
from app.queue import enqueue_delayed
from app.services import assets, canvas_guard, goal_verify, runs, selections, sessions, tools
from app.services.canvas_guard import document_key as _canvas_key
from app.tools import label_of, spec_of
from app.tools.artifacts import parse_artifact_ref
from app.tools.context import FailureKind, flatten_session

logger = logging.getLogger(__name__)

_DEFAULT_OBS_LEASE_TTL_SECONDS = 120
_MAX_OBS_RECOVERY_ATTEMPTS = 2
_DEFAULT_RUNNING_STALE_GRACE_SECONDS = 30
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


async def _schedule_delayed_recovery(
    turn_id: uuid.UUID, *, checkpoint_token: str, delay_seconds: int
) -> None:
    """进入 observing 后异步投递租约过期恢复检查；队列不可用时由定时扫描兜底。"""
    try:
        await enqueue_delayed(
            "recover_goal_turn",
            turn_id,
            job_id=f"recover:{turn_id}:{checkpoint_token[:12]}",
            defer_by=max(5, delay_seconds),
        )
    except Exception:
        logger.debug("跳过延时恢复投递 turn_id=%s（将由定时扫描兜底）", turn_id)


def _copy_steps(steps: list) -> list[dict]:
    return [dict(step) for step in steps]


def _save_turn(
    turn: AgentRun,
    steps: list[dict],
    state: GoalState,
    *,
    bump_version: bool = True,
    now: datetime | None = None,
) -> None:
    state.last_progress_at = utcnow_iso(now)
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


def _capture_pre_step_snapshot(
    step: dict[str, Any], record: EditSession, document: LayerDocument
) -> None:
    """在派发工具前记录服务端可信的画布与图层资产快照，支撑 pre_step:<step_id> 干净回退。"""
    layer_assets = {
        layer.id: str(layer.asset_id)
        for layer in document.layers
        if layer.kind is LayerKind.IMAGE and layer.asset_id is not None
    }
    target_layer_id = (step.get("params") or {}).get("layer_id")
    if target_layer_id and str(target_layer_id) in layer_assets:
        resolved_target = str(target_layer_id)
    else:
        top_img = next(
            (
                layer.id
                for layer in reversed(document.layers)
                if layer.kind is LayerKind.IMAGE and layer.visible and layer.asset_id is not None
            ),
            None,
        )
        resolved_target = top_img
    step["pre_canvas_asset_id"] = (
        str(record.current_asset_id) if record.current_asset_id else None
    )
    step["pre_layer_asset_ids"] = layer_assets
    step["pre_target_layer_id"] = resolved_target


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


def _default_replan_budget_ask(state: GoalState) -> tuple[int, int, int]:
    """当观察器返回空步骤 reconfirm 请求追加授权时，按当前余量推算默认申请的 1 轮修复额度。"""
    b = state.budget
    avail_tools = b.user_approved_tool_calls - (b.spent_tool_calls + b.reserved_tool_calls)
    avail_images = b.user_approved_image_calls - (b.spent_image_calls + b.reserved_image_calls)
    avail_revs = b.user_approved_revisions - b.used_revisions

    req_tools = (
        min(1, max(0, b.system_hard_tool_calls - b.user_approved_tool_calls))
        if avail_tools <= 0
        else 0
    )
    req_images = (
        min(1, max(0, b.system_hard_image_calls - b.user_approved_image_calls))
        if avail_images <= 0
        else 0
    )
    req_revs = (
        min(1, max(0, b.system_hard_revisions - b.user_approved_revisions))
        if avail_revs <= 0
        else 0
    )
    return req_tools, req_images, req_revs


async def _load_observation_images(
    session: AsyncSession,
    record: EditSession | None,
    run: ToolRun,
    step: dict[str, Any],
) -> list[tuple[str, bytes]]:
    """读取本步真实产出图（与执行前/原图参考）供多模态视觉观察；无图时返回空列表禁止盲调 VLM。"""
    images: list[tuple[str, bytes]] = []
    result = run.result or {}
    receipt = result.get("receipt") or {}
    asset_ids = result.get("asset_ids") or []
    step_id = step["id"]

    # 优先附带该步骤执行前快照（或会话原图）作视觉保真对照
    ref_asset_id_raw = step.get("pre_canvas_asset_id") or (
        str(record.original_asset_id) if record is not None and record.original_asset_id else None
    )
    if ref_asset_id_raw:
        try:
            ref_asset = await assets.get_for_user(session, run.user_id, uuid.UUID(ref_asset_id_raw))
            if ref_asset is not None and ref_asset.kind != AssetKind.MASK:
                ref_bytes = await storage.get(ref_asset.storage_key)
                ref_label = (
                    f"步骤 {step_id} 执行前干净快照（pre_step:{step_id}）"
                    if step.get("pre_canvas_asset_id")
                    else "会话原图参考（original）"
                )
                images.append((ref_label, ref_bytes))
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


def _rebind_selection(steps: list[dict], state: GoalState, guard: dict, doc: LayerDocument) -> None:
    """排队冲突经用户明确确认后，后续步骤不能再使用之前的遮罩。"""
    from app.services.agent import CannotConfirm

    mask = guard.get("mask_asset_id")
    for step in steps:
        if (step.get("superseded") or step["status"] not in {plan_mod.PENDING, plan_mod.WAITING}
                or not _wants_mask(step["tool"])):
            continue
        params = dict(step["params"])
        if not mask and params.get("mask_asset_id"):
            raise CannotConfirm("原选区已失效，请先重新选择区域，或取消任务。")
        params["mask_asset_id"] = mask
        if "revision" in params and params["revision"] is not None:
            params["revision"] = guard["revision"]
        step["params"] = params
    state.selection_snapshot = (
        SelectionSnapshot(
            mask_asset_id=mask, canvas_width=doc.width, canvas_height=doc.height,
            layer_ids=[layer.id for layer in doc.layers],
        ) if mask else None
    )


async def confirm_goal_turn(
    session: AsyncSession,
    record: EditSession,
    turn: AgentRun,
    *,
    extra_tool_calls: int = 0,
    extra_image_calls: int = 0,
    extra_revisions: int = 0,
    confirm_token: str | None = None,
    now: datetime | None = None,
    observer_client: MultimodalChatCallable | None = None,
    verifier_client: MultimodalChatCallable | None = None,
) -> AgentRun:
    """确认首次方案或二次核对卡：区分已有修订计划应用与授权后补规划（replan_after_auth）。"""
    from app.services.agent import CannotConfirm

    state = load_goal_state(turn.goal_state)
    if state is None:
        raise CannotConfirm
    if turn.status is not RunStatus.QUEUED or state.phase not in {
        "awaiting_confirm",
        "awaiting_reconfirm",
    }:
        raise CannotConfirm

    # 0) 一次性确认标识：进入新的核对卡必然轮换，旧确认请求不得越过画布变化或二次确认
    if state.phase == "awaiting_reconfirm":
        expected_token = (
            state.pending_reconfirm.confirm_token if state.pending_reconfirm is not None else None
        )
        if not confirm_token or not expected_token or confirm_token != expected_token:
            raise CannotConfirm("确认请求已过期，请刷新页面核对最新方案后再确认")
    elif confirm_token is not None:
        if state.confirm_token is None or confirm_token != state.confirm_token:
            raise CannotConfirm("确认请求已过期，请刷新页面核对最新方案后再确认")

    steps = _copy_steps(turn.plan)
    pending = state.pending_reconfirm
    if pending and pending.canvas_conflict:
        record = await sessions.lock_canvas(session, turn.session_id)
        fresh_guard = await canvas_guard.snapshot(record)
        if fresh_guard != pending.guard_at_pause:
            # 旧按钮不能授权提示卡出现之后的另一次切图、撤销或重新选区。
            pending.guard_at_pause = fresh_guard
            pending.canvas_key_at_pause = fresh_guard["document_key"]
            pending.confirm_token = new_confirm_token()
            pending.reason = "核对期间画布或选区再次变化，请检查最新状态后再选择。"
            turn.reply = pending.reason
            _save_turn(turn, steps, state, now=now)
            await session.commit()
            await session.refresh(turn)
            return turn
    else:
        await session.refresh(record)
        fresh_guard = await canvas_guard.snapshot(record)
    current_doc = LayerDocument.model_validate(record.document)
    current_key = fresh_guard["document_key"]

    # 1) 核对画布是否在等待确认期间被用户手动改动
    planned_mask = state.selection_snapshot.mask_asset_id if state.selection_snapshot else None
    if state.phase == "awaiting_confirm" and (
        current_key != state.authorization.canvas_key
        or record.revision != state.authorization.canvas_revision
        or str(record.current_asset_id) != state.authorization.canvas_asset_id
        or fresh_guard["mask_asset_id"] != planned_mask
    ):
        pause_execution_clock(state, now=now)
        state.phase = "awaiting_reconfirm"
        state.pending_reconfirm = PendingReconfirm(
            kind="canvas_changed",
            reconfirm_mode="resume",
            reason="确认前画布或选区已变化，请核对后再确认执行或取消。",
            canvas_conflict="before_execution",
            guard_at_pause=fresh_guard,
            canvas_key_at_pause=current_key,
            created_at=utcnow_iso(now),
        )
        turn.reply = state.pending_reconfirm.reason
        _save_turn(turn, steps, state, now=now)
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
        state.pending_reconfirm.confirm_token = new_confirm_token()
        state.pending_reconfirm.reason = (
            "等待二次核对期间画布再次变化，请确认是否基于最新画布继续执行。"
        )
        turn.reply = state.pending_reconfirm.reason
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        await session.refresh(turn)
        return turn

    # 2) 应用二次核对的扩容授权，并区分已有修订步骤与待生成修订方案（replan_after_auth）
    saved_run: ToolRun | None = None
    replan_after_auth_target: tuple[
        str | None, str | None, Literal["observe_after", "receipt_warning", "tool_failure"]
    ] | None = None
    verify_replan_round: int | None = None

    if state.phase == "awaiting_reconfirm" and pending is not None:
        proposed = (
            pending.proposed_extra_tool_calls,
            pending.proposed_extra_image_calls,
            pending.proposed_extra_revisions,
        )
        requested = (extra_tool_calls, extra_image_calls, extra_revisions)
        # 必须显式同意卡片上列出的追加额度，空请求/旧请求不得自动放大生图或工具授权
        if requested != proposed:
            raise CannotConfirm("追加额度与当前待确认方案不一致，请刷新页面核对后再确认")
        req_tools, req_images, req_revs = requested
        if req_tools > 0 or req_images > 0 or req_revs > 0:
            grant_extra_budget(
                state,
                extra_tool_calls=req_tools,
                extra_image_calls=req_images,
                extra_revisions=req_revs,
            )
        if pending.canvas_conflict:
            if pending.canvas_conflict == "before_apply":
                step = next((s for s in steps if s["id"] == pending.step_id), None)
                if not step or step["status"] != plan_mod.WAITING:
                    raise CannotConfirm("此步骤已更新，请刷新后重试。")
                if not pending.source_run_id or step.get("run_id") != pending.source_run_id:
                    raise CannotConfirm("待应用结果已变化，请刷新后重试。")
                saved_run = await runs.lock(session, uuid.UUID(pending.source_run_id))
                if (
                    saved_run.user_id != turn.user_id or saved_run.session_id != record.id
                    or saved_run.tool != step["tool"]
                    or saved_run.status is not RunStatus.SUCCEEDED
                    or not (saved_run.result or {}).get("deferred_edit")
                ):
                    raise CannotConfirm("该步骤没有可采用的结果。")
                try:
                    await tools.apply_saved_edit(session, record, saved_run)
                except tools.InvalidParams as exc:
                    raise CannotConfirm(str(exc)) from exc
                fresh_guard = await canvas_guard.snapshot(record)
                current_key = fresh_guard["document_key"]
                # 原步骤已经执行过。恢复终态处理，包括交付物同步、观察和后续步骤。
                step["status"] = plan_mod.RUNNING
            else:
                _rebind_selection(steps, state, fresh_guard, current_doc)
        elif pending.reconfirm_mode == "apply_proposed_steps" or pending.proposed_steps:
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
            if pending.from_verification:
                state.verification.repair_rounds_used += 1
                state.goal_achieved = None
        elif pending.reconfirm_mode == "replan_after_auth":
            if pending.from_verification:
                verify_replan_round = max(1, pending.verification_round or 1)
                state.pending_post_auth_replan = PendingPostAuthReplan(
                    kind="verify",
                    trigger="final_verify",
                    verification_round=verify_replan_round,
                    created_at=utcnow_iso(now),
                )
            else:
                if pending.step_id and pending.source_run_id:
                    state.pending_post_auth_replan = PendingPostAuthReplan(
                        kind="observe",
                        step_id=pending.step_id,
                        source_run_id=pending.source_run_id,
                        trigger=pending.source_trigger or "receipt_warning",
                        created_at=utcnow_iso(now),
                    )
                replan_after_auth_target = (
                    pending.step_id,
                    pending.source_run_id,
                    pending.source_trigger or "receipt_warning",
                )
        state.pending_reconfirm = None
    elif extra_tool_calls > 0 or extra_image_calls > 0 or extra_revisions > 0:
        grant_extra_budget(
            state,
            extra_tool_calls=extra_tool_calls,
            extra_image_calls=extra_image_calls,
            extra_revisions=extra_revisions,
        )

    # 3) 刷新授权画布快照与执行状态，启动执行时钟（此前等待确认时间不计入超时）
    state.confirm_token = None
    state.authorization.confirmed = True
    state.authorization.confirmed_at = utcnow_iso(now)
    state.authorization.confirmed_plan_version = state.plan_version
    state.authorization.canvas_key = current_key
    state.authorization.canvas_revision = record.revision
    state.authorization.canvas_asset_id = (
        str(record.current_asset_id) if record.current_asset_id else None
    )
    state.authorization.expected_canvas_key = current_key
    state.authorization.expected_guard = fresh_guard
    state.authorization.expected_canvas_revision = record.revision

    for step in steps:
        if not step.get("superseded") and step["status"] in {plan_mod.PENDING, plan_mod.WAITING}:
            step["status"] = plan_mod.PENDING
            step["approved"] = True

    state.phase = "running"
    start_execution_clock(state, now=now)
    turn.status = RunStatus.RUNNING
    turn.error = None
    if saved_run is not None:
        _save_turn(turn, steps, state, now=now)
        await session.flush()
        proceed = await _handle_goal_step_terminal(
            session, turn.id, saved_run, already_locked_turn=turn, failure_kind=None,
            observer_client=observer_client, now=now,
        )
        if not proceed:
            await session.refresh(turn)
            return turn
        return await advance_goal_turn(
            session, turn, now=now, observer_client=observer_client,
            verifier_client=verifier_client,
        )

    # 若此前终验 reconfirm 尚未生成修复步骤：同事务原子进入 verifying 补规划检查点
    if verify_replan_round is not None:
        prep_status, ver_ctx = goal_verify.prepare_verification_checkpoint_in_tx(
            turn,
            steps,
            state,
            verification_round=verify_replan_round,
            attempt=1,
            obs_lease_ttl_seconds=_DEFAULT_OBS_LEASE_TTL_SECONDS,
            post_auth_replan=True,
            now=now,
        )
        if prep_status != "proceed":
            _save_turn(turn, steps, state, now=now)
            await session.commit()
            await session.refresh(turn)
            return turn
        acquired = await _acquire_obs_lease(
            turn.id,
            ver_ctx["checkpoint_token"],
            ver_ctx["obs_lease_ttl_seconds"],
            force=True,
        )
        if not acquired:
            settle_reservation(state, ver_ctx["vlm_res_id"], consumed=False)
            state.phase = "running"
            state.checkpoint = None
            _save_turn(turn, steps, state, now=now)
            await session.commit()
            await session.refresh(turn)
            return turn
        _save_turn(turn, steps, state, bump_version=True, now=now)
        await session.commit()
        await _schedule_delayed_recovery(
            turn.id,
            checkpoint_token=ver_ctx["checkpoint_token"],
            delay_seconds=ver_ctx["obs_lease_ttl_seconds"] + 5,
        )
        should_continue = await goal_verify.execute_verification_phase2_and_3(
            session,
            turn.id,
            ver_ctx=ver_ctx,
            post_auth_replan=True,
            now=now,
            verifier_client=verifier_client,
        )
        refreshed = await session.get(AgentRun, turn.id, populate_existing=True)
        if not should_continue or refreshed is None:
            return refreshed or turn
        return await advance_goal_turn(
            session,
            refreshed,
            now=now,
            observer_client=observer_client,
            verifier_client=verifier_client,
        )

    # 若此前 reconfirm 尚未生成修订计划：在同一事务内持久化待补规划意图并原子写入 observing 检查点
    if replan_after_auth_target is not None:
        src_step_id, src_run_id, src_trigger = replan_after_auth_target
        src_step = next(
            (s for s in steps if s.get("id") == src_step_id and not s.get("superseded")),
            None,
        )
        src_run = (
            await session.get(ToolRun, uuid.UUID(src_run_id)) if src_run_id is not None else None
        )
        if src_step is None or src_run is None:
            pause_execution_clock(state, now=now)
            release_all_pending_reservations(state)
            state.pending_post_auth_replan = None
            state.phase = "failed"
            turn.status = RunStatus.FAILED
            turn.error = "缺少原观察步骤执行记录，无法生成修复方案，未交付缺陷图。"
            turn.reply = turn.error
            _save_turn(turn, steps, state, now=now)
            await session.commit()
            await session.refresh(turn)
            return turn

        prep_status, obs_ctx = _prepare_observation_checkpoint_in_tx(
            turn,
            steps,
            state,
            src_step,
            src_run,
            trigger=src_trigger,
            attempt=1,
            obs_lease_ttl_seconds=_DEFAULT_OBS_LEASE_TTL_SECONDS,
            post_auth_replan=True,
            now=now,
        )
        if prep_status == "paused_or_failed":
            _save_turn(turn, steps, state, now=now)
            await session.commit()
            await session.refresh(turn)
            return turn

        acquired = await _acquire_obs_lease(
            turn.id,
            obs_ctx["checkpoint_token"],
            obs_ctx["obs_lease_ttl_seconds"],
            force=True,
        )
        if not acquired:
            # 即使租约暂未取得，也保留 pending_post_auth_replan 持久化，绝不误标 completed
            settle_reservation(state, obs_ctx["obs_res_id"], consumed=False)
            state.phase = "running"
            state.checkpoint = None
            _save_turn(turn, steps, state, now=now)
            await session.commit()
            await session.refresh(turn)
            return turn

        _save_turn(turn, steps, state, bump_version=True, now=now)
        await session.commit()
        await _schedule_delayed_recovery(
            turn.id,
            checkpoint_token=obs_ctx["checkpoint_token"],
            delay_seconds=obs_ctx["obs_lease_ttl_seconds"] + 5,
        )
        should_continue = await _execute_observation_phase2_and_3(
            session,
            turn.id,
            src_step,
            src_run,
            trigger=src_trigger,
            obs_ctx=obs_ctx,
            post_auth_replan=True,
            now=now,
            observer_client=observer_client,
        )
        refreshed = await session.get(AgentRun, turn.id, populate_existing=True)
        if not should_continue or refreshed is None:
            return refreshed or turn
        return await advance_goal_turn(
            session,
            refreshed,
            now=now,
            observer_client=observer_client,
            verifier_client=verifier_client,
        )

    _save_turn(turn, steps, state, now=now)
    await session.commit()
    return await advance_goal_turn(
        session,
        turn,
        now=now,
        observer_client=observer_client,
        verifier_client=verifier_client,
    )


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
        "verifying",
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
    state.pending_post_auth_replan = None
    state.pending_reconfirm = None
    state.confirm_token = None
    state.phase = "canceled"
    state.goal_achieved = False

    has_inflight_running = any(
        not step.get("superseded") and step["status"] == plan_mod.RUNNING for step in steps
    )
    turn.status = RunStatus.RUNNING if has_inflight_running else RunStatus.CANCELED
    _save_turn(turn, steps, state, now=now)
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
    verifier_client: MultimodalChatCallable | None = None,
) -> AgentRun:
    """推进目标驱动轮次的下一步执行：核查超时、画布漂移、执行前快照与原子预算预占。"""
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
            _save_turn(turn, steps, state, now=now)
            await session.commit()
            await session.refresh(turn)
            return turn

        # 1.5) 若存在待补规划意图，禁止直接推进或误标 completed，转交补规划观察或终验
        if state.pending_post_auth_replan is not None:
            pending_replan = state.pending_post_auth_replan
            if pending_replan.kind == "verify":
                await session.commit()
                should_cont = await goal_verify.enter_and_run_verification(
                    session,
                    turn_id,
                    verification_round=pending_replan.verification_round,
                    attempt=1,
                    force_acquire_lease=True,
                    post_auth_replan=True,
                    now=now,
                    verifier_client=verifier_client,
                )
                if not should_cont:
                    refreshed = await session.get(AgentRun, turn_id, populate_existing=True)
                    return refreshed or turn
                continue
            src_step = next(
                (
                    s
                    for s in steps
                    if s.get("id") == pending_replan.step_id and not s.get("superseded")
                ),
                None,
            )
            src_run = await session.get(ToolRun, uuid.UUID(pending_replan.source_run_id))
            if src_step is None or src_run is None:
                pause_execution_clock(state, now=now)
                release_all_pending_reservations(state)
                state.pending_post_auth_replan = None
                state.phase = "failed"
                turn.status = RunStatus.FAILED
                turn.error = "待补规划关联的执行记录缺失，未交付缺陷图。"
                turn.reply = turn.error
                _save_turn(turn, steps, state, now=now)
                await session.commit()
                await session.refresh(turn)
                return turn
            await session.commit()
            should_cont = await _enter_and_run_observation(
                session,
                turn_id,
                src_step,
                src_run,
                trigger=pending_replan.trigger,
                attempt=1,
                force_acquire_lease=True,
                post_auth_replan=True,
                now=now,
                observer_client=observer_client,
            )
            if not should_cont:
                refreshed = await session.get(AgentRun, turn_id, populate_existing=True)
                return refreshed or turn
            continue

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
            # 全部活跃步骤成功后进入三阶段无锁最终验收（同事务原子写入 verifying 检查点）
            if (
                settled is RunStatus.SUCCEEDED
                and state.enable_final_verification
                and state.verification.rounds_completed
                < (1 + state.verification.repair_rounds_used)
            ):
                round_num = state.verification.rounds_completed + 1
                prep_status, ver_ctx = goal_verify.prepare_verification_checkpoint_in_tx(
                    turn,
                    steps,
                    state,
                    verification_round=round_num,
                    attempt=1,
                    obs_lease_ttl_seconds=_DEFAULT_OBS_LEASE_TTL_SECONDS,
                    post_auth_replan=False,
                    now=now,
                )
                if prep_status != "proceed":
                    _save_turn(turn, steps, state, now=now)
                    await session.commit()
                    await session.refresh(turn)
                    return turn
                acquired = await _acquire_obs_lease(
                    turn_id,
                    ver_ctx["checkpoint_token"],
                    ver_ctx["obs_lease_ttl_seconds"],
                    force=False,
                )
                if not acquired:
                    settle_reservation(state, ver_ctx["vlm_res_id"], consumed=False)
                    state.phase = "running"
                    state.checkpoint = None
                    _save_turn(turn, steps, state, now=now)
                    await session.commit()
                    await session.refresh(turn)
                    return turn
                _save_turn(turn, steps, state, bump_version=True, now=now)
                await session.commit()
                await _schedule_delayed_recovery(
                    turn_id,
                    checkpoint_token=ver_ctx["checkpoint_token"],
                    delay_seconds=ver_ctx["obs_lease_ttl_seconds"] + 5,
                )
                should_continue = await goal_verify.execute_verification_phase2_and_3(
                    session,
                    turn_id,
                    ver_ctx=ver_ctx,
                    post_auth_replan=False,
                    now=now,
                    verifier_client=verifier_client,
                )
                if should_continue:
                    continue
                refreshed = await session.get(AgentRun, turn_id, populate_existing=True)
                return refreshed or turn

            pause_execution_clock(state, now=now)
            release_all_pending_reservations(state)
            state.phase = (
                "completed"
                if settled is RunStatus.SUCCEEDED
                else ("canceled" if settled is RunStatus.CANCELED else "failed")
            )
            if settled is not RunStatus.SUCCEEDED:
                state.goal_achieved = False
            turn.status = settled
            _save_turn(turn, steps, state, now=now)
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
            _save_turn(turn, steps, state, now=now)
            await session.commit()
            await session.refresh(turn)
            return turn

        current_doc = LayerDocument.model_validate(record.document)
        dispatch_guard = await canvas_guard.snapshot(record)
        current_key = dispatch_guard["document_key"]
        if current_key != state.authorization.expected_canvas_key or (
            state.authorization.expected_guard is not None
            and dispatch_guard != state.authorization.expected_guard
        ):
            pause_execution_clock(state, now=now)
            state.phase = "awaiting_reconfirm"
            state.pending_reconfirm = PendingReconfirm(
                kind="canvas_changed",
                reconfirm_mode="resume",
                reason="派发前画布或选区已变化，已暂停后续步骤，请核对后确认继续或取消。",
                canvas_conflict="before_execution",
                guard_at_pause=dispatch_guard,
                step_id=next_step["id"],
                canvas_key_at_pause=current_key,
                created_at=utcnow_iso(now),
            )
            turn.status = RunStatus.QUEUED
            turn.reply = state.pending_reconfirm.reason
            _save_turn(turn, steps, state, now=now)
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
                    reconfirm_mode="resume",
                    reason=budget_decision.reason,
                    step_id=next_step["id"],
                    canvas_key_at_pause=current_key,
                    proposed_extra_tool_calls=budget_decision.shortfall_tool_calls,
                    proposed_extra_image_calls=budget_decision.shortfall_image_calls,
                    created_at=utcnow_iso(now),
                )
                turn.status = RunStatus.QUEUED
                turn.reply = budget_decision.reason
            _save_turn(turn, steps, state, now=now)
            await session.commit()
            await session.refresh(turn)
            return turn

        # 5) 记录执行前画布与图层干净快照，创建 ToolRun 并提交预占记录后释放锁再派发
        _capture_pre_step_snapshot(next_step, record, current_doc)
        run = await tools.create_run(
            session,
            turn.user_id,
            next_step["tool"],
            next_step["params"],
            turn.session_id,
            commit=False,
            dispatch_guard=dispatch_guard,
        )
        run_id_str = str(run.id)
        next_step["run_id"] = run_id_str
        next_step["status"] = run.status.value
        next_step["pre_canvas_key"] = current_key
        next_step["pre_canvas_revision"] = record.revision
        turn.status = RunStatus.RUNNING
        _save_turn(turn, steps, state, now=now)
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
    verifier_client: MultimodalChatCallable | None = None,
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
            await advance_goal_turn(
                session,
                refreshed,
                now=now,
                observer_client=observer_client,
                verifier_client=verifier_client,
            )


def _prepare_observation_checkpoint_in_tx(
    turn: AgentRun,
    steps: list[dict[str, Any]],
    state: GoalState,
    completed_step: dict[str, Any],
    run: ToolRun,
    *,
    trigger: Literal["observe_after", "receipt_warning", "tool_failure"],
    attempt: int,
    obs_lease_ttl_seconds: int,
    post_auth_replan: bool = False,
    now: datetime | None,
) -> tuple[Literal["proceed", "skip_continue", "paused_or_failed"], dict[str, Any]]:
    """在已持有的 AgentRun 行锁事务内原子预占 VLM 并写入 observing 检查点（消除崩溃窗口）。"""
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
            steps[:] = plan_mod.cancel_remaining(steps)
            state.pending_post_auth_replan = None
            state.phase = "failed"
            turn.status = RunStatus.FAILED
            turn.error = vlm_decision.reason
            turn.reply = vlm_decision.reason
            return "paused_or_failed", {}
        if trigger == "receipt_warning" or post_auth_replan:
            warnings = receipt.get("warnings") or []
            req_t, req_i, req_r = _default_replan_budget_ask(state)
            pause_execution_clock(state, now=now)
            state.phase = "awaiting_reconfirm"
            state.pending_reconfirm = PendingReconfirm(
                kind="observer_reconfirm",
                reconfirm_mode="replan_after_auth",
                reason=(
                    f"步骤回执触发告警（{'、'.join(str(w) for w in warnings)}），"
                    f"但{vlm_decision.reason}请核对当前图片后再决定继续或取消。"
                ),
                step_id=completed_step["id"],
                source_run_id=str(run.id),
                source_trigger=trigger,
                canvas_key_at_pause=state.authorization.expected_canvas_key,
                proposed_extra_tool_calls=req_t,
                proposed_extra_image_calls=req_i,
                proposed_extra_revisions=req_r,
                created_at=utcnow_iso(now),
            )
            turn.status = RunStatus.QUEUED
            turn.reply = state.pending_reconfirm.reason
            return "paused_or_failed", {}
        state.observations.append(
            {
                "step_id": completed_step["id"],
                "step_label": label_of(
                    str(completed_step.get("tool") or ""), completed_step.get("params")
                ),
                "trigger": trigger,
                "action": "skipped_vlm_budget",
                "reason": vlm_decision.reason,
                "at": utcnow_iso(now),
            }
        )
        return "skip_continue", {}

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
        post_auth_replan=post_auth_replan,
        started_at=utcnow_iso(current_dt),
        lease_expires_at=utcnow_iso(current_dt + timedelta(seconds=obs_lease_ttl_seconds)),
        attempts=attempt,
    )
    ctx = {
        "checkpoint_token": checkpoint_token,
        "obs_res_id": obs_res_id,
        "expected_plan_version": expected_plan_version,
        "expected_state_version": expected_state_version,
        "goal_text": turn.goal,
        "session_id": turn.session_id,
        "receipt": receipt,
        "remaining_snapshot": [
            dict(s)
            for s in steps
            if not s.get("superseded") and s["status"] in {plan_mod.PENDING, plan_mod.WAITING}
        ],
        "deliverables_snapshot": [d.model_dump(mode="json") for d in state.deliverables],
        "acceptance_snapshot": [a.model_dump(mode="json") for a in state.acceptance],
        "budget_hint": budget_summary(state, now=current_dt),
        "obs_lease_ttl_seconds": obs_lease_ttl_seconds,
    }
    return "proceed", ctx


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
    """处理单个步骤终态：工具完成与 observing 检查点原子同事务提交，彻底关闭中间崩溃窗口。"""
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
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        return False

    conflict = (run.result or {}).get("canvas_conflict")
    if failure_kind == FailureKind.TARGET_MISSING and run.canvas_guard:
        latest = await sessions.load_fresh(session, turn.session_id)
        if await canvas_guard.snapshot(latest) != run.canvas_guard:
            conflict = "before_execution"
    if conflict in {"before_execution", "before_apply"}:
        # 排队时未调用提供方，释放额度。已生成的候选只计费一次，确认后复用原结果。
        generated = conflict == "before_apply"
        settle_reservation(state, res_id, consumed=generated)
        pause_execution_clock(state, now=now)
        record = await sessions.load_fresh(session, turn.session_id)
        guard = await canvas_guard.snapshot(record)
        current["status"] = plan_mod.WAITING
        if not generated:
            current["run_id"] = None
        if generated:
            reason = (
                "处理期间画布或选区已变化。生成结果已保存到图片墙，当前画布保持不变。"
                if run.result.get("asset_ids")
                else "处理期间画布或选区已变化，编辑结果尚未应用。"
            )
        else:
            reason = "排队期间画布或选区已变化，这一步还未执行。"
        state.phase = "awaiting_reconfirm"
        state.pending_reconfirm = PendingReconfirm(
            kind="canvas_changed", reason=reason, step_id=current["id"],
            source_run_id=str(run.id), canvas_conflict=conflict, guard_at_pause=guard,
            canvas_key_at_pause=guard["document_key"], created_at=utcnow_iso(now),
        )
        turn.status = RunStatus.QUEUED
        turn.reply = reason
        _save_turn(turn, steps, state, now=now)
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
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        return False

    # 3) 成功态：结算预占预算、同步交付物与预期画布，并在同一事务内原子写入 observing 检查点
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
                if pre_rev is not None and record.revision == int(pre_rev) + 1:
                    # 自己的写入使旧修订的选区失效，新选区须再次确认。
                    state.authorization.expected_guard = {
                        "revision": record.revision,
                        "asset_id": str(record.current_asset_id),
                        "document_key": fresh_key,
                        "mask_asset_id": None,
                    }
                state.authorization.expected_canvas_key = fresh_key
                state.authorization.expected_canvas_revision = record.revision
        elif pre_key is None or fresh_key == pre_key:
            state.authorization.expected_canvas_key = fresh_key
            state.authorization.expected_canvas_revision = record.revision

    trigger = _should_trigger_observation(current, steps, receipt)
    if trigger is None:
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        return True

    # 同事务原子写入 observing + checkpoint_token，避免工具完成与检查点创建之间的崩溃窗口
    prep_status, obs_ctx = _prepare_observation_checkpoint_in_tx(
        turn,
        steps,
        state,
        current,
        run,
        trigger=trigger,
        attempt=1,
        obs_lease_ttl_seconds=_DEFAULT_OBS_LEASE_TTL_SECONDS,
        now=now,
    )
    if prep_status == "paused_or_failed":
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        return False
    if prep_status == "skip_continue":
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        return True

    acquired = await _acquire_obs_lease(
        turn_id,
        obs_ctx["checkpoint_token"],
        obs_ctx["obs_lease_ttl_seconds"],
        force=False,
    )
    if not acquired:
        # 已有并发观察者持有租约，撤销预占与检查点以免重复观察
        settle_reservation(state, obs_ctx["obs_res_id"], consumed=False)
        state.phase = "running"
        state.checkpoint = None
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        return False

    _save_turn(turn, steps, state, bump_version=True, now=now)
    await session.commit()

    await _schedule_delayed_recovery(
        turn_id,
        checkpoint_token=obs_ctx["checkpoint_token"],
        delay_seconds=obs_ctx["obs_lease_ttl_seconds"] + 5,
    )
    return await _execute_observation_phase2_and_3(
        session,
        turn_id,
        current,
        run,
        trigger=trigger,
        obs_ctx=obs_ctx,
        post_auth_replan=False,
        now=now,
        observer_client=observer_client,
    )


async def _enter_and_run_observation(
    session: AsyncSession,
    turn_id: uuid.UUID,
    completed_step: dict[str, Any],
    run: ToolRun,
    *,
    trigger: Literal["observe_after", "receipt_warning", "tool_failure"],
    attempt: int = 1,
    obs_lease_ttl_seconds: int = _DEFAULT_OBS_LEASE_TTL_SECONDS,
    force_acquire_lease: bool = False,
    post_auth_replan: bool = False,
    now: datetime | None = None,
    observer_client: MultimodalChatCallable | None = None,
) -> bool:
    """独立进入三阶段无锁观察（用于租约过期恢复或用户追加授权后的 replan_after_auth）。"""
    turn = await _lock_turn(session, turn_id)
    if turn is None or turn.status is not RunStatus.RUNNING:
        await session.commit()
        return False
    state = load_goal_state(turn.goal_state)
    if state is None or state.phase != "running":
        await session.commit()
        return False

    steps = _copy_steps(turn.plan)
    prep_status, obs_ctx = _prepare_observation_checkpoint_in_tx(
        turn,
        steps,
        state,
        completed_step,
        run,
        trigger=trigger,
        attempt=attempt,
        obs_lease_ttl_seconds=obs_lease_ttl_seconds,
        post_auth_replan=post_auth_replan,
        now=now,
    )
    if prep_status == "paused_or_failed":
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        return False
    if prep_status == "skip_continue":
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        return True

    acquired = await _acquire_obs_lease(
        turn_id,
        obs_ctx["checkpoint_token"],
        obs_ctx["obs_lease_ttl_seconds"],
        force=force_acquire_lease,
    )
    if not acquired:
        settle_reservation(state, obs_ctx["obs_res_id"], consumed=False)
        state.phase = "running"
        state.checkpoint = None
        _save_turn(turn, steps, state, bump_version=False, now=now)
        await session.commit()
        return False

    _save_turn(turn, steps, state, bump_version=True, now=now)
    await session.commit()

    await _schedule_delayed_recovery(
        turn_id,
        checkpoint_token=obs_ctx["checkpoint_token"],
        delay_seconds=obs_ctx["obs_lease_ttl_seconds"] + 5,
    )
    return await _execute_observation_phase2_and_3(
        session,
        turn_id,
        completed_step,
        run,
        trigger=trigger,
        obs_ctx=obs_ctx,
        post_auth_replan=post_auth_replan,
        now=now,
        observer_client=observer_client,
    )


async def _execute_observation_phase2_and_3(
    session: AsyncSession,
    turn_id: uuid.UUID,
    completed_step: dict[str, Any],
    run: ToolRun,
    *,
    trigger: Literal["observe_after", "receipt_warning", "tool_failure"],
    obs_ctx: dict[str, Any],
    post_auth_replan: bool = False,
    now: datetime | None = None,
    observer_client: MultimodalChatCallable | None = None,
) -> bool:
    """Phase 2（无锁调用多模态观察模型）+ Phase 3（重锁严格 CAS 核验并落库决策）。"""
    from app.services import agent as agent_service

    checkpoint_token = obs_ctx["checkpoint_token"]
    obs_res_id = obs_ctx["obs_res_id"]
    expected_plan_version = obs_ctx["expected_plan_version"]
    expected_state_version = obs_ctx["expected_state_version"]
    receipt = obs_ctx["receipt"]

    authorization_note = (
        (
            "用户已同意你刚才提出的追加授权请求，当前可用修订与编辑额度已更新（见 budget_state）。"
            f"请立即输出 action='revise'，并给出使用 {f'r{expected_plan_version + 1}_'} 前缀的完整 "
            "revised_steps、deliverable_updates 与 ref_remap；若上一步已写回画布且损坏，"
            f"修复步骤必须使用 artifact_ref='pre_step:{completed_step['id']}'（或 'original'）"
            "基于干净快照重编，严禁在损坏画布上叠加。"
        )
        if post_auth_replan
        else None
    )

    # --- Phase 2: 无锁加载图片并调用多模态观察模型 ---
    obs_result: ObservationResult | None = None
    no_visual_image = False
    obs_error: str | None = None
    try:
        try:
            record = await sessions.load_fresh(session, obs_ctx["session_id"])
        except sessions.SessionNotFound:
            record = None
        canvas_summary = (
            await agent_service.describe(session, record)
            if record is not None
            else "画布摘要不可用"
        )
        images = await _load_observation_images(session, record, run, completed_step)
        await session.commit()

        if not images:
            no_visual_image = True
        else:
            obs_result = await observe_multimodal(
                ObservationRequest(
                    goal=obs_ctx["goal_text"],
                    completed_step=completed_step,
                    receipt=receipt,
                    remaining_steps=obs_ctx["remaining_snapshot"],
                    deliverables=obs_ctx["deliverables_snapshot"],
                    acceptance=obs_ctx["acceptance_snapshot"],
                    canvas_summary=canvas_summary,
                    artifact_images=images,
                    trigger=trigger,
                    budget_hint=obs_ctx["budget_hint"],
                    next_batch_prefix=f"r{expected_plan_version + 1}_",
                    authorization_note=authorization_note,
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
            logger.info(
                "丢弃过期或并发取消后的中途观察结果 turn_id=%s token=%s",
                turn_id,
                checkpoint_token,
            )
            await session.commit()
            return False

        steps = _copy_steps(turn.plan)
        state.checkpoint = None
        state.pending_post_auth_replan = None

        if no_visual_image:
            settle_reservation(state, obs_res_id, consumed=False)
            state.observations.append(
                {
                    "step_id": completed_step["id"],
                    "step_label": label_of(
                        str(completed_step.get("tool") or ""), completed_step.get("params")
                    ),
                    "trigger": trigger,
                    "action": "skipped_no_image",
                    "reason": "当前步骤没有可读取的视觉产物，跳过视觉模型调用。",
                    "at": utcnow_iso(now),
                }
            )
            if trigger == "receipt_warning" or post_auth_replan:
                pause_execution_clock(state, now=now)
                state.phase = "failed"
                turn.status = RunStatus.FAILED
                turn.error = "步骤回执存在告警且无法读取视觉产物，已中止交付，请人工核对。"
                turn.reply = turn.error
                _save_turn(turn, steps, state, now=now)
                await session.commit()
                return False
            state.phase = "running"
            _save_turn(turn, steps, state, now=now)
            await session.commit()
            return True

        if obs_result is None:
            settle_reservation(state, obs_res_id, consumed=False)
            pause_execution_clock(state, now=now)
            state.phase = "awaiting_reconfirm"
            state.pending_reconfirm = PendingReconfirm(
                kind="observer_reconfirm",
                reconfirm_mode="replan_after_auth" if post_auth_replan else "resume",
                reason=(
                    f"中途视觉观察调用失败（{obs_error or '服务暂不可用'}），"
                    "请核对当前图片后决定继续或取消。"
                ),
                step_id=completed_step["id"],
                source_run_id=str(run.id),
                source_trigger=trigger,
                canvas_key_at_pause=state.authorization.expected_canvas_key,
                created_at=utcnow_iso(now),
            )
            turn.status = RunStatus.QUEUED
            turn.reply = state.pending_reconfirm.reason
            _save_turn(turn, steps, state, now=now)
            await session.commit()
            return False

        settle_reservation(state, obs_res_id, consumed=True)
        state.observations.append(
            {
                "step_id": completed_step["id"],
                "step_label": label_of(
                    str(completed_step.get("tool") or ""), completed_step.get("params")
                ),
                "trigger": trigger,
                "post_auth_replan": post_auth_replan,
                "action": obs_result.action,
                "visual_assessment": obs_result.visual_assessment,
                "reason": obs_result.reason,
                "user_message": obs_result.user_message,
                "at": utcnow_iso(now),
            }
        )

        if obs_result.action == "continue":
            # 防止授权后补规划阶段模型返回 continue 且无剩余步骤时误将缺陷图标为 completed
            has_remaining = any(
                not s.get("superseded") and s["status"] in {plan_mod.PENDING, plan_mod.WAITING}
                for s in steps
            )
            if post_auth_replan and (trigger == "receipt_warning" or not has_remaining):
                pause_execution_clock(state, now=now)
                release_all_pending_reservations(state)
                state.phase = "failed"
                turn.status = RunStatus.FAILED
                turn.error = "已获得追加授权，但模型未生成可执行的修复步骤，未交付原缺陷图。"
                turn.reply = turn.error
                _save_turn(turn, steps, state, now=now)
                await session.commit()
                return False
            state.phase = "running"
            _save_turn(turn, steps, state, now=now)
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
            _save_turn(turn, steps, state, now=now)
            await session.commit()
            return False

        if obs_result.action == "reconfirm":
            if post_auth_replan and not obs_result.revised_steps:
                pause_execution_clock(state, now=now)
                release_all_pending_reservations(state)
                state.phase = "failed"
                turn.status = RunStatus.FAILED
                turn.error = "用户已确认追加授权，但模型仍未输出可执行修复步骤，已中止交付缺陷图。"
                turn.reply = obs_result.user_message or turn.error
                _save_turn(turn, steps, state, now=now)
                await session.commit()
                return False

            pause_execution_clock(state, now=now)
            pending = PendingReconfirm(
                kind="observer_reconfirm",
                reconfirm_mode="resume",
                reason=obs_result.reason,
                step_id=completed_step["id"],
                source_run_id=str(run.id),
                source_trigger=trigger,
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
                        steps,
                        state,
                        obs_result,
                        document=doc,
                        goal=turn.goal,
                        completed_step_id=completed_step["id"],
                        completed_step_receipt=receipt,
                        trigger=trigger,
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
                            pending.reconfirm_mode = "apply_proposed_steps"
                            pending.proposed_steps = checked_steps
                            pending.proposed_deliverables = outcome.updated_deliverables
                            pending.ref_remap = outcome.ref_remap
                            pending.proposed_extra_tool_calls = outcome.extra_tool_calls
                            pending.proposed_extra_image_calls = outcome.extra_image_calls
                            pending.proposed_extra_revisions = outcome.extra_revisions
            else:
                # 关键修复：模型返回空步骤 reconfirm 时，标为 replan_after_auth 并推算默认申请额度
                pending.reconfirm_mode = "replan_after_auth"
                req_t, req_i, req_r = _default_replan_budget_ask(state)
                pending.proposed_extra_tool_calls = req_t
                pending.proposed_extra_image_calls = req_i
                pending.proposed_extra_revisions = req_r

            state.phase = "awaiting_reconfirm"
            state.pending_reconfirm = pending
            turn.status = RunStatus.QUEUED
            turn.reply = obs_result.user_message or pending.reason
            _save_turn(turn, steps, state, now=now)
            await session.commit()
            return False

        # obs_result.action == "revise"
        return await _apply_observer_revision(
            session,
            turn,
            steps,
            state,
            completed_step=completed_step,
            completed_run=run,
            completed_receipt=receipt,
            trigger=trigger,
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
    completed_run: ToolRun,
    completed_receipt: dict[str, Any],
    trigger: Literal["observe_after", "receipt_warning", "tool_failure"],
    obs_result: ObservationResult,
    now: datetime | None = None,
) -> bool:
    """应用观察决策的 revise 分支：校验多批次步骤、干净回退源、交付物重映射、选区与双层预算。"""
    try:
        record = await sessions.load_fresh(session, turn.session_id)
    except sessions.SessionNotFound:
        pause_execution_clock(state, now=now)
        release_all_pending_reservations(state)
        steps = plan_mod.cancel_remaining(steps)
        state.phase = "failed"
        turn.status = RunStatus.FAILED
        turn.error = "会话不存在，无法应用修订方案。"
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        return False

    document = LayerDocument.model_validate(record.document)
    current_key = _canvas_key(document)
    outcome = validate_and_build_revision(
        steps,
        state,
        obs_result,
        document=document,
        goal=turn.goal,
        completed_step_id=completed_step["id"],
        completed_step_receipt=completed_receipt,
        trigger=trigger,
    )

    if outcome.status == "rejected_hard_limit":
        pause_execution_clock(state, now=now)
        release_all_pending_reservations(state)
        steps = plan_mod.cancel_remaining(steps)
        state.phase = "failed"
        turn.status = RunStatus.FAILED
        turn.error = outcome.reason
        turn.reply = outcome.reason
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        return False

    if outcome.status in {"rejected_drift", "invalid"}:
        pause_execution_clock(state, now=now)
        state.phase = "awaiting_reconfirm"
        state.pending_reconfirm = PendingReconfirm(
            kind="goal_change" if outcome.status == "rejected_drift" else "observer_reconfirm",
            reconfirm_mode="replan_after_auth",
            reason=outcome.reason,
            step_id=completed_step["id"],
            source_run_id=str(completed_run.id),
            source_trigger=trigger,
            canvas_key_at_pause=current_key,
            created_at=utcnow_iso(now),
        )
        turn.status = RunStatus.QUEUED
        turn.reply = f"中途观察提出的调整未通过目标防漂移校验，已暂停核对：{outcome.reason}"
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        return False

    compat_ok, compat_reason, checked_steps = await _validate_selection_for_steps(
        session, record, state, outcome.new_steps
    )
    if not compat_ok:
        pause_execution_clock(state, now=now)
        state.phase = "awaiting_reconfirm"
        state.pending_reconfirm = PendingReconfirm(
            kind="selection_incompatible",
            reconfirm_mode="replan_after_auth",
            reason=compat_reason,
            step_id=completed_step["id"],
            source_run_id=str(completed_run.id),
            source_trigger=trigger,
            canvas_key_at_pause=current_key,
            created_at=utcnow_iso(now),
        )
        turn.status = RunStatus.QUEUED
        turn.reply = compat_reason
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        return False

    if outcome.status == "needs_reconfirm":
        pause_execution_clock(state, now=now)
        state.phase = "awaiting_reconfirm"
        state.pending_reconfirm = PendingReconfirm(
            kind="budget_exceeded",
            reconfirm_mode="apply_proposed_steps",
            reason=outcome.reason,
            step_id=completed_step["id"],
            source_run_id=str(completed_run.id),
            source_trigger=trigger,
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
        _save_turn(turn, steps, state, now=now)
        await session.commit()
        return False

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
    _save_turn(turn, merged_steps, state, now=now)
    await session.commit()
    return True


async def recover_goal_turn_state(
    session: AsyncSession,
    turn_id: uuid.UUID,
    *,
    now: datetime | None = None,
    grace_seconds: int = _DEFAULT_RUNNING_STALE_GRACE_SECONDS,
    max_attempts: int = _MAX_OBS_RECOVERY_ATTEMPTS,
    observer_client: MultimodalChatCallable | None = None,
    verifier_client: MultimodalChatCallable | None = None,
) -> bool:
    """统一自动恢复入口：覆盖 observing 租约过期、ToolRun 已终态回调丢失与 running 滞留推进。"""
    locked = await _lock_turn(session, turn_id)
    if locked is None or locked.status is not RunStatus.RUNNING:
        await session.commit()
        return False

    state = load_goal_state(locked.goal_state)
    if state is None:
        await session.commit()
        return False

    current_dt = now or datetime.now(UTC)
    if current_dt.tzinfo is None:
        current_dt = current_dt.replace(tzinfo=UTC)
    steps = _copy_steps(locked.plan)

    # 场景 A0：verifying 节点租约过期或 worker 中断
    if state.phase == "verifying" and state.checkpoint is not None:
        checkpoint = state.checkpoint
        expires_at = parse_iso(checkpoint.lease_expires_at)
        lease_held = await _is_obs_lease_held(turn_id, checkpoint.token)
        if lease_held and expires_at is not None and current_dt < expires_at:
            await session.commit()
            return False

        settle_reservation(state, f"verify:{checkpoint.token}", consumed=False)
        old_token = checkpoint.token
        next_attempt = checkpoint.attempts + 1
        post_auth = checkpoint.post_auth_replan
        round_num = max(
            1, checkpoint.verification_round or (state.verification.rounds_completed + 1)
        )

        if checkpoint.attempts >= max_attempts:
            pause_execution_clock(state, now=current_dt)
            release_all_pending_reservations(state)
            state.checkpoint = None
            state.pending_post_auth_replan = None
            state.phase = "needs_human_review"
            state.goal_achieved = False
            state.verification.latest_verdict = "uncertain"
            state.verification.goal_achieved = False
            state.verification.summary = (
                "最终多模态验收多次超时未完成，已转为人工复核（未计入目标达成）。"
            )
            state.verification.uncertain_points.append(state.verification.summary)
            locked.status = RunStatus.SUCCEEDED
            locked.reply = state.verification.summary
            _save_turn(locked, steps, state, now=current_dt)
            await session.commit()
            await _release_obs_lease(turn_id, old_token)
            return True

        state.checkpoint = None
        state.phase = "running"
        if post_auth:
            state.pending_post_auth_replan = PendingPostAuthReplan(
                kind="verify",
                trigger="final_verify",
                verification_round=round_num,
                created_at=utcnow_iso(current_dt),
            )
        _save_turn(locked, steps, state, now=current_dt)
        await session.commit()
        await _release_obs_lease(turn_id, old_token)

        should_continue = await goal_verify.enter_and_run_verification(
            session,
            turn_id,
            verification_round=round_num,
            attempt=next_attempt,
            force_acquire_lease=True,
            post_auth_replan=post_auth,
            now=current_dt,
            verifier_client=verifier_client,
        )
        if should_continue:
            refreshed = await session.get(AgentRun, turn_id, populate_existing=True)
            if refreshed is not None:
                await advance_goal_turn(
                    session,
                    refreshed,
                    now=current_dt,
                    observer_client=observer_client,
                    verifier_client=verifier_client,
                )
        return True

    # 场景 A：observing 节点租约过期或 worker 中断
    if state.phase == "observing" and state.checkpoint is not None:
        checkpoint = state.checkpoint
        expires_at = parse_iso(checkpoint.lease_expires_at)
        lease_held = await _is_obs_lease_held(turn_id, checkpoint.token)
        if lease_held and expires_at is not None and current_dt < expires_at:
            await session.commit()
            return False

        settle_reservation(state, f"obs:{checkpoint.token}", consumed=False)
        old_token = checkpoint.token
        next_attempt = checkpoint.attempts + 1
        trigger = checkpoint.trigger
        post_auth = checkpoint.post_auth_replan
        step = next(
            (s for s in steps if s.get("id") == checkpoint.step_id and not s.get("superseded")),
            None,
        )
        run = await session.get(ToolRun, uuid.UUID(checkpoint.run_id))

        if checkpoint.attempts >= max_attempts or step is None or run is None:
            pause_execution_clock(state, now=current_dt)
            state.checkpoint = None
            state.pending_post_auth_replan = None
            state.phase = "awaiting_reconfirm"
            state.pending_reconfirm = PendingReconfirm(
                kind="observation_recovery_exhausted",
                reconfirm_mode="replan_after_auth" if post_auth else "resume",
                reason="中途视觉观察多次超时未能完成，请核对当前图片后决定继续或取消。",
                step_id=checkpoint.step_id,
                source_run_id=checkpoint.run_id,
                source_trigger=trigger,
                canvas_key_at_pause=state.authorization.expected_canvas_key,
                created_at=utcnow_iso(current_dt),
            )
            locked.status = RunStatus.QUEUED
            locked.reply = state.pending_reconfirm.reason
            _save_turn(locked, steps, state, now=current_dt)
            await session.commit()
            await _release_obs_lease(turn_id, old_token)
            return True

        state.checkpoint = None
        state.phase = "running"
        if post_auth:
            state.pending_post_auth_replan = PendingPostAuthReplan(
                step_id=checkpoint.step_id,
                source_run_id=checkpoint.run_id,
                trigger=trigger,
                created_at=utcnow_iso(current_dt),
            )
        _save_turn(locked, steps, state, now=current_dt)
        await session.commit()
        await _release_obs_lease(turn_id, old_token)

        should_continue = await _enter_and_run_observation(
            session,
            turn_id,
            step,
            run,
            trigger=trigger,
            attempt=next_attempt,
            force_acquire_lease=True,
            post_auth_replan=post_auth,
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

    # 场景 B：running 态存在持久化待补规划意图（如确认后崩溃）-> 继续补规划，绝不误标 completed
    if state.phase == "running":
        if state.pending_post_auth_replan is not None:
            pending_replan = state.pending_post_auth_replan
            if pending_replan.kind == "verify":
                await session.commit()
                should_continue = await goal_verify.enter_and_run_verification(
                    session,
                    turn_id,
                    verification_round=pending_replan.verification_round,
                    attempt=1,
                    force_acquire_lease=True,
                    post_auth_replan=True,
                    now=current_dt,
                    verifier_client=verifier_client,
                )
                if should_continue:
                    refreshed = await session.get(AgentRun, turn_id, populate_existing=True)
                    if refreshed is not None:
                        await advance_goal_turn(
                            session,
                            refreshed,
                            now=current_dt,
                            observer_client=observer_client,
                            verifier_client=verifier_client,
                        )
                return True
            src_step = next(
                (
                    s
                    for s in steps
                    if s.get("id") == pending_replan.step_id and not s.get("superseded")
                ),
                None,
            )
            src_run = await session.get(ToolRun, uuid.UUID(pending_replan.source_run_id))
            if src_step is None or src_run is None:
                pause_execution_clock(state, now=current_dt)
                release_all_pending_reservations(state)
                state.pending_post_auth_replan = None
                state.phase = "failed"
                locked.status = RunStatus.FAILED
                locked.error = "待补规划关联的执行记录缺失，未交付缺陷图。"
                locked.reply = locked.error
                _save_turn(locked, steps, state, now=current_dt)
                await session.commit()
                return True
            await session.commit()
            should_continue = await _enter_and_run_observation(
                session,
                turn_id,
                src_step,
                src_run,
                trigger=pending_replan.trigger,
                attempt=1,
                force_acquire_lease=True,
                post_auth_replan=True,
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

        # 场景 B2：ToolRun 已在数据库落库终态，但 worker 在回调 continue_goal_plan 前崩溃
    if state.phase == "running":
        for step in steps:
            if (
                not step.get("superseded")
                and step["status"] in {plan_mod.QUEUED, plan_mod.RUNNING}
                and step.get("run_id")
            ):
                run = await session.get(
                    ToolRun, uuid.UUID(step["run_id"]), populate_existing=True
                )
                if run is not None and run.status.is_terminal:
                    fk = FailureKind(run.failure_kind) if run.failure_kind else None
                    await continue_goal_plan(
                        session,
                        locked,
                        run,
                        failure_kind=fk,
                        now=current_dt,
                        observer_client=observer_client,
                    )
                    return True

        # 场景 C：无在途步骤但仍有就绪步骤或未收敛终态，且超过静默宽限期（步骤提交后崩溃）
        has_inflight = any(
            not s.get("superseded") and s["status"] in {plan_mod.QUEUED, plan_mod.RUNNING}
            for s in steps
        )
        last_prog = parse_iso(state.last_progress_at)
        stalled = (
            last_prog is None
            or (current_dt - last_prog).total_seconds() >= max(0, grace_seconds)
        )
        if not has_inflight and stalled:
            await session.commit()
            await advance_goal_turn(
                session, locked, now=current_dt, observer_client=observer_client
            )
            return True

    await session.commit()
    return False


# 向后兼容别名
recover_stale_observation = recover_goal_turn_state


async def scan_stale_goal_turns(
    session: AsyncSession,
    *,
    now: datetime | None = None,
    grace_seconds: int = _DEFAULT_RUNNING_STALE_GRACE_SECONDS,
    observer_client: MultimodalChatCallable | None = None,
    limit: int = 50,
) -> list[uuid.UUID]:
    """定时扫描所有处于 RUNNING 的目标驱动轮次并触发安全幂等恢复。"""
    turn_ids = list(
        await session.scalars(
            select(AgentRun.id)
            .where(AgentRun.status == RunStatus.RUNNING, AgentRun.goal_state.isnot(None))
            .order_by(AgentRun.created_at)
            .limit(limit)
        )
    )
    recovered: list[uuid.UUID] = []
    for tid in turn_ids:
        try:
            did = await recover_goal_turn_state(
                session,
                tid,
                now=now,
                grace_seconds=grace_seconds,
                observer_client=observer_client,
            )
            if did:
                recovered.append(tid)
        except Exception:
            logger.exception("定时扫描恢复目标驱动轮次异常 turn_id=%s", tid)
            await session.rollback()
    return recovered
