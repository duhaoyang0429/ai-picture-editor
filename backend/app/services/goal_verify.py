"""Phase 2.3B 最终多模态验收编排服务（三阶段无锁终验、导出级画布快照与单轮有界修复）。

职责边界：
- 最大程度复用 Phase 2.2 的检查点 CAS、Redis `agent:lease:{turn_id}`、自动恢复、
  `budget.py` 终验额度预留、`goal_revision.py` 多批次防漂移校验与 `pre_step:<id>` 干净回退源；
- `canvas` 交付物必须使用与 `services/exports.py` 一致的 `flatten_session` 实际导出渲染结果
  形成不可变快照资产，确保文字层、裁剪、旋转等修改完整体现，验收图与用户下载图一致；
- 严格区分执行完成（`RunStatus.SUCCEEDED`）与业务验收通过（`goal_achieved=True`）；
- 共享用户授权预算，修复前确保仍有复验 VLM 额度，第 2 轮复验严禁再次自动修复，完整保留初稿与修复版。
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from sqlalchemy.ext.asyncio import AsyncSession

from app.agent import plan as plan_mod
from app.agent.budget import (
    budget_summary,
    can_guarantee_reverification_vlm,
    pause_execution_clock,
    release_all_pending_reservations,
    reserve_vlm_call,
    settle_reservation,
)
from app.agent.goal_revision import validate_and_build_revision
from app.agent.goal_state import (
    DeliverableState,
    GoalState,
    ObservationCheckpoint,
    PendingReconfirm,
    load_goal_state,
    utcnow_iso,
)
from app.agent.multimodal_observer import ObservationResult
from app.agent.multimodal_planner import MultimodalChatCallable
from app.agent.multimodal_verifier import (
    DeliverableImageInput,
    DeliverableOCREvidence,
    DeterministicCheckResult,
    DraftEvidence,
    VerificationRequest,
    VerificationResult,
    verify_multimodal,
)
from app.layers import LayerDocument
from app.models import AgentRun, EditSession, ToolRun
from app.models.asset import AssetKind, AssetSource
from app.models.tool_run import RunStatus
from app.services import assets, sessions
from app.tools.artifacts import parse_artifact_ref
from app.tools.context import flatten_session

logger = logging.getLogger(__name__)


class CanvasSnapshotError(RuntimeError):
    """画布导出渲染快照无法可靠落盘；禁止静默回退到可能不一致的 current_asset_id。"""


def _deliverable_constraints_kwargs(deliv: DeliverableState) -> dict[str, Any]:
    expected_pixels = (
        (deliv.expected_width, deliv.expected_height)
        if deliv.expected_width is not None and deliv.expected_height is not None
        else None
    )
    return {
        "expected_pixels": expected_pixels,
        "background_expectation": deliv.background,
        "required_texts": tuple(deliv.required_texts),
        "forbidden_texts": tuple(deliv.forbidden_texts),
    }


async def _materialize_deliverables(
    session: AsyncSession,
    turn: AgentRun,
    steps: list[dict[str, Any]],
    state: GoalState,
    record: EditSession | None,
) -> tuple[
    list[DeliverableImageInput],
    tuple[str, bytes] | None,
    list[tuple[str, bytes]],
    dict[str, str],
]:
    """加载全部交付物真实字节（canvas 走导出级 flatten_session 渲染快照）、基准图与初稿对照图。"""
    from app import storage

    active_by_id = {
        s["id"]: s
        for s in steps
        if not s.get("superseded") and s.get("status") == plan_mod.SUCCEEDED
    }
    canvas_snapshot_ids: dict[str, str] = {}
    items: list[DeliverableImageInput] = []

    # 查找最近一次修改画布的成功步骤，用于关联 source_tool 与 receipt
    last_canvas_step: dict[str, Any] | None = None
    last_canvas_receipt: dict[str, Any] = {}
    for s in reversed(steps):
        if s.get("superseded") or s.get("status") != plan_mod.SUCCEEDED or not s.get("run_id"):
            continue
        run = await session.get(ToolRun, uuid.UUID(s["run_id"]))
        rcpt = ((run.result or {}).get("receipt") or {}) if run is not None else {}
        if rcpt.get("canvas_mutated"):
            last_canvas_step = s
            last_canvas_receipt = rcpt
            break

    cached_canvas_bytes: bytes | None = None
    cached_canvas_asset_id: str | None = None

    for deliv in state.deliverables:
        constraints_kw = _deliverable_constraints_kwargs(deliv)
        try:
            parsed = parse_artifact_ref(deliv.artifact_ref)
        except ValueError:
            items.append(
                DeliverableImageInput(
                    deliverable_id=deliv.deliverable_id,
                    artifact_ref=deliv.artifact_ref,
                    description=deliv.description,
                    declared_ratio=deliv.ratio,
                    **constraints_kw,
                )
            )
            continue

        if parsed.kind == "canvas":
            if record is not None:
                if cached_canvas_bytes is None:
                    try:
                        cached_canvas_bytes = await flatten_session(session, record)
                    except Exception as exc:
                        logger.exception("渲染 canvas 终验快照失败 turn_id=%s", turn.id)
                        raise CanvasSnapshotError(
                            f"渲染当前画布导出快照失败：{exc}"
                        ) from exc
                    try:
                        snap_asset = await assets.create_from_bytes(
                            session,
                            turn.user_id,
                            cached_canvas_bytes,
                            AssetKind.GENERATED,
                            AssetSource.TOOL,
                        )
                        await sessions.attach_assets(session, record, [snap_asset])
                        cached_canvas_asset_id = str(snap_asset.id)
                    except Exception as exc:
                        logger.exception("创建或挂载 canvas 终验快照失败 turn_id=%s", turn.id)
                        raise CanvasSnapshotError(
                            f"创建画布导出快照资产失败：{exc}"
                        ) from exc
                if cached_canvas_asset_id:
                    canvas_snapshot_ids[deliv.deliverable_id] = cached_canvas_asset_id
                items.append(
                    DeliverableImageInput(
                        deliverable_id=deliv.deliverable_id,
                        artifact_ref="canvas",
                        description=deliv.description,
                        declared_ratio=deliv.ratio,
                        asset_id=cached_canvas_asset_id,
                        image_bytes=cached_canvas_bytes,
                        source_tool=last_canvas_step["tool"] if last_canvas_step else None,
                        receipt=last_canvas_receipt,
                        is_canvas_snapshot=True,
                        **constraints_kw,
                    )
                )
            else:
                items.append(
                    DeliverableImageInput(
                        deliverable_id=deliv.deliverable_id,
                        artifact_ref="canvas",
                        description=deliv.description,
                        declared_ratio=deliv.ratio,
                        is_canvas_snapshot=True,
                        **constraints_kw,
                    )
                )
            continue

        # step:<id>[:idx]
        target_step = active_by_id.get(parsed.step_id or "")
        asset_id_raw = deliv.resolved_asset_id
        receipt: dict[str, Any] = {}
        source_tool: str | None = target_step["tool"] if target_step else None
        if target_step is not None and target_step.get("run_id"):
            run = await session.get(ToolRun, uuid.UUID(target_step["run_id"]))
            if run is not None and run.user_id == turn.user_id:
                res = run.result or {}
                receipt = res.get("receipt") or {}
                ids = res.get("asset_ids") or []
                idx = 0 if parsed.index is None else parsed.index
                if not asset_id_raw and 0 <= idx < len(ids):
                    asset_id_raw = str(ids[idx])

        img_bytes: bytes | None = None
        if asset_id_raw:
            try:
                asset = await assets.get_for_user(session, turn.user_id, uuid.UUID(asset_id_raw))
                if asset is not None and asset.kind != AssetKind.MASK:
                    img_bytes = await storage.get(asset.storage_key)
            except Exception:
                img_bytes = None

        items.append(
            DeliverableImageInput(
                deliverable_id=deliv.deliverable_id,
                artifact_ref=deliv.artifact_ref,
                description=deliv.description,
                declared_ratio=deliv.ratio,
                asset_id=asset_id_raw,
                image_bytes=img_bytes,
                source_tool=source_tool,
                receipt=receipt,
                is_canvas_snapshot=False,
                **constraints_kw,
            )
        )

    # 加载执行前基准图（优先首步执行前快照，其次授权快照或会话原图）
    baseline_image: tuple[str, bytes] | None = None
    first_step = next((s for s in steps if not s.get("superseded")), None)
    base_aid = (
        (first_step.get("pre_canvas_asset_id") if first_step else None)
        or state.authorization.canvas_asset_id
        or (
            str(record.original_asset_id)
            if record is not None and record.original_asset_id
            else None
        )
    )
    if base_aid:
        try:
            base_asset = await assets.get_for_user(session, turn.user_id, uuid.UUID(base_aid))
            if base_asset is not None and base_asset.kind != AssetKind.MASK:
                baseline_image = (
                    "本轮执行前基准原图（original / pre_turn）",
                    await storage.get(base_asset.storage_key),
                )
        except Exception:
            baseline_image = None

    # 仅在第 2 轮及以后（已执行过修复）加载修复前初稿图用于对比，避免 R1 补规划重复附同一张图
    initial_draft_images: list[tuple[str, bytes]] = []
    if (
        state.verification.repair_rounds_used >= 1
        and state.verification.initial_deliverables_snapshot
    ):
        for snap in state.verification.initial_deliverables_snapshot:
            aid = snap.get("resolved_asset_id")
            if not aid:
                continue
            try:
                draft_asset = await assets.get_for_user(session, turn.user_id, uuid.UUID(str(aid)))
                if draft_asset is not None and draft_asset.kind != AssetKind.MASK:
                    did = snap.get("deliverable_id")
                    ref = snap.get("artifact_ref")
                    initial_draft_images.append(
                        (
                            f"修复前初稿 {did}（{ref}）",
                            await storage.get(draft_asset.storage_key),
                        )
                    )
            except Exception:
                continue

    return items, baseline_image, initial_draft_images, canvas_snapshot_ids


def _draft_evidence(state: GoalState, images: list[tuple[str, bytes]]) -> DraftEvidence | None:
    """Reuse first-round evidence only for a complete, unchanged, authorized set."""
    v = state.verification
    snapshots = v.initial_deliverables_snapshot
    if not images or len(images) != len(snapshots) or not v.history:
        return None
    first = v.history[-1]
    if (
        first.get("round") != 1
        or first.get("deliverables") != snapshots
        or first.get("acceptance") != [a.model_dump(mode="json") for a in state.acceptance]
        or not state.authorization.confirmed
    ):
        return None
    try:
        drafts = [DeliverableState.model_validate(s) for s in snapshots]
        checks = [DeterministicCheckResult(**d) for d in first["deterministic_checks"]]
        ocr = [DeliverableOCREvidence(**o) for o in first["ocr_evidence"]]
    except (KeyError, ValueError, TypeError):
        return None
    ids = [d.deliverable_id for d in drafts]
    if (
        ids != [d.deliverable_id for d in state.deliverables]
        or len(set(ids)) != len(ids)
        or set(ids) != set(state.authorization.approved_deliverable_ids)
        or len({d.artifact_ref for d in drafts}) != len(ids)
        or len(checks) != len(ids)
        or first.get("image_hashes") != [hashlib.sha256(raw).hexdigest() for _, raw in images]
    ):
        return None
    # Compare raw constraint fields independently, including partial width/height changes.
    mutable = {"artifact_ref", "description", "status", "resolved_asset_id", "history_refs"}
    for old, new, check in zip(drafts, state.deliverables, checks, strict=True):
        if (
            old.status != "ready"
            or not old.resolved_asset_id
            or old.resolved_asset_id != check.asset_id
            or old.deliverable_id != check.deliverable_id
            or old.artifact_ref != check.artifact_ref
            or old.model_dump(exclude=mutable) != new.model_dump(exclude=mutable)
            or check.hard_failures
        ):
            return None
    needs_text = any(d.required_texts or d.forbidden_texts for d in drafts) or any(
        a.check_by == "ocr" or a.expected_texts or a.forbidden_texts for a in state.acceptance
    )
    if needs_text or ocr:
        if [(o.deliverable_id, o.artifact_ref) for o in ocr] != [
            (d.deliverable_id, d.artifact_ref) for d in drafts
        ]:
            return None
        if any(o.conflicts or (needs_text and o.status != "ok") for o in ocr):
            return None
    return DraftEvidence(checks, ocr)


def prepare_verification_checkpoint_in_tx(
    turn: AgentRun,
    steps: list[dict[str, Any]],
    state: GoalState,
    *,
    verification_round: int,
    attempt: int,
    obs_lease_ttl_seconds: int,
    post_auth_replan: bool = False,
    now: datetime | None = None,
) -> tuple[Literal["proceed", "paused_or_human"], dict[str, Any]]:
    """在已持有的 AgentRun 行锁事务内原子预占终验 VLM 额度并写入 verifying 检查点。"""
    checkpoint_token = uuid.uuid4().hex
    vlm_res_id = f"verify:{checkpoint_token}"

    vlm_decision = reserve_vlm_call(
        state, reservation_id=vlm_res_id, purpose="final_verify", now=now
    )
    if not vlm_decision.allowed:
        pause_execution_clock(state, now=now)
        release_all_pending_reservations(state)
        state.pending_post_auth_replan = None
        if vlm_decision.timed_out:
            state.phase = "failed"
            state.goal_achieved = False
            turn.status = RunStatus.FAILED
            turn.error = vlm_decision.reason
            turn.reply = vlm_decision.reason
        else:
            state.phase = "needs_human_review"
            state.goal_achieved = False
            state.verification.latest_verdict = "uncertain"
            state.verification.goal_achieved = False
            state.verification.summary = (
                f"编辑步骤已执行完成，但{vlm_decision.reason}无法完成自动终验，请人工复核成品。"
            )
            state.verification.uncertain_points.append(vlm_decision.reason)
            turn.status = RunStatus.SUCCEEDED
            turn.reply = state.verification.summary
        return "paused_or_human", {}

    current_dt = now or datetime.now(UTC)
    if current_dt.tzinfo is None:
        current_dt = current_dt.replace(tzinfo=UTC)
    expected_plan_version = state.plan_version
    expected_state_version = state.state_version + 1
    state.phase = "verifying"
    state.checkpoint = ObservationCheckpoint(
        token=checkpoint_token,
        kind="verify",
        step_id="",
        run_id="",
        plan_version=expected_plan_version,
        state_version=expected_state_version,
        trigger="final_verify",
        post_auth_replan=post_auth_replan,
        verification_round=verification_round,
        started_at=utcnow_iso(current_dt),
        lease_expires_at=utcnow_iso(current_dt + timedelta(seconds=obs_lease_ttl_seconds)),
        attempts=attempt,
    )
    ctx = {
        "checkpoint_token": checkpoint_token,
        "vlm_res_id": vlm_res_id,
        "expected_plan_version": expected_plan_version,
        "expected_state_version": expected_state_version,
        "verification_round": verification_round,
        "goal_text": turn.goal,
        "session_id": turn.session_id,
        "acceptance_snapshot": [a.model_dump(mode="json") for a in state.acceptance],
        "budget_hint": budget_summary(state, now=current_dt),
        "obs_lease_ttl_seconds": obs_lease_ttl_seconds,
    }
    return "proceed", ctx


async def enter_and_run_verification(
    session: AsyncSession,
    turn_id: uuid.UUID,
    *,
    verification_round: int,
    attempt: int = 1,
    obs_lease_ttl_seconds: int = 120,
    force_acquire_lease: bool = False,
    post_auth_replan: bool = False,
    now: datetime | None = None,
    verifier_client: MultimodalChatCallable | None = None,
) -> bool:
    """独立进入三阶段无锁终验（用于租约恢复或授权后补规划）。"""
    from app.services import goal_agent

    turn = await goal_agent._lock_turn(session, turn_id)
    if turn is None or turn.status is not RunStatus.RUNNING:
        await session.commit()
        return False
    state = load_goal_state(turn.goal_state)
    if state is None or state.phase != "running":
        await session.commit()
        return False

    steps = goal_agent._copy_steps(turn.plan)
    prep_status, ver_ctx = prepare_verification_checkpoint_in_tx(
        turn,
        steps,
        state,
        verification_round=verification_round,
        attempt=attempt,
        obs_lease_ttl_seconds=obs_lease_ttl_seconds,
        post_auth_replan=post_auth_replan,
        now=now,
    )
    if prep_status != "proceed":
        goal_agent._save_turn(turn, steps, state, now=now)
        await session.commit()
        return False

    acquired = await goal_agent._acquire_obs_lease(
        turn_id,
        ver_ctx["checkpoint_token"],
        ver_ctx["obs_lease_ttl_seconds"],
        force=force_acquire_lease,
    )
    if not acquired:
        settle_reservation(state, ver_ctx["vlm_res_id"], consumed=False)
        state.phase = "running"
        state.checkpoint = None
        goal_agent._save_turn(turn, steps, state, bump_version=False, now=now)
        await session.commit()
        return False

    goal_agent._save_turn(turn, steps, state, bump_version=True, now=now)
    await session.commit()

    await goal_agent._schedule_delayed_recovery(
        turn_id,
        checkpoint_token=ver_ctx["checkpoint_token"],
        delay_seconds=ver_ctx["obs_lease_ttl_seconds"] + 5,
    )
    return await execute_verification_phase2_and_3(
        session,
        turn_id,
        ver_ctx=ver_ctx,
        post_auth_replan=post_auth_replan,
        now=now,
        verifier_client=verifier_client,
    )


def _record_verification_round(
    state: GoalState,
    ver_res: VerificationResult,
    *,
    round_num: int,
    now: datetime | None,
    image_hashes: list[str],
) -> None:
    v = state.verification
    v.rounds_completed = max(v.rounds_completed, round_num)
    v.latest_verdict = ver_res.verdict
    v.goal_achieved = ver_res.goal_achieved
    v.summary = ver_res.summary
    v.goal_direct_assessment = ver_res.goal_direct_assessment
    v.criteria_results = list(ver_res.criteria_results)
    v.deliverable_assessments = list(ver_res.deliverable_assessments)
    v.deterministic_checks = list(ver_res.deterministic_checks)
    v.ocr_evidence = list(ver_res.ocr_evidence)
    v.uncertain_points = list(ver_res.uncertain_points)
    v.guardrail_notes = list(ver_res.guardrail_notes)
    v.selected_version = None
    v.recommended_version = ver_res.recommended_version
    v.selection_reason = ver_res.selection_reason
    if round_num >= 2:
        v.repaired_deliverables_snapshot = [d.model_dump(mode="json") for d in state.deliverables]
        if ver_res.verdict == "pass":
            v.selected_version = ver_res.evaluated_version or "repaired"
    if v.selected_version == "initial":
        # Switch only immutable delivery pointers. Never rewrite the canvas or executed plan.
        restored = [DeliverableState.model_validate(s) for s in v.initial_deliverables_snapshot]
        for old, current in zip(restored, state.deliverables, strict=True):
            old.history_refs = list(
                dict.fromkeys(
                    ref
                    for ref in [*current.history_refs, current.artifact_ref]
                    if ref != old.artifact_ref
                )
            )
        state.deliverables = restored
    evaluated = [d.model_dump(mode="json") for d in state.deliverables]
    if ver_res.evaluated_version == "initial":
        evaluated = v.initial_deliverables_snapshot
    v.history.append(
        {
            "round": round_num,
            "verdict": ver_res.verdict,
            "model_verdict": ver_res.model_verdict,
            "goal_achieved": ver_res.goal_achieved,
            "summary": ver_res.summary,
            "model_summary": ver_res.model_summary,
            "goal_direct_assessment": ver_res.goal_direct_assessment,
            "criteria_results": list(ver_res.criteria_results),
            "deliverable_assessments": list(ver_res.deliverable_assessments),
            "deterministic_checks": list(ver_res.deterministic_checks),
            "ocr_evidence": list(ver_res.ocr_evidence),
            "uncertain_points": list(ver_res.uncertain_points),
            "guardrail_notes": list(ver_res.guardrail_notes),
            "deliverables": evaluated,
            "evaluated_version": ver_res.evaluated_version,
            "selected_version": v.selected_version,
            "recommended_version": v.recommended_version,
            "selection_reason": v.selection_reason,
            "repaired_evidence": ver_res.repaired_evidence,
            "acceptance": [a.model_dump(mode="json") for a in state.acceptance],
            "image_hashes": (
                v.history[-1]["image_hashes"]
                if ver_res.evaluated_version == "initial"
                else image_hashes
            ),
            "at": utcnow_iso(now),
        }
    )


def _sync_verification_override(
    state: GoalState,
    turn: AgentRun,
    *,
    verdict: Literal["pass", "repair", "reconfirm", "uncertain"],
    summary: str,
    guardrail_note: str | None = None,
) -> None:
    """服务端覆写终验判定后，同步更新 latest_verdict / goal_achieved / summary / history / reply."""
    achieved = verdict == "pass"
    state.goal_achieved = achieved
    state.verification.latest_verdict = verdict
    state.verification.goal_achieved = achieved
    state.verification.summary = summary
    if guardrail_note and guardrail_note not in state.verification.guardrail_notes:
        state.verification.guardrail_notes.append(guardrail_note)
    if state.verification.history:
        last = state.verification.history[-1]
        last["verdict"] = verdict
        last["goal_achieved"] = achieved
        last["summary"] = summary
        if guardrail_note and guardrail_note not in last.get("guardrail_notes", []):
            last.setdefault("guardrail_notes", []).append(guardrail_note)
    turn.reply = summary


def _repair_source_context(
    steps: list[dict[str, Any]],
    ver_res: VerificationResult,
) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """检测存在画布污染缺陷的步骤，传给 goal_revision 防止在损坏画布上叠加修复。"""
    bad_deliv_refs = {
        c["artifact_ref"]
        for c in ver_res.deterministic_checks
        if c.get("hard_failures") or c.get("anomaly_signals")
    }
    for s in reversed(steps):
        if s.get("superseded") or s.get("status") != plan_mod.SUCCEEDED:
            continue
        if f"step:{s['id']}" in bad_deliv_refs or "canvas" in bad_deliv_refs:
            return (
                s["id"],
                {"canvas_mutated": True, "warnings": ["verification_defect"]},
                "receipt_warning",
            )
    return None, None, None


async def execute_verification_phase2_and_3(
    session: AsyncSession,
    turn_id: uuid.UUID,
    *,
    ver_ctx: dict[str, Any],
    post_auth_replan: bool = False,
    now: datetime | None = None,
    verifier_client: MultimodalChatCallable | None = None,
) -> bool:
    """Phase 2（无锁加载导出渲染交付物与运行三层验收）+ Phase 3（重锁 CAS 落库与有界修复）。"""
    from app.services import goal_agent

    checkpoint_token = ver_ctx["checkpoint_token"]
    vlm_res_id = ver_ctx["vlm_res_id"]
    expected_plan_version = ver_ctx["expected_plan_version"]
    expected_state_version = ver_ctx["expected_state_version"]
    round_num = int(ver_ctx["verification_round"])

    ver_res: VerificationResult | None = None
    ver_error: str | None = None
    snapshot_error: str | None = None
    canvas_snapshot_ids: dict[str, str] = {}

    # --- Phase 2: 无锁加载真实交付物（含 canvas 导出级渲染快照）并调用独立验收模型 ---
    try:
        turn_snap = await session.get(AgentRun, turn_id, populate_existing=True)
        state_snap = load_goal_state(turn_snap.goal_state) if turn_snap is not None else None
        if turn_snap is None or state_snap is None:
            return False
        try:
            record = await sessions.load_fresh(session, ver_ctx["session_id"])
        except sessions.SessionNotFound:
            record = None

        items, baseline_img, draft_imgs, canvas_snapshot_ids = await _materialize_deliverables(
            session, turn_snap, goal_agent._copy_steps(turn_snap.plan), state_snap, record
        )
        # 释放数据库读/快照事务后再发起外部 VLM 调用
        await session.commit()

        image_hashes = [hashlib.sha256(d.image_bytes or b"").hexdigest() for d in items]
        draft = (
            _draft_evidence(state_snap, draft_imgs)
            if round_num == 2 and not post_auth_replan
            else None
        )
        ver_res = await verify_multimodal(
            VerificationRequest(
                goal=ver_ctx["goal_text"],
                deliverables=items,
                acceptance=ver_ctx["acceptance_snapshot"],
                baseline_image=baseline_img,
                initial_draft_images=draft_imgs,
                draft_evidence=draft,
                verification_round=round_num,
                post_auth_replan=post_auth_replan,
                budget_hint=ver_ctx["budget_hint"],
                next_batch_prefix=f"r{expected_plan_version + 1}_",
            ),
            model_client=verifier_client,
        )
    except Exception as exc:
        logger.exception("最终多模态验收异常 turn_id=%s token=%s", turn_id, checkpoint_token)
        ver_error = str(exc)
        if isinstance(exc, CanvasSnapshotError):
            snapshot_error = str(exc)

    # --- Phase 3: 重锁 AgentRun + 严格 CAS 核验 ---
    try:
        locked = await goal_agent._lock_turn(session, turn_id)
        if locked is None:
            await session.commit()
            return False
        turn = locked
        state = load_goal_state(turn.goal_state)
        if (
            turn.status is not RunStatus.RUNNING
            or state is None
            or state.phase != "verifying"
            or state.checkpoint is None
            or state.checkpoint.kind != "verify"
            or state.checkpoint.token != checkpoint_token
            or state.checkpoint.plan_version != expected_plan_version
            or state.state_version != expected_state_version
        ):
            logger.info(
                "丢弃并发取消或租约过期后的迟到终验结果 turn_id=%s token=%s",
                turn_id,
                checkpoint_token,
            )
            await session.commit()
            return False

        steps = goal_agent._copy_steps(turn.plan)
        state.checkpoint = None
        state.pending_post_auth_replan = None

        # 同步 canvas 交付物的稳定导出渲染快照资产 ID
        for deliv in state.deliverables:
            if deliv.deliverable_id in canvas_snapshot_ids:
                deliv.resolved_asset_id = canvas_snapshot_ids[deliv.deliverable_id]
                deliv.status = "ready"

        if ver_res is None:
            settle_reservation(state, vlm_res_id, consumed=False)
            pause_execution_clock(state, now=now)
            state.phase = "needs_human_review"
            state.goal_achieved = False
            state.verification.latest_verdict = "uncertain"
            state.verification.goal_achieved = False
            if snapshot_error is not None:
                # 快照失败时绝不保留指向实时画布或旧版成品的 resolved_asset_id
                for deliv in state.deliverables:
                    try:
                        parsed_deliv = parse_artifact_ref(deliv.artifact_ref)
                    except ValueError:
                        continue
                    if parsed_deliv.kind == "canvas":
                        deliv.resolved_asset_id = None
                        deliv.status = "pending"
                if "canvas_snapshot_failed" not in state.verification.guardrail_notes:
                    state.verification.guardrail_notes.append("canvas_snapshot_failed")
                state.verification.summary = (
                    f"画布导出快照生成失败（{snapshot_error}），未完成最终验收，"
                    "已转为人工复核（未计入目标达成）。"
                )
            else:
                state.verification.summary = (
                    f"编辑步骤已完成，但最终验收模型调用失败（{ver_error or '服务暂不可用'}），"
                    "已转为人工复核，未计入目标达成。"
                )
            state.verification.uncertain_points.append(state.verification.summary)
            turn.status = RunStatus.SUCCEEDED
            turn.reply = state.verification.summary
            goal_agent._save_turn(turn, steps, state, now=now)
            await session.commit()
            return False

        settle_reservation(state, vlm_res_id, consumed=True)
        _record_verification_round(
            state, ver_res, round_num=round_num, now=now, image_hashes=image_hashes
        )

        # 1) pass -> 真正业务验收通过
        if ver_res.verdict == "pass":
            pause_execution_clock(state, now=now)
            release_all_pending_reservations(state)
            state.phase = "completed"
            state.goal_achieved = True
            turn.status = RunStatus.SUCCEEDED
            turn.reply = ver_res.summary
            goal_agent._save_turn(turn, steps, state, now=now)
            await session.commit()
            return False

        # 2) uncertain -> 人工复核（不计入目标达成）
        if ver_res.verdict == "uncertain":
            pause_execution_clock(state, now=now)
            release_all_pending_reservations(state)
            state.phase = "needs_human_review"
            state.goal_achieved = False
            turn.status = RunStatus.SUCCEEDED
            turn.reply = ver_res.summary
            goal_agent._save_turn(turn, steps, state, now=now)
            await session.commit()
            return False

        # 3) reconfirm 或 repair -> 先核查轮次封顶与复验 VLM 保障
        if ver_res.verdict == "repair":
            if (
                round_num >= 2
                or state.verification.repair_rounds_used >= state.verification.max_repair_rounds
            ):
                pause_execution_clock(state, now=now)
                release_all_pending_reservations(state)
                state.phase = "needs_human_review"
                turn.status = RunStatus.SUCCEEDED
                _sync_verification_override(
                    state,
                    turn,
                    verdict="uncertain",
                    summary=(
                        "已达自动修复次数上限，未再次自动修复，已转为人工复核（未计入目标达成）："
                        f"{ver_res.summary}"
                    ),
                    guardrail_note="repair_rounds_exhausted",
                )
                goal_agent._save_turn(turn, steps, state, now=now)
                await session.commit()
                return False

            if not can_guarantee_reverification_vlm(state):
                pause_execution_clock(state, now=now)
                release_all_pending_reservations(state)
                state.phase = "needs_human_review"
                turn.status = RunStatus.SUCCEEDED
                _sync_verification_override(
                    state,
                    turn,
                    verdict="uncertain",
                    summary=(
                        "剩余 VLM 硬额度不足以保障修复后复验，未启动自动修复，"
                        f"已转为人工复核（未计入目标达成）：{ver_res.summary}"
                    ),
                    guardrail_note="insufficient_vlm_for_reverification",
                )
                goal_agent._save_turn(turn, steps, state, now=now)
                await session.commit()
                return False

        # 保存修复前初稿快照（永不覆盖初稿）
        if not state.verification.initial_deliverables_snapshot:
            state.verification.initial_deliverables_snapshot = [
                d.model_dump(mode="json") for d in state.deliverables
            ]

        try:
            record = await sessions.load_fresh(session, turn.session_id)
        except sessions.SessionNotFound:
            record = None

        if ver_res.verdict == "reconfirm":
            if post_auth_replan and not ver_res.repair_steps:
                pause_execution_clock(state, now=now)
                release_all_pending_reservations(state)
                state.phase = "needs_human_review"
                turn.status = RunStatus.SUCCEEDED
                _sync_verification_override(
                    state,
                    turn,
                    verdict="uncertain",
                    summary="用户已确认追加授权，但验收模型未输出可执行修复步骤，已转为人工复核（未计入目标达成）。",
                    guardrail_note="post_auth_replan_empty_repair_steps",
                )
                goal_agent._save_turn(turn, steps, state, now=now)
                await session.commit()
                return False

            pause_execution_clock(state, now=now)
            pending = PendingReconfirm(
                kind="verification_reconfirm",
                reconfirm_mode="replan_after_auth",
                reason=ver_res.summary,
                source_trigger="final_verify",
                from_verification=True,
                verification_round=round_num,
                canvas_key_at_pause=state.authorization.expected_canvas_key,
                created_at=utcnow_iso(now),
            )
            if ver_res.repair_steps and record is not None:
                doc = LayerDocument.model_validate(record.document)
                obs_adapter = ObservationResult(
                    action="revise",
                    visual_assessment=ver_res.goal_direct_assessment,
                    reason=ver_res.summary,
                    user_message=ver_res.summary,
                    revised_steps=ver_res.repair_steps,
                    deliverable_updates=ver_res.deliverable_updates,
                    ref_remap=ver_res.ref_remap,
                )
                bad_sid, bad_rcpt, bad_trig = _repair_source_context(steps, ver_res)
                outcome = validate_and_build_revision(
                    steps,
                    state,
                    obs_adapter,
                    document=doc,
                    goal=turn.goal,
                    completed_step_id=bad_sid,
                    completed_step_receipt=bad_rcpt,
                    trigger=bad_trig,
                )
                if outcome.status in {"apply", "needs_reconfirm"}:
                    compat_ok, compat_reason, checked = (
                        await goal_agent._validate_selection_for_steps(
                            session, record, state, outcome.new_steps
                        )
                    )
                    if not compat_ok:
                        pending.kind = "selection_incompatible"
                        pending.reason = compat_reason
                    else:
                        pending.reconfirm_mode = "apply_proposed_steps"
                        pending.proposed_steps = checked
                        pending.proposed_deliverables = outcome.updated_deliverables
                        pending.ref_remap = outcome.ref_remap
                        pending.proposed_extra_tool_calls = outcome.extra_tool_calls
                        pending.proposed_extra_image_calls = outcome.extra_image_calls
                        pending.proposed_extra_revisions = outcome.extra_revisions
            if pending.reconfirm_mode == "replan_after_auth":
                req_t, req_i, req_r = goal_agent._default_replan_budget_ask(state)
                pending.proposed_extra_tool_calls = req_t
                pending.proposed_extra_image_calls = req_i
                pending.proposed_extra_revisions = req_r

            state.phase = "awaiting_reconfirm"
            state.goal_achieved = False
            state.pending_reconfirm = pending
            turn.status = RunStatus.QUEUED
            turn.reply = ver_res.summary
            goal_agent._save_turn(turn, steps, state, now=now)
            await session.commit()
            return False

        # ver_res.verdict == "repair": 复用 goal_revision 做完整校验、干净回退源与预算分流
        if record is None or not ver_res.repair_steps:
            pause_execution_clock(state, now=now)
            release_all_pending_reservations(state)
            state.phase = "needs_human_review"
            turn.status = RunStatus.SUCCEEDED
            _sync_verification_override(
                state,
                turn,
                verdict="uncertain",
                summary=(
                    f"验收发现缺陷但未给出可执行修复步骤，已转为人工复核（未计入目标达成）："
                    f"{ver_res.summary}"
                ),
                guardrail_note="missing_repair_steps",
            )
            goal_agent._save_turn(turn, steps, state, now=now)
            await session.commit()
            return False

        doc = LayerDocument.model_validate(record.document)
        obs_adapter = ObservationResult(
            action="revise",
            visual_assessment=ver_res.goal_direct_assessment,
            reason=ver_res.summary,
            user_message=ver_res.summary,
            revised_steps=ver_res.repair_steps,
            deliverable_updates=ver_res.deliverable_updates,
            ref_remap=ver_res.ref_remap,
        )
        bad_sid, bad_rcpt, bad_trig = _repair_source_context(steps, ver_res)
        outcome = validate_and_build_revision(
            steps,
            state,
            obs_adapter,
            document=doc,
            goal=turn.goal,
            completed_step_id=bad_sid,
            completed_step_receipt=bad_rcpt,
            trigger=bad_trig,
        )

        if outcome.status in {"rejected_hard_limit", "rejected_drift", "invalid"}:
            pause_execution_clock(state, now=now)
            release_all_pending_reservations(state)
            state.phase = "needs_human_review"
            turn.status = RunStatus.SUCCEEDED
            _sync_verification_override(
                state,
                turn,
                verdict="uncertain",
                summary=(
                    f"自动修复方案未通过服务端校验（{outcome.reason}），"
                    f"已转为人工复核（未计入目标达成）：{ver_res.summary}"
                ),
                guardrail_note=f"repair_rejected:{outcome.status}",
            )
            goal_agent._save_turn(turn, steps, state, now=now)
            await session.commit()
            return False

        compat_ok, compat_reason, checked_steps = await goal_agent._validate_selection_for_steps(
            session, record, state, outcome.new_steps
        )
        if not compat_ok:
            pause_execution_clock(state, now=now)
            state.phase = "awaiting_reconfirm"
            state.goal_achieved = False
            state.pending_reconfirm = PendingReconfirm(
                kind="selection_incompatible",
                reconfirm_mode="replan_after_auth",
                reason=compat_reason,
                source_trigger="final_verify",
                from_verification=True,
                verification_round=round_num,
                canvas_key_at_pause=goal_agent._canvas_key(doc),
                created_at=utcnow_iso(now),
            )
            turn.status = RunStatus.QUEUED
            turn.reply = compat_reason
            goal_agent._save_turn(turn, steps, state, now=now)
            await session.commit()
            return False

        if outcome.status == "needs_reconfirm":
            pause_execution_clock(state, now=now)
            state.phase = "awaiting_reconfirm"
            state.goal_achieved = False
            state.pending_reconfirm = PendingReconfirm(
                kind="budget_exceeded",
                reconfirm_mode="apply_proposed_steps",
                reason=outcome.reason,
                source_trigger="final_verify",
                from_verification=True,
                verification_round=round_num,
                canvas_key_at_pause=goal_agent._canvas_key(doc),
                proposed_extra_tool_calls=outcome.extra_tool_calls,
                proposed_extra_image_calls=outcome.extra_image_calls,
                proposed_extra_revisions=outcome.extra_revisions,
                proposed_steps=checked_steps,
                proposed_deliverables=outcome.updated_deliverables,
                ref_remap=outcome.ref_remap,
                created_at=utcnow_iso(now),
            )
            turn.status = RunStatus.QUEUED
            turn.reply = f"{ver_res.summary} {outcome.reason}"
            goal_agent._save_turn(turn, steps, state, now=now)
            await session.commit()
            return False

        # 在用户授权与复验预算保障内：应用单轮修复并转回 running 执行，完成后自动进入第 2 轮复验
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
        state.verification.repair_rounds_used += 1
        state.goal_achieved = None
        state.phase = "running"
        goal_agent._save_turn(turn, merged_steps, state, now=now)
        await session.commit()
        return True
    finally:
        await goal_agent._release_obs_lease(turn_id, checkpoint_token)
