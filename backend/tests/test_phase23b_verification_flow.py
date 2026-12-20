"""Phase 2.3B 离线单测：终验状态机、执行完成与目标达成解耦、复验预算保障、并发取消与租约恢复。"""

from __future__ import annotations

import asyncio
import io
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from app.agent.budget import start_execution_clock
from app.agent.goal_state import (
    ObservationCheckpoint,
    dump_goal_state,
    initial_goal_state,
    load_goal_state,
    utcnow_iso,
)
from app.agent.multimodal_planner import MultimodalModelResponse
from app.layers import BASE_LAYER_ID, Layer, LayerDocument, LayerKind
from app.models.asset import AssetKind
from app.models.tool_run import RunStatus
from app.schemas.agent import TurnOut
from app.services import goal_agent, goal_verify


def _png(size: tuple[int, int] = (512, 512), color=(235, 225, 215, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _doc(w: int = 512, h: int = 512, asset_id: uuid.UUID | None = None) -> LayerDocument:
    return LayerDocument(
        width=w,
        height=h,
        layers=[
            Layer(
                id=BASE_LAYER_ID,
                kind=LayerKind.IMAGE,
                name="底图",
                asset_id=asset_id or uuid.uuid4(),
                width=w,
                height=h,
            )
        ],
    )


async def _val(x: Any) -> Any:
    return x


def _verdict_resp(payload: dict[str, Any]) -> MultimodalModelResponse:
    return MultimodalModelResponse(
        tool_calls=[{"id": "call_ver", "name": "submit_verification_verdict", "args": payload}],
        prompt_tokens=1800,
        completion_tokens=220,
        total_tokens=2020,
    )


def _setup_ready_to_verify_fixture(
    monkeypatch: pytest.MonkeyPatch,
    *,
    system_hard_vlm_calls: int = 7,
    spent_vlm_calls: int = 1,
    approved_extra_images: int = 0,
    approved_revisions: int = 0,
    now: datetime | None = None,
):
    from app import storage

    user_id = uuid.uuid4()
    session_id = uuid.uuid4()
    s1_rid = uuid.uuid4()
    orig_id = uuid.uuid4()
    s1_art_id = uuid.uuid4()
    doc = _doc(512, 512, asset_id=orig_id)
    record = SimpleNamespace(
        id=session_id,
        user_id=user_id,
        revision=1,
        current_asset_id=orig_id,
        original_asset_id=orig_id,
        document=doc.model_dump(mode="json"),
    )
    steps = [
        {
            "id": "s1",
            "tool": "replace_background",
            "params": {"prompt": "夏日窗边阳光"},
            "depends_on": [],
            "run_id": str(s1_rid),
            "status": "succeeded",
            "pre_canvas_asset_id": str(orig_id),
            "pre_layer_asset_ids": {BASE_LAYER_ID: str(orig_id)},
            "pre_target_layer_id": BASE_LAYER_ID,
        }
    ]
    state = initial_goal_state(
        steps=steps,
        deliverables=[
            {
                "deliverable_id": "d1",
                "artifact_ref": "step:s1",
                "description": "1:1 夏日阳光图",
                "ratio": "1:1",
            }
        ],
        acceptance=[
            {"id": "c1", "description": "夏日窗边阳光氛围", "required": True, "check_by": "visual"}
        ],
        visual_observation="原图饮品。",
        scope=None,
        canvas_key=goal_agent._canvas_key(doc),
        canvas_revision=1,
        canvas_asset_id=str(orig_id),
        planning_llm_calls=spent_vlm_calls,
        approved_extra_tool_calls=approved_extra_images,
        approved_extra_image_calls=approved_extra_images,
        approved_revisions=approved_revisions,
        system_hard_vlm_calls=system_hard_vlm_calls,
    )
    state.authorization.confirmed = True
    state.phase = "running"
    state.deliverables[0].status = "ready"
    state.deliverables[0].resolved_asset_id = str(s1_art_id)
    state.budget.spent_tool_calls = 1
    state.budget.spent_image_calls = 1
    start_execution_clock(state, now=now)

    turn = SimpleNamespace(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_id,
        revision=1,
        goal="改成夏日室内阳光氛围图",
        reply="执行完成，准备验收",
        plan=steps,
        goal_state=dump_goal_state(state, bump_version=False),
        status=RunStatus.RUNNING,
        error=None,
        created_at=now or datetime.now(UTC),
    )
    s1_run = SimpleNamespace(
        id=s1_rid,
        user_id=user_id,
        session_id=session_id,
        tool="replace_background",
        params={"prompt": "夏日窗边阳光"},
        status=RunStatus.SUCCEEDED,
        result={
            "asset_ids": [str(s1_art_id)],
            "receipt": {"tool": "replace_background", "status": "succeeded", "warnings": []},
        },
    )

    class _DB:
        async def scalar(self, stmt):
            return turn

        async def get(self, model, ident, **kwargs):
            return s1_run if ident == s1_rid else turn

        async def refresh(self, obj):
            return None

        async def commit(self):
            return None

    leases: dict[uuid.UUID, str] = {}
    monkeypatch.setattr(
        goal_agent,
        "_acquire_obs_lease",
        lambda tid, tok, ttl=120, *, force=False: _val(
            leases.__setitem__(tid, tok) is None if force else leases.setdefault(tid, tok) == tok
        ),
    )
    monkeypatch.setattr(
        goal_agent, "_is_obs_lease_held", lambda tid, tok: _val(leases.get(tid) == tok)
    )
    monkeypatch.setattr(
        goal_agent, "_release_obs_lease", lambda tid, tok: _val(leases.pop(tid, None))
    )
    monkeypatch.setattr(goal_agent, "_schedule_delayed_recovery", lambda *a, **k: _val(None))
    monkeypatch.setattr(goal_verify.sessions, "load_fresh", lambda db, sid: _val(record))
    monkeypatch.setattr(
        goal_verify.assets,
        "get_for_user",
        lambda db, uid, aid: _val(
            SimpleNamespace(id=aid, kind=AssetKind.GENERATED, storage_key=f"k/{aid}")
        ),
    )
    monkeypatch.setattr(storage, "get", lambda key: _val(_png((512, 512))))
    monkeypatch.setattr(goal_agent, "flag_modified", lambda *a, **k: None)

    return _DB(), turn, record, leases


async def test_uncertain_verdict_separates_execution_success_from_goal_achieved(
    monkeypatch: pytest.MonkeyPatch,
):
    db, turn, _, _ = _setup_ready_to_verify_fixture(monkeypatch)

    async def uncertain_verifier(messages, tools, tool_choice):
        return _verdict_resp(
            {
                "verdict": "uncertain",
                "summary": "整体氛围接近，但杯身反光细节需人工复核。",
                "goal_direct_assessment": "主体保留良好，细部需复核。",
                "criteria_results": [
                    {"criterion_id": "c1", "status": "uncertain", "evidence": "光影略柔需确认"}
                ],
                "deliverable_assessments": [
                    {"deliverable_id": "d1", "status": "uncertain", "evidence": "需人工核对细节"}
                ],
                "uncertain_points": ["杯身局部反光是否符合预期"],
            }
        )

    out_turn = await goal_agent.advance_goal_turn(
        db,  # type: ignore[arg-type]
        turn,  # type: ignore[arg-type]
        verifier_client=uncertain_verifier,
    )
    # 底层 RunStatus 保持兼容 SUCCEEDED，但业务验收明确为 needs_human_review 且 goal_achieved=False
    assert out_turn.status is RunStatus.SUCCEEDED
    st = load_goal_state(out_turn.goal_state)
    assert st is not None
    assert st.phase == "needs_human_review"
    assert st.goal_achieved is False
    assert st.verification.rounds_completed == 1

    dto = TurnOut.of(out_turn)
    assert dto.goal_phase == "needs_human_review"
    assert dto.goal_achieved is False
    assert dto.verification is not None
    assert dto.verification["latest_verdict"] == "uncertain"


async def test_repair_blocked_when_no_vlm_budget_left_for_reverification(
    monkeypatch: pytest.MonkeyPatch,
):
    # 规划 1 次 + 中途观察 1 次已用 2/3 -> 终验第 1 轮用完第 3 个槽位后剩余 0 -> 绝不启动无复验修复
    db, turn, _, _ = _setup_ready_to_verify_fixture(
        monkeypatch,
        system_hard_vlm_calls=3,
        spent_vlm_calls=1,
        approved_extra_images=1,
        approved_revisions=1,
    )
    st_pre = load_goal_state(turn.goal_state)
    assert st_pre is not None
    st_pre.budget.spent_vlm_calls = st_pre.budget.system_hard_vlm_calls - 1
    turn.goal_state = dump_goal_state(st_pre, bump_version=False)

    async def repair_verifier(messages, tools, tool_choice):
        return _verdict_resp(
            {
                "verdict": "repair",
                "summary": "整体偏暗建议提亮。",
                "goal_direct_assessment": "需要微调亮度。",
                "criteria_results": [
                    {"criterion_id": "c1", "status": "fail", "evidence": "光线偏暗"}
                ],
                "deliverable_assessments": [
                    {"deliverable_id": "d1", "status": "fail", "evidence": "偏暗"}
                ],
                "repair_steps": [
                    {
                        "tool": "adjust_image",
                        "params": {"brightness": 0.2, "artifact_ref": "step:s1"},
                    }
                ],
                "deliverable_updates": [{"deliverable_id": "d1", "artifact_ref": "step:r2_1"}],
            }
        )

    out_turn = await goal_agent.advance_goal_turn(
        db,  # type: ignore[arg-type]
        turn,  # type: ignore[arg-type]
        verifier_client=repair_verifier,
    )
    st = load_goal_state(out_turn.goal_state)
    assert st is not None
    assert st.phase == "needs_human_review"
    assert st.goal_achieved is False
    assert "insufficient_vlm_for_reverification" in st.verification.guardrail_notes
    # 修复 3：Phase 3 覆写终验结论后，summary / reply / history[-1] 必须完全同步一致
    assert st.verification.latest_verdict == "uncertain"
    assert st.verification.goal_achieved is False
    assert st.verification.summary == out_turn.reply
    assert "剩余 VLM 硬额度不足以保障修复后复验" in st.verification.summary
    assert st.verification.history[-1]["verdict"] == "uncertain"
    assert st.verification.history[-1]["goal_achieved"] is False
    assert st.verification.history[-1]["summary"] == st.verification.summary


async def test_concurrent_cancel_during_verifying_drops_late_verdict(
    monkeypatch: pytest.MonkeyPatch,
):
    db, turn, record, leases = _setup_ready_to_verify_fixture(monkeypatch)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow_verifier(messages, tools, tool_choice):
        entered.set()
        await release.wait()
        return _verdict_resp(
            {
                "verdict": "pass",
                "summary": "迟到的通过",
                "goal_direct_assessment": "迟到",
                "criteria_results": [
                    {"criterion_id": "c1", "status": "pass", "evidence": "ok"}
                ],
                "deliverable_assessments": [
                    {"deliverable_id": "d1", "status": "pass", "evidence": "ok"}
                ],
            }
        )

    ver_task = asyncio.create_task(
        goal_agent.advance_goal_turn(
            db,  # type: ignore[arg-type]
            turn,  # type: ignore[arg-type]
            verifier_client=slow_verifier,
        )
    )
    await entered.wait()

    mid = load_goal_state(turn.goal_state)
    assert mid is not None and mid.phase == "verifying" and turn.id in leases

    canceled = await goal_agent.cancel_goal_turn(
        db,  # type: ignore[arg-type]
        record,  # type: ignore[arg-type]
        turn,  # type: ignore[arg-type]
    )
    assert canceled.status is RunStatus.CANCELED
    assert turn.id not in leases

    release.set()
    await ver_task
    final = load_goal_state(turn.goal_state)
    assert final is not None
    assert final.phase == "canceled"
    assert final.goal_achieved is False
    assert final.verification.rounds_completed == 0


async def test_verifying_lease_expiry_recovery_and_exhaustion_to_human_review(
    monkeypatch: pytest.MonkeyPatch,
):
    t0 = datetime(2026, 12, 20, 8, 0, 0, tzinfo=UTC)
    db, turn, _, leases = _setup_ready_to_verify_fixture(monkeypatch, now=t0)

    # 模拟 verifying 检查点租约已过期且尝试次数已达上限 -> 转为 needs_human_review（绝不误标 pass）
    st = load_goal_state(turn.goal_state)
    assert st is not None
    st.phase = "verifying"
    st.checkpoint = ObservationCheckpoint(
        token="stale_verify_tok_1234",
        kind="verify",
        plan_version=1,
        state_version=st.state_version,
        trigger="final_verify",
        verification_round=1,
        started_at=utcnow_iso(t0),
        lease_expires_at=utcnow_iso(t0 + timedelta(seconds=60)),
        attempts=2,
    )
    turn.goal_state = dump_goal_state(st, bump_version=False)
    leases.clear()

    recovered = await goal_agent.recover_goal_turn_state(
        db,  # type: ignore[arg-type]
        turn.id,
        now=t0 + timedelta(seconds=120),
        max_attempts=2,
    )
    assert recovered is True
    after = load_goal_state(turn.goal_state)
    assert after is not None
    assert after.phase == "needs_human_review"
    assert after.goal_achieved is False
    assert turn.status is RunStatus.SUCCEEDED


async def test_canvas_snapshot_failure_never_falls_back_to_current_asset(
    monkeypatch: pytest.MonkeyPatch,
):
    """canvas 快照创建失败时禁止静默回退，转人工复核并清空 resolved_asset_id。"""
    db, turn, record, _ = _setup_ready_to_verify_fixture(monkeypatch)
    st = load_goal_state(turn.goal_state)
    assert st is not None
    st.deliverables[0].artifact_ref = "canvas"
    st.deliverables[0].resolved_asset_id = str(record.current_asset_id)
    st.deliverables[0].status = "ready"
    turn.goal_state = dump_goal_state(st, bump_version=False)

    async def fake_create(*args, **kwargs):
        raise RuntimeError("minio unavailable")

    verifier_called = False

    async def should_not_verify(messages, tools, tool_choice):
        nonlocal verifier_called
        verifier_called = True
        raise AssertionError("快照失败时不应调用终验模型")

    monkeypatch.setattr(goal_verify.assets, "create_from_bytes", fake_create)

    out_turn = await goal_agent.advance_goal_turn(
        db,  # type: ignore[arg-type]
        turn,  # type: ignore[arg-type]
        verifier_client=should_not_verify,
    )
    assert verifier_called is False
    assert out_turn.status is RunStatus.SUCCEEDED
    after = load_goal_state(out_turn.goal_state)
    assert after is not None
    assert after.phase == "needs_human_review"
    assert after.goal_achieved is False
    assert after.verification.latest_verdict == "uncertain"
    assert "canvas_snapshot_failed" in after.verification.guardrail_notes
    assert "画布导出快照生成失败" in after.verification.summary
    assert "已转为人工复核" in out_turn.reply
    # 绝不把 current_asset_id 或旧版成品当作验收产物
    assert after.deliverables[0].resolved_asset_id is None
    assert after.deliverables[0].status == "pending"
