"""Phase 2.2B 离线单测：视觉观察、失败分流、检查点 CAS、租约恢复、并发取消与选区核验。"""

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
    SelectionSnapshot,
    dump_goal_state,
    initial_goal_state,
    load_goal_state,
)
from app.agent.multimodal_observer import (
    ObservationRequest,
    check_selection_compatibility,
    classify_failure_route,
    observe_multimodal,
)
from app.agent.multimodal_planner import MultimodalModelResponse, MultimodalPlannerUnavailable
from app.layers import BASE_LAYER_ID, Layer, LayerDocument, LayerKind
from app.models.asset import AssetKind
from app.models.tool_run import RunStatus
from app.prompts import MULTIMODAL_OBSERVER_SYSTEM, manifest, prompt_of
from app.services import goal_agent
from app.tools.context import FailureKind


def _png(size: tuple[int, int] = (256, 256), color=(210, 140, 100, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _doc(w: int = 512, h: int = 512, *, extra_text: bool = False) -> LayerDocument:
    layers = [
        Layer(
            id=BASE_LAYER_ID,
            kind=LayerKind.IMAGE,
            name="底图",
            asset_id=uuid.uuid4(),
            width=w,
            height=h,
        )
    ]
    if extra_text:
        layers.append(
            Layer(
                id="text_1",
                kind=LayerKind.TEXT,
                name="标题",
                text="促销",
                width=200,
                height=60,
            )
        )
    return LayerDocument(width=w, height=h, layers=layers)


def _obs_response(payload: dict[str, Any]) -> MultimodalModelResponse:
    return MultimodalModelResponse(
        tool_calls=[{"id": "call_obs", "name": "submit_observation_decision", "args": payload}],
        prompt_tokens=1500,
        completion_tokens=180,
        total_tokens=1680,
    )


def test_observer_prompt_registered_without_polluting_legacy_planner():
    assert prompt_of("multimodal.observer") is MULTIMODAL_OBSERVER_SYSTEM
    assert set(manifest("planner.")) == {"planner.system", "planner.repair", "planner.revise"}
    assert "multimodal.observer" in manifest("multimodal.")


def test_failure_routing_never_calls_vlm_for_non_visual_errors():
    for kind, expected_route, expected_retry in [
        (FailureKind.INFRA, "retryable_infra", True),
        (FailureKind.USER_ACTION, "user_action_stop", False),
        (FailureKind.TARGET_MISSING, "non_visual_stop", False),
        (FailureKind.NON_RECOVERABLE, "hard_fail", False),
        (None, "unknown_fail", False),
    ]:
        route = classify_failure_route(kind, error="模拟错误", has_visual_artifact=False)
        assert route.route == expected_route
        assert route.call_vlm is False
        assert route.retryable is expected_retry


async def test_observe_multimodal_four_actions_and_strict_image_requirement():
    base_req = ObservationRequest(
        goal="换夏日室内阳光背景并输出方图和 9:16 竖屏壁纸",
        completed_step={
            "id": "s1",
            "tool": "replace_background",
            "params": {"prompt": "夏日窗边"},
            "observe_after": True,
            "observe_reason": "检查饮品保真与氛围",
        },
        receipt={"tool": "replace_background", "status": "succeeded", "warnings": []},
        remaining_steps=[
            {"id": "s2", "tool": "expand_canvas", "params": {"ratio": "9:16"}, "depends_on": ["s1"]}
        ],
        deliverables=[
            {
                "deliverable_id": "d1",
                "artifact_ref": "step:s1",
                "description": "1:1 方图",
                "ratio": "1:1",
            }
        ],
        acceptance=[
            {"id": "c1", "description": "饮品主体保真", "required": True, "check_by": "visual"}
        ],
        canvas_summary="画幅 1024×1024",
        artifact_images=[("step:s1 产出图", _png())],
    )

    for action in ("continue", "revise", "reconfirm", "stop"):
        captured: list[dict[str, Any]] = []

        async def fake_client(messages, tools, tool_choice, _action=action, _cap=captured):
            _cap.extend(messages)
            return _obs_response(
                {
                    "action": _action,
                    "visual_assessment": "已检查画面。",
                    "reason": f"测试行动 {_action}",
                    "user_message": f"给用户的消息 {_action}",
                }
            )

        res = await observe_multimodal(base_req, model_client=fake_client)
        assert res.action == action
        assert res.error is None
        blocks = captured[-1]["content"]
        assert any(b.get("type") == "image_url" for b in blocks)

    # 无图片禁止调用视觉观察
    with pytest.raises(ValueError, match="至少一张真实图片"):
        await observe_multimodal(
            ObservationRequest(
                goal="测试",
                completed_step={"id": "s1", "tool": "replace_background", "params": {}},
                receipt={},
                remaining_steps=[],
                deliverables=[],
                acceptance=[],
                canvas_summary="画幅 256×256",
                artifact_images=[],
            ),
            model_client=lambda *a: _obs_response({}),  # type: ignore[arg-type, return-value]
        )

    # 纯文本提供方禁止静默降级
    with pytest.raises(MultimodalPlannerUnavailable):
        await observe_multimodal(base_req, provider="deepseek", model="deepseek-chat")


def test_selection_inheritance_checks_geometry_layer_and_mask_validity():
    doc = _doc(512, 512, extra_text=True)
    snap = SelectionSnapshot(
        mask_asset_id=str(uuid.uuid4()),
        canvas_width=512,
        canvas_height=512,
        layer_ids=[BASE_LAYER_ID, "text_1"],
    )

    # 尺寸与图层均兼容
    ok = check_selection_compatibility(
        snap,
        doc,
        [{"tool": "replace_region", "params": {"prompt": "改价", "layer_id": BASE_LAYER_ID}}],
        mask_exists_and_valid=True,
    )
    assert ok.compatible is True and ok.needs_mask is True

    # 画布尺寸变化（如被裁剪/扩图）-> 拒绝静默继承
    resized_doc = _doc(1080, 1920)
    bad_geo = check_selection_compatibility(
        snap,
        resized_doc,
        [{"tool": "replace_region", "params": {"prompt": "改价"}}],
        mask_exists_and_valid=True,
    )
    assert bad_geo.compatible is False
    assert "画布尺寸" in bad_geo.reason

    # 目标图层是文字图层而非图像图层 -> 拒绝继承
    bad_layer = check_selection_compatibility(
        snap,
        doc,
        [{"tool": "replace_region", "params": {"prompt": "改价", "layer_id": "text_1"}}],
        mask_exists_and_valid=True,
    )
    assert bad_layer.compatible is False
    assert "text_1" in bad_layer.reason

    # 遮罩资产失效 -> 拒绝继承
    bad_mask = check_selection_compatibility(
        snap,
        doc,
        [{"tool": "replace_region", "params": {"prompt": "改价"}}],
        mask_exists_and_valid=False,
    )
    assert bad_mask.compatible is False
    assert "遮罩素材" in bad_mask.reason


class _InMemoryTurnDB:
    def __init__(self, turn: Any, runs_by_id: dict[uuid.UUID, Any]) -> None:
        self.turn = turn
        self.runs_by_id = runs_by_id
        self.commits = 0

    async def scalar(self, stmt: Any) -> Any:
        return self.turn

    async def get(self, model: Any, ident: Any, **kwargs) -> Any:
        if ident in self.runs_by_id:
            return self.runs_by_id[ident]
        return self.turn

    async def refresh(self, obj: Any) -> None:
        return None

    async def commit(self) -> None:
        self.commits += 1

    async def rollback(self) -> None:
        return None


def _setup_observing_fixture(
    monkeypatch: pytest.MonkeyPatch,
    *,
    observe_after: bool = True,
    warnings: list[str] | None = None,
    run_status: RunStatus = RunStatus.SUCCEEDED,
    failure_kind: FailureKind | None = None,
    now: datetime | None = None,
):
    from app.services import agent as agent_service

    user_id = uuid.uuid4()
    session_id = uuid.uuid4()
    s1_run_id = uuid.uuid4()
    art_asset_id = uuid.uuid4()
    doc = _doc(512, 512)
    record = SimpleNamespace(
        id=session_id,
        user_id=user_id,
        revision=1,
        current_asset_id=doc.layers[0].asset_id,
        original_asset_id=doc.layers[0].asset_id,
        document=doc.model_dump(mode="json"),
    )

    steps = [
        {
            "id": "s1",
            "tool": "replace_background",
            "params": {"prompt": "夏日窗边"},
            "depends_on": [],
            "run_id": str(s1_run_id),
            "status": "running",
            "observe_after": observe_after,
            "observe_reason": "检查第 1 步风格与主体保真",
            "pre_canvas_key": goal_agent._canvas_key(doc),
            "pre_canvas_revision": 1,
        },
        {
            "id": "s2",
            "tool": "expand_canvas",
            "params": {"ratio": "9:16", "artifact_ref": "step:s1"},
            "depends_on": ["s1"],
            "run_id": None,
            "status": "pending",
            "observe_after": False,
            "observe_reason": None,
        },
    ]
    state = initial_goal_state(
        steps=steps,
        deliverables=[
            {
                "deliverable_id": "d1",
                "artifact_ref": "step:s1",
                "description": "方图",
                "ratio": "1:1",
            },
            {
                "deliverable_id": "d2",
                "artifact_ref": "step:s2",
                "description": "竖图",
                "ratio": "9:16",
            },
        ],
        acceptance=[
            {"id": "c1", "description": "主体保真", "required": True, "check_by": "visual"}
        ],
        visual_observation="原图饮品。",
        scope=None,
        canvas_key=goal_agent._canvas_key(doc),
        canvas_revision=1,
        canvas_asset_id=str(doc.layers[0].asset_id),
        planning_llm_calls=1,
        system_hard_vlm_calls=6,
    )
    state.authorization.confirmed = True
    state.phase = "running"
    start_execution_clock(state, now=now)

    turn = SimpleNamespace(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_id,
        revision=1,
        goal="换夏日室内阳光背景并出两张图",
        reply="执行中",
        plan=steps,
        goal_state=dump_goal_state(state, bump_version=False),
        status=RunStatus.RUNNING,
        error=None,
    )

    run = SimpleNamespace(
        id=s1_run_id,
        user_id=user_id,
        session_id=session_id,
        tool="replace_background",
        params={"prompt": "夏日窗边"},
        status=run_status,
        failure_kind=str(failure_kind) if failure_kind else None,
        error="网络限流 429" if run_status is RunStatus.FAILED else None,
        result=(
            {}
            if run_status is RunStatus.FAILED
            else {
                "asset_ids": [str(art_asset_id)],
                "receipt": {
                    "tool": "replace_background",
                    "status": "succeeded",
                    "canvas_mutated": False,
                    "warnings": list(warnings or []),
                },
            }
        ),
    )

    leases: dict[uuid.UUID, str] = {}

    async def fake_acquire(tid, token, ttl=120, *, force=False):
        if not force and tid in leases:
            return False
        leases[tid] = token
        return True

    async def fake_is_held(tid, token):
        return leases.get(tid) == token

    async def fake_release(tid, token):
        if leases.get(tid) == token:
            leases.pop(tid, None)

    async def fake_load_fresh(db, sid):
        return record

    async def fake_describe(db, rec):
        return "画幅 512×512"

    async def fake_get_asset(db, uid, aid):
        return SimpleNamespace(id=aid, kind=AssetKind.GENERATED, storage_key=f"k/{aid}")

    async def fake_storage_get(key):
        return _png((512, 512))

    monkeypatch.setattr(goal_agent, "_acquire_obs_lease", fake_acquire)
    monkeypatch.setattr(goal_agent, "_is_obs_lease_held", fake_is_held)
    monkeypatch.setattr(goal_agent, "_release_obs_lease", fake_release)
    monkeypatch.setattr(goal_agent.sessions, "load_fresh", fake_load_fresh)
    monkeypatch.setattr(agent_service, "describe", fake_describe)
    monkeypatch.setattr(goal_agent.assets, "get_for_user", fake_get_asset)
    monkeypatch.setattr(goal_agent.storage, "get", fake_storage_get)
    monkeypatch.setattr(goal_agent, "flag_modified", lambda *a, **k: None)

    db = _InMemoryTurnDB(turn, {s1_run_id: run})
    return db, turn, run, record, leases


async def test_infra_failure_skips_vlm_and_keeps_run_result_empty(
    monkeypatch: pytest.MonkeyPatch,
):
    db, turn, run, _, _ = _setup_observing_fixture(
        monkeypatch, run_status=RunStatus.FAILED, failure_kind=FailureKind.INFRA
    )
    obs_calls = 0

    async def spy_observer(*args, **kwargs):
        nonlocal obs_calls
        obs_calls += 1
        return _obs_response({"action": "continue", "visual_assessment": "ok", "reason": "ok"})

    should_continue = await goal_agent._handle_goal_step_terminal(
        db,  # type: ignore[arg-type]
        turn.id,
        run,  # type: ignore[arg-type]
        failure_kind=FailureKind.INFRA,
        observer_client=spy_observer,
    )
    assert should_continue is False
    assert obs_calls == 0
    assert run.result == {}
    assert turn.status is RunStatus.FAILED
    assert turn.plan[0]["failure_route"] == "retryable_infra"


async def test_duplicate_callback_is_idempotent_and_triggers_observer_once(
    monkeypatch: pytest.MonkeyPatch,
):
    db, turn, run, _, _ = _setup_observing_fixture(monkeypatch, observe_after=True)
    obs_calls = 0

    async def fake_observer(messages, tools, tool_choice):
        nonlocal obs_calls
        obs_calls += 1
        return _obs_response(
            {"action": "continue", "visual_assessment": "效果干净自然", "reason": "继续扩图"}
        )

    first = await goal_agent._handle_goal_step_terminal(
        db,  # type: ignore[arg-type]
        turn.id,
        run,  # type: ignore[arg-type]
        failure_kind=None,
        observer_client=fake_observer,
    )
    # 重复回调同一已终态的 run -> 必须幂等忽略，绝不再次调用 VLM
    second = await goal_agent._handle_goal_step_terminal(
        db,  # type: ignore[arg-type]
        turn.id,
        run,  # type: ignore[arg-type]
        failure_kind=None,
        observer_client=fake_observer,
    )
    assert first is True
    assert second is False
    assert obs_calls == 1
    state = load_goal_state(turn.goal_state)
    assert state is not None
    assert state.phase == "running"
    assert state.checkpoint is None
    assert state.budget.spent_vlm_calls == 2  # 规划 1 + 观察 1


async def test_concurrent_cancel_during_observing_drops_late_llm_response(
    monkeypatch: pytest.MonkeyPatch,
):
    db, turn, run, record, leases = _setup_observing_fixture(monkeypatch, observe_after=True)
    entered_phase2 = asyncio.Event()
    allow_phase2_return = asyncio.Event()

    async def slow_observer(messages, tools, tool_choice):
        entered_phase2.set()
        await allow_phase2_return.wait()
        return _obs_response(
            {"action": "continue", "visual_assessment": "迟到结果", "reason": "不应覆盖取消态"}
        )

    obs_task = asyncio.create_task(
        goal_agent._handle_goal_step_terminal(
            db,  # type: ignore[arg-type]
            turn.id,
            run,  # type: ignore[arg-type]
            failure_kind=None,
            observer_client=slow_observer,
        )
    )
    await entered_phase2.wait()

    # Phase 2 期间数据库行锁已释放：此时应处在 observing，且 /cancel 立即生效不阻塞
    mid_state = load_goal_state(turn.goal_state)
    assert mid_state is not None
    assert mid_state.phase == "observing"
    assert mid_state.checkpoint is not None
    assert turn.id in leases

    canceled = await goal_agent.cancel_goal_turn(
        db,  # type: ignore[arg-type]
        record,  # type: ignore[arg-type]
        turn,  # type: ignore[arg-type]
    )
    assert canceled.status is RunStatus.CANCELED
    assert turn.id not in leases

    # 放行迟到的 LLM 响应 -> Phase 3 CAS 必须丢弃，不得复活任务
    allow_phase2_return.set()
    should_continue = await obs_task
    assert should_continue is False
    assert turn.status is RunStatus.CANCELED
    final_state = load_goal_state(turn.goal_state)
    assert final_state is not None
    assert final_state.phase == "canceled"
    assert final_state.observations == []


async def test_lease_expiry_recovery_reissues_token_and_rejects_stale_worker(
    monkeypatch: pytest.MonkeyPatch,
):
    t0 = datetime(2026, 12, 20, 5, 0, 0, tzinfo=UTC)
    db, turn, run, _, leases = _setup_observing_fixture(
        monkeypatch, observe_after=True, now=t0
    )
    entered_worker_a = asyncio.Event()
    release_worker_a = asyncio.Event()

    async def stalled_worker_a(messages, tools, tool_choice):
        entered_worker_a.set()
        await release_worker_a.wait()
        # 迟到的 Worker A 甚至试图 stop，绝不能覆盖已恢复的新状态
        return _obs_response(
            {"action": "stop", "visual_assessment": "旧响应", "reason": "旧响应应被丢弃"}
        )

    async def healthy_worker_b(messages, tools, tool_choice):
        return _obs_response(
            {"action": "continue", "visual_assessment": "恢复后核验通过", "reason": "继续执行"}
        )

    worker_a = asyncio.create_task(
        goal_agent._handle_goal_step_terminal(
            db,  # type: ignore[arg-type]
            turn.id,
            run,  # type: ignore[arg-type]
            failure_kind=None,
            now=t0,
            observer_client=stalled_worker_a,
        )
    )
    await entered_worker_a.wait()

    # 租约未过期时触发恢复 -> 必须返回 False，不重复调用观察模型
    not_stale = await goal_agent.recover_stale_observation(
        db,  # type: ignore[arg-type]
        turn.id,
        now=t0 + timedelta(seconds=30),
        observer_client=healthy_worker_b,
    )
    assert not_stale is False

    # 模拟租约过期且 Redis 租约已消失 -> 显式恢复签发新 token 并完成观察
    leases.clear()
    # 拦截 advance_goal_turn 以便专注检验恢复与迟到响应丢弃
    advanced_called = 0

    async def fake_advance(session, t, **kwargs):
        nonlocal advanced_called
        advanced_called += 1
        return t

    monkeypatch.setattr(goal_agent, "advance_goal_turn", fake_advance)

    recovered = await goal_agent.recover_stale_observation(
        db,  # type: ignore[arg-type]
        turn.id,
        now=t0 + timedelta(seconds=180),
        observer_client=healthy_worker_b,
    )
    assert recovered is True
    assert advanced_called == 1

    # 现在放行迟到的 Worker A -> CAS 因 token 与 state_version 均失效而丢弃
    release_worker_a.set()
    worker_a_res = await worker_a
    assert worker_a_res is False

    final_state = load_goal_state(turn.goal_state)
    assert final_state is not None
    assert final_state.phase == "running"
    assert turn.status is RunStatus.RUNNING
    assert len(final_state.observations) == 1
    assert final_state.observations[0]["action"] == "continue"


async def test_observation_recovery_exhausted_escalates_to_reconfirm(
    monkeypatch: pytest.MonkeyPatch,
):
    db, turn, run, _, leases = _setup_observing_fixture(monkeypatch, observe_after=True)
    t0 = datetime(2026, 12, 20, 5, 0, 0, tzinfo=UTC)
    state = load_goal_state(turn.goal_state)
    assert state is not None
    from app.agent.goal_state import ObservationCheckpoint, utcnow_iso

    state.phase = "observing"
    state.checkpoint = ObservationCheckpoint(
        token="deadbeef1234",
        step_id="s1",
        run_id=str(run.id),
        plan_version=1,
        state_version=state.state_version,
        trigger="observe_after",
        started_at=utcnow_iso(t0),
        lease_expires_at=utcnow_iso(t0 + timedelta(seconds=60)),
        attempts=2,
    )
    turn.goal_state = dump_goal_state(state, bump_version=False)
    leases.clear()

    recovered = await goal_agent.recover_stale_observation(
        db,  # type: ignore[arg-type]
        turn.id,
        now=t0 + timedelta(seconds=120),
        max_attempts=2,
    )
    assert recovered is True
    assert turn.status is RunStatus.QUEUED
    after = load_goal_state(turn.goal_state)
    assert after is not None
    assert after.phase == "awaiting_reconfirm"
    assert after.pending_reconfirm is not None
    assert after.pending_reconfirm.kind == "observation_recovery_exhausted"
    assert after.budget.active_started_at is None
