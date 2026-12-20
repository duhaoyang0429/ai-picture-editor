"""Phase 2.2A 离线单元测试：GoalState 持久化模型、双层预算原子预占、首次确认与画布漂移核对。"""

from __future__ import annotations

import io
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from app.agent.budget import (
    active_elapsed_seconds,
    check_execution_timeout,
    check_revision_budget,
    grant_extra_budget,
    pause_execution_clock,
    release_all_pending_reservations,
    reserve_tool_call,
    reserve_vlm_call,
    settle_reservation,
    start_execution_clock,
)
from app.agent.goal_state import (
    GOAL_STATE_SCHEMA_VERSION,
    dump_goal_state,
    initial_goal_state,
    load_goal_state,
)
from app.agent.multimodal_planner import ExecutionScopePreview, MultimodalModelResponse
from app.layers import BASE_LAYER_ID, Layer, LayerDocument, LayerKind
from app.models.tool_run import RunStatus
from app.schemas.agent import TurnOut
from app.services import goal_agent


def _sample_png(size: tuple[int, int] = (256, 256), color=(220, 120, 90, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _doc(w: int = 256, h: int = 256, asset_id: uuid.UUID | None = None) -> LayerDocument:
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


def _make_single_image_state(**overrides) -> Any:
    steps = [
        {
            "id": "s1",
            "tool": "replace_region",
            "params": {"prompt": "把价格改为 149"},
            "depends_on": [],
            "run_id": None,
            "status": "pending",
            "observe_after": False,
            "observe_reason": None,
        }
    ]
    deliverables = [
        {
            "deliverable_id": "d1",
            "artifact_ref": "step:s1",
            "description": "改价后主图",
            "ratio": "1:1",
        }
    ]
    acceptance = [
        {
            "id": "c1",
            "description": "价格文字显示 ¥149",
            "required": True,
            "check_by": "ocr",
        }
    ]
    kwargs: dict[str, Any] = {
        "steps": steps,
        "deliverables": deliverables,
        "acceptance": acceptance,
        "visual_observation": "商品价签原为 ¥199。",
        "scope": ExecutionScopePreview(
            tool_call_count=1,
            estimated_image_calls=1,
            estimated_deliverable_count=1,
            mid_checkpoints=0,
            final_verification=True,
            max_auto_revisions=0,
        ),
        "canvas_key": "canvas-v1",
        "canvas_revision": 1,
        "canvas_asset_id": str(uuid.uuid4()),
        "planning_llm_calls": 1,
    }
    kwargs.update(overrides)
    return initial_goal_state(**kwargs)


def test_goal_state_schema_version_and_monotonic_state_version():
    state = _make_single_image_state()
    assert state.schema_version == GOAL_STATE_SCHEMA_VERSION
    assert state.plan_version == 1
    assert state.state_version == 1
    assert state.phase == "awaiting_confirm"
    assert state.authorization.confirmed is False
    # 1 次生图计划默认仅授权 1 次，绝不默认扩展至 3 次
    assert state.budget.user_approved_image_calls == 1
    assert state.budget.user_approved_tool_calls == 1
    assert state.budget.user_approved_revisions == 0
    assert state.budget.system_hard_image_calls == 6

    dumped = dump_goal_state(state, bump_version=True)
    assert dumped["state_version"] == 2
    reloaded = load_goal_state(dumped)
    assert reloaded is not None
    assert reloaded.state_version == 2
    assert reloaded.deliverables[0].deliverable_id == "d1"


def test_turn_out_backward_compatibility_for_legacy_and_goal_turns():
    now = datetime.now(UTC)
    legacy_turn = SimpleNamespace(
        id=uuid.uuid4(),
        revision=1,
        goal="调亮",
        reply="已调亮",
        status=RunStatus.SUCCEEDED,
        error=None,
        created_at=now,
        plan=[],
        goal_state=None,
    )
    legacy_out = TurnOut.of(legacy_turn)
    assert legacy_out.goal_phase is None
    assert legacy_out.plan_version is None
    assert legacy_out.deliverables is None
    assert legacy_out.budget is None
    assert legacy_out.pending_reconfirm is None

    state = _make_single_image_state()
    goal_turn = SimpleNamespace(
        id=uuid.uuid4(),
        revision=1,
        goal="把价格改成 149",
        reply="将局部修改价格文字。",
        status=RunStatus.QUEUED,
        error=None,
        created_at=now,
        plan=[
            {
                "id": "s1",
                "tool": "replace_region",
                "params": {"prompt": "改价 149"},
                "depends_on": [],
                "run_id": None,
                "status": "pending",
            }
        ],
        goal_state=dump_goal_state(state, bump_version=False),
    )
    goal_out = TurnOut.of(goal_turn)
    assert goal_out.goal_phase == "awaiting_confirm"
    assert goal_out.plan_version == 1
    assert goal_out.deliverables is not None and goal_out.deliverables[0]["deliverable_id"] == "d1"
    assert goal_out.budget is not None
    assert goal_out.budget["user_approved_image_calls"] == 1
    assert goal_out.budget["system_hard_image_calls"] == 6


def test_budget_separates_user_cap_from_hard_cap_and_atomic_reservation():
    state = _make_single_image_state(system_hard_image_calls=3, system_hard_tool_calls=4)

    # 第 1 次预占成功，同 reservation_id 重复预占幂等不双扣
    d1 = reserve_tool_call(state, reservation_id="step:s1", image_calls=1)
    assert d1.allowed is True
    d1_dup = reserve_tool_call(state, reservation_id="step:s1", image_calls=1)
    assert d1_dup.allowed is True
    assert state.budget.reserved_tool_calls == 1
    assert state.budget.reserved_image_calls == 1

    # 结算后从 reserved 转为 spent，再次结算幂等返回 False
    assert settle_reservation(state, "step:s1", consumed=True) is True
    assert settle_reservation(state, "step:s1", consumed=True) is False
    assert state.budget.reserved_image_calls == 0
    assert state.budget.spent_image_calls == 1

    # 第 2 次生图超出用户授权（1 次），但未超系统硬上限（3 次）-> 必须暂停二次确认
    d2 = reserve_tool_call(state, reservation_id="step:r2_1", image_calls=1)
    assert d2.allowed is False
    assert d2.needs_reconfirm is True
    assert d2.hard_exceeded is False
    assert d2.shortfall_tool_calls == 1
    assert d2.shortfall_image_calls == 1

    # 用户显式扩容即使填了 99，也严格受 system_hard_* 封顶
    gt, gi, _ = grant_extra_budget(state, extra_tool_calls=99, extra_image_calls=99)
    assert gt == 3
    assert gi == 2
    assert state.budget.user_approved_image_calls == 3

    # 现在第 2、3 次可以预占，第 4 次触碰系统硬上限直接拒绝（不可再确认）
    assert reserve_tool_call(state, reservation_id="step:r2_1", image_calls=1).allowed is True
    assert settle_reservation(state, "step:r2_1", consumed=True) is True
    assert reserve_tool_call(state, reservation_id="step:r2_2", image_calls=1).allowed is True
    d4 = reserve_tool_call(state, reservation_id="step:r2_3", image_calls=1)
    assert d4.allowed is False
    assert d4.hard_exceeded is True
    assert d4.needs_reconfirm is False

    # 取消/失败时可释放未结算预占
    assert release_all_pending_reservations(state) == 1
    assert state.budget.reserved_image_calls == 0


def test_budget_reserves_vlm_slot_for_final_verification_and_pauses_clock_on_confirm():
    t0 = datetime(2026, 12, 20, 4, 0, 0, tzinfo=UTC)
    state = _make_single_image_state(
        planning_llm_calls=1,
        system_hard_vlm_calls=3,
        reserved_final_verify_vlm_calls=1,
        system_execution_timeout_seconds=60.0,
    )

    # 等待确认 20 分钟不计入执行超时
    t_after_wait = t0 + timedelta(minutes=20)
    assert active_elapsed_seconds(state.budget, now=t_after_wait) == 0.0
    assert check_execution_timeout(state, now=t_after_wait) is None

    # 确认开始执行 30 秒后暂停二次确认，再等 10 分钟，累计执行耗时仍只有 30 秒
    start_execution_clock(state, now=t_after_wait)
    t_pause = t_after_wait + timedelta(seconds=30)
    assert pause_execution_clock(state, now=t_pause) == 30.0
    t_resume = t_pause + timedelta(minutes=10)
    assert active_elapsed_seconds(state.budget, now=t_resume) == 30.0
    assert check_execution_timeout(state, now=t_resume) is None

    # 恢复执行再跑 35 秒 -> 总执行耗时 65 秒 >= 60 秒触发超时
    start_execution_clock(state, now=t_resume)
    timeout = check_execution_timeout(state, now=t_resume + timedelta(seconds=35))
    assert timeout is not None and timeout.timed_out is True

    # VLM 终验预留验证：hard=3, spent=1(规划), reserve_final=1 -> 中途观察最多只能用 1 次
    obs1 = reserve_vlm_call(state, reservation_id="obs:1", purpose="observe", now=t_resume)
    assert obs1.allowed is True
    settle_reservation(state, "obs:1", consumed=True)

    obs2 = reserve_vlm_call(state, reservation_id="obs:2", purpose="observe", now=t_resume)
    assert obs2.allowed is False
    assert "最终验收保留" in obs2.reason

    # 但 purpose="final_verify" 可以使用预留的最后 1 个槽位
    final_v = reserve_vlm_call(
        state, reservation_id="final:1", purpose="final_verify", now=t_resume
    )
    assert final_v.allowed is True


def test_check_revision_budget_requires_reconfirm_when_user_revisions_zero():
    state = _make_single_image_state(approved_revisions=0, system_hard_revisions=2)
    res = check_revision_budget(state, additional_tool_calls=1, additional_image_calls=1)
    assert res.allowed is False
    assert res.needs_reconfirm is True
    # 未消费前 0+1 <= 1，但修订次数超出 user_approved_revisions=0
    assert res.shortfall_tool_calls == 0


class _FakeAsyncSession:
    def __init__(self, turn: Any | None = None) -> None:
        self.turn = turn
        self.commits = 0
        self.rollbacks = 0

    def add(self, obj: Any) -> None:
        if getattr(obj, "id", None) is None:
            obj.id = uuid.uuid4()
        self.turn = obj

    async def commit(self) -> None:
        self.commits += 1

    async def rollback(self) -> None:
        self.rollbacks += 1

    async def refresh(self, obj: Any) -> None:
        return None

    async def get(self, model: Any, ident: Any, **kwargs) -> Any:
        return self.turn

    async def scalar(self, stmt: Any) -> Any:
        return self.turn


async def test_single_step_paid_task_waits_for_first_confirm_and_detects_canvas_change(
    monkeypatch: pytest.MonkeyPatch,
):
    from app.services import agent as agent_service

    user_id = uuid.uuid4()
    session_id = uuid.uuid4()
    doc1 = _doc(512, 512)
    record = SimpleNamespace(
        id=session_id,
        user_id=user_id,
        revision=1,
        current_asset_id=doc1.layers[0].asset_id,
        document=doc1.model_dump(mode="json"),
    )

    async def fake_describe(session, rec):
        return "画幅 512×512；图层 1 个（base=底图）"

    async def fake_memory(session, rec):
        return []

    async def fake_flatten(session, rec):
        return _sample_png((512, 512))

    async def fake_sel_get(sid, rev):
        return None

    async def fake_model(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "submit_goal_plan",
                    "args": {
                        "action": "execute",
                        "visual_observation": "白色背景商品图，价签 ¥199。",
                        "summary": "将商品价签修改为 ¥149。",
                        "steps": [
                            {"tool": "replace_region", "params": {"prompt": "把 ¥199 改为 ¥149"}}
                        ],
                        "deliverables": [
                            {
                                "artifact_ref": "step:s1",
                                "description": "改价后主图",
                                "ratio": "1:1",
                            }
                        ],
                        "acceptance": [
                            {
                                "id": "c1",
                                "description": "价签显示 ¥149",
                                "required": True,
                                "check_by": "ocr",
                            }
                        ],
                    },
                }
            ],
            prompt_tokens=1000,
            completion_tokens=200,
            total_tokens=1200,
        )

    monkeypatch.setattr(agent_service, "describe", fake_describe)
    monkeypatch.setattr(agent_service, "memory_of", fake_memory)
    monkeypatch.setattr(goal_agent, "flatten_session", fake_flatten)
    monkeypatch.setattr(goal_agent.selections, "get", fake_sel_get)
    monkeypatch.setattr(goal_agent, "flag_modified", lambda *args, **kwargs: None)

    fake_db = _FakeAsyncSession()
    turn = await goal_agent.respond_multimodal(
        fake_db,  # type: ignore[arg-type]
        record,  # type: ignore[arg-type]
        "把价格改成 ¥149",
        model_client=fake_model,
    )

    # 即使是单步付费任务，首次方案也必须停在 QUEUED / awaiting_confirm，不得自动执行
    assert turn.status is RunStatus.QUEUED
    assert turn.goal_state is not None
    state = load_goal_state(turn.goal_state)
    assert state is not None
    assert state.phase == "awaiting_confirm"
    assert state.authorization.confirmed is False
    assert state.budget.user_approved_image_calls == 1
    assert state.budget.active_started_at is None

    # 确认前用户手动改动画布 -> confirm 必须暂停进入 awaiting_reconfirm，绝不盲目执行
    doc2 = _doc(640, 640)
    record.document = doc2.model_dump(mode="json")
    record.revision = 2

    paused = await goal_agent.confirm_goal_turn(
        fake_db,  # type: ignore[arg-type]
        record,  # type: ignore[arg-type]
        turn,
    )
    assert paused.status is RunStatus.QUEUED
    paused_state = load_goal_state(paused.goal_state)
    assert paused_state is not None
    assert paused_state.phase == "awaiting_reconfirm"
    assert paused_state.pending_reconfirm is not None
    assert paused_state.pending_reconfirm.kind == "canvas_changed"
    assert paused_state.budget.active_started_at is None

    # 用户取消待核对任务 -> 正常取消并保持未消耗预算
    canceled = await goal_agent.cancel_goal_turn(
        fake_db,  # type: ignore[arg-type]
        record,  # type: ignore[arg-type]
        paused,
    )
    assert canceled.status is RunStatus.CANCELED
    canceled_state = load_goal_state(canceled.goal_state)
    assert canceled_state is not None
    assert canceled_state.phase == "canceled"
    assert canceled_state.budget.spent_tool_calls == 0
