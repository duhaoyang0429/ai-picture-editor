"""Phase 2.2C 离线单元测试：多批次动态步骤调整、稳定 deliverable_id 重映射、防漂移与零信任核验。"""

from __future__ import annotations

import io
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from app.agent.budget import start_execution_clock
from app.agent.goal_revision import validate_and_build_revision
from app.agent.goal_state import dump_goal_state, initial_goal_state, load_goal_state
from app.agent.multimodal_observer import ObservationResult
from app.agent.multimodal_planner import MultimodalModelResponse
from app.layers import BASE_LAYER_ID, Layer, LayerDocument, LayerKind
from app.models.asset import AssetKind
from app.models.tool_run import RunStatus
from app.services import goal_agent
from app.tools.artifacts import resolve_source
from app.tools.context import UserActionRequired


def _doc(w: int = 1024, h: int = 1024) -> LayerDocument:
    return LayerDocument(
        width=w,
        height=h,
        layers=[
            Layer(
                id=BASE_LAYER_ID,
                kind=LayerKind.IMAGE,
                name="底图",
                asset_id=uuid.uuid4(),
                width=w,
                height=h,
            )
        ],
    )


def _png(size: tuple[int, int] = (256, 256)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, (220, 180, 140, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _base_two_step_plan(
    *,
    approved_extra_tools: int = 2,
    approved_extra_images: int = 2,
    approved_revisions: int = 2,
):
    doc = _doc()
    s1_run_id = str(uuid.uuid4())
    s1_asset_id = str(uuid.uuid4())
    steps = [
        {
            "id": "s1",
            "tool": "replace_background",
            "params": {"prompt": "夏日窗边"},
            "depends_on": [],
            "run_id": s1_run_id,
            "status": "succeeded",
            "observe_after": True,
            "observe_reason": "检查第 1 步质量",
        },
        {
            "id": "s2",
            "tool": "expand_canvas",
            "params": {"ratio": "9:16", "prompt": "延展背景", "artifact_ref": "step:s1"},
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
                "description": "1:1 方图",
                "ratio": "1:1",
            },
            {
                "deliverable_id": "d2",
                "artifact_ref": "step:s2",
                "description": "9:16 竖屏壁纸",
                "ratio": "9:16",
            },
        ],
        acceptance=[
            {"id": "c1", "description": "主体保真", "required": True, "check_by": "visual"},
            {
                "id": "c2",
                "description": "交付 1:1 和 9:16",
                "required": True,
                "check_by": "metadata",
            },
        ],
        visual_observation="原图饮品。",
        scope=None,
        canvas_key=goal_agent._canvas_key(doc),
        canvas_revision=1,
        canvas_asset_id=str(doc.layers[0].asset_id),
        approved_extra_tool_calls=approved_extra_tools,
        approved_extra_image_calls=approved_extra_images,
        approved_revisions=approved_revisions,
        system_hard_tool_calls=12,
        system_hard_image_calls=6,
        system_hard_revisions=2,
    )
    state.deliverables[0].status = "ready"
    state.deliverables[0].resolved_asset_id = s1_asset_id
    state.budget.spent_tool_calls = 1
    state.budget.spent_image_calls = 1
    return doc, steps, state, s1_asset_id


def test_multibatch_revision_wires_explicit_depends_on_and_remaps_deliverables():
    doc, steps, state, s1_asset_id = _base_two_step_plan()

    # 第 1 次动态修订（plan_version 1 -> 2）：先调亮 s1，再基于调亮结果 r2_1 扩 9:16 -> r2_2
    obs1 = ObservationResult(
        action="revise",
        visual_assessment="s1 主体保真良好但整体偏暗，需先提亮再扩 9:16。",
        reason="先局部提亮 s1 再扩图",
        revised_steps=[
            {
                "tool": "adjust_image",
                "params": {"brightness": 0.15, "artifact_ref": "step:s1"},
                "observe_after": True,
                "observe_reason": "检查提亮效果",
            },
            {
                "tool": "expand_canvas",
                "params": {"ratio": "9:16", "prompt": "延展明亮窗边", "artifact_ref": "step:r1"},
                "observe_after": False,
            },
        ],
        deliverable_updates=[
            {"deliverable_id": "d1", "artifact_ref": "step:r1"},
            {"deliverable_id": "d2", "artifact_ref": "step:r2"},
        ],
        ref_remap={"step:s1": "step:r2_1", "step:s2": "step:r2_2"},
    )

    out1 = validate_and_build_revision(
        steps, state, obs1, document=doc, goal="夏日饮品方图与 9:16 竖图"
    )
    assert out1.status == "apply"
    assert out1.next_plan_version == 2
    assert [s["id"] for s in out1.new_steps] == ["r2_1", "r2_2"]
    # 显式跨批次 depends_on 与规范引用
    assert out1.new_steps[0]["depends_on"] == ["s1"]
    assert out1.new_steps[0]["params"]["artifact_ref"] == "step:s1"
    assert out1.new_steps[1]["depends_on"] == ["r2_1"]
    assert out1.new_steps[1]["params"]["artifact_ref"] == "step:r2_1"
    assert out1.new_steps[1]["observe_after"] is False

    # 稳定 deliverable_id 与 history_refs 审计链路
    d1, d2 = out1.updated_deliverables
    assert d1["deliverable_id"] == "d1"
    assert d1["artifact_ref"] == "step:r2_1"
    assert d1["history_refs"] == ["step:s1"]
    assert d1["status"] == "pending"  # 重映射到未执行的新步骤，重置为 pending
    assert d2["deliverable_id"] == "d2"
    assert d2["artifact_ref"] == "step:r2_2"
    assert d2["history_refs"] == ["step:s2"]
    assert out1.ref_remap == {"step:s1": "step:r2_1", "step:s2": "step:r2_2"}

    # r2_1 成功后第 2 次修订（v2 -> v3）：保留 d1=step:r2_1，重映射 d2 -> step:r3_1
    r2_1_done = {**out1.new_steps[0], "status": "succeeded", "run_id": str(uuid.uuid4())}
    r2_2_sup = {**out1.new_steps[1], "status": "pending"}
    steps_v2 = [
        steps[0],
        {**steps[1], "status": "canceled", "superseded": True},
        r2_1_done,
        r2_2_sup,
    ]
    from app.agent.goal_state import DeliverableState

    state.plan_version = 2
    state.budget.used_revisions = 1
    state.deliverables = [DeliverableState.model_validate(d) for d in out1.updated_deliverables]
    state.deliverables[0].status = "ready"
    state.deliverables[0].resolved_asset_id = s1_asset_id

    obs2 = ObservationResult(
        action="revise",
        visual_assessment="r2_1 提亮后非常适合，调整扩图提示词避免边缘拼接痕迹。",
        reason="优化 9:16 扩图提示词",
        revised_steps=[
            {
                "tool": "expand_canvas",
                "params": {
                    "ratio": "9:16",
                    "prompt": "柔和自然延展窗边",
                    "artifact_ref": "step:r2_1",
                },
            }
        ],
        deliverable_updates=[{"deliverable_id": "d2", "artifact_ref": "step:r3_1"}],
    )
    out2 = validate_and_build_revision(
        steps_v2, state, obs2, document=doc, goal="夏日饮品方图与 9:16 竖图"
    )
    assert out2.status == "apply"
    assert out2.next_plan_version == 3
    assert out2.new_steps[0]["id"] == "r3_1"
    assert out2.new_steps[0]["depends_on"] == ["r2_1"]
    assert out2.updated_deliverables[0]["artifact_ref"] == "step:r2_1"
    assert out2.updated_deliverables[0]["status"] == "ready"
    assert out2.updated_deliverables[0]["resolved_asset_id"] == s1_asset_id
    assert out2.updated_deliverables[1]["artifact_ref"] == "step:r3_1"
    assert out2.updated_deliverables[1]["history_refs"] == ["step:s2", "step:r2_2"]


def test_revision_blocks_goal_drift_dangling_refs_and_hidden_params():
    doc, steps, state, _ = _base_two_step_plan()

    # 1) 试图把 d2 的目标比例 9:16 改成 4:5 -> 拦截
    drift_ratio = ObservationResult(
        action="revise",
        visual_assessment="想改 4:5",
        reason="改比例",
        revised_steps=[
            {"tool": "expand_canvas", "params": {"ratio": "4:5", "artifact_ref": "step:s1"}}
        ],
        deliverable_updates=[{"deliverable_id": "d2", "artifact_ref": "step:r1", "ratio": "4:5"}],
    )
    r1 = validate_and_build_revision(steps, state, drift_ratio, document=doc, goal="方图与 9:16")
    assert r1.status == "rejected_drift"
    assert "比例" in r1.reason

    # 2) 不更新 d2 引用导致 d2 悬空指向被取代的 step:s2 -> 拦截
    dangling = ObservationResult(
        action="revise",
        visual_assessment="重做扩图但忘了重映射 d2",
        reason="重做",
        revised_steps=[
            {"tool": "expand_canvas", "params": {"ratio": "9:16", "artifact_ref": "step:s1"}}
        ],
        deliverable_updates=[],
    )
    r2 = validate_and_build_revision(steps, state, dangling, document=doc, goal="方图与 9:16")
    assert r2.status == "rejected_drift"
    assert "已被取代" in r2.reason

    # 3) 传入隐藏参数 mask_asset_id -> 拦截
    hidden = ObservationResult(
        action="revise",
        visual_assessment="非法参数",
        reason="注入隐藏参数",
        revised_steps=[
            {
                "tool": "replace_region",
                "params": {"prompt": "改色", "mask_asset_id": str(uuid.uuid4())},
            }
        ],
    )
    r3 = validate_and_build_revision(steps, state, hidden, document=doc, goal="改色")
    assert r3.status == "invalid"
    assert "隐藏参数" in r3.reason


async def test_single_image_auth_warning_revise_pauses_for_reconfirm_then_applies(
    monkeypatch: pytest.MonkeyPatch,
):
    """单步授权遇告警 -> 观察建议再修 1 步 -> 不静默超支，挂起二次确认，确认后应用重映射。"""
    from app.services import agent as agent_service

    user_id = uuid.uuid4()
    session_id = uuid.uuid4()
    s1_run_id = uuid.uuid4()
    art_id = uuid.uuid4()
    doc = _doc(1080, 1080)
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
            "tool": "replace_region",
            "params": {"prompt": "把价格 ¥199 改为 ¥149"},
            "depends_on": [],
            "run_id": str(s1_run_id),
            "status": "running",
            "observe_after": False,
            "observe_reason": None,
            "pre_canvas_key": goal_agent._canvas_key(doc),
            "pre_canvas_revision": 1,
        }
    ]
    state = initial_goal_state(
        steps=steps,
        deliverables=[
            {
                "deliverable_id": "d1",
                "artifact_ref": "step:s1",
                "description": "改价主图",
                "ratio": "1:1",
            }
        ],
        acceptance=[
            {
                "id": "c1",
                "description": "价签显示 ¥149 且背景完整",
                "required": True,
                "check_by": "ocr",
            }
        ],
        visual_observation="原价 ¥199。",
        scope=None,
        canvas_key=goal_agent._canvas_key(doc),
        canvas_revision=1,
        canvas_asset_id=str(doc.layers[0].asset_id),
        approved_extra_tool_calls=0,
        approved_extra_image_calls=0,
        approved_revisions=0,
        system_hard_image_calls=4,
        system_hard_revisions=2,
    )
    state.authorization.confirmed = True
    state.phase = "running"
    state.budget.reserved_tool_calls = 1
    state.budget.reserved_image_calls = 1
    from app.agent.goal_state import BudgetReservation, utcnow_iso

    state.budget.reservations["step:s1"] = BudgetReservation(
        reservation_id="step:s1",
        kind="tool",
        tool_calls=1,
        image_calls=1,
        status="reserved",
        created_at=utcnow_iso(),
    )
    start_execution_clock(state)

    turn = SimpleNamespace(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_id,
        revision=1,
        goal="把价格 ¥199 改为 ¥149",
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
        tool="replace_region",
        params={"prompt": "把价格 ¥199 改为 ¥149"},
        status=RunStatus.SUCCEEDED,
        failure_kind=None,
        error=None,
        result={
            "asset_ids": [str(art_id)],
            "receipt": {
                "tool": "replace_region",
                "status": "succeeded",
                "canvas_mutated": False,
                "warnings": ["unexpected_high_transparency"],
            },
        },
    )

    class _FakeDB:
        async def scalar(self, stmt):
            return turn

        async def get(self, model, ident, **kwargs):
            return run if ident == s1_run_id else turn

        async def refresh(self, obj):
            return None

        async def commit(self):
            return None

    async def fake_obs(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_obs",
                    "name": "submit_observation_decision",
                    "args": {
                        "action": "revise",
                        "visual_assessment": "价签已改成 ¥149，但背景出现异常透明孔洞。",
                        "reason": "基于原图重新以不透明背景执行改价修复",
                        "user_message": (
                            "检测到背景异常透明，建议额外消耗 1 次编辑调用重新生成完整背景。"
                        ),
                        "revised_steps": [
                            {
                                "tool": "replace_region",
                                "params": {"prompt": "保持原背景完全不透明，仅把价签改为 ¥149"},
                            }
                        ],
                        "deliverable_updates": [
                            {"deliverable_id": "d1", "artifact_ref": "step:r2_1"}
                        ],
                        "ref_remap": {"step:s1": "step:r2_1"},
                    },
                }
            ],
            prompt_tokens=1600,
            completion_tokens=220,
            total_tokens=1820,
        )

    leases: dict[uuid.UUID, str] = {}
    monkeypatch.setattr(
        goal_agent,
        "_acquire_obs_lease",
        lambda tid, tok, ttl=120, *, force=False: _async_val(leases.setdefault(tid, tok) == tok),
    )
    monkeypatch.setattr(
        goal_agent, "_release_obs_lease", lambda tid, tok: _async_val(leases.pop(tid, None))
    )
    monkeypatch.setattr(goal_agent.sessions, "load_fresh", lambda db, sid: _async_val(record))
    monkeypatch.setattr(agent_service, "describe", lambda db, rec: _async_val("画幅 1080×1080"))
    monkeypatch.setattr(
        goal_agent.assets,
        "get_for_user",
        lambda db, uid, aid: _async_val(
            SimpleNamespace(id=aid, kind=AssetKind.GENERATED, storage_key=f"k/{aid}")
        ),
    )
    monkeypatch.setattr(goal_agent.storage, "get", lambda key: _async_val(_png((256, 256))))
    monkeypatch.setattr(goal_agent, "flag_modified", lambda *a, **k: None)

    db = _FakeDB()
    should_cont = await goal_agent._handle_goal_step_terminal(
        db,  # type: ignore[arg-type]
        turn.id,
        run,  # type: ignore[arg-type]
        failure_kind=None,
        observer_client=fake_obs,
    )
    # 因为用户仅授权 1 次生图，修订需第 2 次 -> 必须暂停 awaiting_reconfirm，绝不静默超支
    assert should_cont is False
    assert turn.status is RunStatus.QUEUED
    paused = load_goal_state(turn.goal_state)
    assert paused is not None
    assert paused.phase == "awaiting_reconfirm"
    assert paused.pending_reconfirm is not None
    assert paused.pending_reconfirm.kind == "budget_exceeded"
    assert paused.pending_reconfirm.proposed_extra_image_calls == 1
    assert paused.pending_reconfirm.proposed_steps[0]["id"] == "r2_1"
    assert paused.pending_reconfirm.ref_remap == {"step:s1": "step:r2_1"}

    # 用户确认后：应用新批次 r2_1、plan_version 升级为 2、用户额度精确扩至 2 次、交付物重映射完成
    async def stop_after_apply(session, t, **kwargs):
        return t

    pending = paused.pending_reconfirm
    monkeypatch.setattr(goal_agent, "advance_goal_turn", stop_after_apply)
    confirmed = await goal_agent.confirm_goal_turn(
        db,  # type: ignore[arg-type]
        record,  # type: ignore[arg-type]
        turn,  # type: ignore[arg-type]
        extra_tool_calls=pending.proposed_extra_tool_calls,
        extra_image_calls=pending.proposed_extra_image_calls,
        extra_revisions=pending.proposed_extra_revisions,
        confirm_token=pending.confirm_token,
    )
    assert confirmed.status is RunStatus.RUNNING
    after = load_goal_state(confirmed.goal_state)
    assert after is not None
    assert after.plan_version == 2
    assert after.budget.user_approved_image_calls == 2
    assert after.budget.user_approved_revisions == 1
    assert after.budget.used_revisions == 1
    assert after.deliverables[0].artifact_ref == "step:r2_1"
    assert after.deliverables[0].history_refs == ["step:s1"]
    assert after.ref_remap == {"step:s1": "step:r2_1"}
    assert [s["id"] for s in confirmed.plan] == ["s1", "r2_1"]


async def _async_val(val: Any) -> Any:
    return val


async def test_multibatch_artifact_ref_enforces_explicit_depends_on_zero_trust(
    monkeypatch: pytest.MonkeyPatch,
):
    """运行期 artifacts.py 对多批次 r2_1 / r3_1 严格要求显式 depends_on，绝不放宽零信任核验。"""
    from app.services import tools as tool_service

    user_id = uuid.uuid4()
    session_id = uuid.uuid4()
    s1_rid = uuid.uuid4()
    r2_rid = uuid.uuid4()
    asset_id = uuid.uuid4()
    png_bytes = _png((128, 128))

    s1_run = SimpleNamespace(
        id=s1_rid,
        user_id=user_id,
        session_id=session_id,
        tool="replace_background",
        params={"prompt": "窗边"},
        status=RunStatus.SUCCEEDED,
        recorded_at=True,
        result={"asset_ids": [str(asset_id)]},
    )
    r2_run = SimpleNamespace(
        id=r2_rid,
        user_id=user_id,
        session_id=session_id,
        tool="expand_canvas",
        params={"ratio": "9:16", "artifact_ref": "step:s1"},
        status=RunStatus.RUNNING,
    )

    class _MockDB:
        def __init__(self, plan_rows: list[dict[str, Any]]):
            self._plan = plan_rows

        async def scalar(self, stmt):
            return self._plan

        async def get(self, model, ident):
            return s1_run if ident == s1_rid else None

    fake_assets = SimpleNamespace(
        get_for_user=lambda db, uid, aid: _async_val(
            SimpleNamespace(id=asset_id, kind=AssetKind.GENERATED, storage_key="s1.png")
            if uid == user_id and aid == asset_id
            else None
        )
    )
    fake_storage = SimpleNamespace(get=lambda key: _async_val(png_bytes))
    monkeypatch.setattr(
        tool_service,
        "verified_result",
        lambda db, r: _async_val((True, dict(r.result))),
    )

    # 缺少显式 depends_on 的 r2_1 引用 step:s1 -> 必须被拒绝（不放宽零信任）
    plan_missing_dep = [
        {"id": "s1", "tool": "replace_background", "status": "succeeded", "run_id": str(s1_rid)},
        {
            "id": "r2_1",
            "tool": "expand_canvas",
            "status": "running",
            "run_id": str(r2_rid),
            "depends_on": [],
        },
    ]
    with pytest.raises(UserActionRequired, match="依赖前驱"):
        await resolve_source(
            _MockDB(plan_missing_dep),  # type: ignore[arg-type]
            r2_run,  # type: ignore[arg-type]
            None,
            artifact_ref="step:s1",
            assets_module=fake_assets,
            storage_module=fake_storage,
        )

    # 具备显式 depends_on=["s1"] 的 r2_1 引用 step:s1 -> 通过全部 6 项零信任核验
    plan_with_dep = [
        {"id": "s1", "tool": "replace_background", "status": "succeeded", "run_id": str(s1_rid)},
        {
            "id": "r2_1",
            "tool": "expand_canvas",
            "status": "running",
            "run_id": str(r2_rid),
            "depends_on": ["s1"],
        },
    ]
    resolved = await resolve_source(
        _MockDB(plan_with_dep),  # type: ignore[arg-type]
        r2_run,  # type: ignore[arg-type]
        None,
        artifact_ref="step:s1",
        assets_module=fake_assets,
        storage_module=fake_storage,
    )
    assert resolved.ref == "step:s1"
    assert resolved.asset_id == asset_id
    assert resolved.data == png_bytes
