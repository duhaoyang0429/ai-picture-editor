"""Phase 2.2 收尾修复离线回归测试：
1. 真实 case2_t10_defect.json 回放（空步骤 reconfirm 获授权后补规划，绝不误标 completed）；
2. 独立多模态模型配置（保留旧 PLANNER_PROVIDER=deepseek 不变）；
3. 工具完成与 observing 检查点同事务原子落库 + 自动恢复扫描器（覆盖三类崩溃窗口）；
4. 画布污染步禁止叠加修改，支持 pre_step:<step_id> 零信任干净快照回退重编。
"""

from __future__ import annotations

import io
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from app.agent.budget import start_execution_clock
from app.agent.goal_revision import validate_and_build_revision
from app.agent.goal_state import (
    BudgetReservation,
    dump_goal_state,
    initial_goal_state,
    load_goal_state,
    utcnow_iso,
)
from app.agent.multimodal_observer import ObservationResult
from app.agent.multimodal_planner import (
    MultimodalModelResponse,
    MultimodalPlannerUnavailable,
    resolve_multimodal_config,
)
from app.config import get_settings
from app.layers import BASE_LAYER_ID, Layer, LayerDocument, LayerKind
from app.models.asset import AssetKind
from app.models.tool_run import RunStatus
from app.services import goal_agent
from app.tools.artifacts import resolve_source
from app.tools.context import UserActionRequired
from app.worker import WorkerSettings

# 逐字取自真实实验留档 .data/goal-eval/phase22_verify/case2_t10_defect.json
REAL_CASE2_T10_RECONFIRM_ARGS: dict[str, Any] = {
    "action": "reconfirm",
    "visual_assessment": (
        "价格已显示为红色 ¥149，两只耳机仍可见，但原有白底和顶部米色横幅大面积缺失，"
        "标题周围有明显杂色。回执显示透明区域占 87.77%。"
    ),
    "reason": (
        "产出不满足背景完整和全图不透明的必验标准，原画布未被修改。"
        "已用完获准的编辑次数，重试需用户授权。"
    ),
    "user_message": (
        "这次生成的图片里，价格已改为 ¥149，但白底和顶部米色横幅大面积变透明，"
        "标题周围也出现了杂色。原图未被覆盖。是否允许我再编辑一次，从原图出发，"
        "只把价格中间的「9」改成「4」，再核对商品、版式和背景是否保持不变？"
    ),
    "revised_steps": [],
    "deliverable_updates": [],
    "ref_remap": {},
}


def _png(size: tuple[int, int] = (256, 256), color=(240, 230, 215, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _doc(w: int = 1080, h: int = 1080, asset_id: uuid.UUID | None = None) -> LayerDocument:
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


def test_independent_multimodal_config_preserves_legacy_deepseek_planner(
    monkeypatch: pytest.MonkeyPatch,
):
    settings = get_settings()
    monkeypatch.setattr(settings, "planner_provider", "deepseek")
    monkeypatch.setattr(settings, "planner_model", "deepseek-flash")
    monkeypatch.setattr(settings, "multimodal_provider", "openai")
    monkeypatch.setattr(settings, "multimodal_model", "gpt-6.3-astra")

    provider, model = resolve_multimodal_config()
    assert (provider, model) == ("openai", "gpt-6.3-astra")
    # 旧纯文本规划器配置完全保留不受影响
    assert settings.planner_provider == "deepseek"
    assert settings.planner_model == "deepseek-flash"

    # 若未配置独立多模态模型且旧规划器是 deepseek，仍拒绝退化为纯文本
    monkeypatch.setattr(settings, "multimodal_provider", None)
    monkeypatch.setattr(settings, "multimodal_model", "")
    with pytest.raises(MultimodalPlannerUnavailable):
        resolve_multimodal_config()


def test_worker_registers_periodic_stale_goal_turn_scanner():
    cron_names = [getattr(job.coroutine, "__name__", "") for job in WorkerSettings.cron_jobs]
    assert "scan_stale_goal_turns" in cron_names


def test_corrupted_canvas_step_blocks_canvas_repair_and_accepts_pre_step_ref():
    orig_id = uuid.uuid4()
    doc = _doc(1080, 1080, asset_id=orig_id)
    steps = [
        {
            "id": "s1",
            "tool": "replace_region",
            "params": {"prompt": "把 ¥199 改为 ¥149"},
            "depends_on": [],
            "run_id": str(uuid.uuid4()),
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
                "description": "改价促销图",
                "ratio": "1:1",
            }
        ],
        acceptance=[
            {
                "id": "c1",
                "description": "价格为 ¥149 且背景不透明",
                "required": True,
                "check_by": "ocr",
            }
        ],
        visual_observation="促销商品图。",
        scope=None,
        canvas_key="k1",
        canvas_revision=1,
        canvas_asset_id=str(orig_id),
        approved_extra_tool_calls=1,
        approved_extra_image_calls=1,
        approved_revisions=1,
    )
    state.budget.spent_tool_calls = 1
    state.budget.spent_image_calls = 1
    bad_receipt = {"canvas_mutated": True, "warnings": ["unexpected_high_transparency"]}

    # 在已污染画布（canvas/layer_id="base"）上继续叠加修复 -> 必须拦截！
    bad_obs = ObservationResult(
        action="revise",
        visual_assessment="透明背景缺陷",
        reason="尝试直接改底图",
        revised_steps=[
            {"tool": "replace_region", "params": {"layer_id": "base", "prompt": "改为 ¥149"}}
        ],
        deliverable_updates=[{"deliverable_id": "d1", "artifact_ref": "step:r2_1"}],
    )
    rejected = validate_and_build_revision(
        steps,
        state,
        bad_obs,
        document=doc,
        goal="改价",
        completed_step_id="s1",
        completed_step_receipt=bad_receipt,
        trigger="receipt_warning",
    )
    assert rejected.status == "rejected_drift"
    assert "pre_step:s1" in rejected.reason

    # 基于干净执行前快照 pre_step:s1 重编 -> 放行并写入显式 depends_on=["s1"]
    good_obs = ObservationResult(
        action="revise",
        visual_assessment="透明背景缺陷",
        reason="从执行前干净快照重编",
        revised_steps=[
            {
                "tool": "replace_region",
                "params": {
                    "artifact_ref": "pre_step:s1",
                    "prompt": "保持不透明，将 ¥199 改为 ¥149",
                },
            }
        ],
        deliverable_updates=[{"deliverable_id": "d1", "artifact_ref": "step:r2_1"}],
        ref_remap={"step:s1": "step:r2_1"},
    )
    accepted = validate_and_build_revision(
        steps,
        state,
        good_obs,
        document=doc,
        goal="改价",
        completed_step_id="s1",
        completed_step_receipt=bad_receipt,
        trigger="receipt_warning",
    )
    assert accepted.status == "apply"
    assert accepted.new_steps[0]["id"] == "r2_1"
    assert accepted.new_steps[0]["depends_on"] == ["s1"]
    assert accepted.new_steps[0]["params"]["artifact_ref"] == "pre_step:s1"


async def test_pre_step_artifact_ref_runtime_zero_trust_resolution():
    user_id = uuid.uuid4()
    session_id = uuid.uuid4()
    s1_rid = uuid.uuid4()
    r2_rid = uuid.uuid4()
    clean_asset_id = uuid.uuid4()
    clean_bytes = _png((128, 128), (255, 250, 240, 255))

    r2_run = SimpleNamespace(
        id=r2_rid,
        user_id=user_id,
        session_id=session_id,
        tool="replace_region",
        params={"artifact_ref": "pre_step:s1", "prompt": "修复"},
        status=RunStatus.RUNNING,
    )

    class _MockDB:
        def __init__(self, plan_rows):
            self._plan = plan_rows

        async def scalar(self, stmt):
            return self._plan

    fake_assets = SimpleNamespace(
        get_for_user=lambda db, uid, aid: _val(
            SimpleNamespace(id=clean_asset_id, kind=AssetKind.ORIGINAL, storage_key="clean.png")
            if uid == user_id and aid == clean_asset_id
            else None
        )
    )
    fake_storage = SimpleNamespace(get=lambda key: _val(clean_bytes))

    # 缺少显式 depends_on 时拒绝读取 pre_step:s1
    bad_plan = [
        {
            "id": "s1",
            "tool": "replace_region",
            "status": "succeeded",
            "run_id": str(s1_rid),
            "pre_canvas_asset_id": str(clean_asset_id),
        },
        {
            "id": "r2_1",
            "tool": "replace_region",
            "status": "running",
            "run_id": str(r2_rid),
            "depends_on": [],
        },
    ]
    with pytest.raises(UserActionRequired, match="依赖前驱"):
        await resolve_source(
            _MockDB(bad_plan),  # type: ignore[arg-type]
            r2_run,  # type: ignore[arg-type]
            None,
            artifact_ref="pre_step:s1",
            assets_module=fake_assets,
            storage_module=fake_storage,
        )

    # 具备显式 depends_on=["s1"] 且归属核验通过 -> 返回干净执行前字节
    good_plan = [
        {
            "id": "s1",
            "tool": "replace_region",
            "status": "succeeded",
            "run_id": str(s1_rid),
            "pre_canvas_asset_id": str(clean_asset_id),
            "pre_layer_asset_ids": {BASE_LAYER_ID: str(clean_asset_id)},
            "pre_target_layer_id": BASE_LAYER_ID,
        },
        {
            "id": "r2_1",
            "tool": "replace_region",
            "status": "running",
            "run_id": str(r2_rid),
            "depends_on": ["s1"],
        },
    ]
    resolved = await resolve_source(
        _MockDB(good_plan),  # type: ignore[arg-type]
        r2_run,  # type: ignore[arg-type]
        None,
        artifact_ref="pre_step:s1",
        assets_module=fake_assets,
        storage_module=fake_storage,
    )
    assert resolved.ref == "pre_step:s1"
    assert resolved.asset_id == clean_asset_id
    assert resolved.data == clean_bytes


async def test_replay_real_case2_reconfirm_empty_steps_triggers_replan_after_auth(
    monkeypatch: pytest.MonkeyPatch,
):
    """回放真实 case2_t10_defect.json：空步骤 reconfirm 获授权后必须补规划并派发修复步骤。"""
    from app.services import agent as agent_service

    user_id = uuid.uuid4()
    session_id = uuid.uuid4()
    s1_rid = uuid.uuid4()
    orig_id = uuid.uuid4()
    bad_art_id = uuid.uuid4()
    doc = _doc(1080, 1080, asset_id=bad_art_id)
    record = SimpleNamespace(
        id=session_id,
        user_id=user_id,
        revision=2,
        current_asset_id=bad_art_id,
        original_asset_id=orig_id,
        document=doc.model_dump(mode="json"),
    )
    steps = [
        {
            "id": "s1",
            "tool": "replace_region",
            "params": {"prompt": "把 ¥199 改为 ¥149"},
            "depends_on": [],
            "run_id": str(s1_rid),
            "status": "running",
            "observe_after": False,
            "pre_canvas_key": goal_agent._canvas_key(doc),
            "pre_canvas_revision": 1,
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
                "description": "改价促销图",
                "ratio": "1:1",
            }
        ],
        acceptance=[
            {
                "id": "c1",
                "description": "价格 ¥149 且无透明背景",
                "required": True,
                "check_by": "ocr",
            }
        ],
        visual_observation="促销商品图。",
        scope=None,
        canvas_key=goal_agent._canvas_key(doc),
        canvas_revision=1,
        canvas_asset_id=str(orig_id),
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
        goal="把促销图里的 ¥199 改成 ¥149",
        reply="执行中",
        plan=steps,
        goal_state=dump_goal_state(state, bump_version=False),
        status=RunStatus.RUNNING,
        error=None,
    )
    s1_run = SimpleNamespace(
        id=s1_rid,
        user_id=user_id,
        session_id=session_id,
        tool="replace_region",
        params={"prompt": "把 ¥199 改为 ¥149"},
        status=RunStatus.SUCCEEDED,
        failure_kind=None,
        error=None,
        result={
            "asset_ids": [str(bad_art_id)],
            "receipt": {
                "tool": "replace_region",
                "status": "succeeded",
                "canvas_mutated": True,
                "warnings": ["unexpected_high_transparency"],
            },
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

    obs_calls = 0
    captured_auth_notes: list[str] = []

    async def replay_observer(messages, tools, tool_choice):
        nonlocal obs_calls
        obs_calls += 1
        user_text = messages[-1]["content"][0]["text"]
        if obs_calls == 1:
            # 第一次观察：逐字回放真实 case2_t10_defect.json 的空步骤 reconfirm
            return MultimodalModelResponse(
                tool_calls=[
                    {
                        "id": "call_case2",
                        "name": "submit_observation_decision",
                        "args": REAL_CASE2_T10_RECONFIRM_ARGS,
                    }
                ],
                prompt_tokens=7076,
                completion_tokens=203,
                total_tokens=7279,
            )
        # 第二次观察（用户追加授权后）：收到 <authorization_update>，生成基于 pre_step:s1 的修复步骤
        captured_auth_notes.append(user_text)
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_replan",
                    "name": "submit_observation_decision",
                    "args": {
                        "action": "revise",
                        "visual_assessment": "基于执行前干净快照重新局部改价。",
                        "reason": "使用 pre_step:s1 避免在透明损坏画布上叠加",
                        "revised_steps": [
                            {
                                "tool": "replace_region",
                                "params": {
                                    "artifact_ref": "pre_step:s1",
                                    "prompt": "保持原背景完全不透明，仅将 ¥199 改为 ¥149",
                                },
                            }
                        ],
                        "deliverable_updates": [
                            {"deliverable_id": "d1", "artifact_ref": "step:r2_1"}
                        ],
                        "ref_remap": {"step:s1": "step:r2_1"},
                    },
                }
            ],
            prompt_tokens=7100,
            completion_tokens=260,
            total_tokens=7360,
        )

    leases: dict[uuid.UUID, str] = {}
    monkeypatch.setattr(
        goal_agent,
        "_acquire_obs_lease",
        lambda tid, tok, ttl=120, *, force=False: _val(leases.setdefault(tid, tok) == tok),
    )
    monkeypatch.setattr(
        goal_agent, "_release_obs_lease", lambda tid, tok: _val(leases.pop(tid, None))
    )
    monkeypatch.setattr(goal_agent, "_schedule_delayed_recovery", lambda *a, **k: _val(None))
    monkeypatch.setattr(goal_agent.sessions, "load_fresh", lambda db, sid: _val(record))
    monkeypatch.setattr(agent_service, "describe", lambda db, rec: _val("画幅 1080×1080"))
    monkeypatch.setattr(
        goal_agent.assets,
        "get_for_user",
        lambda db, uid, aid: _val(
            SimpleNamespace(id=aid, kind=AssetKind.GENERATED, storage_key=f"k/{aid}")
        ),
    )
    monkeypatch.setattr(goal_agent.storage, "get", lambda key: _val(_png()))
    monkeypatch.setattr(goal_agent, "flag_modified", lambda *a, **k: None)

    db = _DB()
    # 1) s1 触发回执告警 -> 回放 case2 空步骤 reconfirm -> awaiting_reconfirm(replan_after_auth)
    cont = await goal_agent._handle_goal_step_terminal(
        db,  # type: ignore[arg-type]
        turn.id,
        s1_run,  # type: ignore[arg-type]
        failure_kind=None,
        observer_client=replay_observer,
    )
    assert cont is False
    assert turn.status is RunStatus.QUEUED
    paused = load_goal_state(turn.goal_state)
    assert paused is not None
    assert paused.phase == "awaiting_reconfirm"
    assert paused.pending_reconfirm is not None
    assert paused.pending_reconfirm.reconfirm_mode == "replan_after_auth"
    assert paused.pending_reconfirm.proposed_extra_image_calls == 1
    assert paused.pending_reconfirm.proposed_extra_revisions == 1

    # 2) 用户点击二次确认卡（必须携带卡片标识并明确同意列出的追加额度）-> 补规划生成 r2_1 并进入执行
    dispatched_turns: list[Any] = []

    async def spy_advance(session, t, **kwargs):
        dispatched_turns.append(t)
        return t

    monkeypatch.setattr(goal_agent, "advance_goal_turn", spy_advance)
    pending = paused.pending_reconfirm
    resumed = await goal_agent.confirm_goal_turn(
        db,  # type: ignore[arg-type]
        record,  # type: ignore[arg-type]
        turn,  # type: ignore[arg-type]
        extra_tool_calls=pending.proposed_extra_tool_calls,
        extra_image_calls=pending.proposed_extra_image_calls,
        extra_revisions=pending.proposed_extra_revisions,
        confirm_token=pending.confirm_token,
        observer_client=replay_observer,
    )
    assert obs_calls == 2
    assert captured_auth_notes and "<authorization_update>" in captured_auth_notes[0]
    assert len(dispatched_turns) == 1
    assert resumed.status is RunStatus.RUNNING
    after = load_goal_state(resumed.goal_state)
    assert after is not None
    assert after.phase == "running"
    assert after.plan_version == 2
    assert after.deliverables[0].artifact_ref == "step:r2_1"
    assert [s["id"] for s in resumed.plan] == ["s1", "r2_1"]
    assert resumed.plan[1]["params"]["artifact_ref"] == "pre_step:s1"


async def test_atomic_checkpoint_closes_crash_window_and_recovers_stranded_running(
    monkeypatch: pytest.MonkeyPatch,
):
    """验证：(1) 工具完成与 observing 检查点同事务原子落库；(2) running 滞留轮次自动恢复推进。"""
    from app.services import agent as agent_service

    user_id = uuid.uuid4()
    session_id = uuid.uuid4()
    s1_rid = uuid.uuid4()
    art_id = uuid.uuid4()
    doc = _doc(512, 512)
    record = SimpleNamespace(
        id=session_id,
        user_id=user_id,
        revision=1,
        current_asset_id=doc.layers[0].asset_id,
        original_asset_id=doc.layers[0].asset_id,
        document=doc.model_dump(mode="json"),
    )
    t0 = datetime(2026, 12, 20, 6, 0, 0, tzinfo=UTC)
    steps = [
        {
            "id": "s1",
            "tool": "replace_background",
            "params": {"prompt": "窗边"},
            "depends_on": [],
            "run_id": str(s1_rid),
            "status": "running",
            "observe_after": True,
            "observe_reason": "检查第 1 步",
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
        acceptance=[],
        visual_observation="原图。",
        scope=None,
        canvas_key=goal_agent._canvas_key(doc),
        canvas_revision=1,
        canvas_asset_id=str(doc.layers[0].asset_id),
    )
    state.authorization.confirmed = True
    state.phase = "running"
    start_execution_clock(state, now=t0)

    turn = SimpleNamespace(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_id,
        revision=1,
        goal="测试原子检查点",
        reply="",
        plan=steps,
        goal_state=dump_goal_state(state, bump_version=False),
        status=RunStatus.RUNNING,
        error=None,
    )
    s1_run = SimpleNamespace(
        id=s1_rid,
        user_id=user_id,
        session_id=session_id,
        tool="replace_background",
        params={"prompt": "窗边"},
        status=RunStatus.SUCCEEDED,
        failure_kind=None,
        error=None,
        result={
            "asset_ids": [str(art_id)],
            "receipt": {"tool": "replace_background", "status": "succeeded", "warnings": []},
        },
    )

    commit_snapshots: list[tuple[str, str, bool]] = []

    class _SpyCommitDB:
        async def scalar(self, stmt):
            return turn

        async def get(self, model, ident, **kwargs):
            return s1_run if ident == s1_rid else turn

        async def refresh(self, obj):
            return None

        async def commit(self):
            st = load_goal_state(turn.goal_state)
            assert st is not None
            commit_snapshots.append((turn.plan[0]["status"], st.phase, st.checkpoint is not None))

    leases: dict[uuid.UUID, str] = {}
    monkeypatch.setattr(
        goal_agent,
        "_acquire_obs_lease",
        lambda tid, tok, ttl=120, *, force=False: _val(leases.setdefault(tid, tok) == tok),
    )
    monkeypatch.setattr(
        goal_agent, "_release_obs_lease", lambda tid, tok: _val(leases.pop(tid, None))
    )
    monkeypatch.setattr(goal_agent, "_schedule_delayed_recovery", lambda *a, **k: _val(None))
    monkeypatch.setattr(goal_agent.sessions, "load_fresh", lambda db, sid: _val(record))
    monkeypatch.setattr(agent_service, "describe", lambda db, rec: _val("画幅 512×512"))
    monkeypatch.setattr(
        goal_agent.assets,
        "get_for_user",
        lambda db, uid, aid: _val(
            SimpleNamespace(id=aid, kind=AssetKind.GENERATED, storage_key=f"k/{aid}")
        ),
    )
    monkeypatch.setattr(goal_agent.storage, "get", lambda key: _val(_png()))
    monkeypatch.setattr(goal_agent, "flag_modified", lambda *a, **k: None)

    async def ok_obs(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "c1",
                    "name": "submit_observation_decision",
                    "args": {
                        "action": "continue",
                        "visual_assessment": "通过",
                        "reason": "继续",
                    },
                }
            ]
        )

    db = _SpyCommitDB()
    await goal_agent._handle_goal_step_terminal(
        db,  # type: ignore[arg-type]
        turn.id,
        s1_run,  # type: ignore[arg-type]
        failure_kind=None,
        now=t0,
        observer_client=ok_obs,
    )
    # 第一次 commit 必须同时落库 s1=succeeded 且 phase=observing 且 checkpoint!=None（零崩溃窗口）
    assert commit_snapshots[0] == ("succeeded", "observing", True)

    # 场景 C：模拟 s1 已成功、phase=running、s2 尚未派发就发生崩溃，超过宽限期后由自动恢复推进
    advanced = 0

    async def spy_adv(session, t, **kwargs):
        nonlocal advanced
        advanced += 1
        return t

    monkeypatch.setattr(goal_agent, "advance_goal_turn", spy_adv)
    # 宽限期内不误触发
    assert (
        await goal_agent.recover_goal_turn_state(
            db,  # type: ignore[arg-type]
            turn.id,
            now=t0 + timedelta(seconds=5),
            grace_seconds=30,
        )
        is False
    )
    # 超过宽限期自动恢复推进
    assert (
        await goal_agent.recover_goal_turn_state(
            db,  # type: ignore[arg-type]
            turn.id,
            now=t0 + timedelta(seconds=45),
            grace_seconds=30,
        )
        is True
    )
    assert advanced == 1


async def test_initial_planner_rejects_pre_step_as_deliverable_or_initial_input():
    """初始规划器必须禁止 pre_step:s1 与 pre_step:missing 作为最终交付物或初始步骤输入。"""
    from app.agent.multimodal_planner import MultimodalPlanRequest, plan_multimodal

    for bad_ref in ("pre_step:s1", "pre_step:missing"):
        async def bad_deliv_client(messages, tools, tool_choice, _ref=bad_ref):
            return MultimodalModelResponse(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "submit_goal_plan",
                        "args": {
                            "action": "execute",
                            "visual_observation": "商品图。",
                            "summary": "改价。",
                            "steps": [{"tool": "replace_region", "params": {"prompt": "改价"}}],
                            "deliverables": [{"artifact_ref": _ref, "description": "非法快照"}],
                            "acceptance": [],
                        },
                    }
                ]
            )

        res = await plan_multimodal(
            MultimodalPlanRequest(
                goal="改价", canvas_summary="画幅 512×512", image_bytes=_png()
            ),
            model_client=bad_deliv_client,
        )
        assert res.action == "failed"
        assert "pre_step" in (res.error or "")

    async def bad_step_ref_client(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_2",
                    "name": "submit_goal_plan",
                    "args": {
                        "action": "execute",
                        "visual_observation": "商品图。",
                        "summary": "改价。",
                        "steps": [
                            {
                                "tool": "replace_region",
                                "params": {"prompt": "改价", "artifact_ref": "pre_step:s1"},
                            }
                        ],
                        "deliverables": [{"artifact_ref": "step:s1", "description": "图"}],
                        "acceptance": [],
                    },
                }
            ]
        )

    res2 = await plan_multimodal(
        MultimodalPlanRequest(goal="改价", canvas_summary="画幅 512×512", image_bytes=_png()),
        model_client=bad_step_ref_client,
    )
    assert res2.action == "failed"
    assert "pre_step" in (res2.error or "")


async def test_post_auth_replan_crash_recovery_never_completes_defective_artifact(
    monkeypatch: pytest.MonkeyPatch,
):
    """确认追加授权后模拟崩溃（running + pending_post_auth_replan 及 observing 租约过期）：
    恢复后必须保留 post_auth_replan 语义并继续补规划，绝不直接 completed 交付原缺陷图。
    """
    from app.agent.goal_state import ObservationCheckpoint, PendingPostAuthReplan
    from app.services import agent as agent_service

    user_id = uuid.uuid4()
    session_id = uuid.uuid4()
    s1_rid = uuid.uuid4()
    orig_id = uuid.uuid4()
    bad_art_id = uuid.uuid4()
    doc = _doc(1080, 1080, asset_id=bad_art_id)
    record = SimpleNamespace(
        id=session_id,
        user_id=user_id,
        revision=2,
        current_asset_id=bad_art_id,
        original_asset_id=orig_id,
        document=doc.model_dump(mode="json"),
    )
    t0 = datetime(2026, 12, 20, 7, 0, 0, tzinfo=UTC)
    steps = [
        {
            "id": "s1",
            "tool": "replace_region",
            "params": {"prompt": "把 ¥199 改为 ¥149"},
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
                "description": "改价促销图",
                "ratio": "1:1",
            }
        ],
        acceptance=[],
        visual_observation="促销图。",
        scope=None,
        canvas_key=goal_agent._canvas_key(doc),
        canvas_revision=2,
        canvas_asset_id=str(orig_id),
        approved_extra_tool_calls=1,
        approved_extra_image_calls=1,
        approved_revisions=1,
    )
    state.authorization.confirmed = True
    state.budget.spent_tool_calls = 1
    state.budget.spent_image_calls = 1
    # 场景 1：模拟 confirm 后在 phase="running" + pending_post_auth_replan 时崩溃
    state.phase = "running"
    state.pending_post_auth_replan = PendingPostAuthReplan(
        step_id="s1",
        source_run_id=str(s1_rid),
        trigger="receipt_warning",
        created_at=utcnow_iso(t0),
    )
    start_execution_clock(state, now=t0)

    turn = SimpleNamespace(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_id,
        revision=1,
        goal="把 ¥199 改为 ¥149",
        reply="已授权",
        plan=steps,
        goal_state=dump_goal_state(state, bump_version=False),
        status=RunStatus.RUNNING,
        error=None,
    )
    s1_run = SimpleNamespace(
        id=s1_rid,
        user_id=user_id,
        session_id=session_id,
        tool="replace_region",
        params={"prompt": "把 ¥199 改为 ¥149"},
        status=RunStatus.SUCCEEDED,
        failure_kind=None,
        error=None,
        result={
            "asset_ids": [str(bad_art_id)],
            "receipt": {
                "tool": "replace_region",
                "status": "succeeded",
                "canvas_mutated": True,
                "warnings": ["unexpected_high_transparency"],
            },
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
    monkeypatch.setattr(goal_agent.sessions, "load_fresh", lambda db, sid: _val(record))
    monkeypatch.setattr(agent_service, "describe", lambda db, rec: _val("画幅 1080×1080"))
    monkeypatch.setattr(
        goal_agent.assets,
        "get_for_user",
        lambda db, uid, aid: _val(
            SimpleNamespace(id=aid, kind=AssetKind.GENERATED, storage_key=f"k/{aid}")
        ),
    )
    monkeypatch.setattr(goal_agent.storage, "get", lambda key: _val(_png()))
    monkeypatch.setattr(goal_agent, "flag_modified", lambda *a, **k: None)

    captured_prompts: list[str] = []

    async def replan_obs(messages, tools, tool_choice):
        captured_prompts.append(messages[-1]["content"][0]["text"])
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_rec",
                    "name": "submit_observation_decision",
                    "args": {
                        "action": "revise",
                        "visual_assessment": "崩溃恢复后补规划修复。",
                        "reason": "基于 pre_step:s1 重编",
                        "revised_steps": [
                            {
                                "tool": "replace_region",
                                "params": {"artifact_ref": "pre_step:s1", "prompt": "改为 ¥149"},
                            }
                        ],
                        "deliverable_updates": [
                            {"deliverable_id": "d1", "artifact_ref": "step:r2_1"}
                        ],
                        "ref_remap": {"step:s1": "step:r2_1"},
                    },
                }
            ]
        )

    advanced_calls = 0

    async def spy_adv(session, t, **kwargs):
        nonlocal advanced_calls
        advanced_calls += 1
        return t

    monkeypatch.setattr(goal_agent, "advance_goal_turn", spy_adv)
    db = _DB()

    did = await goal_agent.recover_goal_turn_state(
        db,  # type: ignore[arg-type]
        turn.id,
        now=t0 + timedelta(seconds=2),
        observer_client=replan_obs,
    )
    assert did is True
    assert advanced_calls == 1
    assert captured_prompts and "<authorization_update>" in captured_prompts[0]
    after = load_goal_state(turn.goal_state)
    assert after is not None
    assert after.plan_version == 2
    assert after.pending_post_auth_replan is None
    assert [s["id"] for s in turn.plan] == ["s1", "r2_1"]

    # 场景 2：observing + post_auth_replan=True 租约过期，恢复时模型误回 continue -> fail-closed！
    st2 = load_goal_state(turn.goal_state)
    assert st2 is not None
    st2.phase = "observing"
    st2.checkpoint = ObservationCheckpoint(
        token="expired_post_auth_tok",
        step_id="s1",
        run_id=str(s1_rid),
        plan_version=1,
        state_version=st2.state_version,
        trigger="receipt_warning",
        post_auth_replan=True,
        started_at=utcnow_iso(t0),
        lease_expires_at=utcnow_iso(t0 + timedelta(seconds=60)),
        attempts=1,
    )
    turn.plan = steps
    turn.goal_state = dump_goal_state(st2, bump_version=False)
    turn.status = RunStatus.RUNNING
    leases.clear()

    async def bad_continue_obs(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_cont",
                    "name": "submit_observation_decision",
                    "args": {
                        "action": "continue",
                        "visual_assessment": "忽略缺陷",
                        "reason": "直接继续",
                    },
                }
            ]
        )

    did2 = await goal_agent.recover_goal_turn_state(
        db,  # type: ignore[arg-type]
        turn.id,
        now=t0 + timedelta(seconds=120),
        observer_client=bad_continue_obs,
    )
    assert did2 is True
    assert turn.status is RunStatus.FAILED
    final_st = load_goal_state(turn.goal_state)
    assert final_st is not None and final_st.phase == "failed"
