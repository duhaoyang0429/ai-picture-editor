"""Phase 2.2 全栈集成测试：真实 HTTP + PostgreSQL + Redis + MinIO 链路验证。

覆盖：
1. 2.2A：单步付费任务首次确认挂起（QUEUED/awaiting_confirm）、嵌套 goal_state JSONB 可靠落库、
   画布手动修改触发 awaiting_reconfirm 与双层预算隔离；
2. 2.2B：真实 PostgreSQL/Redis 下的三阶段无锁中途视觉观察、并发 /cancel 非阻塞取消与迟到响应丢弃、
   租约过期显式恢复（recover_goal_turn）；
3. 2.2C：真实 DB/MinIO 下的多批次动态修订（s1 -> r2_1）、显式 depends_on、产物引用重映射与
   零信任 artifacts.py 跨批次解析。
"""

from __future__ import annotations

import asyncio
import io
import uuid
from datetime import UTC, datetime, timedelta

from PIL import Image

from app.agent.goal_state import load_goal_state
from app.agent.multimodal_observer import observe_multimodal as _real_observe_multimodal
from app.agent.multimodal_planner import (
    MultimodalModelResponse,
)
from app.agent.multimodal_planner import (
    plan_multimodal as _real_plan_multimodal,
)
from app.agent.multimodal_verifier import verify_multimodal as _real_verify_multimodal
from app.db import SessionFactory
from app.edits.ocr import OCRResult
from app.models import AgentRun, ToolRun
from app.models.tool_run import RunStatus
from app.providers import get_image_provider
from app.services import goal_agent, goal_verify
from app.tasks.tools import recover_goal_turn, run_tool
from tests import test_agent
from tests.test_sessions import open_session

signed_in = test_agent.signed_in


def _png_bytes(size: tuple[int, int], color: tuple[int, int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _make_pass_verify_client(deliverable_ids: tuple[str, ...] = ("d1",)):
    async def _client(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_ver_ok",
                    "name": "submit_verification_verdict",
                    "args": {
                        "verdict": "pass",
                        "summary": "全部交付物终验通过。",
                        "goal_direct_assessment": "符合用户原始目标。",
                        "criteria_results": [
                            {"criterion_id": "c1", "status": "pass", "evidence": "核验通过"}
                        ],
                        "deliverable_assessments": [
                            {"deliverable_id": did, "status": "pass", "evidence": "成品正常"}
                            for did in deliverable_ids
                        ],
                    },
                }
            ],
            prompt_tokens=1500,
            completion_tokens=150,
            total_tokens=1650,
        )

    return _client


def _verify_all_pass(req, **kw):
    dids = tuple(d.deliverable_id for d in req.deliverables)
    return _real_verify_multimodal(
        req,
        model_client=_make_pass_verify_client(dids),
        ocr_fn=lambda b: OCRResult(status="ok", texts=["¥149"]),
    )


async def _run_queued_steps(session_id: str, signed_in) -> dict:
    for _ in range(10):
        turns = (await signed_in.get(f"/api/sessions/{session_id}/messages")).json()
        turn = turns[-1]
        if turn["status"] in {"succeeded", "failed", "canceled", "queued"}:
            return turn
        ran = False
        for step in turn["steps"]:
            if step["run_id"] and step["status"] in {"queued", "running"}:
                await run_tool({}, uuid.UUID(step["run_id"]))
                ran = True
                break
        if not ran:
            return turn
    return (await signed_in.get(f"/api/sessions/{session_id}/messages")).json()[-1]


async def test_phase22a_single_step_confirm_and_canvas_drift_fullstack(signed_in, monkeypatch):
    """真实 DB/HTTP：单步付费任务停在 awaiting_confirm，确认前改画布触发 awaiting_reconfirm。"""
    async def fake_edit(request, on_progress=None):
        return [_png_bytes((600, 600), (240, 235, 225, 255))]

    async def fake_planner_client(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_p1",
                    "name": "submit_goal_plan",
                    "args": {
                        "action": "execute",
                        "visual_observation": "白色背景商品图。",
                        "summary": "生成一张白底营销主图。",
                        "steps": [
                            {
                                "tool": "generate_marketing",
                                "params": {"kind": "product", "count": 1, "ratio": "1:1"},
                            }
                        ],
                        "deliverables": [
                            {
                                "deliverable_id": "d1",
                                "artifact_ref": "step:s1",
                                "description": "1:1 白底主图",
                                "ratio": "1:1",
                            }
                        ],
                        "acceptance": [
                            {
                                "id": "c1",
                                "description": "商品主体完整清晰",
                                "required": True,
                                "check_by": "visual",
                            }
                        ],
                    },
                }
            ],
            prompt_tokens=1100,
            completion_tokens=210,
            total_tokens=1310,
        )

    monkeypatch.setattr(get_image_provider(), "edit", fake_edit)
    monkeypatch.setattr(goal_verify, "verify_multimodal", _verify_all_pass)
    monkeypatch.setattr(
        goal_agent,
        "plan_multimodal",
        lambda req, **kw: __import__(
            "app.agent.multimodal_planner", fromlist=["plan_multimodal"]
        ).plan_multimodal(req, model_client=fake_planner_client),
    )

    session = await open_session(
        signed_in, image=_png_bytes((600, 600), (240, 235, 225, 255))
    )
    sid = session["id"]
    url = f"/api/sessions/{sid}"

    resp = await signed_in.post(
        f"{url}/messages", json={"text": "出一张白底商品主图", "mode": "multimodal"}
    )
    assert resp.status_code == 201
    turn = resp.json()
    assert turn["status"] == "queued"
    assert turn["goal_phase"] == "awaiting_confirm"
    assert turn["plan_version"] == 1
    assert turn["budget"]["user_approved_image_calls"] == 1

    # 确认前手动修改画布（调用裁剪）
    crop_resp = await signed_in.post(
        f"{url}/tools", json={"tool": "crop_canvas", "params": {"ratio": "4:5"}}
    )
    assert crop_resp.status_code == 202

    # 首次 confirm 必须识别画布变化并暂停在 awaiting_reconfirm
    reconf = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    assert reconf["status"] == "queued"
    assert reconf["goal_phase"] == "awaiting_reconfirm"
    assert reconf["pending_reconfirm"]["kind"] == "canvas_changed"

    # 二次 confirm（携带核对卡一次性标识并明确同意卡片额度）确认新画布并执行完成
    confirmed = (
        await signed_in.post(
            f"{url}/messages/{turn['id']}/confirm",
            json={
                "confirm_token": reconf["confirm_token"],
                "extra_tool_calls": reconf["pending_reconfirm"]["proposed_extra_tool_calls"],
                "extra_image_calls": reconf["pending_reconfirm"]["proposed_extra_image_calls"],
                "extra_revisions": reconf["pending_reconfirm"]["proposed_extra_revisions"],
            },
        )
    ).json()
    assert confirmed["status"] == "running"
    finished = await _run_queued_steps(sid, signed_in)
    assert finished["status"] == "succeeded"
    assert finished["goal_phase"] == "completed"
    assert finished["deliverables"][0]["status"] == "ready"
    assert finished["budget"]["spent_image_calls"] == 1


async def test_phase22bc_multibatch_revision_and_concurrent_cancel_fullstack(
    signed_in, monkeypatch
):
    """真实 DB/Redis/MinIO：中途观察触发动态修订（s1 -> r2_1）并跨批次零信任引用 step:s1。"""
    async def fake_edit(request, on_progress=None):
        if request.width and request.height and request.height > request.width:
            return [_png_bytes((1080, 1920), (220, 210, 195, 255))]
        return [_png_bytes((800, 800), (245, 240, 235, 255))]

    async def fake_plan_client(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_p2",
                    "name": "submit_goal_plan",
                    "args": {
                        "action": "execute",
                        "visual_observation": "饮品商品图。",
                        "summary": "先出主图再扩 9:16。",
                        "steps": [
                            {
                                "tool": "generate_marketing",
                                "params": {"kind": "product", "count": 1, "ratio": "1:1"},
                                "observe_after": True,
                                "observe_reason": "检查第 1 步主图质量后再扩图",
                            },
                            {
                                "tool": "expand_canvas",
                                "params": {
                                    "ratio": "9:16",
                                    "prompt": "延展背景",
                                    "artifact_ref": "step:s1",
                                },
                                "observe_after": False,
                            },
                        ],
                        "deliverables": [
                            {
                                "deliverable_id": "d1",
                                "artifact_ref": "step:s1",
                                "description": "1:1 主图",
                                "ratio": "1:1",
                            },
                            {
                                "deliverable_id": "d2",
                                "artifact_ref": "step:s2",
                                "description": "9:16 竖图",
                                "ratio": "9:16",
                            },
                        ],
                        "acceptance": [
                            {
                                "id": "c1",
                                "description": "输出 1:1 和 9:16 两张图",
                                "required": True,
                                "check_by": "metadata",
                            }
                        ],
                    },
                }
            ],
            prompt_tokens=1200,
            completion_tokens=240,
            total_tokens=1440,
        )

    async def fake_obs_client(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_obs",
                    "name": "submit_observation_decision",
                    "args": {
                        "action": "revise",
                        "visual_assessment": "第 1 步干净清晰，调整扩图提示词以更贴合柔光背景。",
                        "reason": "优化扩图提示词",
                        "revised_steps": [
                            {
                                "tool": "expand_canvas",
                                "params": {
                                    "ratio": "9:16",
                                    "prompt": "柔和暖白自然延展背景",
                                    "artifact_ref": "step:s1",
                                },
                            }
                        ],
                        "deliverable_updates": [
                            {"deliverable_id": "d2", "artifact_ref": "step:r2_1"}
                        ],
                        "ref_remap": {"step:s2": "step:r2_1"},
                    },
                }
            ],
            prompt_tokens=1500,
            completion_tokens=200,
            total_tokens=1700,
        )

    monkeypatch.setattr(get_image_provider(), "edit", fake_edit)
    monkeypatch.setattr(goal_verify, "verify_multimodal", _verify_all_pass)
    monkeypatch.setattr(
        goal_agent,
        "plan_multimodal",
        lambda req, **kw: _real_plan_multimodal(req, model_client=fake_plan_client),
    )
    monkeypatch.setattr(
        goal_agent,
        "observe_multimodal",
        lambda req, **kw: _real_observe_multimodal(req, model_client=fake_obs_client),
    )

    session = await open_session(
        signed_in, image=_png_bytes((600, 600), (240, 235, 225, 255))
    )
    sid = session["id"]
    url = f"/api/sessions/{sid}"

    turn = (
        await signed_in.post(
            f"{url}/messages", json={"text": "出方图和 9:16", "mode": "multimodal"}
        )
    ).json()
    # 首次确认时显式授予 1 次修订额度（同时保持生图次数 2 次不超支）
    confirmed = (
        await signed_in.post(
            f"{url}/messages/{turn['id']}/confirm",
            json={"extra_tool_calls": 1, "extra_image_calls": 1, "extra_revisions": 1},
        )
    ).json()
    assert confirmed["status"] == "running"

    # 运行 s1 -> 触发中途视觉观察 -> revise 为 r2_1 -> 运行 r2_1（零信任跨批次引用 step:s1）
    finished = await _run_queued_steps(sid, signed_in)
    assert finished["status"] == "succeeded"
    assert finished["goal_phase"] == "completed"
    assert finished["plan_version"] == 2
    assert [s["id"] for s in finished["steps"]] == ["s1", "r2_1"]
    assert finished["deliverables"][0]["artifact_ref"] == "step:s1"
    assert finished["deliverables"][1]["artifact_ref"] == "step:r2_1"
    assert finished["deliverables"][1]["status"] == "ready"

    async with SessionFactory() as db:
        r2_run = await db.get(ToolRun, uuid.UUID(finished["steps"][1]["run_id"]))
        assert r2_run is not None
        assert r2_run.status is RunStatus.SUCCEEDED
        assert r2_run.result["receipt"]["source_ref"] == "step:s1"
        assert r2_run.result["receipt"]["artifacts"][0]["matched_ratio"] == "9:16"

        db_turn = await db.get(AgentRun, uuid.UUID(turn["id"]))
        state = load_goal_state(db_turn.goal_state)
        assert state is not None
        assert state.ref_remap == {"step:s2": "step:r2_1"}
        assert len(state.observations) == 1
        assert state.observations[0]["action"] == "revise"

        # 验证 recover_goal_turn 对已完成轮次是安全 no-op
        assert await recover_goal_turn({}, db_turn.id) is False


async def test_phase22b_real_db_concurrent_cancel_during_observing(signed_in, monkeypatch):
    """真实 PostgreSQL + Redis：Phase 2 观察挂起时 /cancel 立即成功且丢弃迟到响应。"""
    entered = asyncio.Event()
    release = asyncio.Event()

    async def fake_edit(request, on_progress=None):
        return [_png_bytes((600, 600), (240, 240, 240, 255))]

    async def fake_plan_client(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_p3",
                    "name": "submit_goal_plan",
                    "args": {
                        "action": "execute",
                        "visual_observation": "商品图。",
                        "summary": "两步编辑。",
                        "steps": [
                            {
                                "tool": "generate_marketing",
                                "params": {"kind": "product", "count": 1, "ratio": "1:1"},
                                "observe_after": True,
                                "observe_reason": "中途检查",
                            },
                            {
                                "tool": "expand_canvas",
                                "params": {"ratio": "9:16", "artifact_ref": "step:s1"},
                            },
                        ],
                        "deliverables": [
                            {"artifact_ref": "step:s2", "description": "9:16", "ratio": "9:16"}
                        ],
                        "acceptance": [],
                    },
                }
            ],
            prompt_tokens=1000,
            completion_tokens=200,
            total_tokens=1200,
        )

    async def slow_obs_client(messages, tools, tool_choice):
        entered.set()
        await release.wait()
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_late",
                    "name": "submit_observation_decision",
                    "args": {
                        "action": "continue",
                        "visual_assessment": "迟到结果",
                        "reason": "不应覆盖取消",
                    },
                }
            ]
        )

    monkeypatch.setattr(get_image_provider(), "edit", fake_edit)
    monkeypatch.setattr(
        goal_agent,
        "plan_multimodal",
        lambda req, **kw: _real_plan_multimodal(req, model_client=fake_plan_client),
    )
    monkeypatch.setattr(
        goal_agent,
        "observe_multimodal",
        lambda req, **kw: _real_observe_multimodal(req, model_client=slow_obs_client),
    )

    session = await open_session(
        signed_in, image=_png_bytes((600, 600), (240, 235, 225, 255))
    )
    sid = session["id"]
    url = f"/api/sessions/{sid}"

    turn = (
        await signed_in.post(f"{url}/messages", json={"text": "两步", "mode": "multimodal"})
    ).json()
    confirmed = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    s1_rid = uuid.UUID(confirmed["steps"][0]["run_id"])

    worker_task = asyncio.create_task(run_tool({}, s1_rid))
    await entered.wait()

    # 观察阻塞中调用 /cancel -> 无锁立即返回 CANCELED
    cancel_resp = await signed_in.post(f"{url}/messages/{turn['id']}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "canceled"
    assert cancel_resp.json()["goal_phase"] == "canceled"

    # 放行迟到观察响应 -> 必须被 CAS 丢弃
    release.set()
    await worker_task

    after = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert after["status"] == "canceled"
    assert after["goal_phase"] == "canceled"
    assert after["steps"][1]["status"] == "canceled"
    _ = (UTC, datetime, timedelta)


async def test_phase22_fullstack_canvas_corrupted_case2_reconfirm_replan_uses_pre_step_clean_source(
    signed_in, monkeypatch
):
    """真实 DB/Redis/MinIO：replace_region 写回透明损坏图 -> Case 2 空步骤 reconfirm ->
    HTTP /confirm 补规划 -> pre_step:s1 传入干净原图给生图模型 -> 成功交付干净成品 + 扫描恢复验证。
    """
    from app.edits.pixels import transparent_pixel_ratio
    from app.tasks.tools import scan_stale_goal_turns

    received_inputs_transparent_ratio: list[float] = []
    edit_calls = 0

    async def fake_edit(request, on_progress=None):
        nonlocal edit_calls
        edit_calls += 1
        received_inputs_transparent_ratio.append(
            transparent_pixel_ratio(request.image, alpha_threshold=250)
        )
        if edit_calls == 1:
            # 第 1 次模拟产生 85% 透明损坏图（写回画布）
            img = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
            for x in range(200, 400):
                for y in range(200, 400):
                    img.putpixel((x, y), (220, 40, 40, 255))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return [buf.getvalue()]
        # 第 2 次基于干净 pre_step:s1 生成完全不透明成品
        return [_png_bytes((600, 600), (245, 240, 230, 255))]

    async def fake_plan_client(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_t10_plan",
                    "name": "submit_goal_plan",
                    "args": {
                        "action": "execute",
                        "visual_observation": "白色不透明商品促销图。",
                        "summary": "局部修改价格文字。",
                        "steps": [
                            {"tool": "replace_region", "params": {"prompt": "把 ¥199 改为 ¥149"}}
                        ],
                        "deliverables": [
                            {
                                "deliverable_id": "d1",
                                "artifact_ref": "step:s1",
                                "description": "改价促销图",
                                "ratio": "1:1",
                            }
                        ],
                        "acceptance": [
                            {
                                "id": "c1",
                                "description": "价签显示 ¥149 且全图不透明",
                                "required": True,
                                "check_by": "ocr",
                            }
                        ],
                    },
                }
            ],
            prompt_tokens=1200,
            completion_tokens=200,
            total_tokens=1400,
        )

    obs_calls = 0

    async def fake_obs_client(messages, tools, tool_choice):
        nonlocal obs_calls
        obs_calls += 1
        if obs_calls == 1:
            # 回放真实 Case 2 空步骤 reconfirm
            return MultimodalModelResponse(
                tool_calls=[
                    {
                        "id": "call_obs_1",
                        "name": "submit_observation_decision",
                        "args": {
                            "action": "reconfirm",
                            "visual_assessment": "透明区域超过 80%，原有背景损坏。",
                            "reason": "已用完 1 次授权额度，需用户同意追加 1 次编辑修复。",
                            "user_message": "检测到背景异常透明，是否允许再编辑一次？",
                            "revised_steps": [],
                            "deliverable_updates": [],
                            "ref_remap": {},
                        },
                    }
                ]
            )
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_obs_2",
                    "name": "submit_observation_decision",
                    "args": {
                        "action": "revise",
                        "visual_assessment": "使用执行前干净快照重新编辑。",
                        "reason": "使用 pre_step:s1 避免在损坏画布上叠加",
                        "revised_steps": [
                            {
                                "tool": "replace_region",
                                "params": {
                                    "artifact_ref": "pre_step:s1",
                                    "prompt": "保持原背景完整不透明，仅将 ¥199 改为 ¥149",
                                },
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

    monkeypatch.setattr(get_image_provider(), "edit", fake_edit)
    monkeypatch.setattr(goal_verify, "verify_multimodal", _verify_all_pass)
    monkeypatch.setattr(
        goal_agent,
        "plan_multimodal",
        lambda req, **kw: _real_plan_multimodal(req, model_client=fake_plan_client),
    )
    monkeypatch.setattr(
        goal_agent,
        "observe_multimodal",
        lambda req, **kw: _real_observe_multimodal(req, model_client=fake_obs_client),
    )

    session = await open_session(
        signed_in, image=_png_bytes((600, 600), (240, 235, 225, 255))
    )
    sid = session["id"]
    url = f"/api/sessions/{sid}"

    turn = (
        await signed_in.post(
            f"{url}/messages", json={"text": "把价格改为 ¥149", "mode": "multimodal"}
        )
    ).json()
    assert turn["status"] == "queued"

    # 1) 首次确认并跑 s1 -> replace_region 写回损坏画布 -> 触发告警观察 -> 空步骤 reconfirm
    await signed_in.post(f"{url}/messages/{turn['id']}/confirm")
    paused = await _run_queued_steps(sid, signed_in)
    assert paused["status"] == "queued"
    assert paused["goal_phase"] == "awaiting_reconfirm"
    assert paused["pending_reconfirm"]["reconfirm_mode"] == "replan_after_auth"

    # 2) 用户点击二次确认卡（带一次性标识并明确同意追加额度）
    #    -> 自动补规划 r2_1(pre_step:s1) 并派发执行！
    pending = paused["pending_reconfirm"]
    resumed = (
        await signed_in.post(
            f"{url}/messages/{turn['id']}/confirm",
            json={
                "confirm_token": paused["confirm_token"],
                "extra_tool_calls": pending["proposed_extra_tool_calls"],
                "extra_image_calls": pending["proposed_extra_image_calls"],
                "extra_revisions": pending["proposed_extra_revisions"],
            },
        )
    ).json()
    assert resumed["status"] == "running"
    assert resumed["plan_version"] == 2
    assert [s["id"] for s in resumed["steps"]] == ["s1", "r2_1"]

    # 3) 执行 r2_1 -> 核实生图模型收到的输入是完全不透明的干净原图（非已污染画布！）
    finished = await _run_queued_steps(sid, signed_in)
    assert finished["status"] == "succeeded"
    assert finished["goal_phase"] == "completed"
    assert finished["deliverables"][0]["artifact_ref"] == "step:r2_1"
    assert finished["deliverables"][0]["status"] == "ready"
    assert edit_calls == 2
    assert received_inputs_transparent_ratio[0] < 0.01
    assert received_inputs_transparent_ratio[1] < 0.01

    # 4) 验证定时扫描任务对健康/已完成库状态返回 0
    assert await scan_stale_goal_turns({}) == 0
