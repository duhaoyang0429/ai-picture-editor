"""Phase 2.3 全栈集成测试（真实 HTTP + PostgreSQL + Redis + MinIO）。

覆盖：
1. canvas 交付物使用与 /exports 一致的 flatten_session 实际导出渲染快照（含裁剪/文字层）；
2. 第 1 轮终验触发 repair -> 共享用户授权预算挂起二次确认 -> HTTP /confirm 执行修复 ->
   自动进入第 2 轮复验（同时传入初稿与修复版对照）-> pass 且保留完整双版本与两轮证据；
3. verifying 期间并发 HTTP /cancel 立即生效并丢弃迟到终验结果。
"""

from __future__ import annotations

import asyncio
import io
import uuid

from PIL import Image

from app.agent.goal_state import load_goal_state
from app.agent.multimodal_planner import MultimodalModelResponse
from app.agent.multimodal_planner import plan_multimodal as _real_plan
from app.agent.multimodal_verifier import verify_multimodal as _real_verify
from app.db import SessionFactory
from app.models import AgentRun
from app.providers import get_image_provider
from app.services import goal_agent, goal_verify
from app.services.images import probe
from app.tasks.tools import run_tool
from tests import test_agent
from tests.canvas import scene
from tests.test_sessions import open_session

signed_in = test_agent.signed_in


def _png(size: tuple[int, int], color: tuple[int, int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


async def _drive_until_pause_or_done(session_id: str, signed_in) -> dict:
    for _ in range(10):
        turn = (await signed_in.get(f"/api/sessions/{session_id}/messages")).json()[-1]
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


async def test_phase23_canvas_deliverable_uses_export_rendered_snapshot_fullstack(
    signed_in, monkeypatch
):
    """canvas 交付物经 crop_canvas(4:5) 后，终验收到的是导出渲染 4:5 快照图而非旧原图。"""
    verified_dims: list[tuple[int, int]] = []
    verified_is_canvas_snap: list[bool] = []

    async def fake_plan(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_c1",
                    "name": "submit_goal_plan",
                    "args": {
                        "action": "execute",
                        "visual_observation": "1:1 商品原图。",
                        "summary": "裁剪画布为 4:5。",
                        "steps": [{"tool": "crop_canvas", "params": {"ratio": "4:5"}}],
                        "deliverables": [
                            {
                                "deliverable_id": "d1",
                                "artifact_ref": "canvas",
                                "description": "4:5 裁剪画布",
                                "ratio": "4:5",
                            }
                        ],
                        "acceptance": [
                            {
                                "id": "c1",
                                "description": "画幅为 4:5",
                                "required": True,
                                "check_by": "metadata",
                            }
                        ],
                    },
                }
            ]
        )

    async def spy_verify(req, **kw):
        item = req.deliverables[0]
        assert item.image_bytes is not None
        info = probe(item.image_bytes)
        verified_dims.append((info.width, info.height))
        verified_is_canvas_snap.append(item.is_canvas_snapshot)

        async def pass_client(messages, tools, tool_choice):
            return MultimodalModelResponse(
                tool_calls=[
                    {
                        "id": "call_vp",
                        "name": "submit_verification_verdict",
                        "args": {
                            "verdict": "pass",
                            "summary": "导出渲染的 4:5 画布快照校验通过。",
                            "goal_direct_assessment": "画幅精确为 4:5。",
                            "criteria_results": [
                                {"criterion_id": "c1", "status": "pass", "evidence": "4:5 匹配"}
                            ],
                            "deliverable_assessments": [
                                {"deliverable_id": "d1", "status": "pass", "evidence": "裁剪正常"}
                            ],
                        },
                    }
                ]
            )

        return await _real_verify(req, model_client=pass_client)

    monkeypatch.setattr(
        goal_agent, "plan_multimodal", lambda req, **kw: _real_plan(req, model_client=fake_plan)
    )
    monkeypatch.setattr(goal_verify, "verify_multimodal", spy_verify)

    session = await open_session(signed_in, image=scene())
    sid = session["id"]
    orig_asset_id = session["current_asset_id"]
    url = f"/api/sessions/{sid}"

    turn = (
        await signed_in.post(
            f"{url}/messages", json={"text": "把画布裁成 4:5", "mode": "multimodal"}
        )
    ).json()
    finished = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    assert finished["status"] == "succeeded"
    assert finished["goal_phase"] == "completed"
    assert finished["goal_achieved"] is True
    assert verified_is_canvas_snap == [True]
    # 校验送去终验的图片真实为 4:5（而非未渲染的 1:1 原始底图）
    w, h = verified_dims[0]
    assert abs((w / h) - 0.8) < 0.02
    assert finished["deliverables"][0]["resolved_asset_id"] != orig_asset_id


async def test_phase23_bounded_repair_reconfirm_and_round2_reverify_fullstack(
    signed_in, monkeypatch
):
    """第 1 轮终验触发 repair -> 超用户授权挂起二次确认 -> 确认修复 -> 第 2 轮带初稿复验通过。"""
    edit_calls = 0

    async def fake_edit(request, on_progress=None):
        nonlocal edit_calls
        edit_calls += 1
        return [_png((600, 600), (240, 230, 220, 255))]

    async def fake_plan(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_p",
                    "name": "submit_goal_plan",
                    "args": {
                        "action": "execute",
                        "visual_observation": "商品原图。",
                        "summary": "更换柔和窗边背景。",
                        "steps": [
                            {"tool": "replace_background", "params": {"prompt": "柔和窗边"}}
                        ],
                        "deliverables": [
                            {
                                "deliverable_id": "d1",
                                "artifact_ref": "step:s1",
                                "description": "1:1 窗边主图",
                                "ratio": "1:1",
                            }
                        ],
                        "acceptance": [
                            {
                                "id": "c1",
                                "description": "明亮温暖窗边氛围",
                                "required": True,
                                "check_by": "visual",
                            }
                        ],
                    },
                }
            ]
        )

    verify_rounds_seen: list[tuple[int, int]] = []

    async def two_round_verify(req, **kw):
        verify_rounds_seen.append((req.verification_round, len(req.initial_draft_images)))
        if req.verification_round == 1:

            async def r1_client(messages, tools, tool_choice):
                return MultimodalModelResponse(
                    tool_calls=[
                        {
                            "id": "call_v1",
                            "name": "submit_verification_verdict",
                            "args": {
                                "verdict": "repair",
                                "summary": "第 1 版整体偏暗，建议对 step:s1 提亮修复。",
                                "goal_direct_assessment": "需要适度提亮以匹配温暖氛围。",
                                "criteria_results": [
                                    {"criterion_id": "c1", "status": "fail", "evidence": "亮度偏低"}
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
                                "deliverable_updates": [
                                    {"deliverable_id": "d1", "artifact_ref": "step:r2_1"}
                                ],
                                "ref_remap": {"step:s1": "step:r2_1"},
                            },
                        }
                    ]
                )

            return await _real_verify(req, model_client=r1_client)

        async def r2_client(messages, tools, tool_choice):
            return MultimodalModelResponse(
                tool_calls=[
                    {
                        "id": "call_v2",
                        "name": "submit_verification_verdict",
                        "args": {
                            "verdict": "pass",
                            "summary": "修复版亮度显著优于初稿，主体与氛围均达标。",
                            "goal_direct_assessment": "完整达成用户目标。",
                            "criteria_results": [
                                {"criterion_id": "c1", "status": "pass", "evidence": "温暖明亮"}
                            ],
                            "deliverable_assessments": [
                                {"deliverable_id": "d1", "status": "pass", "evidence": "优于初稿"}
                            ],
                        },
                    }
                ]
            )

        return await _real_verify(req, model_client=r2_client)

    monkeypatch.setattr(get_image_provider(), "edit", fake_edit)
    monkeypatch.setattr(
        goal_agent, "plan_multimodal", lambda req, **kw: _real_plan(req, model_client=fake_plan)
    )
    monkeypatch.setattr(goal_verify, "verify_multimodal", two_round_verify)

    session = await open_session(signed_in, image=scene())
    sid = session["id"]
    url = f"/api/sessions/{sid}"

    turn = (
        await signed_in.post(
            f"{url}/messages", json={"text": "换温暖窗边背景", "mode": "multimodal"}
        )
    ).json()
    await signed_in.post(f"{url}/messages/{turn['id']}/confirm")

    # s1 执行 -> 第 1 轮终验建议 adjust_image 修复 -> 因用户仅授权 1 次工具，先挂起二次确认
    paused = await _drive_until_pause_or_done(sid, signed_in)
    assert paused["status"] == "queued"
    assert paused["goal_phase"] == "awaiting_reconfirm"
    assert paused["goal_achieved"] is False
    assert paused["pending_reconfirm"]["from_verification"] is True
    assert paused["pending_reconfirm"]["proposed_steps"][0]["id"] == "r2_1"

    # 用户确认修复 -> 执行 r2_1 -> 自动进入第 2 轮复验（带修复前初稿对照）-> pass
    resumed = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    finished = await _drive_until_pause_or_done(sid, signed_in)
    assert resumed["plan_version"] == 2
    assert finished["status"] == "succeeded"
    assert finished["goal_phase"] == "completed"
    assert finished["goal_achieved"] is True
    assert verify_rounds_seen == [(1, 0), (2, 1)]
    assert finished["verification"]["rounds_completed"] == 2
    assert len(finished["verification"]["initial_deliverables_snapshot"]) == 1
    assert len(finished["verification"]["repaired_deliverables_snapshot"]) == 1
    assert len(finished["verification"]["history"]) == 2


async def test_phase23_concurrent_cancel_during_verifying_fullstack(signed_in, monkeypatch):
    """真实 PostgreSQL + Redis：终验阻塞期间并发 /cancel 立即生效并丢弃迟到终验结果。"""
    entered = asyncio.Event()
    release = asyncio.Event()

    async def fake_plan(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_pc",
                    "name": "submit_goal_plan",
                    "args": {
                        "action": "execute",
                        "visual_observation": "原图。",
                        "summary": "裁剪。",
                        "steps": [{"tool": "crop_canvas", "params": {"ratio": "4:5"}}],
                        "deliverables": [
                            {"deliverable_id": "d1", "artifact_ref": "canvas", "description": "4:5"}
                        ],
                        "acceptance": [],
                    },
                }
            ]
        )

    async def slow_verify(req, **kw):
        entered.set()
        await release.wait()

        async def late_pass(messages, tools, tool_choice):
            return MultimodalModelResponse(
                tool_calls=[
                    {
                        "id": "call_late",
                        "name": "submit_verification_verdict",
                        "args": {
                            "verdict": "pass",
                            "summary": "迟到通过",
                            "goal_direct_assessment": "迟到",
                            "criteria_results": [],
                            "deliverable_assessments": [
                                {"deliverable_id": "d1", "status": "pass", "evidence": "ok"}
                            ],
                        },
                    }
                ]
            )

        return await _real_verify(req, model_client=late_pass)

    monkeypatch.setattr(
        goal_agent, "plan_multimodal", lambda req, **kw: _real_plan(req, model_client=fake_plan)
    )
    monkeypatch.setattr(goal_verify, "verify_multimodal", slow_verify)

    session = await open_session(signed_in, image=scene())
    sid = session["id"]
    url = f"/api/sessions/{sid}"

    turn = (
        await signed_in.post(f"{url}/messages", json={"text": "裁成 4:5", "mode": "multimodal"})
    ).json()

    confirm_task = asyncio.create_task(signed_in.post(f"{url}/messages/{turn['id']}/confirm"))
    await entered.wait()

    cancel_resp = await signed_in.post(f"{url}/messages/{turn['id']}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "canceled"
    assert cancel_resp.json()["goal_achieved"] is False

    release.set()
    await confirm_task

    async with SessionFactory() as db:
        db_turn = await db.get(AgentRun, uuid.UUID(turn["id"]))
        st = load_goal_state(db_turn.goal_state)
        assert st is not None
        assert st.phase == "canceled"
        assert st.goal_achieved is False
        assert st.verification.rounds_completed == 0
