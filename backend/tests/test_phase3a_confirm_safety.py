"""Phase 3A P0-2：一次性确认标识、重复确认幂等与二次确认额度显式同意。

真实 HTTP + PostgreSQL + Redis + MinIO 集成测试。
"""

from __future__ import annotations

import asyncio
import uuid

from sqlalchemy import select

from app.agent.goal_state import (
    PendingReconfirm,
    dump_goal_state,
    initial_goal_state,
    utcnow_iso,
)
from app.agent.multimodal_planner import ExecutionScopePreview, MultimodalModelResponse
from app.agent.multimodal_planner import plan_multimodal as _real_plan
from app.db import SessionFactory
from app.layers import LayerDocument
from app.models import AgentRun, ToolRun
from app.models.tool_run import RunStatus
from app.services import goal_agent
from tests import test_agent
from tests.canvas import apply, scene
from tests.test_sessions import open_session

signed_in = test_agent.signed_in


def _fake_plan(monkeypatch) -> None:
    async def fake_plan(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_p",
                    "name": "submit_goal_plan",
                    "args": {
                        "action": "execute",
                        "visual_observation": "浅色背景商品图。",
                        "summary": "把价格改为 ¥149。",
                        "steps": [
                            {
                                "tool": "replace_region",
                                "params": {"prompt": "把价格改为 ¥149"},
                            }
                        ],
                        "deliverables": [
                            {
                                "deliverable_id": "d1",
                                "artifact_ref": "step:s1",
                                "description": "改价主图",
                                "ratio": "1:1",
                            }
                        ],
                        "acceptance": [
                            {
                                "id": "c1",
                                "description": "价格显示 ¥149",
                                "required": True,
                                "check_by": "ocr",
                            }
                        ],
                    },
                }
            ]
        )

    monkeypatch.setattr(
        goal_agent, "plan_multimodal", lambda req, **kw: _real_plan(req, model_client=fake_plan)
    )


async def _session_runs(sid: str) -> list[ToolRun]:
    async with SessionFactory() as db:
        result = await db.scalars(select(ToolRun).where(ToolRun.session_id == uuid.UUID(sid)))
        return list(result)


async def _send_goal(signed_in, sid: str) -> dict:
    resp = await signed_in.post(
        f"/api/sessions/{sid}/messages",
        json={"text": "把价签改为 ¥149", "mode": "multimodal"},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


async def test_rapid_and_concurrent_confirm_only_authorizes_and_dispatches_once(
    signed_in, monkeypatch
):
    """连点两次 / 双标签同时确认 / 超时重发：同一份授权只生效一次，工具只派发一次。"""
    _fake_plan(monkeypatch)
    sid = (await open_session(signed_in, image=scene()))["id"]
    turn = await _send_goal(signed_in, sid)
    token = turn["confirm_token"]
    assert token and turn["budget"]["user_approved_image_calls"] == 1
    url = f"/api/sessions/{sid}/messages/{turn['id']}/confirm"
    body = {
        "confirm_token": token,
        "extra_tool_calls": 1,
        "extra_image_calls": 1,
        "extra_revisions": 1,
    }

    first, second = await asyncio.gather(
        signed_in.post(url, json=body), signed_in.post(url, json=body)
    )
    statuses = sorted([first.status_code, second.status_code])
    assert statuses == [200, 409], (first.text, second.text)
    winner = first if first.status_code == 200 else second
    winner_body = winner.json()
    assert winner_body["status"] == "running"
    assert winner_body["confirm_token"] is None
    # 授权只累加一次：初始 1 次生图/1 次工具 + 额外 1 次
    assert winner_body["budget"]["user_approved_image_calls"] == 2
    assert winner_body["budget"]["user_approved_tool_calls"] == 2
    assert len(await _session_runs(sid)) == 1

    # 模拟网络超时后的重复提交：绝不能再次扣额度或重复派发工具
    replay = await signed_in.post(url, json=body)
    assert replay.status_code == 409
    messages = (await signed_in.get(f"/api/sessions/{sid}/messages")).json()
    latest = messages[-1]
    assert latest["budget"]["user_approved_image_calls"] == 2
    assert latest["budget"]["user_approved_tool_calls"] == 2
    assert len(await _session_runs(sid)) == 1


async def test_stale_confirm_cannot_cross_canvas_change_reconfirm(signed_in, monkeypatch):
    """首次确认前画布被修改：旧确认请求只能触发核对卡，不能自动批准新出现的二次确认。"""
    _fake_plan(monkeypatch)
    sid = (await open_session(signed_in, image=scene()))["id"]
    turn = await _send_goal(signed_in, sid)
    old_token = turn["confirm_token"]
    assert old_token
    url = f"/api/sessions/{sid}/messages/{turn['id']}/confirm"

    await apply(signed_in, sid, "crop_canvas", {"ratio": "4:5"})
    baseline_runs = len(await _session_runs(sid))

    # 原确认请求（携带旧标识）到达：只能进入 canvas_changed 核对卡，不派发任何工具
    paused = await signed_in.post(url, json={"confirm_token": old_token})
    assert paused.status_code == 200, paused.text
    paused_body = paused.json()
    assert paused_body["status"] == "queued"
    assert paused_body["goal_phase"] == "awaiting_reconfirm"
    assert paused_body["pending_reconfirm"]["kind"] == "canvas_changed"
    assert paused_body["confirm_token"] and paused_body["confirm_token"] != old_token
    assert paused_body["budget"]["user_approved_image_calls"] == 1
    assert len(await _session_runs(sid)) == baseline_runs

    # 重复发送原确认请求 / 空请求：均被过期标识拦截
    for stale in (
        {"confirm_token": old_token},
        {},
    ):
        rejected = await signed_in.post(url, json=stale)
        assert rejected.status_code == 409, (stale, rejected.text)

    latest = (await signed_in.get(f"/api/sessions/{sid}/messages")).json()[-1]
    assert latest["goal_phase"] == "awaiting_reconfirm"
    assert latest["pending_reconfirm"]["kind"] == "canvas_changed"
    assert all(step["run_id"] is None for step in latest["steps"])
    assert len(await _session_runs(sid)) == baseline_runs

    # 携带新核对卡标识并明确同意卡片额度后才真正执行
    pending = paused_body["pending_reconfirm"]
    confirmed = await signed_in.post(
        url,
        json={
            "confirm_token": paused_body["confirm_token"],
            "extra_tool_calls": pending["proposed_extra_tool_calls"],
            "extra_image_calls": pending["proposed_extra_image_calls"],
            "extra_revisions": pending["proposed_extra_revisions"],
        },
    )
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json()["status"] == "running"
    assert len(await _session_runs(sid)) == baseline_runs + 1


async def _seed_awaiting_reconfirm(signed_in) -> tuple[str, str, str, str]:
    session = await open_session(signed_in, image=scene())
    sid = session["id"]
    me = (await signed_in.get("/api/auth/me")).json()
    doc = LayerDocument.model_validate(session["document"])
    steps = [
        {
            "id": "s1",
            "tool": "replace_region",
            "params": {"prompt": "把价格改为 ¥149"},
            "depends_on": [],
            "run_id": None,
            "status": "pending",
            "observe_after": False,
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
            {"id": "c1", "description": "价格显示 ¥149", "required": True, "check_by": "ocr"}
        ],
        visual_observation="浅色背景商品图。",
        scope=ExecutionScopePreview(
            tool_call_count=1,
            estimated_image_calls=1,
            estimated_deliverable_count=1,
            mid_checkpoints=0,
            final_verification=True,
            max_auto_revisions=1,
        ),
        canvas_key=goal_agent._canvas_key(doc),
        canvas_revision=session["revision"],
        canvas_asset_id=session["current_asset_id"],
        planning_llm_calls=1,
        approved_extra_tool_calls=0,
        approved_revisions=0,
    )
    pending = PendingReconfirm(
        kind="budget_exceeded",
        reason="继续修复需要追加 1 次工具调用、1 次生图/编辑和 1 次修订额度。",
        reconfirm_mode="resume",
        proposed_extra_tool_calls=1,
        proposed_extra_image_calls=1,
        proposed_extra_revisions=1,
        created_at=utcnow_iso(),
    )
    state.phase = "awaiting_reconfirm"
    state.pending_reconfirm = pending
    turn = AgentRun(
        user_id=uuid.UUID(me["id"]),
        session_id=uuid.UUID(sid),
        revision=session["revision"],
        goal="把价签改为 ¥149",
        reply=pending.reason,
        plan=steps,
        goal_state=dump_goal_state(state, bump_version=False),
        status=RunStatus.QUEUED,
    )
    async with SessionFactory() as db:
        db.add(turn)
        await db.commit()
        await db.refresh(turn)
    assert pending.confirm_token
    return sid, str(turn.id), pending.confirm_token, session["revision"]


async def test_empty_or_partial_reconfirm_never_grants_image_budget(signed_in, monkeypatch):
    """追加预算确认：空请求 / 旧空请求 / 额度不全 / 错误标识均 409，且不得放大生图额度。"""
    _fake_plan(monkeypatch)
    sid, turn_id, token, _ = await _seed_awaiting_reconfirm(signed_in)
    url = f"/api/sessions/{sid}/messages/{turn_id}/confirm"
    proposed = {"extra_tool_calls": 1, "extra_image_calls": 1, "extra_revisions": 1}

    rejected_bodies = [
        {},  # 之前的空确认请求重放
        {"confirm_token": token},  # 未显式同意额度
        {
            "confirm_token": token,
            "extra_tool_calls": 1,
            "extra_image_calls": 0,
            "extra_revisions": 1,
        },
        {"confirm_token": "stale-token", **proposed},
    ]
    for body in rejected_bodies:
        resp = await signed_in.post(url, json=body)
        assert resp.status_code == 409, (body, resp.text)

    latest = (await signed_in.get(f"/api/sessions/{sid}/messages")).json()[-1]
    assert latest["status"] == "queued"
    assert latest["goal_phase"] == "awaiting_reconfirm"
    assert latest["confirm_token"] == token
    assert latest["budget"]["user_approved_image_calls"] == 1
    assert latest["budget"]["user_approved_tool_calls"] == 1
    assert latest["budget"]["user_approved_revisions"] == 0
    assert len(await _session_runs(sid)) == 0

    # 明确同意与卡片一致的额度后才生效，且同一份确认不能重复生效
    ok = await signed_in.post(url, json={"confirm_token": token, **proposed})
    assert ok.status_code == 200, ok.text
    ok_body = ok.json()
    assert ok_body["status"] == "running"
    assert ok_body["budget"]["user_approved_image_calls"] == 2
    assert ok_body["budget"]["user_approved_tool_calls"] == 2
    assert ok_body["budget"]["user_approved_revisions"] == 1
    assert len(await _session_runs(sid)) == 1

    replay = await signed_in.post(url, json={"confirm_token": token, **proposed})
    assert replay.status_code == 409
    latest = (await signed_in.get(f"/api/sessions/{sid}/messages")).json()[-1]
    assert latest["budget"]["user_approved_image_calls"] == 2
    assert len(await _session_runs(sid)) == 1
