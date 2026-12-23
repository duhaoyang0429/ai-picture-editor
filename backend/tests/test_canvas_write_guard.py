"""异步编辑的整画布校验。真实会话、存储、Worker 入口，图像服务用事件控制。"""

import asyncio
import io
import uuid
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from app.db import SessionFactory
from app.models import ToolRun
from app.providers import get_image_provider
from app.services import goal_verify
from app.tasks.tools import run_tool
from tests import test_sessions
from tests.canvas import invoke, select
from tests.test_phase3a_confirm_safety import _fake_plan, _send_goal
from tests.test_phase22_fullstack import _png_bytes, _verify_all_pass
from tests.test_sessions import open_session, upload

signed_in = test_sessions.signed_in

BLUE = (32, 64, 192, 255)
GREEN = (32, 180, 64, 255)
RED = (180, 46, 42, 255)


def image(color):
    return _png_bytes((256, 256), color)


async def start(client, monkeypatch):
    _fake_plan(monkeypatch)
    monkeypatch.setattr(goal_verify, "verify_multimodal", _verify_all_pass)
    other = await upload(client, data=image(GREEN))
    s = await open_session(client, image=image(BLUE), asset_ids=[other])
    url = f"/api/sessions/{s['id']}"
    turn = await _send_goal(client, s["id"])
    message = f"{url}/messages/{turn['id']}"
    approved = await client.post(
        message + "/confirm", json={"confirm_token": turn["confirm_token"]}
    )
    assert approved.status_code == 200, approved.text
    run_id = uuid.UUID(approved.json()["steps"][0]["run_id"])
    return url, message, run_id, other


async def switch(client, url, other):
    resp = await client.patch(url, json={"current_asset_id": other})
    assert resp.status_code == 200
    assert resp.json()["current_asset_id"] == other
    return resp.json()


async def pending(client, url, when):
    turn = (await client.get(url + "/messages")).json()[-1]
    assert turn["goal_phase"] == "awaiting_reconfirm", turn.get("error")
    assert turn["pending_reconfirm"]["canvas_conflict"] == when
    assert turn["budget"]["spent_image_calls"] == int(when == "before_apply")
    return {"confirm_token": turn["confirm_token"]}


async def draw(client, session_id, rev):
    mask = await select(
        client, session_id, rev, strokes=[[{"x": 0.25, "y": 0.25}, {"x": 0.62, "y": 0.62}]]
    )
    return mask["mask"]["id"]


async def test_queue_switch_requires_fresh_consent_and_only_pays_once(signed_in, monkeypatch):
    edit = AsyncMock(return_value=[image(RED)])
    monkeypatch.setattr(get_image_provider(), "edit", edit)
    url, message, run_id, other = await start(signed_in, monkeypatch)
    await switch(signed_in, url, other)
    await run_tool({}, run_id)
    token = await pending(signed_in, url, "before_execution")
    await run_tool({}, run_id)
    assert await pending(signed_in, url, "before_execution") == token
    edit.assert_not_awaited()
    resumed = await signed_in.post(message + "/confirm", json=token)
    assert resumed.status_code == 200, resumed.text
    new_id = uuid.UUID(resumed.json()["steps"][0]["run_id"])
    assert new_id != run_id
    await run_tool({}, new_id)
    edit.assert_awaited_once()
    source = edit.await_args.args[0].image
    assert Image.open(io.BytesIO(source)).convert("RGBA").getpixel((40, 40)) == GREEN
    turn = (await signed_in.get(url + "/messages")).json()[-1]
    assert turn["goal_phase"] == "completed"
    assert turn["budget"]["spent_image_calls"] == 1


@pytest.mark.parametrize("action", ["accept", "keep", "new_selection"])
async def test_saved_result_does_not_replace_new_work(signed_in, monkeypatch, action):
    entered, release = asyncio.Event(), asyncio.Event()

    async def slow_edit(request, on_progress=None):
        entered.set()
        await asyncio.wait_for(release.wait(), 10)
        return [image(RED)]

    edit = AsyncMock(side_effect=slow_edit)
    monkeypatch.setattr(get_image_provider(), "edit", edit)
    url, message, run_id, other = await start(signed_in, monkeypatch)
    task = asyncio.create_task(run_tool({}, run_id))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        # 生成期间必须允许新请求完成，数据库锁不能跨模型调用。
        latest = await asyncio.wait_for(switch(signed_in, url, other), 5)
        mask = await draw(signed_in, latest["id"], latest["revision"])
    finally:
        release.set()
        await asyncio.wait_for(task, 10)

    token = await pending(signed_in, url, "before_apply")
    await run_tool({}, run_id)
    assert await pending(signed_in, url, "before_apply") == token
    async with SessionFactory() as db:
        run = await db.get(ToolRun, run_id)
        assert run.result["receipt"]["canvas_mutated"] is False
        assert "adopt_asset_id" not in run.result
        saved = run.result["asset_ids"][0]
    after = (await signed_in.get(url)).json()
    assert saved in {asset["id"] for asset in after["assets"]}
    assert after["current_asset_id"] == other
    assert after["document"] == latest["document"]
    assert after["history_seq"] == latest["history_seq"]
    assert (await signed_in.get(url + "/selection")).json()["mask"]["id"] == mask

    if action == "new_selection":
        await draw(signed_in, latest["id"], latest["revision"])
        changed = await signed_in.post(message + "/confirm", json=token)
        assert changed.status_code == 200
        replacement = await pending(signed_in, url, "before_apply")
        assert replacement != token
        assert (await signed_in.post(message + "/confirm", json=token)).status_code == 409
        assert (await signed_in.get(url)).json()["current_asset_id"] == other
    elif action == "keep":
        response = await signed_in.post(message + "/cancel")
        assert response.status_code == 200 and response.json()["status"] == "canceled"
        assert (await signed_in.post(message + "/confirm", json=token)).status_code == 409
        kept = (await signed_in.get(url)).json()
        assert kept["current_asset_id"] == other
        assert saved in {asset["id"] for asset in kept["assets"]}
        assert (await signed_in.get(url + "/selection")).json()["mask"]["id"] == mask
    else:
        both = await asyncio.gather(
            *[signed_in.post(message + "/confirm", json=token) for _ in range(2)]
        )
        assert sorted(r.status_code for r in both) == [200, 409]
        done = next(r.json() for r in both if r.status_code == 200)
        assert done["goal_phase"] == "completed"
        assert done["budget"]["spent_image_calls"] == 1
        await run_tool({}, run_id)
        accepted = (await signed_in.get(url)).json()
        assert accepted["current_asset_id"] == saved
        assert accepted["history_seq"] == latest["history_seq"] + 1
        restored = (await signed_in.post(url + "/undo")).json()
        assert restored["current_asset_id"] == other
    edit.assert_awaited_once()


async def test_reused_revision_does_not_authorize_another_document(signed_in, monkeypatch):
    edit = AsyncMock(return_value=[image(RED)])
    monkeypatch.setattr(get_image_provider(), "edit", edit)
    s = await open_session(signed_in, image=image(BLUE))
    sid = s["id"]
    url = f"/api/sessions/{sid}"
    before = (await invoke(signed_in, sid, "crop_canvas", {"ratio": "4:5"}))["session"]
    job = await invoke(signed_in, sid, "replace_region", {"prompt": "改红"})
    await signed_in.post(url + "/undo")
    live = (await invoke(signed_in, sid, "crop_canvas", {"ratio": "16:9"}))["session"]
    assert live["revision"] == before["revision"] and live["document"] != before["document"]
    await run_tool({}, uuid.UUID(job["run"]["id"]))
    edit.assert_not_awaited()
    assert (await signed_in.get(url)).json()["document"] == live["document"]


async def test_selection_between_confirmation_and_dispatch_requires_new_consent(
    signed_in, monkeypatch
):
    from app.services import goal_agent

    _fake_plan(monkeypatch)
    monkeypatch.setattr(goal_verify, "verify_multimodal", _verify_all_pass)
    edit = AsyncMock(return_value=[image(RED)])
    monkeypatch.setattr(get_image_provider(), "edit", edit)
    s = await open_session(signed_in, image=image(BLUE))
    sid, rev = s["id"], s["revision"]
    url = f"/api/sessions/{sid}"
    original_mask = await draw(signed_in, sid, rev)
    turn = await _send_goal(signed_in, sid)
    confirm = f"{url}/messages/{turn['id']}/confirm"
    real_advance = goal_agent.advance_goal_turn
    new_mask = None

    async def change_before_dispatch(*args, **kwargs):
        nonlocal new_mask
        if new_mask is None:
            new_mask = await draw(signed_in, sid, rev)
        return await real_advance(*args, **kwargs)

    monkeypatch.setattr(goal_agent, "advance_goal_turn", change_before_dispatch)
    first = await signed_in.post(confirm, json={"confirm_token": turn["confirm_token"]})
    assert first.status_code == 200
    assert new_mask and new_mask != original_mask
    assert not first.json()["steps"][0]["run_id"]
    token = await pending(signed_in, url, "before_execution")
    edit.assert_not_awaited()
    resumed = await signed_in.post(confirm, json=token)
    run_id = uuid.UUID(resumed.json()["steps"][0]["run_id"])
    async with SessionFactory() as db:
        job = await db.get(ToolRun, run_id)
        assert job.params["mask_asset_id"] == new_mask
        assert job.canvas_guard["mask_asset_id"] == new_mask
    await run_tool({}, run_id)
    edit.assert_awaited_once()
    assert (await signed_in.get(url + "/selection")).json() is None
