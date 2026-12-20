"""Phase 3A P1-6：多交付物固定字节导出、验收后继续编辑与部分缺失整包阻断。

真实 HTTP + PostgreSQL + MinIO 集成测试。
"""

from __future__ import annotations

import hashlib
import io
import json
import uuid
import zipfile

from sqlalchemy.orm.attributes import flag_modified

from app.agent.goal_state import load_goal_state
from app.agent.multimodal_planner import MultimodalModelResponse
from app.agent.multimodal_planner import plan_multimodal as _real_plan
from app.agent.multimodal_verifier import verify_multimodal as _real_verify
from app.db import SessionFactory
from app.models import AgentRun
from app.services import goal_agent, goal_verify
from app.tasks.tools import run_tool
from tests import test_agent
from tests.canvas import apply, scene
from tests.test_sessions import open_session

signed_in = test_agent.signed_in


async def _drive_steps(signed_in, sid: str) -> dict:
    for _ in range(10):
        turn = (await signed_in.get(f"/api/sessions/{sid}/messages")).json()[-1]
        if turn["status"] in {"succeeded", "failed", "canceled", "queued"}:
            return turn
        pending = next(
            (
                step
                for step in turn["steps"]
                if step["run_id"] and step["status"] in {"queued", "running"}
            ),
            None,
        )
        if pending is None:
            return turn
        await run_tool({}, uuid.UUID(pending["run_id"]))
    return (await signed_in.get(f"/api/sessions/{sid}/messages")).json()[-1]


async def test_multi_deliverable_fixed_bytes_after_reedit_and_missing_member_blocks_zip(
    signed_in, monkeypatch
):
    verified_hashes: dict[str, str] = {}

    async def fake_plan(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_gen",
                    "name": "submit_goal_plan",
                    "args": {
                        "action": "execute",
                        "visual_observation": "浅色背景素材图。",
                        "summary": "生成两张 1:1 商品主图。",
                        "steps": [
                            {
                                "tool": "generate_image",
                                "params": {"prompt": "两张 1:1 白底耳机主图", "count": 2},
                            }
                        ],
                        "deliverables": [
                            {
                                "deliverable_id": "d1",
                                "artifact_ref": "step:s1:0",
                                "description": "1:1 主图 A",
                                "ratio": "1:1",
                            },
                            {
                                "deliverable_id": "d2",
                                "artifact_ref": "step:s1:1",
                                "description": "1:1 主图 B",
                                "ratio": "1:1",
                            },
                        ],
                        "acceptance": [
                            {
                                "id": "c1",
                                "description": "d1 为 1:1 清晰主图",
                                "required": True,
                                "check_by": "metadata",
                                "deliverable_ids": ["d1"],
                            },
                            {
                                "id": "c2",
                                "description": "d2 为 1:1 清晰主图",
                                "required": True,
                                "check_by": "metadata",
                                "deliverable_ids": ["d2"],
                            },
                        ],
                    },
                }
            ]
        )

    async def spy_verify(req, **kw):
        assert [d.deliverable_id for d in req.deliverables] == ["d1", "d2"]
        for item in req.deliverables:
            assert item.image_bytes is not None
            verified_hashes[item.deliverable_id] = hashlib.sha256(item.image_bytes).hexdigest()

        async def pass_client(messages, tools, tool_choice):
            return MultimodalModelResponse(
                tool_calls=[
                    {
                        "id": "call_v_ok",
                        "name": "submit_verification_verdict",
                        "args": {
                            "verdict": "pass",
                            "summary": "两张 1:1 成品均通过验收。",
                            "goal_direct_assessment": "符合目标。",
                            "criteria_results": [
                                {
                                    "criterion_id": "c1",
                                    "status": "pass",
                                    "evidence": "d1 为 1:1",
                                    "deliverable_ids": ["d1"],
                                },
                                {
                                    "criterion_id": "c2",
                                    "status": "pass",
                                    "evidence": "d2 为 1:1",
                                    "deliverable_ids": ["d2"],
                                },
                            ],
                            "deliverable_assessments": [
                                {"deliverable_id": "d1", "status": "pass", "evidence": "正常"},
                                {"deliverable_id": "d2", "status": "pass", "evidence": "正常"},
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
    url = f"/api/sessions/{sid}"
    turn = (
        await signed_in.post(
            f"{url}/messages", json={"text": "生成两张 1:1 主图", "mode": "multimodal"}
        )
    ).json()
    await signed_in.post(f"{url}/messages/{turn['id']}/confirm")
    finished = await _drive_steps(signed_in, sid)
    assert finished["goal_phase"] == "completed", finished
    assert finished["goal_achieved"] is True
    assert set(verified_hashes) == {"d1", "d2"}
    assert verified_hashes["d1"] != verified_hashes["d2"]
    by_id = {d["deliverable_id"]: d for d in finished["deliverables"]}
    snap_a = by_id["d1"]["resolved_asset_id"]
    snap_b = by_id["d2"]["resolved_asset_id"]
    assert snap_a and snap_b and snap_a != snap_b

    # Phase 3B 前端契约：resolved_asset_id 必须能在会话资产墙中解析到可预览 URL
    detail = (await signed_in.get(url)).json()
    assets_by_id = {asset["id"]: asset for asset in detail["assets"]}
    assert snap_a in assets_by_id and snap_b in assets_by_id
    assert assets_by_id[snap_a]["url"] and assets_by_id[snap_b]["url"]

    # 将已验收成品 A 设为画布后继续旋转与裁剪（真实执行工具），历史交付物字节不得改变
    switched = (await signed_in.patch(url, json={"current_asset_id": snap_a})).json()
    assert switched["current_asset_id"] == snap_a
    await apply(signed_in, sid, "rotate_layer", {"layer_id": "base", "angle": 12})
    after_edit = await apply(signed_in, sid, "crop_canvas", {"ratio": "4:5"})
    base_layer = next(layer for layer in after_edit["document"]["layers"] if layer["id"] == "base")
    assert base_layer["transform"]["rotation"] == 12
    assert after_edit["document"]["width"] != after_edit["document"]["height"]

    canvas_zip = await signed_in.post(f"{url}/exports", json={})
    assert canvas_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(canvas_zip.content), "r") as zf:
        canvas_images = [n for n in zf.namelist() if n.startswith("images/")]
        assert len(canvas_images) == 1
        canvas_hash = hashlib.sha256(zf.read(canvas_images[0])).hexdigest()
        assert canvas_hash not in set(verified_hashes.values())

    # 单图下载与 ZIP 均仍为验收时固定字节
    for did in ("d1", "d2"):
        single = await signed_in.get(f"{url}/messages/{turn['id']}/deliverables/{did}")
        assert single.status_code == 200, single.text
        assert hashlib.sha256(single.content).hexdigest() == verified_hashes[did]

    deliverable_zip = await signed_in.get(f"{url}/messages/{turn['id']}/deliverables/export")
    assert deliverable_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(deliverable_zip.content), "r") as zf:
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["goal_achieved"] is True
        assert [item["deliverable_id"] for item in manifest["items"]] == ["d1", "d2"]
        assert all(item["verified"] is True for item in manifest["items"])
        assert len(manifest["items"]) == 2
        for item in manifest["items"]:
            assert hashlib.sha256(zf.read(item["file"])).hexdigest() == verified_hashes[
                item["deliverable_id"]
            ]
        assert len([n for n in zf.namelist() if n.startswith("deliverables/")]) == 2

    # 模拟其中一张交付物文件缺失：ZIP 必须整体 409，绝不静默打包剩余图片
    async with SessionFactory() as db:
        run = await db.get(AgentRun, uuid.UUID(turn["id"]))
        state = load_goal_state(run.goal_state)
        assert state is not None
        next(d for d in state.deliverables if d.deliverable_id == "d2").resolved_asset_id = str(
            uuid.uuid4()
        )
        run.goal_state = state.model_dump(mode="json")
        flag_modified(run, "goal_state")
        await db.commit()

    blocked = await signed_in.get(f"{url}/messages/{turn['id']}/deliverables/export")
    assert blocked.status_code == 409, blocked.text
    assert "d2" in blocked.json()["detail"]
    assert "缺失或不完整" in blocked.json()["detail"]
    missing_single = await signed_in.get(f"{url}/messages/{turn['id']}/deliverables/d2")
    assert missing_single.status_code == 409
    # 单张仍存在的 d1 可单独下载，但不会被误当成整包成功
    still_ok = await signed_in.get(f"{url}/messages/{turn['id']}/deliverables/d1")
    assert still_ok.status_code == 200
    assert hashlib.sha256(still_ok.content).hexdigest() == verified_hashes["d1"]
