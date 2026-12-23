"""Phase 2.3 全栈集成测试（真实 HTTP + PostgreSQL + Redis + MinIO）。

覆盖：
1. canvas 交付物使用与 /exports 一致的 flatten_session 实际导出渲染快照（含裁剪/文字层）；
2. 第 1 轮终验触发 repair -> 共享用户授权预算挂起二次确认 -> HTTP /confirm 执行修复 ->
   自动进入第 2 轮复验（同时传入初稿与修复版对照）-> pass 且保留完整双版本与两轮证据；
3. verifying 期间并发 HTTP /cancel 立即生效并丢弃迟到终验结果。
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import uuid
import zipfile

import pytest
from PIL import Image

from app import storage
from app.agent.goal_state import load_goal_state
from app.agent.multimodal_planner import MultimodalModelResponse
from app.agent.multimodal_planner import plan_multimodal as _real_plan
from app.agent.multimodal_verifier import verify_multimodal as _real_verify
from app.db import SessionFactory
from app.models import AgentRun, Asset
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
    """canvas 经 crop_canvas(4:5) 后，终验快照与下载、显式/默认 ZIP 导出哈希一致且归属会话。"""
    verified_dims: list[tuple[int, int]] = []
    verified_is_canvas_snap: list[bool] = []
    verified_hashes: list[str] = []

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
        verified_hashes.append(hashlib.sha256(item.image_bytes).hexdigest())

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
    snap_asset_id = finished["deliverables"][0]["resolved_asset_id"]
    assert snap_asset_id is not None and snap_asset_id != orig_asset_id
    expected_sha256 = verified_hashes[0]

    # 1) 单资产接口可访问，且 MinIO 原始对象哈希与终验快照字节完全一致
    asset_resp = await signed_in.get(f"/api/assets/{snap_asset_id}")
    assert asset_resp.status_code == 200
    assert asset_resp.json()["width"] == w and asset_resp.json()["height"] == h
    async with SessionFactory() as db:
        db_asset = await db.get(Asset, uuid.UUID(snap_asset_id))
        assert db_asset is not None
        stored_bytes = await storage.get(db_asset.storage_key)
    assert hashlib.sha256(stored_bytes).hexdigest() == expected_sha256

    # 2) 会话图片墙已关联快照，显式指定 asset_ids=[snap_asset_id] ZIP 导出成功且文件哈希一致
    detail = (await signed_in.get(url)).json()
    assert any(a["id"] == snap_asset_id for a in detail["assets"])
    zip_explicit = await signed_in.post(f"{url}/exports", json={"asset_ids": [snap_asset_id]})
    assert zip_explicit.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_explicit.content), "r") as zf:
        img_names = [n for n in zf.namelist() if n.startswith("images/")]
        assert len(img_names) == 1
        assert hashlib.sha256(zf.read(img_names[0])).hexdigest() == expected_sha256

    # 3) 默认 ZIP 导出（asset_ids=[]）渲染的 canvas PNG 与终验快照字节哈希完全一致
    zip_default = await signed_in.post(f"{url}/exports", json={"asset_ids": []})
    assert zip_default.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_default.content), "r") as zf:
        img_names = [n for n in zf.namelist() if n.startswith("images/")]
        assert len(img_names) == 1
        assert hashlib.sha256(zf.read(img_names[0])).hexdigest() == expected_sha256

    # 4) 素材库中不泄漏为“未归入会话”孤儿资产
    library = (await signed_in.get("/api/assets/library")).json()
    assert all(group["session_id"] is not None for group in library)


@pytest.mark.parametrize("preferred", ["repaired", "initial", "review"])
async def test_phase23_bounded_repair_reconfirm_and_round2_reverify_fullstack(
    signed_in, monkeypatch, preferred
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
    versions: dict[str, bytes] = {}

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
            assert req.draft_evidence is not None
            assert "preferred_version" in tools[0]["function"]["parameters"]["required"]
            versions["initial"] = req.initial_draft_images[0][1]
            versions["repaired"] = req.deliverables[0].image_bytes
            reason = {
                "initial": "初稿经对比可见暖阳，亮度足够，修复版高光过曝。",
                "repaired": "修复版亮度显著优于初稿，主体与氛围均达标。",
                "review": "修复版高光过曝，初稿较好但明暗仍待核实。",
            }[preferred]
            decision = "uncertain" if preferred == "review" else "pass"
            return MultimodalModelResponse(
                tool_calls=[
                    {
                        "id": "call_v2",
                        "name": "submit_verification_verdict",
                        "args": {
                            "preferred_version": "initial" if preferred == "review" else preferred,
                            "selection_reason": reason,
                            "verdict": decision,
                            "summary": reason,
                            "goal_direct_assessment": reason,
                            "criteria_results": [
                                {"criterion_id": "c1", "status": decision, "evidence": reason}
                            ],
                            "deliverable_assessments": [
                                {"deliverable_id": "d1", "status": decision, "evidence": reason}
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

    # 用户确认修复（带一次性标识并明确同意卡片额度）-> 执行 r2_1 -> 自动进入第 2 轮复验 -> pass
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
    finished = await _drive_until_pause_or_done(sid, signed_in)
    assert resumed["plan_version"] == 2
    assert finished["status"] == "succeeded"
    assert verify_rounds_seen == [(1, 0), (2, 1)]
    assert finished["verification"]["rounds_completed"] == 2
    assert len(finished["verification"]["initial_deliverables_snapshot"]) == 1
    assert len(finished["verification"]["repaired_deliverables_snapshot"]) == 1
    assert len(finished["verification"]["history"]) == 2
    verification = finished["verification"]
    initial = verification["initial_deliverables_snapshot"][0]
    repaired = verification["repaired_deliverables_snapshot"][0]
    assert initial["resolved_asset_id"] != repaired["resolved_asset_id"]
    assert versions["initial"] != versions["repaired"]
    assert edit_calls == 1
    assert finished["budget"]["used_revisions"] == 1
    delivery = finished["deliverables"][0]
    if preferred == "review":
        assert finished["goal_phase"] == "needs_human_review"
        assert finished["goal_achieved"] is False
        assert verification["selected_version"] is None
        assert verification["recommended_version"] == "initial"
        assert delivery["resolved_asset_id"] == repaired["resolved_asset_id"]
        return
    assert finished["goal_phase"] == "completed"
    assert finished["goal_achieved"] is True
    assert verification["selected_version"] == preferred
    chosen = initial if preferred == "initial" else repaired
    assert delivery["resolved_asset_id"] == chosen["resolved_asset_id"]
    assert delivery["artifact_ref"] == chosen["artifact_ref"]
    assert verification["deterministic_checks"][0]["asset_id"] == chosen["resolved_asset_id"]
    if preferred == "initial":
        assert delivery["history_refs"] == ["step:r2_1"]
        assert (
            verification["history"][1]["repaired_evidence"]["deterministic_checks"][0]["asset_id"]
            == repaired["resolved_asset_id"]
        )
        assert "初稿" in finished["reply"]
    endpoint = f"{url}/messages/{turn['id']}/deliverables"
    single = await signed_in.get(f"{endpoint}/d1")
    assert single.content == versions[preferred]
    archive = await signed_in.get(f"{endpoint}/export")
    with zipfile.ZipFile(io.BytesIO(archive.content)) as zf:
        (image_name,) = [n for n in zf.namelist() if n.endswith(".png")]
        assert zf.read(image_name) == versions[preferred]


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


async def test_phase23_accepted_deliverables_keep_fixed_bytes_after_reedit_fullstack(
    signed_in, monkeypatch
):
    """已验收资产设为画布后再次编辑：交付物下载/ZIP 仍为验收时固定字节，当前画布导出反映新编辑。"""
    verified_hashes: list[str] = []

    async def fake_plan(messages, tools, tool_choice):
        return MultimodalModelResponse(
            tool_calls=[
                {
                    "id": "call_cr",
                    "name": "submit_goal_plan",
                    "args": {
                        "action": "execute",
                        "visual_observation": "1:1 商品原图。",
                        "summary": "裁剪为 4:5 竖图。",
                        "steps": [{"tool": "crop_canvas", "params": {"ratio": "4:5"}}],
                        "deliverables": [
                            {
                                "deliverable_id": "d1",
                                "artifact_ref": "canvas",
                                "description": "4:5 裁剪成品",
                                "ratio": "4:5",
                            }
                        ],
                        "acceptance": [
                            {
                                "id": "c1",
                                "description": "画幅为 4:5",
                                "required": True,
                                "check_by": "metadata",
                                "deliverable_ids": ["d1"],
                            }
                        ],
                    },
                }
            ]
        )

    async def spy_verify(req, **kw):
        item = req.deliverables[0]
        assert item.image_bytes is not None
        verified_hashes.append(hashlib.sha256(item.image_bytes).hexdigest())

        async def pass_client(messages, tools, tool_choice):
            return MultimodalModelResponse(
                tool_calls=[
                    {
                        "id": "call_v_ok",
                        "name": "submit_verification_verdict",
                        "args": {
                            "verdict": "pass",
                            "summary": "4:5 成品通过验收。",
                            "goal_direct_assessment": "符合目标。",
                            "criteria_results": [
                                {
                                    "criterion_id": "c1",
                                    "status": "pass",
                                    "evidence": "4:5 精确匹配",
                                    "deliverable_ids": ["d1"],
                                }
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
    url = f"/api/sessions/{sid}"

    turn = (
        await signed_in.post(
            f"{url}/messages", json={"text": "把画布裁成 4:5", "mode": "multimodal"}
        )
    ).json()
    # 尚未完成验收时不能下载交付物
    not_ready = await signed_in.get(
        f"{url}/messages/{turn['id']}/deliverables/export"
    )
    assert not_ready.status_code == 409

    finished = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    assert finished["goal_phase"] == "completed"
    assert finished["goal_achieved"] is True
    snap_asset_id = finished["deliverables"][0]["resolved_asset_id"]
    assert snap_asset_id is not None
    expected_sha256 = verified_hashes[0]

    # 1) 将已验收资产设为当前画布，再继续手动编辑
    switched = (
        await signed_in.patch(url, json={"current_asset_id": snap_asset_id})
    ).json()
    assert switched["current_asset_id"] == snap_asset_id
    edited = await signed_in.post(
        f"{url}/tools", json={"tool": "flip_layer", "params": {"direction": "horizontal"}}
    )
    assert edited.status_code == 202

    # 2) 当前画布导出反映最新编辑（与验收快照字节不同）
    canvas_zip = await signed_in.post(f"{url}/exports", json={})
    assert canvas_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(canvas_zip.content), "r") as zf:
        canvas_images = [n for n in zf.namelist() if n.startswith("images/")]
        assert len(canvas_images) == 1
        assert hashlib.sha256(zf.read(canvas_images[0])).hexdigest() != expected_sha256

    # 3) 历史交付物 ZIP 仍导出验收时的固定字节
    deliverable_zip = await signed_in.get(f"{url}/messages/{turn['id']}/deliverables/export")
    assert deliverable_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(deliverable_zip.content), "r") as zf:
        deliverable_images = [n for n in zf.namelist() if n.startswith("deliverables/")]
        assert len(deliverable_images) == 1
        assert hashlib.sha256(zf.read(deliverable_images[0])).hexdigest() == expected_sha256
        manifest = __import__("json").loads(zf.read("manifest.json"))
        assert manifest["goal_achieved"] is True
        assert manifest["items"][0]["deliverable_id"] == "d1"
        assert manifest["items"][0]["asset_id"] == snap_asset_id

    # 4) 单张交付物下载同样是固定字节
    single = await signed_in.get(f"{url}/messages/{turn['id']}/deliverables/d1")
    assert single.status_code == 200
    assert single.headers["content-type"].startswith("image/png")
    assert hashlib.sha256(single.content).hexdigest() == expected_sha256

    # 5) 不存在的交付物返回 404
    missing = await signed_in.get(f"{url}/messages/{turn['id']}/deliverables/d9")
    assert missing.status_code == 404
