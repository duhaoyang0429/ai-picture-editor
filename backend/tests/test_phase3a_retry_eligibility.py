"""Phase 3A P1-5：TurnOut.can_retry 与 HTTP /retry 后端资格判定一致。

真实 HTTP + PostgreSQL + Redis + MinIO 集成测试。
"""

from __future__ import annotations

import io
import uuid

from PIL import Image

from app.agent.goal_state import dump_goal_state, initial_goal_state
from app.agent.multimodal_planner import ExecutionScopePreview, MultimodalModelResponse
from app.agent.multimodal_planner import plan_multimodal as _real_plan
from app.db import SessionFactory
from app.layers import LayerDocument
from app.models import AgentRun, ToolRun
from app.models.tool_run import RunStatus
from app.providers import ProviderError, get_image_provider
from app.services import goal_agent, goal_verify
from tests import test_agent
from tests.canvas import scene, settle
from tests.test_agent import send, tool_call
from tests.test_sessions import open_session

signed_in = test_agent.signed_in
fake_planner = test_agent.fake_planner


def _crop_fake_plan(monkeypatch) -> None:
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

    monkeypatch.setattr(
        goal_agent, "plan_multimodal", lambda req, **kw: _real_plan(req, model_client=fake_plan)
    )


async def test_provider_network_error_is_retryable_until_result_is_persisted(
    signed_in, fake_planner, monkeypatch
):
    should_fail = True

    async def flaky_edit(request, on_progress=None):
        if should_fail:
            raise ProviderError("上游服务超时")
        return [await_original(request)]

    async def await_original(request):
        source = Image.open(io.BytesIO(request.image)).convert("RGBA")
        buf = io.BytesIO()
        source.save(buf, format="PNG")
        return buf.getvalue()

    monkeypatch.setattr(get_image_provider(), "edit", flaky_edit)
    fake_planner(tool_call("replace_region", {"layer_id": "base", "prompt": "改成黑色"}))
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "把底图改成黑色")
    failed = await settle(signed_in, sid)
    assert failed["status"] == "failed"
    assert failed["can_retry"] is True
    listed = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert listed["can_retry"] is True

    # 模拟“已有持久化结果”的执行异常：后端判定不可重试，前端也不能展示重试按钮
    async with SessionFactory() as db:
        run = await db.get(ToolRun, uuid.UUID(failed["steps"][0]["run_id"]))
        run.result = {"asset_ids": [str(uuid.uuid4())]}
        await db.commit()
    polluted = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert polluted["can_retry"] is False
    assert (await signed_in.post(f"{url}/messages/{turn['id']}/retry")).status_code == 409


async def test_retryable_infra_failure_can_retry_and_succeeds(signed_in, fake_planner, monkeypatch):
    should_fail = True

    async def flaky_edit(request, on_progress=None):
        nonlocal should_fail
        if should_fail:
            raise ProviderError("上游短暂超时")
        source = Image.open(io.BytesIO(request.image)).convert("RGBA")
        buf = io.BytesIO()
        source.save(buf, format="PNG")
        return [buf.getvalue()]

    monkeypatch.setattr(get_image_provider(), "edit", flaky_edit)
    fake_planner(tool_call("replace_region", {"layer_id": "base", "prompt": "改成黑色"}))
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "把底图改成黑色")
    failed = await settle(signed_in, sid)
    assert failed["status"] == "failed"
    assert failed["can_retry"] is True

    should_fail = False
    retried = await signed_in.post(f"{url}/messages/{turn['id']}/retry")
    assert retried.status_code == 200, retried.text
    assert retried.json()["can_retry"] is False
    assert (await settle(signed_in, sid))["status"] == "succeeded"


async def test_missing_target_layer_is_not_retryable(signed_in, fake_planner):
    fake_planner(tool_call("rotate_layer", {"layer_id": "ghost-layer", "angle": 10}))
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "旋转幽灵图层")
    failed = await settle(signed_in, sid)
    assert failed["status"] == "failed"
    assert failed["can_retry"] is False
    assert (await signed_in.post(f"{url}/messages/{turn['id']}/retry")).status_code == 409


async def test_budget_exhausted_goal_turn_is_not_retryable(signed_in, monkeypatch):
    _crop_fake_plan(monkeypatch)  # confirm 不改预算即可触发硬上限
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
            max_auto_revisions=0,
        ),
        canvas_key=goal_agent._canvas_key(doc),
        canvas_revision=session["revision"],
        canvas_asset_id=session["current_asset_id"],
        planning_llm_calls=1,
    )
    # 构造“工具硬额度已耗尽”的待确认轮次：确认后 advance 直接判定 hard_exceeded
    state.budget.spent_tool_calls = state.budget.system_hard_tool_calls
    turn = AgentRun(
        user_id=uuid.UUID(me["id"]),
        session_id=uuid.UUID(sid),
        revision=session["revision"],
        goal="把价签改为 ¥149",
        reply="确认后执行",
        plan=steps,
        goal_state=dump_goal_state(state, bump_version=False),
        status=RunStatus.QUEUED,
    )
    async with SessionFactory() as db:
        db.add(turn)
        await db.commit()
        await db.refresh(turn)
    token = (await signed_in.get(f"/api/sessions/{sid}/messages")).json()[-1]["confirm_token"]
    resp = await signed_in.post(
        f"/api/sessions/{sid}/messages/{turn.id}/confirm",
        json={"confirm_token": token},
    )
    assert resp.status_code == 200, resp.text
    failed = resp.json()
    assert failed["status"] == "failed"
    assert failed["goal_phase"] == "failed"
    assert failed["can_retry"] is False
    assert (
        await signed_in.post(f"/api/sessions/{sid}/messages/{turn.id}/retry")
    ).status_code == 409


async def test_verifier_model_failure_goes_to_human_review_without_retry(
    signed_in, monkeypatch
):
    _crop_fake_plan(monkeypatch)

    async def broken_verify(req, **kwargs):
        raise RuntimeError("验收模型服务暂不可用")

    monkeypatch.setattr(goal_verify, "verify_multimodal", broken_verify)
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = (
        await signed_in.post(
            f"{url}/messages", json={"text": "把画布裁成 4:5", "mode": "multimodal"}
        )
    ).json()
    finished = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    assert finished["status"] == "succeeded"
    assert finished["goal_phase"] == "needs_human_review"
    assert finished["goal_achieved"] is False
    assert finished["can_retry"] is False
    assert "验收模型调用失败" in finished["reply"]
    assert (await signed_in.post(f"{url}/messages/{turn['id']}/retry")).status_code == 409
    listed = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert listed["can_retry"] is False
