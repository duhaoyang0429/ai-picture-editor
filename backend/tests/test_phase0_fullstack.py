"""Phase 0 全栈集成回归测试：真实 HTTP + PostgreSQL + Redis + MinIO 链路验证。

覆盖：
1. artifact_ref 跨步骤连续引用（generate_marketing -> expand_canvas -> prepare_delivery_sizes）
   与非画布产物写回隔离（不覆盖原画布）。
2. ToolReceipt 在 ToolRun / EditHistory / 仅凭 EditHistory 崩溃恢复（recorded_at=None）
   三处完全一致，且后续 step:s1 引用能无缝消费崩溃恢复后的前序产物。
3. 失败 ToolRun 在 PostgreSQL 中保持 run.result == {}，确保 /retry 与重规划守卫零退化。
"""

from __future__ import annotations

import io
import uuid

from PIL import Image
from sqlalchemy import select

from app.db import SessionFactory
from app.models import EditHistory, ToolRun
from app.models.tool_run import RunStatus
from app.providers import get_image_provider
from app.services import tools as tool_service
from app.tasks.tools import run_tool
from app.tools.receipt import build_failure_receipt
from tests import test_agent
from tests.canvas import scene, settle
from tests.test_agent import send, tool_calls
from tests.test_sessions import open_session

signed_in = test_agent.signed_in
fake_planner = test_agent.fake_planner


class _SimulatedCrash(BaseException):
    pass


def _png_bytes(size: tuple[int, int], color: tuple[int, int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


async def test_artifact_ref_chain_and_receipt_fullstack(signed_in, fake_planner, monkeypatch):
    """真实 DB/MinIO 链路：s1 生营销图 -> s2 基于 step:s1 扩图 9:16 -> s3 基于 step:s2 出尺寸。"""
    # 模拟 GPT Image 返回 1024x1536（2:3），验证 expand_canvas 经 fit_cover 无变形适配为 9:16
    async def fake_edit(request, on_progress=None):
        if request.width and request.height and request.height > request.width:
            return [_png_bytes((1024, 1536), (220, 200, 180, 255))]
        return [_png_bytes((1080, 1080), (245, 245, 245, 255))]

    monkeypatch.setattr(get_image_provider(), "edit", fake_edit)
    fake_planner(
        tool_calls(
            ("generate_marketing", {"kind": "product", "count": 1, "ratio": "1:1"}),
            ("expand_canvas", {"ratio": "9:16", "prompt": "延展背景", "artifact_ref": "step:s1"}),
            ("prepare_delivery_sizes", {"ratios": ["1:1", "4:5"], "artifact_ref": "step:s2"}),
        )
    )

    session = await open_session(signed_in, image=scene())
    sid = session["id"]
    url = f"/api/sessions/{sid}"
    orig_asset_id = session["current_asset_id"]
    orig_revision = session["revision"]

    turn = await send(signed_in, sid, "先出主图，再延展 9:16，再适配 1:1 和 4:5")
    assert turn["status"] == "queued"
    assert (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).status_code == 200
    finished = await settle(signed_in, sid)
    assert finished["status"] == "succeeded"
    assert [step["status"] for step in finished["steps"]] == ["succeeded", "succeeded", "succeeded"]

    # 非画布产物链只入图片墙，不覆盖原画布、不递增画布 revision
    after = (await signed_in.get(url)).json()
    assert after["current_asset_id"] == orig_asset_id
    assert after["revision"] == orig_revision

    # 核查 PostgreSQL 中三步 ToolRun 与 EditHistory 的 ToolReceipt 完全一致
    async with SessionFactory() as db:
        runs = [await db.get(ToolRun, uuid.UUID(step["run_id"])) for step in finished["steps"]]
        assert all(run is not None and run.status is RunStatus.SUCCEEDED for run in runs)

        # s2 expand_canvas 经 fit_cover 精确输出 1080x1920（9:16），且 source_ref=step:s1
        s2_receipt = runs[1].result["receipt"]
        assert s2_receipt["source_ref"] == "step:s1"
        assert s2_receipt["canvas_mutated"] is False
        assert s2_receipt["artifacts"][0]["width"] == 1080
        assert s2_receipt["artifacts"][0]["height"] == 1920
        assert s2_receipt["artifacts"][0]["matched_ratio"] == "9:16"
        assert s2_receipt["artifacts"][0]["adopted"] is False

        # s3 prepare_delivery_sizes 基于 step:s2 输出两张规格图
        s3_receipt = runs[2].result["receipt"]
        assert s3_receipt["source_ref"] == "step:s2"
        assert [(a["width"], a["height"]) for a in s3_receipt["artifacts"]] == [
            (1080, 1080),
            (1080, 1350),
        ]

        # 校验 EditHistory 中的 receipt 与 ToolRun.result["receipt"] 逐字段一致
        histories = list(
            await db.scalars(
                select(EditHistory)
                .where(EditHistory.session_id == uuid.UUID(sid))
                .order_by(EditHistory.seq)
            )
        )
        by_run_id = {
            (h.params or {}).get("run_id"): h for h in histories if (h.params or {}).get("run_id")
        }
        for run in runs:
            assert by_run_id[str(run.id)].result["receipt"] == run.result["receipt"]


async def test_edit_history_crash_recovery_preserves_receipt_and_feeds_next_step(
    signed_in, fake_planner, monkeypatch
):
    """s1 崩溃并清空 recorded_at/result，经 EditHistory 恢复后 s2 引用 step:s1 成功。"""
    async def fake_edit(request, on_progress=None):
        return [_png_bytes((600, 600), (230, 225, 220, 255))]

    monkeypatch.setattr(get_image_provider(), "edit", fake_edit)
    fake_planner(
        tool_calls(
            ("generate_marketing", {"kind": "product", "count": 1, "ratio": "1:1"}),
            ("expand_canvas", {"ratio": "4:5", "prompt": "延展", "artifact_ref": "step:s1"}),
        )
    )

    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "先出主图再基于主图扩成 4:5")
    confirmed = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    s1_rid = uuid.UUID(confirmed["steps"][0]["run_id"])

    orig_record = tool_service._record

    async def crash_once_after_s1(db, run, result):
        await orig_record(db, run, result)
        if run.id == s1_rid:
            raise _SimulatedCrash

    monkeypatch.setattr(tool_service, "_record", crash_once_after_s1)
    try:
        await run_tool({}, s1_rid)
    except _SimulatedCrash:
        pass

    # 模拟仅保留 EditHistory（清空 recorded_at 与 run.result）
    async with SessionFactory() as db:
        stalled = await db.get(ToolRun, s1_rid)
        stalled.recorded_at = None
        stalled.result = {}
        await db.commit()

    monkeypatch.setattr(tool_service, "_record", orig_record)
    # 重投 s1：从 EditHistory 恢复 receipt 并自动派发/推进 s2
    await run_tool({}, s1_rid)
    finished = await settle(signed_in, sid)
    assert finished["status"] == "succeeded"
    assert [step["status"] for step in finished["steps"]] == ["succeeded", "succeeded"]

    async with SessionFactory() as db:
        s1 = await db.get(ToolRun, s1_rid)
        s2 = await db.get(ToolRun, uuid.UUID(finished["steps"][1]["run_id"]))
        assert s1.status is RunStatus.SUCCEEDED
        assert s1.recorded_at is None
        assert s1.result["receipt"]["status"] == "succeeded"
        assert s2.status is RunStatus.SUCCEEDED
        assert s2.result["receipt"]["source_ref"] == "step:s1"
        assert s2.result["receipt"]["artifacts"][0]["matched_ratio"] == "4:5"


async def test_failed_run_persists_empty_result_so_http_retry_works(
    signed_in, fake_planner, monkeypatch
):
    """失败 run 在真实数据库中保持 result={}，允许人工 /retry 恢复。"""
    from app.providers import ProviderError

    calls = 0

    async def flaky_edit(request, on_progress=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ProviderError("上游短暂超时")
        return [_png_bytes((600, 600), (240, 235, 230, 255))]

    monkeypatch.setattr(get_image_provider(), "edit", flaky_edit)
    fake_planner(tool_calls(("generate_marketing", {"kind": "product", "count": 1})))

    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "帮我出一张白底商品主图")
    failed = await settle(signed_in, sid)
    assert failed["status"] == "failed"

    failed_rid = uuid.UUID(failed["steps"][0]["run_id"])
    async with SessionFactory() as db:
        failed_run = await db.get(ToolRun, failed_rid)
        assert failed_run.status is RunStatus.FAILED
        assert failed_run.result == {}
        diag = build_failure_receipt(failed_run)
        assert diag["status"] == "failed"
        assert diag["failure_kind"] == "infra"

    # 因为 result={} 未被污染，HTTP /retry 可正常重试并成功
    retry_resp = await signed_in.post(f"{url}/messages/{turn['id']}/retry")
    assert retry_resp.status_code == 200
    succeeded = await settle(signed_in, sid)
    assert succeeded["status"] == "succeeded"
    assert calls == 2
