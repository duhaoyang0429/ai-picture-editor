"""Phase 0 离线回归测试：白底合成、无变形扩图、artifact_ref、统一回执与可靠性守卫。"""

from __future__ import annotations

import io
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app import storage
from app.agent import plan
from app.edits.pixels import fit_cover, letterbox, prepare_delivery_frame
from app.eval.goal_eval import runner as goal_runner
from app.eval.goal_eval.dataset import get_case
from app.eval.goal_eval.models import LLMCallRecord, ModelSpec
from app.eval.goal_eval.tools_sandbox import SandboxSession
from app.layers import BASE_LAYER_ID, Layer, LayerDocument, LayerKind
from app.models import Asset, EditHistory, ToolRun
from app.models.asset import AssetKind, AssetSource
from app.models.tool_run import RunStatus
from app.providers.base import EditRequest
from app.providers.openai_image import OpenAIImageProvider
from app.schemas.batch import BatchOpIn
from app.services import agent as agent_service
from app.services import assets as asset_service
from app.services import batch as batch_service
from app.services import images as image_service
from app.services import runs as runs_service
from app.services import sessions as session_service
from app.services import tools as tool_service
from app.tools import artifacts, enhance, marketing, region, retouch
from app.tools.context import FailureKind, ToolError, UserActionRequired
from app.tools.receipt import build_failure_receipt


def _make_png(
    size: tuple[int, int] = (200, 200),
    bg: tuple[int, int, int, int] = (255, 255, 255, 255),
    box: tuple[int, int, int, int] | None = None,
    box_color: tuple[int, int, int, int] = (210, 40, 40, 255),
) -> bytes:
    img = Image.new("RGBA", size, bg)
    if box is not None:
        ImageDraw.Draw(img).rectangle(box, fill=box_color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _base_doc(asset_id: uuid.UUID, w: int = 200, h: int = 200) -> dict:
    return LayerDocument(
        width=w,
        height=h,
        layers=[
            Layer(
                id=BASE_LAYER_ID,
                kind=LayerKind.IMAGE,
                name="底图",
                asset_id=asset_id,
                width=w,
                height=h,
            )
        ],
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# 1. 白底合成 4 场景 + 批处理路径 + 无变形 fit_cover
# ---------------------------------------------------------------------------


def test_letterbox_four_alpha_scenarios():
    # (1) 同尺寸透明抠图：preserve_alpha=False 必须合成纯白底
    cutout_sq = _make_png((1080, 1080), (0, 0, 0, 0), box=(340, 340, 740, 740))
    same_white = Image.open(io.BytesIO(letterbox(cutout_sq, 1080, 1080))).convert("RGBA")
    assert same_white.size == (1080, 1080)
    assert same_white.getchannel("A").getextrema() == (255, 255)
    assert same_white.getpixel((10, 10)) == (255, 255, 255, 255)
    assert same_white.getpixel((540, 540)) == (210, 40, 40, 255)

    # (2) 异尺寸透明抠图：4:5 同样必须合成纯白底
    diff_white = Image.open(io.BytesIO(letterbox(cutout_sq, 1080, 1350))).convert("RGBA")
    assert diff_white.size == (1080, 1350)
    assert diff_white.getchannel("A").getextrema() == (255, 255)
    assert diff_white.getpixel((10, 10)) == (255, 255, 255, 255)

    # (3) 近不透明边缘像素（alpha=246）：preserve_alpha=True 同/异尺寸均保留原字节
    img = Image.new("RGBA", (1080, 1080), (255, 255, 255, 255))
    img.putpixel((300, 400), (25, 40, 80, 246))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    near_opaque = buf.getvalue()

    same_keep = Image.open(
        io.BytesIO(letterbox(near_opaque, 1080, 1080, preserve_alpha=True))
    ).convert("RGBA")
    assert same_keep.getpixel((300, 400)) == (25, 40, 80, 246)
    diff_keep = Image.open(
        io.BytesIO(letterbox(near_opaque, 1080, 1350, preserve_alpha=True))
    ).convert("RGBA")
    top = (1350 - 1080) // 2
    assert diff_keep.getpixel((300, top + 400)) == (25, 40, 80, 246)

    # (4) 显式保留原始透明度（含透明边框）
    keep_alpha = Image.open(
        io.BytesIO(letterbox(cutout_sq, 1080, 1350, fill=(0, 0, 0, 0), preserve_alpha=True))
    ).convert("RGBA")
    assert keep_alpha.getpixel((10, 10))[3] == 0
    assert keep_alpha.getpixel((540, 675))[3] == 255

    # (5) 半透明抗锯齿边缘（alpha=128/180）：白底合成必须经 alpha_composite 得到严格 alpha=255
    semi = Image.new("RGBA", (1080, 1080), (255, 255, 255, 255))
    semi.putpixel((200, 200), (25, 40, 80, 128))
    semi.putpixel((201, 200), (25, 40, 80, 180))
    buf_semi = io.BytesIO()
    semi.save(buf_semi, format="PNG")
    semi_bytes = buf_semi.getvalue()

    for tw, th in ((1080, 1080), (1080, 1350)):
        flat = Image.open(
            io.BytesIO(prepare_delivery_frame(semi_bytes, tw, th, preserve_near_opaque=True))
        ).convert("RGBA")
        assert flat.getchannel("A").getextrema() == (255, 255)

    # prepare_delivery_frame：透明抠图即使 preserve_near_opaque=True 也强制铺白底
    cutout_deliv = Image.open(
        io.BytesIO(prepare_delivery_frame(cutout_sq, 1080, 1080, preserve_near_opaque=True))
    ).convert("RGBA")
    assert cutout_deliv.getchannel("A").getextrema() == (255, 255)


def test_fit_cover_preserves_aspect_without_stretching():
    # 在 1024x1536 画幅正中画一个 200x200 正方形标记，适配 4:5 与 9:16 后仍应保持 1:1 比例
    src = _make_png((1024, 1536), (240, 235, 225, 255), box=(412, 668, 612, 868))

    for tw, th in ((1080, 1350), (1080, 1920)):
        out = Image.open(io.BytesIO(fit_cover(src, tw, th))).convert("RGBA")
        assert out.size == (tw, th)
        # 统计红色标记外接框，验证宽高比约为 1.0（未发生非等比拉伸）
        xs, ys = [], []
        pix = out.load()
        for y in range(0, th, 2):
            for x in range(0, tw, 2):
                r, g, b, _ = pix[x, y]
                if r > 180 and g < 80 and b < 80:
                    xs.append(x)
                    ys.append(y)
        box_w = max(xs) - min(xs)
        box_h = max(ys) - min(ys)
        assert abs(box_w / box_h - 1.0) < 0.04


async def test_batch_path_cutout_delivery_adjust_and_expand(monkeypatch):
    # 批处理：去背景 -> 1:1 投放尺寸，产出必须不透明纯白底
    sq = _make_png((1080, 1080), (255, 255, 255, 255), box=(300, 300, 780, 780))
    cut = (await batch_service.apply_op(sq, BatchOpIn(tool="remove_background")))[0]
    assert Image.open(io.BytesIO(cut)).convert("RGBA").getpixel((5, 5))[3] == 0

    delivered = await batch_service.apply_op(
        cut, BatchOpIn(tool="prepare_delivery_sizes", params={"ratios": ["1:1", "4:5"]})
    )
    assert len(delivered) == 2
    for frame, expected_size in zip(delivered, ((1080, 1080), (1080, 1350)), strict=True):
        im = Image.open(io.BytesIO(frame)).convert("RGBA")
        assert im.size == expected_size
        assert im.getchannel("A").getextrema() == (255, 255)

    # 批处理 adjust_image：新增 artifact_ref 字段不会导致 adjust() 参数报错
    adjusted = await batch_service.apply_op(
        sq, BatchOpIn(tool="adjust_image", params={"brightness": 0.2})
    )
    assert len(adjusted) == 1

    # 批处理 expand_canvas：返回 2:3 图像时通过 fit_cover 无变形适配为 9:16
    raw_2_3 = _make_png((1024, 1536), (230, 220, 210, 255), box=(412, 668, 612, 868))
    provider = SimpleNamespace(edit=AsyncMock(return_value=[raw_2_3]))
    monkeypatch.setattr(batch_service, "get_image_provider", lambda: provider)
    expanded = (
        await batch_service.apply_op(
            sq, BatchOpIn(tool="expand_canvas", params={"ratio": "9:16", "prompt": "延展"})
        )
    )[0]
    assert Image.open(io.BytesIO(expanded)).size == (1080, 1920)


async def test_sandbox_and_production_expand_canvas_share_fit_cover(monkeypatch):
    raw_2_3 = _make_png((1024, 1536), (220, 210, 200, 255), box=(412, 668, 612, 868))
    provider = SimpleNamespace(edit=AsyncMock(return_value=[raw_2_3]))
    src = _make_png((1080, 1080), (200, 200, 200, 255))

    sandbox = SandboxSession(src, provider=provider)
    exec_rec = await sandbox.execute(
        "expand_canvas", {"ratio": "4:5", "prompt": "自然延展"}, step_index=1
    )
    assert exec_rec.status == "succeeded"
    art = sandbox.artifacts[exec_rec.produced_refs[0]]
    assert (art.meta["width"], art.meta["height"]) == (1080, 1350)
    assert art.data == fit_cover(raw_2_3, 1080, 1350)


# ---------------------------------------------------------------------------
# 2. 正式 artifact_ref（v1 仅支持 canvas / original / step:<id>[:idx]）
# ---------------------------------------------------------------------------


def test_prepare_delivery_sizes_schema_honest_and_conflict_safe():
    # 不再暴露虚假 prompt 字段
    assert "prompt" not in marketing.PrepareDeliverySizesIn.model_fields

    # 合法组合及二次校验幂等性
    for payload in (
        {},
        {"source": "canvas"},
        {"artifact_ref": "step:s1"},
        {"artifact_ref": "original"},
        {"source": "previous_marketing", "artifact_ref": "step:s1"},
    ):
        parsed = marketing.PrepareDeliverySizesIn.model_validate(payload)
        dumped = parsed.model_dump(mode="json")
        reparsed = marketing.PrepareDeliverySizesIn.model_validate(dumped)
        assert reparsed.model_dump(mode="json") == dumped

    # 新旧来源冲突必须报错
    with pytest.raises(ValidationError):
        marketing.PrepareDeliverySizesIn.model_validate(
            {"source": "canvas", "artifact_ref": "step:s1"}
        )
    with pytest.raises(ValidationError):
        marketing.PrepareDeliverySizesIn.model_validate(
            {"source": "previous_marketing", "artifact_ref": "original"}
        )

    # 第一版显式拒绝跨轮 run:* 与裸 UUID
    with pytest.raises(ValidationError):
        enhance.ExpandCanvasIn.model_validate(
            {"ratio": "4:5", "artifact_ref": f"run:{uuid.uuid4()}"}
        )
    with pytest.raises(ValidationError):
        enhance.ExpandCanvasIn.model_validate({"ratio": "4:5", "artifact_ref": str(uuid.uuid4())})

    # layer_id 与非画布 artifact_ref 冲突必须报错
    with pytest.raises(ValidationError):
        retouch.AdjustIn.model_validate(
            {"layer_id": "subject", "artifact_ref": "step:s1", "brightness": 0.2}
        )


def test_plan_validation_artifact_ref_rules():
    # 支持数字简写规范化、索引引用与传递依赖
    steps = plan.validate(
        [
            {"tool": "replace_background", "params": {"prompt": "窗边阳光", "count": 2}},
            {"tool": "adjust_image", "params": {"artifact_ref": "step:1:1", "brightness": 0.1}},
            {"tool": "expand_canvas", "params": {"ratio": "9:16", "artifact_ref": "step:s1:0"}},
        ]
    )
    assert steps[1]["params"]["artifact_ref"] == "step:s1:1"
    assert steps[2]["params"]["artifact_ref"] == "step:s1:0"

    # 多候选未指定索引 -> AMBIGUOUS_SOURCE
    with pytest.raises(plan.PlanValidationError) as exc_info:
        plan.validate(
            [
                {"tool": "replace_background", "params": {"prompt": "窗边", "count": 2}},
                {"tool": "expand_canvas", "params": {"ratio": "4:5", "artifact_ref": "step:s1"}},
            ]
        )
    assert exc_info.value.issue.kind is plan.IssueKind.AMBIGUOUS_SOURCE

    # 索引越界 -> INVALID_PARAMS
    with pytest.raises(plan.PlanValidationError) as exc_info:
        plan.validate(
            [
                {"tool": "replace_background", "params": {"prompt": "窗边", "count": 2}},
                {"tool": "expand_canvas", "params": {"ratio": "4:5", "artifact_ref": "step:s1:2"}},
            ]
        )
    assert exc_info.value.issue.kind is plan.IssueKind.INVALID_PARAMS

    # 无依赖关系 -> STRUCTURE
    with pytest.raises(plan.PlanValidationError) as exc_info:
        plan.validate(
            [
                {"tool": "replace_background", "params": {"prompt": "窗边"}},
                {
                    "tool": "expand_canvas",
                    "params": {"ratio": "4:5", "artifact_ref": "step:s1"},
                    "depends_on": [],
                },
            ]
        )
    assert exc_info.value.issue.kind is plan.IssueKind.STRUCTURE

    # 非图片产出工具不能被引用 -> STRUCTURE
    with pytest.raises(plan.PlanValidationError):
        plan.validate(
            [
                {"tool": "set_layer_visible", "params": {"visible": False}},
                {"tool": "expand_canvas", "params": {"ratio": "4:5", "artifact_ref": "step:s1"}},
            ]
        )


async def test_runtime_artifact_ref_edit_history_recovery_and_replan_deps(monkeypatch):
    user_id, session_id = uuid.uuid4(), uuid.uuid4()
    asset_id = uuid.uuid4()
    png = _make_png((200, 200), (10, 120, 200, 255))
    asset = Asset(
        id=asset_id,
        user_id=user_id,
        kind=AssetKind.GENERATED,
        source=AssetSource.TOOL,
        storage_key=f"users/{user_id}/{asset_id}.png",
        image_format="PNG",
        width=200,
        height=200,
        size_bytes=len(png),
        has_alpha=True,
    )

    # 场景 A：s1 经 EditHistory 恢复成功（recorded_at=None），r1 为重规划后步骤（depends_on=[]）
    s1_run = ToolRun(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_id,
        tool="replace_background",
        params={"prompt": "木桌"},
        status=RunStatus.SUCCEEDED,
        result={},
        recorded_at=None,
    )
    r1_run = ToolRun(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_id,
        tool="expand_canvas",
        params={"ratio": "4:5", "artifact_ref": "step:s1"},
        status=RunStatus.RUNNING,
    )
    plan_steps = [
        {
            "id": "s1",
            "tool": "replace_background",
            "depends_on": [],
            "run_id": str(s1_run.id),
            "status": "succeeded",
        },
        {
            "id": "s2",
            "tool": "expand_canvas",
            "depends_on": ["s1"],
            "run_id": str(uuid.uuid4()),
            "status": "failed",
            "superseded": True,
        },
        {
            "id": "r1",
            "tool": "expand_canvas",
            "depends_on": [],
            "run_id": str(r1_run.id),
            "status": "running",
        },
    ]

    db = MagicMock(spec=AsyncSession)
    db.scalar = AsyncMock(return_value=plan_steps)
    db.get = AsyncMock(return_value=s1_run)

    history_entry = EditHistory(
        user_id=user_id,
        session_id=session_id,
        seq=2,
        action="replace_background",
        params={"run_id": str(s1_run.id)},
        result={"asset_ids": [str(asset_id)], "current_asset_id": str(asset_id), "revision": 2},
    )
    monkeypatch.setattr(
        session_service, "find_history_for_run", AsyncMock(return_value=history_entry)
    )
    monkeypatch.setattr(asset_service, "get_for_user", AsyncMock(return_value=asset))
    monkeypatch.setattr(storage, "get", AsyncMock(return_value=png))

    resolved = await artifacts.resolve_source(db, r1_run, None, artifact_ref="step:s1")
    assert resolved.ref == "step:s1"
    assert resolved.is_canvas is False
    assert resolved.asset_id == asset_id
    assert resolved.data == png

    # 场景 B：recorded_at=None 且无 EditHistory 时必须拒绝（绝不回退画布）
    monkeypatch.setattr(session_service, "find_history_for_run", AsyncMock(return_value=None))
    with pytest.raises(UserActionRequired):
        await artifacts.resolve_source(db, r1_run, None, artifact_ref="step:s1")

    # 场景 C：引用已被 superseded 的失败步骤 s2 必须拒绝
    with pytest.raises(UserActionRequired):
        await artifacts.resolve_source(db, r1_run, None, artifact_ref="step:s2")


async def test_off_canvas_artifact_ref_never_mutates_canvas(monkeypatch):
    user_id, session_id = uuid.uuid4(), uuid.uuid4()
    orig_id = uuid.uuid4()
    orig_png = _make_png((200, 200), (180, 120, 80, 255))
    orig_asset = Asset(
        id=orig_id,
        user_id=user_id,
        kind=AssetKind.ORIGINAL,
        source=AssetSource.UPLOAD,
        storage_key=f"users/{user_id}/{orig_id}.png",
        image_format="PNG",
        width=200,
        height=200,
        size_bytes=len(orig_png),
        has_alpha=True,
    )
    record = SimpleNamespace(
        id=session_id,
        user_id=user_id,
        original_asset_id=orig_id,
        current_asset_id=uuid.uuid4(),
        document=_base_doc(orig_id, 200, 200),
    )

    created_assets: list[Asset] = []

    async def fake_create(session, uid, data, kind, source, meta=None):
        a = Asset(
            id=uuid.uuid4(),
            user_id=uid,
            kind=kind,
            source=source,
            storage_key="k",
            image_format="PNG",
            width=200,
            height=250,
            size_bytes=len(data),
            has_alpha=True,
        )
        created_assets.append(a)
        return a

    db = MagicMock(spec=AsyncSession)
    monkeypatch.setattr(enhance, "require_session", AsyncMock(return_value=record))
    monkeypatch.setattr(enhance.runs, "report", AsyncMock())
    monkeypatch.setattr(enhance.assets, "create_from_bytes", fake_create)
    monkeypatch.setattr(retouch, "require_session", AsyncMock(return_value=record))
    monkeypatch.setattr(retouch.runs, "report", AsyncMock())
    monkeypatch.setattr(retouch.assets, "create_from_bytes", fake_create)
    monkeypatch.setattr(asset_service, "get_for_user", AsyncMock(return_value=orig_asset))
    monkeypatch.setattr(storage, "get", AsyncMock(return_value=orig_png))
    monkeypatch.setattr(
        enhance,
        "get_image_provider",
        lambda: SimpleNamespace(edit=AsyncMock(return_value=[_make_png((200, 250))])),
    )

    exp_run = ToolRun(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_id,
        tool="expand_canvas",
        params={"ratio": "4:5", "prompt": "延展", "artifact_ref": "original"},
    )
    exp_res = await enhance.expand_canvas_exec(db, exp_run)
    assert "adopt_asset_id" not in exp_res and "document" not in exp_res
    assert len(exp_res["asset_ids"]) == 1

    adj_run = ToolRun(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_id,
        tool="adjust_image",
        params={"brightness": 0.2, "artifact_ref": "original"},
    )
    adj_res = await retouch.adjust_image_exec(db, adj_run)
    assert "adopt_asset_id" not in adj_res and "document" not in adj_res
    assert len(adj_res["asset_ids"]) == 1


# ---------------------------------------------------------------------------
# 3. ToolReceipt 持久化一致性 + 失败 run.result 为空守卫（重试/重规划/恢复不退化）
# ---------------------------------------------------------------------------


async def test_receipt_persists_consistently_and_survives_recovery(monkeypatch):
    user_id, session_id = uuid.uuid4(), uuid.uuid4()
    png = _make_png((1080, 1080), (0, 0, 0, 0), box=(440, 440, 640, 640))
    meta = image_service.probe(png)
    assert meta.metrics is not None
    assert meta.metrics.matched_ratio == "1:1"
    assert meta.metrics.transparent_ratio > 0.9

    asset_id = uuid.uuid4()
    asset = Asset(
        id=asset_id,
        user_id=user_id,
        kind=AssetKind.GENERATED,
        source=AssetSource.TOOL,
        storage_key=f"users/{user_id}/{asset_id}.png",
        image_format="PNG",
        width=1080,
        height=1080,
        size_bytes=len(png),
        has_alpha=True,
    )
    asset_service.cache_metrics(asset_id, meta.metrics)
    # 命中缓存时不应额外读取对象存储
    storage_get = AsyncMock(side_effect=AssertionError("should not fetch storage on cache hit"))
    monkeypatch.setattr(storage, "get", storage_get)

    record = SimpleNamespace(
        id=session_id,
        user_id=user_id,
        current_asset_id=asset_id,
        document=_base_doc(asset_id, 1080, 1080),
    )
    run = ToolRun(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_id,
        tool="replace_region",
        params={"prompt": "改价格"},
        status=RunStatus.RUNNING,
    )
    recorded_history_result: dict = {}

    async def fake_apply_edit(session, rec, action, **kwargs):
        recorded_history_result.update(
            {**(kwargs.get("result") or {}), "current_asset_id": str(asset_id), "revision": 2}
        )
        return rec

    db = MagicMock(spec=AsyncSession)
    db.commit = AsyncMock()
    monkeypatch.setattr(session_service, "load_fresh", AsyncMock(return_value=record))
    monkeypatch.setattr(session_service, "apply_edit", fake_apply_edit)
    monkeypatch.setattr(asset_service, "get_for_user", AsyncMock(return_value=asset))

    result = {"asset_ids": [str(asset_id)], "adopt_asset_id": str(asset_id)}
    await tool_service._record(db, run, result)

    # ToolRun 与 EditHistory 拿到完全一致的 receipt，且触发异常高透明告警
    assert run.result["receipt"] == recorded_history_result["receipt"]
    receipt = run.result["receipt"]
    assert receipt["status"] == "succeeded"
    assert receipt["canvas_mutated"] is True
    assert "unexpected_high_transparency" in receipt["warnings"]
    assert receipt["artifacts"][0]["transparent_ratio"] == meta.metrics.transparent_ratio
    storage_get.assert_not_awaited()

    # 模拟崩溃恢复（仅保留 EditHistory，清空 recorded_at 与 run.result）
    run.recorded_at = None
    run.result = {}
    entry = EditHistory(
        user_id=user_id,
        session_id=session_id,
        seq=2,
        action="replace_region",
        params={"run_id": str(run.id)},
        result=recorded_history_result,
    )
    monkeypatch.setattr(session_service, "find_history_for_run", AsyncMock(return_value=entry))
    verified, recovered = await tool_service.verified_result(db, run)
    assert verified is True
    assert recovered["receipt"] == receipt


async def test_receipt_canvas_reflects_newly_adopted_asset_dimensions(monkeypatch):
    """expand_canvas/upscale 返回 adopt_asset_id 且 document=None 时，receipt.canvas 反映新画幅。"""
    user_id, session_id = uuid.uuid4(), uuid.uuid4()
    old_id, new_id = uuid.uuid4(), uuid.uuid4()
    new_png = _make_png((1080, 1920), (235, 230, 225, 255))
    new_meta = image_service.probe(new_png)
    new_asset = Asset(
        id=new_id,
        user_id=user_id,
        kind=AssetKind.GENERATED,
        source=AssetSource.TOOL,
        storage_key=f"users/{user_id}/{new_id}.png",
        image_format="PNG",
        width=1080,
        height=1920,
        size_bytes=len(new_png),
        has_alpha=True,
    )
    asset_service.cache_metrics(new_id, new_meta.metrics)

    # record.document 此时仍是 apply_edit 之前的旧 1080x1080 画布
    record = SimpleNamespace(
        id=session_id,
        user_id=user_id,
        current_asset_id=old_id,
        document=_base_doc(old_id, 1080, 1080),
    )
    run = ToolRun(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_id,
        tool="expand_canvas",
        params={"ratio": "9:16", "prompt": "延展"},
        status=RunStatus.RUNNING,
    )

    db = MagicMock(spec=AsyncSession)
    db.commit = AsyncMock()
    monkeypatch.setattr(session_service, "load_fresh", AsyncMock(return_value=record))
    monkeypatch.setattr(session_service, "apply_edit", AsyncMock(return_value=record))
    monkeypatch.setattr(asset_service, "get_for_user", AsyncMock(return_value=new_asset))

    result = {"asset_ids": [str(new_id)], "adopt_asset_id": str(new_id)}
    await tool_service._record(db, run, result)

    canvas_info = run.result["receipt"]["canvas"]
    assert canvas_info == {"width": 1080, "height": 1920, "layer_count": 1}
    assert run.result["receipt"]["canvas_mutated"] is True


async def test_failed_tool_run_keeps_empty_result_for_retry_and_replan(monkeypatch):
    """失败回执严禁写入 ToolRun.result，否则会破坏 services/agent.py L271/L431 的守卫。"""
    run = ToolRun(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        tool="replace_region",
        params={"layer_id": "subject", "prompt": "改成黑色"},
        status=RunStatus.QUEUED,
        result={},
    )

    @asynccontextmanager
    async def fake_lease(_run_id):
        yield True

    fake_spec = SimpleNamespace(
        handler=AsyncMock(side_effect=ToolError("图层不存在", kind=FailureKind.TARGET_MISSING))
    )
    finished_payload: dict = {}

    async def fake_finish(session, target, **kwargs):
        target.status = kwargs["status"]
        target.result = kwargs.get("result") or {}
        target.error = kwargs.get("error")
        target.failure_kind = (
            str(kwargs["failure_kind"]) if kwargs.get("failure_kind") is not None else None
        )
        finished_payload.update(kwargs)

    db = MagicMock(spec=AsyncSession)
    monkeypatch.setattr(runs_service, "lease", fake_lease)
    monkeypatch.setattr(runs_service, "lock", AsyncMock(return_value=run))
    monkeypatch.setattr(runs_service, "start", AsyncMock())
    monkeypatch.setattr(runs_service, "finish", fake_finish)
    monkeypatch.setattr(tool_service, "spec_of", lambda _name: fake_spec)

    kind = await tool_service.execute(db, run, notify_plan=False)
    assert kind is FailureKind.TARGET_MISSING
    # 核心不变量：失败 run.result 保持为空 dict
    assert run.result == {}
    assert not run.result

    # 失败诊断只能动态构建，且不修改 run.result
    diag = build_failure_receipt(run, failure_kind=kind)
    assert diag["status"] == "failed"
    assert diag["failure_kind"] == "target_missing"
    assert diag["error"] == "图层不存在"
    assert run.result == {}

    # 确认 services/agent.py 并发取消守卫在 cancel_requested 时阻断重规划
    turn = SimpleNamespace(
        id=uuid.uuid4(),
        user_id=run.user_id,
        session_id=run.session_id,
        goal="把主体改黑",
        status=RunStatus.RUNNING,
        plan=[
            {
                "id": "s1",
                "tool": "replace_region",
                "params": run.params,
                "depends_on": [],
                "run_id": str(run.id),
                "status": "running",
                "cancel_requested": True,
            }
        ],
    )
    db.commit = AsyncMock()
    monkeypatch.setattr(agent_service, "_touch", lambda _t: None)
    handled = await agent_service._reflect(db, turn, run, FailureKind.TARGET_MISSING)
    assert handled is True
    assert turn.status is RunStatus.CANCELED
    assert turn.plan[0]["status"] == "canceled"


# ---------------------------------------------------------------------------
# 4. Provider background 扩展 + 公平结构化一次性规划基线
# ---------------------------------------------------------------------------


async def test_openai_image_provider_forwards_explicit_background(monkeypatch):
    import base64

    captured: dict = {}
    sample_png = _make_png((64, 64))

    class FakeImages:
        async def edit(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                data=[SimpleNamespace(b64_json=base64.b64encode(sample_png).decode())]
            )

    fake_client = SimpleNamespace(images=FakeImages(), close=AsyncMock())
    provider = object.__new__(OpenAIImageProvider)
    provider._api_key = "test"
    provider._base_url = "https://example.com/v1"
    provider._gen_model = "gpt-image-1.5"
    provider._edit_model = "gpt-image-1.5"
    provider._quality = "medium"
    provider._fidelity = "high"
    monkeypatch.setattr(provider, "_client", lambda: fake_client)

    await provider.edit(EditRequest(prompt="test", image=sample_png, background="opaque"))
    assert captured["background"] == "opaque"

    captured.clear()
    await provider.edit(EditRequest(prompt="test", image=sample_png))
    assert "background" not in captured


def test_region_edit_request_adapts_to_input_transparency():
    opaque_img = _make_png((200, 200), (255, 255, 255, 255), box=(60, 60, 140, 140))
    req_opaque = region.build_region_edit_request(
        opaque_img, is_replace=True, prompt="改价格为¥149", has_selection_mask=False
    )
    assert req_opaque.background == "opaque"
    assert "透明区域仍然透明" not in req_opaque.prompt
    assert "原有不透明背景" in req_opaque.prompt

    cutout_img = _make_png((200, 200), (0, 0, 0, 0), box=(60, 60, 140, 140))
    req_cutout = region.build_region_edit_request(
        cutout_img, is_replace=True, prompt="换成金色材质", has_selection_mask=False
    )
    assert req_cutout.background == "auto"
    assert "透明区域仍然透明" in req_cutout.prompt


async def test_oneshot_structured_arm_executes_multi_step_array(monkeypatch):
    fake_out = _make_png((1024, 1536))
    fake_provider = SimpleNamespace(edit=AsyncMock(return_value=[fake_out]))

    async def fake_invoke_chat(spec, *, messages, tools=None, call_index=1, phase="", **kwargs):
        rec = LLMCallRecord(
            call_index=call_index,
            phase=phase,
            provider=spec.provider,
            model=spec.model,
            text="",
            tool_calls=[
                {
                    "id": "call_plan",
                    "name": "submit_plan",
                    "args": {
                        "action": "execute",
                        "summary": "先换背景，再扩图 9:16。",
                        "steps": [
                            {
                                "tool": "replace_background",
                                "args": {"prompt": "夏日窗边阳光", "source_ref": "canvas"},
                            },
                            {
                                "tool": "expand_canvas",
                                "args": {"ratio": "9:16", "source_ref": "step:1"},
                            },
                        ],
                    },
                }
            ],
            finish_reason="tool_calls",
        )
        return rec, {"role": "assistant", "content": None}

    monkeypatch.setattr(goal_runner, "invoke_chat", fake_invoke_chat)
    arm = goal_runner.ArmConfig(
        "M2_STRUCTURED",
        "oneshot_structured",
        ModelSpec.parse("openai:gpt-6.3-astra"),
        "结构化一次性测试臂",
    )
    trace = await goal_runner.run_single(
        get_case("T06"),
        arm,
        image_provider=fake_provider,
        judge_spec=None,
    )
    assert trace["action_outcome"] == "executed"
    assert trace["agent_self_assessment"]["agent_claim"] == "unverified_completed"
    assert len(trace["tool_executions"]) == 2
    assert [t["tool"] for t in trace["tool_executions"]] == ["replace_background", "expand_canvas"]
    assert trace["tool_executions"][1]["validated_args"]["source_ref"] == "step:1"
