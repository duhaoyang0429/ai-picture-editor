"""离线回归。用现有耳机样图替代模型返回值，检查打包后的实际像素。"""

import io
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage
from PIL import Image
from sqlalchemy.ext.asyncio import AsyncSession

from app import storage
from app.agent import graph, plan
from app.models import Asset, ToolRun
from app.models.tool_run import RunStatus
from app.services import exports, sessions
from app.tools import label_of, marketing
from app.tools.context import UserActionRequired

GENERATE = {"tool": "generate_marketing", "params": {"kind": "product"}}
DELIVER = {"tool": "prepare_delivery_sizes", "params": {}}
IMAGES = Path(__file__).parents[1] / "app/eval/dataset/images"


def test_delivery_source_is_visible_before_confirmation():
    steps = plan.validate([GENERATE, DELIVER])
    assert plan.needs_confirm(steps)
    assert steps[1]["params"]["source"] == "previous_marketing"
    assert "上一步营销图" in label_of(steps[1]["tool"], steps[1]["params"])
    assert plan.validate([DELIVER])[0]["params"]["source"] == "canvas"
    explicit = {**DELIVER, "params": {"source": "canvas"}}
    assert plan.validate([GENERATE, explicit])[1]["params"]["source"] == "canvas"


async def test_ambiguous_candidates_require_clarification_before_generation(monkeypatch):
    reply = AIMessage(
        content="",
        tool_calls=[
            {"id": "a", "name": GENERATE["tool"], "args": {"kind": "product", "count": 2}},
            {"id": "b", "name": DELIVER["tool"], "args": {}},
        ],
    )
    planner = SimpleNamespace(ainvoke=AsyncMock(return_value=reply))
    monkeypatch.setattr(graph, "planner", lambda: planner)
    result = await graph.run("帮我出两张候选主图，再出三种尺寸", "当前画布为耳机", [])
    assert not result.error and not result.plan
    assert "挑选" in result.reply and result.reply.endswith("？")
    planner.ainvoke.assert_awaited_once()


def test_cannot_reference_missing_or_independent_generation():
    with pytest.raises(plan.PlanValidationError):
        plan.validate([{**DELIVER, "params": {"source": "previous_marketing"}}])
    with pytest.raises(plan.PlanValidationError):
        plan.validate([GENERATE, {**DELIVER, "depends_on": []}])


def _runs():
    user, sid = uuid.uuid4(), uuid.uuid4()
    steps = plan.validate([GENERATE, {**DELIVER, "params": {"source": "previous_marketing"}}])
    runs = []
    for step, status in zip(steps, (RunStatus.SUCCEEDED, RunStatus.RUNNING), strict=True):
        run = ToolRun(
            id=uuid.uuid4(),
            user_id=user,
            session_id=sid,
            tool=step["tool"],
            params=step["params"],
            status=status,
            recorded_at=datetime.now(UTC) if status is RunStatus.SUCCEEDED else None,
        )
        step.update(run_id=str(run.id), status=status.value)
        runs.append(run)
    db = MagicMock(spec=AsyncSession)
    db.scalar.return_value = steps
    db.get.return_value = runs[0]
    return db, *runs


@pytest.mark.parametrize("fault", ["no_plan", "other_session", "other_user", "failed", "multiple"])
async def test_invalid_source_never_falls_back_to_canvas(fault):
    db, prev, current = _runs()
    prev.result = {"asset_ids": [str(uuid.uuid4())]}
    if fault == "no_plan":
        db.scalar.return_value = None
    elif fault == "other_session":
        prev.session_id = uuid.uuid4()
    elif fault == "other_user":
        prev.user_id = uuid.uuid4()
    elif fault == "failed":
        prev.status = RunStatus.FAILED
    elif fault == "multiple":
        prev.result["asset_ids"].append(str(uuid.uuid4()))
    with pytest.raises(UserActionRequired):
        await marketing._previous_marketing(db, current)


@pytest.mark.parametrize("use_marketing", [True, False])
async def test_delivery_zip_source_pixels(monkeypatch, use_marketing):
    db, prev, current = _runs()
    if not use_marketing:
        current.params = plan.validate([DELIVER])[0]["params"]
    original = (IMAGES / "product.png").read_bytes()
    with Image.open(IMAGES / "product-white.png") as image:
        # 实际图像接口会在边缘返回接近不透明的像素。
        image.putpixel((300, 400), (25, 40, 80, 246))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        candidate = buffer.getvalue()
    canvas_id = uuid.uuid4()
    record = SimpleNamespace(id=current.session_id, title="耳机", current_asset_id=canvas_id)
    blobs: dict[str, bytes] = {}
    wall: list[Asset] = []

    async def put(key, data, content_type):
        blobs[key] = data

    async def get(key):
        return blobs[key]

    db.add.side_effect = wall.append
    monkeypatch.setattr(storage, "put", put)
    monkeypatch.setattr(storage, "get", get)
    monkeypatch.setattr(marketing.runs, "report", AsyncMock())
    monkeypatch.setattr(marketing, "require_session", AsyncMock(return_value=record))
    monkeypatch.setattr(marketing, "flatten_session", AsyncMock(return_value=original))
    provider = SimpleNamespace(edit=AsyncMock(return_value=[candidate]))
    monkeypatch.setattr(marketing, "get_image_provider", lambda: provider)
    prev.result = await marketing.generate_marketing_exec(db, prev)
    lookup = AsyncMock(return_value=wall[0])
    monkeypatch.setattr(marketing.assets, "get_for_user", lookup)
    result = await marketing.prepare_delivery_sizes_exec(db, current)
    if use_marketing:
        lookup.assert_awaited_once_with(db, current.user_id, wall[0].id)
    else:
        lookup.assert_not_awaited()
    assert record.current_asset_id == canvas_id

    monkeypatch.setattr(sessions, "assets_of", AsyncMock(return_value=wall))
    packed = await exports.pack(db, record, [uuid.UUID(x) for x in result["asset_ids"]])
    expected = Image.open(io.BytesIO(candidate if use_marketing else original)).convert("RGBA")
    with zipfile.ZipFile(io.BytesIO(packed.data)) as archive:
        images = [name for name in archive.namelist() if name.startswith("images/")]
        assert len(images) == 3
        for name, height in zip(images, (1080, 1350, 1920), strict=True):
            image = Image.open(io.BytesIO(archive.read(name))).convert("RGBA")
            assert image.size == (1080, height)
            top = (height - 1080) // 2
            assert image.crop((0, top, 1080, top + 1080)).tobytes() == expected.tobytes()
