import enum
import uuid
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app import storage
from app.edits.pixels import fit_cover, prepare_delivery_frame
from app.models import AgentRun
from app.models.asset import AssetKind, AssetSource
from app.models.tool_run import RunStatus, ToolRun
from app.prompts import MARKETING_PROMPTS
from app.providers import EditRequest, get_image_provider
from app.ratios import DELIVERY_RATIOS, Ratio, size_of
from app.services import assets, runs
from app.tools.base import ToolSpec
from app.tools.context import UserActionRequired, flatten_session, require_session


class MarketingKind(enum.StrEnum):
    PRODUCT = "product"
    SCENE = "scene"
    MODEL = "model"
    POSTER = "poster"


class GenerateMarketingIn(BaseModel):
    kind: MarketingKind = Field(
        description="product 商品主图、scene 场景氛围图、model 模特上身、poster 促销海报"
    )
    caption: str | None = Field(default=None, max_length=200, description="海报文案或补充要求")
    count: int = Field(default=1, ge=1, le=4)
    ratio: Ratio = Field(default=Ratio.SQUARE, description="输出比例，默认 1:1")


class PrepareDeliverySizesIn(BaseModel):
    source: Literal["canvas", "previous_marketing"] = Field(
        default="canvas",
        description="canvas 使用当前画布，previous_marketing 使用紧邻上一步生成的唯一营销图。",
    )
    ratios: list[Ratio] = Field(
        default_factory=lambda: list(DELIVERY_RATIOS),
        min_length=1,
        max_length=len(Ratio),
        description="要输出的投放比例。默认 1:1、4:5、9:16。纯白留白适配，主体不被裁切。",
    )


async def _store(
    session: AsyncSession,
    run: ToolRun,
    images: list[bytes],
    *,
    kind: AssetKind,
    variants: list[dict],
) -> dict:
    created = [
        await assets.create_from_bytes(session, run.user_id, data, kind, AssetSource.TOOL)
        for data in images
    ]
    labeled = []
    for asset, variant in zip(created, variants, strict=True):
        labeled.append({**variant, "asset_id": str(asset.id)})
    return {"asset_ids": [str(asset.id) for asset in created], "variants": labeled}


async def _progress(session: AsyncSession, run: ToolRun, progress: int, stage: str) -> None:
    await runs.report(session, run, progress, stage)


def _prompt_of(kind: MarketingKind, caption: str | None) -> str:
    text = MARKETING_PROMPTS[kind.value].template
    extra = (caption or "").strip()
    return f"{text} 文案：{extra}" if extra else text


def _unique(ratios: list[Ratio]) -> list[Ratio]:
    seen: list[Ratio] = []
    for ratio in ratios:
        if ratio not in seen:
            seen.append(ratio)
    return seen


async def generate_marketing_exec(session: AsyncSession, run: ToolRun) -> dict:
    record = await require_session(session, run)
    kind = MarketingKind(run.params["kind"])
    ratio = Ratio(run.params["ratio"])
    width, height = size_of(ratio)
    await runs.report(session, run, 15, "读取画布")
    source = await flatten_session(session, record)
    await runs.report(session, run, 30, "生成营销图")
    images = await get_image_provider().edit(
        EditRequest(
            prompt=_prompt_of(kind, run.params.get("caption")),
            image=source,
            count=run.params["count"],
            width=width,
            height=height,
        ),
        on_progress=lambda progress, stage: _progress(session, run, progress, stage),
    )
    fitted = [fit_cover(data, width, height) for data in images]
    await runs.report(session, run, 95, "营销图已加入图片墙")
    return await _store(
        session,
        run,
        fitted,
        kind=AssetKind.MARKETING,
        variants=[{"kind": kind.value, "ratio": ratio.value, "width": width, "height": height}]
        * len(fitted),
    )


async def _previous_marketing(session: AsyncSession, run: ToolRun) -> bytes:
    """只认本轮已完成的前一步。图片墙顺序、画布和模型传入的素材 ID 都不可信。"""
    plan = await session.scalar(
        select(AgentRun.plan).where(
            AgentRun.user_id == run.user_id,
            AgentRun.session_id == run.session_id,
            AgentRun.plan.contains([{"run_id": str(run.id)}]),
        )
    )
    active = [step for step in plan or [] if not step.get("superseded")]
    index = next((i for i, step in enumerate(active) if step.get("run_id") == str(run.id)), -1)
    if index < 1:
        raise UserActionRequired("没有可用的上一步营销图，请先选图再出尺寸。")
    step = active[index - 1]
    if (
        step["tool"] != "generate_marketing"
        or step["status"] != "succeeded"
        or not step.get("run_id")
        or step["id"] not in active[index]["depends_on"]
    ):
        raise UserActionRequired("上一步营销图尚未完成，已停止生成投放尺寸。")
    previous = await session.get(ToolRun, uuid.UUID(step["run_id"]))
    if (
        previous is None
        or previous.user_id != run.user_id
        or previous.session_id != run.session_id
        or previous.tool != "generate_marketing"
        or previous.status != RunStatus.SUCCEEDED
        or previous.params.get("count") != 1
    ):
        raise UserActionRequired("无法核实上一步营销图，请先选图再出尺寸。")
    ids = (previous.result or {}).get("asset_ids")
    if not isinstance(ids, list) or len(ids) != 1:
        raise UserActionRequired("没有唯一的营销图，请先选图再出尺寸。")
    asset = await assets.get_for_user(session, run.user_id, uuid.UUID(ids[0]))
    if asset is None or asset.kind != AssetKind.MARKETING:
        raise UserActionRequired("上一步营销图不可用，请重新选图。")
    return await storage.get(asset.storage_key)


async def prepare_delivery_sizes_exec(session: AsyncSession, run: ToolRun) -> dict:
    record = await require_session(session, run)
    ratios = _unique([Ratio(value) for value in run.params["ratios"]])
    use_marketing = run.params.get("source") == "previous_marketing"
    if use_marketing:
        await runs.report(session, run, 20, "读取上一步营销图")
        source = await _previous_marketing(session, run)
    else:
        await runs.report(session, run, 20, "读取画布")
        source = await flatten_session(session, record)
    images: list[bytes] = []
    variants: list[dict] = []
    total = len(ratios)
    for index, ratio in enumerate(ratios):
        width, height = size_of(ratio)
        await runs.report(session, run, 30 + int(60 * index / total), f"适配 {ratio.value}")
        images.append(
            prepare_delivery_frame(source, width, height, preserve_near_opaque=use_marketing)
        )
        variants.append({"kind": "export", "ratio": ratio.value, "width": width, "height": height})
    await runs.report(session, run, 95, "投放尺寸已加入图片墙")
    return await _store(session, run, images, kind=AssetKind.EXPORT, variants=variants)


GENERATE_MARKETING = ToolSpec(
    name="generate_marketing",
    label="营销图",
    description=(
        "按当前画布生成电商营销图，只进图片墙，不改当前画布。"
        "kind：product 商品主图（白底）、scene 场景氛围图、"
        "model 模特上身、poster 促销海报。caption 可填海报标题或补充要求。"
    ),
    params=GenerateMarketingIn,
    handler=generate_marketing_exec,
    queued=True,
    session_required=True,
)

PREPARE_DELIVERY_SIZES = ToolSpec(
    name="prepare_delivery_sizes",
    label="投放尺寸",
    description=(
        "仅用纯白留白（letterbox）把图片完整居中放入指定投放比例，不裁切、不做生成式扩图，"
        "只进图片墙，仅适用于白底图。默认一次出 1:1、4:5、9:16。"
        "非白底或需要自然延展画面铺满、不留白边时，请使用 expand_canvas，"
        "不要用本工具或 crop_canvas。"
    ),
    params=PrepareDeliverySizesIn,
    detail=lambda p: (
        "用上一步营销图出投放尺寸" if p.get("source") == "previous_marketing" else "投放尺寸"
    ),
    handler=prepare_delivery_sizes_exec,
    queued=False,
    session_required=True,
)
