import enum
from typing import Literal

from pydantic import Field, model_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app import storage
from app.edits.pixels import fit_cover, prepare_delivery_frame
from app.models import AgentRun
from app.models.asset import AssetKind, AssetSource
from app.models.tool_run import ToolRun
from app.prompts import MARKETING_PROMPTS
from app.providers import EditRequest, get_image_provider
from app.ratios import DELIVERY_RATIOS, Ratio, size_of
from app.services import assets, runs
from app.tools.artifacts import ResolvedArtifact, resolve_source
from app.tools.base import ArtifactRef, ToolSpec
from app.tools.context import UserActionRequired, flatten_session, require_session


class MarketingKind(enum.StrEnum):
    PRODUCT = "product"
    SCENE = "scene"
    MODEL = "model"
    POSTER = "poster"


class GenerateMarketingIn(ArtifactRef):
    kind: MarketingKind = Field(
        description="product 商品主图、scene 场景氛围图、model 模特上身、poster 促销海报"
    )
    caption: str | None = Field(default=None, max_length=200, description="海报文案或补充要求")
    count: int = Field(default=1, ge=1, le=4)
    ratio: Ratio = Field(default=Ratio.SQUARE, description="输出比例，默认 1:1")


class PrepareDeliverySizesIn(ArtifactRef):
    source: Literal["canvas", "previous_marketing"] | None = Field(
        default=None,
        description=(
            "兼容旧字段：canvas 使用当前画布，previous_marketing 使用紧邻上一步唯一营销图；"
            "推荐优先使用 artifact_ref。"
        ),
    )
    ratios: list[Ratio] = Field(
        default_factory=lambda: list(DELIVERY_RATIOS),
        min_length=1,
        max_length=len(Ratio),
        description="要输出的投放比例。默认 1:1、4:5、9:16。纯白留白适配，主体不被裁切。",
    )

    @model_validator(mode="after")
    def _normalize_and_check_source(self) -> "PrepareDeliverySizesIn":
        if self.source is None and self.artifact_ref in (None, "canvas"):
            self.source = "canvas"
            return self
        if self.source == "canvas" and self.artifact_ref not in (None, "canvas"):
            raise ValueError("source='canvas' 与非画布 artifact_ref 冲突，请只指定一种来源")
        if self.source == "previous_marketing" and self.artifact_ref in ("canvas", "original"):
            raise ValueError("source='previous_marketing' 与 artifact_ref 冲突，请只指定一种来源")
        return self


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
    artifact_ref = run.params.get("artifact_ref")
    await runs.report(session, run, 15, "读取输入图片" if artifact_ref else "读取画布")
    resolved = await resolve_source(
        session,
        run,
        record,
        artifact_ref=artifact_ref,
        flatten_fn=flatten_session,
        assets_module=assets,
        storage_module=storage,
    )
    await runs.report(session, run, 30, "生成营销图")
    images = await get_image_provider().edit(
        EditRequest(
            prompt=_prompt_of(kind, run.params.get("caption")),
            image=resolved.data,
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


async def _previous_marketing_ref(session: AsyncSession, run: ToolRun) -> str:
    """兼容旧 source='previous_marketing'：定位紧邻上一步营销图并转为正式 step:<id> 引用。"""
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
    prev_step = active[index - 1]
    if prev_step.get("tool") != "generate_marketing":
        raise UserActionRequired("没有可用的上一步营销图，请先选图再出尺寸。")
    return f"step:{prev_step['id']}"


async def _previous_marketing(session: AsyncSession, run: ToolRun) -> bytes:
    """只认本轮已完成的前一步营销图；复用正式 artifact_ref 零信任校验，不静默回退画布。"""
    ref = run.params.get("artifact_ref") or await _previous_marketing_ref(session, run)
    resolved = await resolve_source(
        session,
        run,
        None,
        artifact_ref=ref,
        flatten_fn=flatten_session,
        assets_module=assets,
        storage_module=storage,
        require_tool="generate_marketing",
        require_kind=AssetKind.MARKETING,
    )
    return resolved.data


async def _resolve_delivery_source(
    session: AsyncSession, run: ToolRun, record
) -> ResolvedArtifact:
    artifact_ref = run.params.get("artifact_ref")
    use_legacy_marketing = run.params.get("source") == "previous_marketing"
    if use_legacy_marketing:
        await runs.report(session, run, 20, "读取上一步营销图")
        ref = artifact_ref or await _previous_marketing_ref(session, run)
        return await resolve_source(
            session,
            run,
            record,
            artifact_ref=ref,
            flatten_fn=flatten_session,
            assets_module=assets,
            storage_module=storage,
            require_tool="generate_marketing",
            require_kind=AssetKind.MARKETING,
        )
    await runs.report(session, run, 20, "读取前序产物" if artifact_ref else "读取画布")
    return await resolve_source(
        session,
        run,
        record,
        artifact_ref=artifact_ref,
        flatten_fn=flatten_session,
        assets_module=assets,
        storage_module=storage,
    )


async def prepare_delivery_sizes_exec(session: AsyncSession, run: ToolRun) -> dict:
    record = await require_session(session, run)
    ratios = _unique([Ratio(value) for value in run.params["ratios"]])
    resolved = await _resolve_delivery_source(session, run, record)
    preserve_near_opaque = (
        run.params.get("source") == "previous_marketing"
        or resolved.source_tool == "generate_marketing"
    )
    images: list[bytes] = []
    variants: list[dict] = []
    total = len(ratios)
    for index, ratio in enumerate(ratios):
        width, height = size_of(ratio)
        await runs.report(session, run, 30 + int(60 * index / total), f"适配 {ratio.value}")
        images.append(
            prepare_delivery_frame(
                resolved.data, width, height, preserve_near_opaque=preserve_near_opaque
            )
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

def _delivery_detail(params: dict) -> str:
    if params.get("source") == "previous_marketing":
        return "用上一步营销图出投放尺寸"
    ref = params.get("artifact_ref")
    if ref and ref != "canvas":
        return f"用 {ref} 出投放尺寸"
    return "投放尺寸"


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
    detail=_delivery_detail,
    handler=prepare_delivery_sizes_exec,
    queued=False,
    session_required=True,
)
