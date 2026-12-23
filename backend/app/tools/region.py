import io

from PIL import Image
from pydantic import Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.edits.mask import apply_masked, overlay_png, to_luma
from app.edits.pixels import transparent_pixel_ratio
from app.edits.split import EmptyCut, alpha_mask
from app.layers import Layer, LayerDocument
from app.models.asset import AssetKind, AssetSource
from app.models.tool_run import ToolRun
from app.prompts import (
    IMAGE_ERASE_SCOPED,
    IMAGE_ERASE_WHOLE,
    IMAGE_REPLACE_REGION_SCOPED,
    IMAGE_REPLACE_REGION_WHOLE,
    IMAGE_REPLACE_REGION_WHOLE_OPAQUE,
)
from app.providers import EditRequest, get_image_provider
from app.services import assets, runs
from app.tools.artifacts import resolve_source
from app.tools.base import HIDDEN_MASK, ArtifactRef, LayerRef, MaskRef, ToolSpec
from app.tools.context import ToolError, UserActionRequired, document_of, require_session
from app.tools.target import (
    layer_image,
    layer_under_mask,
    mask_for_layer,
    resolve_target,
    selection_mask,
    write_layer_image,
)


class RegionIn(LayerRef, MaskRef, ArtifactRef):
    prompt: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _no_layer_with_external_ref(self) -> "RegionIn":
        if self.layer_id and self.artifact_ref not in (None, "canvas"):
            raise ValueError("使用非画布 artifact_ref 时不能同时指定 layer_id")
        return self


class ReplaceRegionIn(LayerRef, MaskRef, ArtifactRef):
    prompt: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _no_layer_with_external_ref(self) -> "ReplaceRegionIn":
        if self.layer_id and self.artifact_ref not in (None, "canvas"):
            raise ValueError("使用非画布 artifact_ref 时不能同时指定 layer_id")
        return self


def _target(document: LayerDocument, layer_id: str | None, mask: bytes | None) -> Layer:
    """点名了图层就改那一层；否则取选区下最上层，没选区就取最上层图像。"""
    if not layer_id and mask is not None:
        return layer_under_mask(document, mask)
    return resolve_target(document, layer_id)


def _region(source: bytes, mask: bytes | None, layer: Layer, canvas: tuple[int, int]) -> bytes:
    """无选区就用该层透明通道当区域改整层；有选区则取与该层的交集。"""
    if mask is None:
        return alpha_mask(source)
    try:
        return mask_for_layer(mask, layer, canvas)
    except EmptyCut as exc:
        raise ToolError("选区没有覆盖到该图层") from exc


def build_region_edit_request(
    source: bytes,
    *,
    is_replace: bool,
    prompt: str,
    has_selection_mask: bool,
) -> EditRequest:
    """按输入图层客观透明属性构造局部编辑请求：不透明图强制保底，透明图层保留透明区。"""
    is_opaque = transparent_pixel_ratio(source, alpha_threshold=250) < 0.005
    if is_replace:
        if has_selection_mask:
            rendered = IMAGE_REPLACE_REGION_SCOPED.render(prompt=prompt)
        elif is_opaque:
            rendered = IMAGE_REPLACE_REGION_WHOLE_OPAQUE.render(prompt=prompt)
        else:
            rendered = IMAGE_REPLACE_REGION_WHOLE.render(prompt=prompt)
    else:
        asked = prompt.strip()
        if has_selection_mask:
            rendered = asked or IMAGE_ERASE_SCOPED.template
        else:
            rendered = asked or IMAGE_ERASE_WHOLE.template
    return EditRequest(
        prompt=rendered,
        image=source,
        background="opaque" if is_opaque else "auto",
    )


async def _edit_region(
    session: AsyncSession, run: ToolRun, *, is_replace: bool, prompt: str
) -> dict:
    """按「图层 × 选区」改一层，或基于非画布 artifact_ref（如 original / pre_step:s1）干净重编。"""
    record = await require_session(session, run)
    if run.params.get("revision") not in (None, record.revision):
        raise UserActionRequired("选区已过期，请重新选择")

    artifact_ref = run.params.get("artifact_ref")
    if artifact_ref and artifact_ref != "canvas":
        await runs.report(session, run, 20, "读取指定来源")
        resolved = await resolve_source(session, run, record, artifact_ref=artifact_ref)
        source = resolved.data
        mask = await selection_mask(session, record, run.params.get("mask_asset_id"))
        if mask is not None:
            with Image.open(io.BytesIO(source)) as src_img:
                src_size = src_img.size
            luma = to_luma(mask, src_size)
            if luma.getbbox() is None:
                raise ToolError("选区没有覆盖到目标来源图像")
            local_mask = overlay_png(luma)
        else:
            local_mask = alpha_mask(source)
        await runs.report(session, run, 40, "局部生成")
        request = build_region_edit_request(
            source,
            is_replace=is_replace,
            prompt=prompt,
            has_selection_mask=mask is not None,
        )
        edited = (
            await get_image_provider().edit(
                request,
                on_progress=lambda progress, stage: runs.report(session, run, progress, stage),
            )
        )[0]
        await runs.report(session, run, 85, "合并结果")
        output = apply_masked(source, edited, local_mask)
        asset = await assets.create_from_bytes(
            session, run.user_id, output, AssetKind.GENERATED, AssetSource.TOOL
        )
        return {"asset_ids": [str(asset.id)]}

    document = document_of(record)
    mask_id = run.params.get("mask_asset_id") or (run.canvas_guard or {}).get("mask_asset_id")
    mask = (
        await selection_mask(session, record, mask_id) if mask_id or not run.canvas_guard else None
    )
    layer = _target(document, run.params.get("layer_id"), mask)

    await runs.report(session, run, 20, "读取图层")
    source = await layer_image(session, record, layer)
    local_mask = _region(source, mask, layer, (document.width, document.height))
    await runs.report(session, run, 40, "局部生成")
    request = build_region_edit_request(
        source,
        is_replace=is_replace,
        prompt=prompt,
        has_selection_mask=mask is not None,
    )
    edited = (
        await get_image_provider().edit(
            request,
            on_progress=lambda progress, stage: runs.report(session, run, progress, stage),
        )
    )[0]
    await runs.report(session, run, 85, "合并结果")
    output = apply_masked(source, edited, local_mask)
    return await write_layer_image(session, run, record, layer.id, output, AssetKind.GENERATED)


async def erase_region_exec(session: AsyncSession, run: ToolRun) -> dict:
    return await _edit_region(
        session,
        run,
        is_replace=False,
        prompt=run.params.get("prompt") or "",
    )


async def replace_region_exec(session: AsyncSession, run: ToolRun) -> dict:
    return await _edit_region(
        session,
        run,
        is_replace=True,
        prompt=run.params["prompt"],
    )


def _region_detail(base: str):
    def _detail(params: dict) -> str | None:
        layer = (params.get("layer_id") or "").strip()
        prompt = (params.get("prompt") or "").strip()
        if len(prompt) > 16:
            prompt = prompt[:16].rstrip() + "…"
        parts = [part for part in (layer, prompt) if part]
        return f"{base}（{'：'.join(parts)}）" if parts else None

    return _detail


ERASE_REGION = ToolSpec(
    name="erase_region",
    label="局部消除",
    description=(
        "消除物体，并用周围内容自然填补。"
        "有选区时只消除选区内；用 layer_id 点名图层时消除该层内容；两者都有取交集。"
    ),
    params=RegionIn,
    handler=erase_region_exec,
    queued=True,
    session_required=True,
    agent_hidden=HIDDEN_MASK,
    detail=_region_detail("局部消除"),
)

REPLACE_REGION = ToolSpec(
    name="replace_region",
    label="局部替换",
    description=(
        "按文字描述替换画面内容，改颜色、换材质、换成另一个物体都用它。"
        "有选区时只改选区内；用 layer_id 点名图层时改该层整层；两者都有取交集。"
        "只需给出替换描述，不必确认选区是否点准。"
    ),
    params=ReplaceRegionIn,
    handler=replace_region_exec,
    queued=True,
    session_required=True,
    agent_hidden=HIDDEN_MASK,
    detail=_region_detail("局部替换"),
)
