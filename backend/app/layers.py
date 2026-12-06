"""画布文档结构。工具只修改此文档，像素合成由渲染环节按文档执行。"""

import enum
import uuid

from pydantic import BaseModel, Field

from app.models import Asset

BASE_LAYER_ID = "base"
BACKGROUND_LAYER_ID = "background"
SUBJECT_LAYER_ID = "subject"


class LayerKind(enum.StrEnum):
    IMAGE = "image"
    TEXT = "text"
    SHAPE = "shape"


class Transform(BaseModel):
    """相对画布左上角的位置与形变，缩放为倍率而非像素。"""

    x: float = 0
    y: float = 0
    scale_x: float = 1
    scale_y: float = 1
    rotation: float = 0


class Layer(BaseModel):
    id: str
    kind: LayerKind
    name: str
    width: int
    height: int
    asset_id: uuid.UUID | None = None
    transform: Transform = Field(default_factory=Transform)
    opacity: float = 1
    visible: bool = True
    locked: bool = False
    source_hash: str | None = None
    text: str | None = None
    font_size: float = 24
    fill: str = "#141414"


class LayerDocument(BaseModel):
    width: int
    height: int
    layers: list[Layer] = Field(default_factory=list)


class LayerMissing(Exception):
    """指定图层不存在，或画布上没有可操作的图像层。"""


class AmbiguousLayer(Exception):
    """同名图层存在歧义，无法唯一确定用户指代的目标。"""


def resolve_layer(document: LayerDocument, layer_id: str | None) -> Layer:
    """按 id 取图层，找不到时按图层名兜底，Agent 可以直接说「物体2」。

    未指定时取最上层可见图像层，供界面与 Agent 共用默认目标。
    """
    if layer_id:
        wanted = layer_id.strip()
        for layer in document.layers:
            if layer.id == wanted:
                return layer
        for layer in document.layers:
            if layer.name == wanted:
                return layer
        raise LayerMissing(f"图层不存在：{layer_id}")

    for layer in reversed(document.layers):
        if layer.kind is LayerKind.IMAGE and layer.visible:
            return layer
    raise LayerMissing("没有可操作的图层")


def _guard_unique_name(document: LayerDocument, target: Layer, goal: str) -> Layer:
    same_name = [layer for layer in document.layers if layer.name == target.name]
    if len(same_name) > 1 and target.id not in goal:
        ids = "、".join(layer.id for layer in same_name)
        raise AmbiguousLayer(
            f"画布上有多个名为「{target.name}」的图层（{ids}），请说明具体要修改哪一层"
        )
    return target


def resolve_unique_layer(document: LayerDocument, layer_id: str, *, goal: str = "") -> Layer:
    """Agent 规划期严格解析图层：支持确定性去后缀/大小写归一化，拒绝同名指代歧义。"""
    wanted = layer_id.strip().strip("「」“”\"'")
    if not wanted:
        raise LayerMissing("没有可操作的图层")

    for layer in document.layers:
        if layer.id == wanted:
            return _guard_unique_name(document, layer, goal)

    exact_name = [layer for layer in document.layers if layer.name == wanted]
    if len(exact_name) > 1:
        ids = "、".join(layer.id for layer in exact_name)
        raise AmbiguousLayer(
            f"画布上有多个名为「{wanted}」的图层（{ids}），请说明具体要修改哪一层"
        )
    if len(exact_name) == 1:
        return exact_name[0]

    candidates = {wanted.removesuffix(suffix).strip().lower() for suffix in ("", "层", "图层")} - {
        ""
    }
    matches = [
        layer
        for layer in document.layers
        if layer.id.lower() in candidates or layer.name.lower() in candidates
    ]
    if len(matches) > 1:
        names = "、".join(f"{layer.id}（{layer.name}）" for layer in matches)
        raise AmbiguousLayer(f"「{layer_id}」匹配到多个图层（{names}），请说明具体要修改哪一层")
    if len(matches) == 1:
        return _guard_unique_name(document, matches[0], goal)

    raise LayerMissing(f"图层不存在：{layer_id}")


def document_of(asset: Asset) -> LayerDocument:
    """以整张图片作为底图建立文档。底图锁定，拆层后才会被主体与背景层取代。"""
    return LayerDocument(
        width=asset.width,
        height=asset.height,
        layers=[
            Layer(
                id=BASE_LAYER_ID,
                kind=LayerKind.IMAGE,
                name="底图",
                width=asset.width,
                height=asset.height,
                asset_id=asset.id,
                locked=True,
            )
        ],
    )
