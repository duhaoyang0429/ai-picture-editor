"""Phase 1 评测沙盒工具引擎（P0-2 契约修复 + P0-3 对称 artifact_ref 机制）。

特性：
- 不写数据库、不改正式业务链路，所有图像均在内存中执行并落盘到本次评测输出目录。
- 调用真实的像素处理、rembg 抠图、rapidocr 文字识别、图层文档渲染与 DashScope 图像生成/编辑 API。
- 所有多模态实验臂（M1/M2/M3/M4）共享完全一致的工具目录与产物引用能力：
  - 支持运行时句柄（"canvas"、"a1"、"a2"...）
  - 同时支持一次性计划的前序引用（"step:1"、"step:2"...），保证 M1/M2 与 M3/M4 工具能力严格对称。
"""

from __future__ import annotations

import asyncio
import io
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from app.config import get_settings
from app.edits import document as doc_edits
from app.edits import pixels
from app.edits.mask import apply_masked
from app.edits.ocr import detect_text
from app.edits.render import TRANSPARENT, WHITE, flatten
from app.edits.split import (
    alpha_mask,
    already_split,
    expand_mask,
    fill_background,
    mask_hash,
    remove_text,
    split_document,
)
from app.eval.goal_eval.metrics import inspect_image_metrics
from app.eval.goal_eval.models import estimate_image_cost_cny
from app.layers import (
    BACKGROUND_LAYER_ID,
    BASE_LAYER_ID,
    Layer,
    LayerDocument,
    LayerKind,
    resolve_unique_layer,
)
from app.prompts import (
    IMAGE_ERASE_WHOLE,
    IMAGE_RECONSTRUCT_HOLE,
    IMAGE_REPLACE_BACKGROUND,
    IMAGE_REPLACE_REGION_WHOLE,
    MARKETING_PROMPTS,
)
from app.providers import EditRequest, GenerateRequest, ImageProvider, get_image_provider
from app.ratios import DELIVERY_RATIOS, Ratio, cover_size, size_of

CLOUD_IMAGE_TOOLS = frozenset(
    {
        "generate_image",
        "generate_marketing",
        "replace_background",
        "expand_canvas",
        "upscale_image",
        "erase_region",
        "replace_region",
        "split_layers",
    }
)


# --- 对称沙盒工具参数 Schema（M1~M4 共享，修复 P0-2 并引入 P0-3 source_ref） ---


class SandboxGenerateMarketingIn(BaseModel):
    kind: Literal["product", "scene", "model", "poster"] = Field(
        description="product 商品白底主图、scene 场景氛围图、model 模特展示图、poster 促销海报"
    )
    caption: str | None = Field(default=None, max_length=240, description="文案或风格补充要求")
    count: int = Field(default=1, ge=1, le=4, description="生成张数，默认 1")
    ratio: Ratio = Field(default=Ratio.SQUARE, description="输出比例，默认 1:1")
    source_ref: str = Field(
        default="canvas",
        description="输入素材句柄：默认 canvas；也可填已有产物 ref（如 a1）或前序步骤（如 step:1）",
    )


class SandboxPrepareDeliverySizesIn(BaseModel):
    source_ref: str = Field(
        default="canvas",
        description="输入素材句柄：canvas、已有产物 ref（如 a1）或前序步骤（如 step:1）",
    )
    ratios: list[Ratio] = Field(
        default_factory=lambda: list(DELIVERY_RATIOS),
        min_length=1,
        max_length=len(Ratio),
        description="目标投放比例列表，例如 ['1:1', '4:5', '9:16']",
    )


class SandboxExpandCanvasIn(BaseModel):
    ratio: Ratio = Field(description="要延展到的目标比例，如 16:9、4:5、9:16")
    prompt: str = Field(
        default="自然延伸画面边缘，保持主体完整，不要裁切或改变商品细节",
        max_length=500,
        description="描述延展区域应自然补全的背景内容",
    )
    source_ref: str = Field(
        default="canvas",
        description="输入素材句柄：默认 canvas；也可填已有产物 ref（如 a1）或前序步骤（如 step:1）",
    )


class SandboxReplaceBackgroundIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=500, description="新背景场景与光照描述")
    count: int = Field(default=1, ge=1, le=4)
    source_ref: str = Field(default="canvas", description="输入素材句柄，默认 canvas")


class SandboxRemoveBackgroundIn(BaseModel):
    layer_id: str | None = Field(default=None, description="目标图层 id 或名字，默认最上层图像")
    source_ref: str = Field(
        default="canvas", description="若指定产物 ref 则对该产物抠图，默认 canvas"
    )


class SandboxAdjustImageIn(BaseModel):
    layer_id: str | None = Field(default=None, description="目标图层 id 或名字，默认最上层图像")
    source_ref: str = Field(default="canvas", description="输入素材句柄，默认 canvas")
    brightness: float = Field(default=0, ge=-1, le=1)
    contrast: float = Field(default=0, ge=-1, le=1)
    highlights: float = Field(default=0, ge=-1, le=1)
    shadows: float = Field(default=0, ge=-1, le=1)
    temperature: float = Field(default=0, ge=-1, le=1)
    tint: float = Field(default=0, ge=-1, le=1)
    saturation: float = Field(default=0, ge=-1, le=1)
    vibrance: float = Field(default=0, ge=-1, le=1)
    sharpness: float = Field(default=0, ge=-1, le=1)
    clarity: float = Field(default=0, ge=-1, le=1)
    vignette: float = Field(default=0, ge=0, le=1)


class SandboxEraseRegionIn(BaseModel):
    layer_id: str | None = Field(default=None, description="目标图层 id 或名字")
    prompt: str = Field(default="", max_length=500, description="要消除的对象及填补要求")
    source_ref: str = Field(default="canvas", description="输入素材句柄，默认 canvas")


class SandboxReplaceRegionIn(BaseModel):
    layer_id: str | None = Field(default=None, description="目标图层 id 或名字")
    prompt: str = Field(min_length=1, max_length=500, description="局部替换/改色/改材质描述")
    source_ref: str = Field(default="canvas", description="输入素材句柄，默认 canvas")


class SandboxUpscaleIn(BaseModel):
    scale: int = Field(default=2, ge=2, le=4)
    source_ref: str = Field(default="canvas", description="输入素材句柄，默认 canvas")


class SandboxSplitLayersIn(BaseModel):
    include_text: bool = Field(default=False, description="是否同时通过 OCR 拆出独立文字图层")


class SandboxSetLayerTextIn(BaseModel):
    layer_id: str = Field(description="目标文字图层 id 或名字")
    text: str = Field(max_length=500)
    font_size: float | None = Field(default=None, ge=8, le=400)
    fill: str | None = Field(default=None, pattern=r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


class SandboxCropCanvasIn(BaseModel):
    ratio: Ratio | None = None
    x: float | None = Field(default=None, ge=0, le=1)
    y: float | None = Field(default=None, ge=0, le=1)
    width: float | None = Field(default=None, gt=0, le=1)
    height: float | None = Field(default=None, gt=0, le=1)


class SandboxFlipLayerIn(BaseModel):
    layer_id: str | None = None
    direction: Literal["horizontal", "vertical"]


class SandboxRotateLayerIn(BaseModel):
    layer_id: str | None = None
    angle: float | None = Field(default=None, ge=-360, le=360)
    rotation: float | None = Field(default=None, ge=-360, le=360)


class SandboxScaleLayerIn(BaseModel):
    layer_id: str | None = None
    factor: float | None = Field(default=None, gt=0, le=8)
    scale_x: float | None = Field(default=None, gt=0, le=8)
    scale_y: float | None = Field(default=None, gt=0, le=8)


class SandboxMoveLayerIn(BaseModel):
    layer_id: str | None = None
    dx: float | None = None
    dy: float | None = None
    x: float | None = None
    y: float | None = None


class SandboxSetOpacityIn(BaseModel):
    layer_id: str | None = None
    opacity: float = Field(ge=0, le=1)


class SandboxSetVisibleIn(BaseModel):
    layer_id: str | None = None
    visible: bool


class SandboxReorderLayerIn(BaseModel):
    layer_id: str | None = None
    place: Literal["top", "bottom", "up", "down"]


class SandboxGenerateImageIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    ratio: Ratio = Field(default=Ratio.SQUARE)
    count: int = Field(default=1, ge=1, le=4)


class SandboxAdoptArtifactIn(BaseModel):
    source_ref: str = Field(description="要提升为当前画布的产物 ref（如 a1 或 step:1）")


@dataclass(frozen=True)
class SandboxToolDef:
    name: str
    description: str
    schema: type[BaseModel]


SANDBOX_TOOLS: tuple[SandboxToolDef, ...] = (
    SandboxToolDef(
        "generate_marketing",
        "基于指定素材生成电商营销图（product 白底商品主图 / scene 场景氛围图 / model 模特图 / poster 促销海报），返回新产物 ref，不覆写画布。",
        SandboxGenerateMarketingIn,
    ),
    SandboxToolDef(
        "prepare_delivery_sizes",
        "【仅限纯白底留白适配】将指定素材完整等比放入目标比例画幅，四周填充纯白色留白，不裁切不重绘。非白底或要求铺满无白边时严禁使用此工具，应改用 expand_canvas。",
        SandboxPrepareDeliverySizesIn,
    ),
    SandboxToolDef(
        "expand_canvas",
        "将画布或指定产物 ref 自然延展至目标比例（支持 16:9、4:5、9:16 等），由图像模型补全边缘画面、不留白边不裁切主体。",
        SandboxExpandCanvasIn,
    ),
    SandboxToolDef(
        "replace_background",
        "保留主体并按描述替换背景场景与光线；未拆层且 count=1 时更新画布，同时返回产物 ref。",
        SandboxReplaceBackgroundIn,
    ),
    SandboxToolDef(
        "remove_background",
        "确定性抠图去除背景，输出含透明通道的 PNG 主体素材（不重绘主体像素）。",
        SandboxRemoveBackgroundIn,
    ),
    SandboxToolDef(
        "adjust_image",
        "确定性调色（亮度/对比度/高光/阴影/色温/色调/饱和度/锐化等，范围 -1~1），不改动画面内容。",
        SandboxAdjustImageIn,
    ),
    SandboxToolDef(
        "erase_region",
        "消除指定对象或杂物并用周围自然纹理填补。",
        SandboxEraseRegionIn,
    ),
    SandboxToolDef(
        "replace_region",
        "按描述局部替换画面中的某个物体、改颜色、换材质或修改局部文字。",
        SandboxReplaceRegionIn,
    ),
    SandboxToolDef(
        "upscale_image",
        "提高画面清晰度与分辨率（2~4 倍），不改变构图内容。",
        SandboxUpscaleIn,
    ),
    SandboxToolDef(
        "split_layers",
        "将单底图拆分为 subject（主体）与 background（修复后的背景）独立图层；设 include_text=true 可通过 OCR 拆出可编辑文字图层。",
        SandboxSplitLayersIn,
    ),
    SandboxToolDef(
        "set_layer_text",
        "修改已拆出的文字图层的文案、字号或颜色。",
        SandboxSetLayerTextIn,
    ),
    SandboxToolDef(
        "crop_canvas",
        "裁切画布比例或指定区域（会裁掉边缘内容）。",
        SandboxCropCanvasIn,
    ),
    SandboxToolDef(
        "flip_layer",
        "水平或垂直翻转指定图层。",
        SandboxFlipLayerIn,
    ),
    SandboxToolDef(
        "rotate_layer",
        "旋转指定图层角度。",
        SandboxRotateLayerIn,
    ),
    SandboxToolDef(
        "scale_layer",
        "按倍率缩放指定图层（factor<1 缩小，>1 放大）。",
        SandboxScaleLayerIn,
    ),
    SandboxToolDef(
        "move_layer",
        "平移指定图层位置（支持相对偏移 dx/dy 或绝对坐标 x/y）。",
        SandboxMoveLayerIn,
    ),
    SandboxToolDef(
        "set_layer_opacity",
        "调整指定图层不透明度（0~1）。",
        SandboxSetOpacityIn,
    ),
    SandboxToolDef(
        "set_layer_visible",
        "切换指定图层显示或隐藏。",
        SandboxSetVisibleIn,
    ),
    SandboxToolDef(
        "reorder_layer",
        "调整图层上下层级顺序。",
        SandboxReorderLayerIn,
    ),
    SandboxToolDef(
        "generate_image",
        "从零生成全新画面（修改现有图片不要使用它）。",
        SandboxGenerateImageIn,
    ),
    SandboxToolDef(
        "adopt_artifact",
        "将某个已生成的产物 ref（如 a1 或 step:1）设为当前画布底图，便于后续继续拆层、调色或排版。",
        SandboxAdoptArtifactIn,
    ),
)

_SANDBOX_BY_NAME = {t.name: t for t in SANDBOX_TOOLS}


def sandbox_tool_schemas() -> list[dict[str, Any]]:
    """生成 OpenAI Function Calling 格式的工具目录（所有多模态臂 M1~M4 严格一致）。"""
    result: list[dict[str, Any]] = []
    for item in SANDBOX_TOOLS:
        schema = item.schema.model_json_schema()
        schema.pop("title", None)
        result.append(
            {
                "type": "function",
                "function": {
                    "name": item.name,
                    "description": item.description,
                    "parameters": schema,
                },
            }
        )
    return result


@dataclass
class ArtifactRecord:
    ref: str
    tool: str
    step_index: int
    kind: str
    data: bytes
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolExecRecord:
    step_index: int
    tool: str
    raw_args: dict[str, Any]
    validated_args: dict[str, Any]
    status: str  # "succeeded" | "failed"
    latency_ms: float
    image_api_calls: int = 0
    estimated_image_cost_cny: float | None = 0.0
    produced_refs: list[str] = field(default_factory=list)
    receipt: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _single_layer_doc(asset_id: uuid.UUID, width: int, height: int) -> LayerDocument:
    return LayerDocument(
        width=width,
        height=height,
        layers=[
            Layer(
                id=BASE_LAYER_ID,
                kind=LayerKind.IMAGE,
                name="底图",
                width=width,
                height=height,
                asset_id=asset_id,
            )
        ],
    )


class SandboxSession:
    """单题内存画布 + Artifact Registry + 真实工具执行器。"""

    def __init__(
        self,
        input_bytes: bytes,
        *,
        provider: ImageProvider | None = None,
        max_image_gen_calls: int = 3,
    ) -> None:
        self.input_bytes = input_bytes
        self._provider = provider
        self.max_image_gen_calls = max_image_gen_calls
        self.image_api_calls_used = 0
        self.estimated_image_cost_cny: float | None = 0.0
        self.image_model_used: str = self._image_model_name()

        with Image.open(io.BytesIO(input_bytes)) as img:
            w, h = img.size
            has_alpha = "A" in img.getbands() and img.getchannel("A").getextrema()[0] < 250

        base_id = uuid.uuid4()
        self.blobs: dict[uuid.UUID, bytes] = {base_id: input_bytes}
        self.document: LayerDocument = _single_layer_doc(base_id, w, h)
        self.canvas_has_alpha = has_alpha
        self.revision = 1

        self.artifacts: dict[str, ArtifactRecord] = {}
        self._step_outputs: dict[int, list[str]] = {}
        self._next_artifact_num = 1
        self.last_produced_refs: list[str] = []
        self.last_marketing_ref: str | None = None
        self.history: list[ToolExecRecord] = []

    def _get_provider(self) -> ImageProvider:
        if self._provider is None:
            self._provider = get_image_provider()
        return self._provider

    def _image_model_name(self) -> str:
        return get_settings().image_edit_model

    def current_canvas_bytes(self, *, include_text: bool = True) -> bytes:
        bg = TRANSPARENT if self.canvas_has_alpha else WHITE
        if (
            len(self.document.layers) == 1
            and self.document.layers[0].kind is LayerKind.IMAGE
            and self.document.layers[0].asset_id is not None
            and self.document.layers[0].transform.rotation == 0
            and self.document.layers[0].transform.scale_x == 1
            and self.document.layers[0].transform.scale_y == 1
            and self.document.layers[0].transform.x == 0
            and self.document.layers[0].transform.y == 0
            and self.document.layers[0].width == self.document.width
            and self.document.layers[0].height == self.document.height
        ):
            raw = self.blobs.get(self.document.layers[0].asset_id)
            if raw is not None:
                return raw
        return flatten(self.document, self.blobs, background=bg, include_text=include_text)

    def describe_canvas(self) -> str:
        names = []
        for layer in self.document.layers:
            if layer.kind is LayerKind.TEXT and layer.text:
                label = f"{layer.id}=文字「{layer.text[:12]}」"
            else:
                label = f"{layer.id}={layer.name}"
            names.append(label if layer.visible else f"{label}·隐藏")
        parts = [
            f"画幅 {self.document.width}×{self.document.height}",
            f"图层 {len(self.document.layers)} 个，自下而上（{'、'.join(names)}）",
            f"修订号 {self.revision}",
            f"当前图 PNG{'，含透明通道' if self.canvas_has_alpha else ''}",
            "当前无选区",
        ]
        if self.artifacts:
            refs = ", ".join(
                f"{ref}({rec.meta.get('width')}×{rec.meta.get('height')},{rec.tool})"
                for ref, rec in self.artifacts.items()
            )
            parts.append(f"已有产物句柄：{refs}")
        return "；".join(parts)

    def resolve_source_bytes(self, ref: str | None) -> tuple[bytes, str]:
        """解析 canvas / aN / step:N / previous_marketing 句柄。"""
        key = (ref or "canvas").strip()
        if key == "canvas":
            return self.current_canvas_bytes(), "canvas"
        if key == "orig":
            return self.input_bytes, "orig"
        if key == "previous_marketing":
            if not self.last_marketing_ref or self.last_marketing_ref not in self.artifacts:
                raise ValueError("没有可用的上一步唯一营销图")
            return self.artifacts[self.last_marketing_ref].data, self.last_marketing_ref
        if key.startswith("step:"):
            parts = key.split(":")
            step_num = int(parts[1])
            idx = int(parts[2]) if len(parts) > 2 else 0
            refs = self._step_outputs.get(step_num) or []
            if idx >= len(refs):
                raise ValueError(f"步骤 {step_num} 没有可引用的输出产物（{key}）")
            chosen = refs[idx]
            return self.artifacts[chosen].data, chosen
        if key in self.artifacts:
            return self.artifacts[key].data, key
        raise ValueError(
            f"未知产物句柄：{key}（可用：canvas 或 {', '.join(self.artifacts) or '无'}）"
        )

    def register_external_draft(self, data: bytes, *, ref: str = "a0", label: str = "prior_draft") -> ArtifactRecord:
        """用于失败成品恢复实验：注入上一轮生成的初稿并置为当前画布，不向模型泄露任何失败原因。"""
        meta = inspect_image_metrics(data)
        rec = ArtifactRecord(ref=ref, tool=label, step_index=0, kind="external_draft", data=data, meta=meta)
        self.artifacts[ref] = rec
        self._set_single_layer_canvas(data, preserve_alpha=True)
        self.last_produced_refs = [ref]
        return rec

    def _register_artifact(
        self,
        *,
        tool: str,
        step_index: int,
        kind: str,
        data: bytes,
        extra: dict[str, Any] | None = None,
    ) -> ArtifactRecord:
        ref = f"a{self._next_artifact_num}"
        self._next_artifact_num += 1
        meta = inspect_image_metrics(data)
        if extra:
            meta.update(extra)
        rec = ArtifactRecord(
            ref=ref, tool=tool, step_index=step_index, kind=kind, data=data, meta=meta
        )
        self.artifacts[ref] = rec
        self._step_outputs.setdefault(step_index, []).append(ref)
        return rec

    def _set_single_layer_canvas(self, data: bytes, *, preserve_alpha: bool = False) -> None:
        with Image.open(io.BytesIO(data)) as img:
            w, h = img.size
            has_alpha = preserve_alpha and (
                "A" in img.getbands() and img.getchannel("A").getextrema()[0] < 250
            )
        new_id = uuid.uuid4()
        self.blobs[new_id] = data
        self.document = _single_layer_doc(new_id, w, h)
        self.canvas_has_alpha = has_alpha
        self.revision += 1

    def _write_layer_bytes(self, layer_id: str, data: bytes, *, alpha: bool = False) -> None:
        new_id = uuid.uuid4()
        self.blobs[new_id] = data
        with Image.open(io.BytesIO(data)) as img:
            w, h = img.size
        layers = []
        for layer in self.document.layers:
            if layer.id == layer_id:
                layers.append(
                    layer.model_copy(update={"asset_id": new_id, "width": w, "height": h})
                )
            else:
                layers.append(layer)
        self.document = self.document.model_copy(update={"layers": layers})
        if len(self.document.layers) == 1:
            self.canvas_has_alpha = alpha
        self.revision += 1

    def _consume_image_budget(self, count: int) -> float | None:
        if self.image_api_calls_used + count > self.max_image_gen_calls:
            raise RuntimeError(
                f"超出云端图像调用预算上限（已用 {self.image_api_calls_used}，请求 +{count}，上限 {self.max_image_gen_calls}）"
            )
        self.image_api_calls_used += count
        self.image_model_used = self._image_model_name()
        cost = estimate_image_cost_cny(self.image_model_used, count)
        if cost is None or self.estimated_image_cost_cny is None:
            self.estimated_image_cost_cny = None
        else:
            self.estimated_image_cost_cny = round(self.estimated_image_cost_cny + cost, 4)
        return cost

    async def execute(
        self,
        tool_name: str,
        raw_args: dict[str, Any],
        *,
        step_index: int,
        legacy_b0_mode: bool = False,
    ) -> ToolExecRecord:
        started = time.perf_counter()
        args = dict(raw_args or {})
        # 兼容 B0 原版 prepare_delivery_sizes 的 source 参数
        if legacy_b0_mode and tool_name == "prepare_delivery_sizes":
            if "source" in args and "source_ref" not in args:
                args["source_ref"] = args.pop("source")
            args.pop("prompt", None)
        if legacy_b0_mode and tool_name == "replace_background":
            args.pop("negative_prompt", None)

        spec = _SANDBOX_BY_NAME.get(tool_name)
        if spec is None:
            elapsed = round((time.perf_counter() - started) * 1000.0, 1)
            rec = ToolExecRecord(
                step_index=step_index,
                tool=tool_name,
                raw_args=raw_args,
                validated_args={},
                status="failed",
                latency_ms=elapsed,
                error=f"未注册的工具：{tool_name}",
                receipt={"ok": False, "error": f"未注册的工具：{tool_name}"},
            )
            self.history.append(rec)
            return rec

        try:
            validated = spec.schema.model_validate(args).model_dump(mode="json")
        except ValidationError as exc:
            elapsed = round((time.perf_counter() - started) * 1000.0, 1)
            msg = str(exc.errors()[0]["msg"])
            rec = ToolExecRecord(
                step_index=step_index,
                tool=tool_name,
                raw_args=raw_args,
                validated_args={},
                status="failed",
                latency_ms=elapsed,
                error=f"参数校验失败：{msg}",
                receipt={"ok": False, "error": f"参数校验失败：{msg}"},
            )
            self.history.append(rec)
            return rec

        img_calls_before = self.image_api_calls_used
        img_cost_before = self.estimated_image_cost_cny
        try:
            receipt, produced = await self._dispatch(tool_name, validated, step_index=step_index)
        except Exception as exc:
            elapsed = round((time.perf_counter() - started) * 1000.0, 1)
            step_cost = (
                None
                if (self.estimated_image_cost_cny is None or img_cost_before is None)
                else round(self.estimated_image_cost_cny - img_cost_before, 4)
            )
            rec = ToolExecRecord(
                step_index=step_index,
                tool=tool_name,
                raw_args=raw_args,
                validated_args=validated,
                status="failed",
                latency_ms=elapsed,
                image_api_calls=self.image_api_calls_used - img_calls_before,
                estimated_image_cost_cny=step_cost,
                error=f"{type(exc).__name__}: {exc}",
                receipt={"ok": False, "error": str(exc)},
            )
            self.history.append(rec)
            return rec

        elapsed = round((time.perf_counter() - started) * 1000.0, 1)
        if produced:
            self.last_produced_refs = list(produced)
        step_cost = (
            None
            if (self.estimated_image_cost_cny is None or img_cost_before is None)
            else round(self.estimated_image_cost_cny - img_cost_before, 4)
        )
        rec = ToolExecRecord(
            step_index=step_index,
            tool=tool_name,
            raw_args=raw_args,
            validated_args=validated,
            status="succeeded",
            latency_ms=elapsed,
            image_api_calls=self.image_api_calls_used - img_calls_before,
            estimated_image_cost_cny=step_cost,
            produced_refs=produced,
            receipt={"ok": True, **receipt},
        )
        self.history.append(rec)
        return rec

    async def _dispatch(
        self, tool: str, params: dict[str, Any], *, step_index: int
    ) -> tuple[dict[str, Any], list[str]]:
        if tool == "generate_marketing":
            source, resolved = self.resolve_source_bytes(params.get("source_ref"))
            kind = params["kind"]
            ratio = Ratio(params["ratio"])
            width, height = size_of(ratio)
            count = params["count"]
            prompt = MARKETING_PROMPTS[kind].template
            extra = (params.get("caption") or "").strip()
            if extra:
                prompt = f"{prompt} 补充要求/文案：{extra}"
            self._consume_image_budget(count)
            images = await self._get_provider().edit(
                EditRequest(prompt=prompt, image=source, count=count, width=width, height=height)
            )
            refs = []
            variants = []
            for data in images:
                fitted = pixels.resize_to(data, width, height)
                art = self._register_artifact(
                    tool=tool,
                    step_index=step_index,
                    kind=f"marketing:{kind}",
                    data=fitted,
                    extra={"ratio": ratio.value, "source_ref": resolved},
                )
                refs.append(art.ref)
                variants.append({"ref": art.ref, "kind": kind, "ratio": ratio.value, **art.meta})
            self.last_marketing_ref = refs[0] if len(refs) == 1 else None
            return {
                "source_ref": resolved,
                "artifact_refs": refs,
                "variants": variants,
                "canvas_updated": False,
            }, refs

        if tool == "prepare_delivery_sizes":
            source_ref_raw = params.get("source_ref", "canvas")
            source, resolved = self.resolve_source_bytes(source_ref_raw)
            src_metrics = inspect_image_metrics(source)
            is_cutout = bool(src_metrics["has_alpha_transparency"])
            if is_cutout:
                # 透明抠图做白底投放适配时，无论目标尺寸是否与原图相同，都必须合成到纯白不透明画布上
                with Image.open(io.BytesIO(source)) as src_img:
                    rgba = src_img.convert("RGBA")
                    flat_white = Image.new("RGBA", rgba.size, WHITE)
                    flat_white.paste(rgba, (0, 0), rgba)
                    buf = io.BytesIO()
                    flat_white.save(buf, format="PNG")
                    source = buf.getvalue()
            preserve_alpha = (resolved != "canvas") and (not is_cutout)
            seen: list[Ratio] = []
            for r in params["ratios"]:
                ratio = Ratio(r)
                if ratio not in seen:
                    seen.append(ratio)
            refs = []
            variants = []
            for ratio in seen:
                w, h = size_of(ratio)
                out = pixels.letterbox(source, w, h, preserve_alpha=preserve_alpha)
                art = self._register_artifact(
                    tool=tool,
                    step_index=step_index,
                    kind="delivery_letterbox",
                    data=out,
                    extra={"ratio": ratio.value, "source_ref": resolved},
                )
                refs.append(art.ref)
                variants.append({"ref": art.ref, "ratio": ratio.value, **art.meta})
            return {
                "source_ref": resolved,
                "artifact_refs": refs,
                "variants": variants,
                "canvas_updated": False,
            }, refs

        if tool == "expand_canvas":
            source, resolved = self.resolve_source_bytes(params.get("source_ref"))
            with Image.open(io.BytesIO(source)) as img:
                sw, sh = img.size
            ratio = Ratio(params["ratio"])
            tw, th = cover_size(sw, sh, ratio)
            self._consume_image_budget(1)
            edited = (
                await self._get_provider().edit(
                    EditRequest(prompt=params["prompt"], image=source, width=tw, height=th)
                )
            )[0]
            fitted = pixels.resize_to(edited, tw, th)
            art = self._register_artifact(
                tool=tool,
                step_index=step_index,
                kind="expanded",
                data=fitted,
                extra={"ratio": ratio.value, "source_ref": resolved},
            )
            updated = False
            if resolved == "canvas" and not already_split(self.document):
                self._set_single_layer_canvas(fitted)
                updated = True
            return {
                "source_ref": resolved,
                "artifact_refs": [art.ref],
                "variants": [{"ref": art.ref, "ratio": ratio.value, **art.meta}],
                "canvas_updated": updated,
            }, [art.ref]

        if tool == "replace_background":
            source, resolved = self.resolve_source_bytes(params.get("source_ref"))
            count = params["count"]
            self._consume_image_budget(count)
            prompt = IMAGE_REPLACE_BACKGROUND.render(prompt=params["prompt"])
            images = await self._get_provider().edit(
                EditRequest(prompt=prompt, image=source, count=count)
            )
            refs = []
            variants = []
            for data in images:
                art = self._register_artifact(
                    tool=tool,
                    step_index=step_index,
                    kind="replace_background",
                    data=data,
                    extra={"source_ref": resolved},
                )
                refs.append(art.ref)
                variants.append({"ref": art.ref, **art.meta})
            updated = False
            if count == 1 and resolved == "canvas":
                if already_split(self.document):
                    bg_layer = next(
                        (
                            layer
                            for layer in self.document.layers
                            if layer.id == BACKGROUND_LAYER_ID
                        ),
                        None,
                    )
                    if bg_layer is not None:
                        self._write_layer_bytes(bg_layer.id, images[0])
                        updated = True
                else:
                    self._set_single_layer_canvas(images[0])
                    updated = True
            return {
                "source_ref": resolved,
                "artifact_refs": refs,
                "variants": variants,
                "canvas_updated": updated,
            }, refs

        if tool == "remove_background":
            source_ref = params.get("source_ref", "canvas")
            if source_ref != "canvas":
                source, resolved = self.resolve_source_bytes(source_ref)
                out = await asyncio.to_thread(pixels.remove_background, source)
                art = self._register_artifact(
                    tool=tool, step_index=step_index, kind="subject_alpha", data=out
                )
                return {
                    "source_ref": resolved,
                    "artifact_refs": [art.ref],
                    "variants": [{"ref": art.ref, **art.meta}],
                    "canvas_updated": False,
                }, [art.ref]
            layer = self._resolve_image_layer(params.get("layer_id"))
            source = self.blobs[layer.asset_id]  # type: ignore[index]
            out = await asyncio.to_thread(pixels.remove_background, source)
            self._write_layer_bytes(layer.id, out, alpha=True)
            art = self._register_artifact(
                tool=tool, step_index=step_index, kind="subject_alpha", data=out
            )
            return {
                "layer_id": layer.id,
                "artifact_refs": [art.ref],
                "variants": [{"ref": art.ref, **art.meta}],
                "canvas_updated": True,
            }, [art.ref]

        if tool == "adjust_image":
            adjust_keys = {
                "brightness",
                "contrast",
                "highlights",
                "shadows",
                "temperature",
                "tint",
                "saturation",
                "vibrance",
                "sharpness",
                "clarity",
                "vignette",
            }
            kwargs = {k: v for k, v in params.items() if k in adjust_keys and v}
            source_ref = params.get("source_ref", "canvas")
            if source_ref != "canvas":
                source, resolved = self.resolve_source_bytes(source_ref)
                out = await asyncio.to_thread(lambda: pixels.adjust(source, **kwargs))
                art = self._register_artifact(
                    tool=tool, step_index=step_index, kind="adjusted", data=out
                )
                return {
                    "source_ref": resolved,
                    "artifact_refs": [art.ref],
                    "variants": [{"ref": art.ref, **art.meta}],
                    "canvas_updated": False,
                }, [art.ref]
            layer = self._resolve_image_layer(params.get("layer_id"))
            source = self.blobs[layer.asset_id]  # type: ignore[index]
            out = await asyncio.to_thread(lambda: pixels.adjust(source, **kwargs))
            self._write_layer_bytes(layer.id, out, alpha=self.canvas_has_alpha)
            flat = self.current_canvas_bytes()
            art = self._register_artifact(
                tool=tool, step_index=step_index, kind="adjusted", data=flat
            )
            return {
                "layer_id": layer.id,
                "artifact_refs": [art.ref],
                "variants": [{"ref": art.ref, **art.meta}],
                "canvas_updated": True,
            }, [art.ref]

        if tool in {"erase_region", "replace_region"}:
            source_ref = params.get("source_ref", "canvas")
            if source_ref != "canvas":
                source, resolved = self.resolve_source_bytes(source_ref)
                target_layer = None
            else:
                target_layer = self._resolve_image_layer(params.get("layer_id"))
                source = self.blobs[target_layer.asset_id]  # type: ignore[index]
                resolved = f"canvas:{target_layer.id}"

            if tool == "erase_region":
                prompt = (params.get("prompt") or "").strip() or IMAGE_ERASE_WHOLE.template
            else:
                prompt = IMAGE_REPLACE_REGION_WHOLE.render(prompt=params["prompt"])

            self._consume_image_budget(1)
            edited = (await self._get_provider().edit(EditRequest(prompt=prompt, image=source)))[0]
            mask = alpha_mask(source)
            output = apply_masked(source, edited, mask)
            updated = False
            if target_layer is not None:
                self._write_layer_bytes(target_layer.id, output, alpha=self.canvas_has_alpha)
                updated = True
                artifact_data = self.current_canvas_bytes()
            else:
                artifact_data = output
            art = self._register_artifact(
                tool=tool, step_index=step_index, kind=tool, data=artifact_data
            )
            return {
                "source_ref": resolved,
                "artifact_refs": [art.ref],
                "variants": [{"ref": art.ref, **art.meta}],
                "canvas_updated": updated,
            }, [art.ref]

        if tool == "upscale_image":
            source, resolved = self.resolve_source_bytes(params.get("source_ref"))
            self._consume_image_budget(1)
            out = await self._get_provider().upscale(source, params["scale"])
            art = self._register_artifact(
                tool=tool, step_index=step_index, kind="upscaled", data=out
            )
            updated = False
            if resolved == "canvas" and not already_split(self.document):
                self._set_single_layer_canvas(out)
                updated = True
            return {
                "source_ref": resolved,
                "artifact_refs": [art.ref],
                "variants": [{"ref": art.ref, **art.meta}],
                "canvas_updated": updated,
            }, [art.ref]

        if tool == "split_layers":
            if already_split(self.document):
                return (
                    {
                        "layers": [layer.id for layer in self.document.layers],
                        "canvas_updated": False,
                    },
                    [],
                )
            source = self.current_canvas_bytes()
            subject = await asyncio.to_thread(pixels.remove_background, source)
            mask = alpha_mask(subject)
            hole = expand_mask(mask, Image.open(io.BytesIO(source)).size)
            prepared = await asyncio.to_thread(fill_background, source, hole)
            self._consume_image_budget(1)
            edited = (
                await self._get_provider().edit(
                    EditRequest(prompt=IMAGE_RECONSTRUCT_HOLE.template, image=prepared)
                )
            )[0]
            background = apply_masked(prepared, edited, hole)
            texts = []
            if params.get("include_text"):
                texts = await asyncio.to_thread(detect_text, source)
                if texts:
                    size = Image.open(io.BytesIO(source)).size
                    subject, background = await asyncio.to_thread(
                        remove_text, subject, background, texts, size
                    )
            bg_id = uuid.uuid4()
            subj_id = uuid.uuid4()
            self.blobs[bg_id] = background
            self.blobs[subj_id] = subject
            self.document = split_document(
                self.document,
                background_id=bg_id,
                subject_id=subj_id,
                texts=texts,
                subject_hash=mask_hash(mask),
            )
            self.canvas_has_alpha = False
            self.revision += 1
            bg_art = self._register_artifact(
                tool=tool, step_index=step_index, kind="layer_background", data=background
            )
            subj_art = self._register_artifact(
                tool=tool, step_index=step_index, kind="layer_subject", data=subject
            )
            return {
                "layers": [
                    {
                        "id": layer.id,
                        "kind": layer.kind.value,
                        "name": layer.name,
                        "text": layer.text,
                    }
                    for layer in self.document.layers
                ],
                "artifact_refs": [bg_art.ref, subj_art.ref],
                "canvas_updated": True,
            }, [bg_art.ref, subj_art.ref]

        if tool == "generate_image":
            ratio = Ratio(params["ratio"])
            w, h = size_of(ratio)
            count = params["count"]
            self._consume_image_budget(count)
            images = await self._get_provider().generate(
                GenerateRequest(prompt=params["prompt"], width=w, height=h, count=count)
            )
            refs = []
            variants = []
            for data in images:
                art = self._register_artifact(
                    tool=tool, step_index=step_index, kind="generated", data=data
                )
                refs.append(art.ref)
                variants.append({"ref": art.ref, **art.meta})
            return {"artifact_refs": refs, "variants": variants, "canvas_updated": False}, refs

        if tool == "adopt_artifact":
            data, resolved = self.resolve_source_bytes(params["source_ref"])
            self._set_single_layer_canvas(data, preserve_alpha=True)
            return {
                "adopted_ref": resolved,
                "canvas": self.describe_canvas(),
                "canvas_updated": True,
            }, [resolved] if resolved != "canvas" else []

        # 图层/画布文档几何与文字编辑工具
        return self._dispatch_document_tool(tool, params, step_index=step_index)

    def _resolve_image_layer(self, layer_id: str | None):
        if layer_id:
            return resolve_unique_layer(self.document, layer_id)
        for layer in reversed(self.document.layers):
            if layer.kind is LayerKind.IMAGE and layer.visible:
                return layer
        return self.document.layers[0]

    def _dispatch_document_tool(
        self, tool: str, params: dict[str, Any], *, step_index: int
    ) -> tuple[dict[str, Any], list[str]]:
        if tool == "set_layer_text":
            target = resolve_unique_layer(self.document, params["layer_id"])
            self.document = doc_edits.set_text(
                self.document,
                target.id,
                text=params["text"],
                font_size=params.get("font_size"),
                fill=params.get("fill"),
            )
        elif tool == "crop_canvas":
            if params.get("ratio"):
                self.document = doc_edits.crop(self.document, ratio=Ratio(params["ratio"]))
            else:
                rect = {
                    k: params[k] for k in ("x", "y", "width", "height") if params.get(k) is not None
                }
                self.document = doc_edits.crop(self.document, rect=rect)
        elif tool == "flip_layer":
            target = self._resolve_image_layer(params.get("layer_id"))
            self.document = doc_edits.flip(self.document, target.id, params["direction"])
        elif tool == "rotate_layer":
            target = self._resolve_image_layer(params.get("layer_id"))
            self.document = doc_edits.rotate(
                self.document,
                target.id,
                angle=params.get("angle"),
                rotation=params.get("rotation"),
            )
        elif tool == "scale_layer":
            target = self._resolve_image_layer(params.get("layer_id"))
            self.document = doc_edits.scale(
                self.document,
                target.id,
                factor=params.get("factor"),
                scale_x=params.get("scale_x"),
                scale_y=params.get("scale_y"),
            )
        elif tool == "move_layer":
            target = self._resolve_image_layer(params.get("layer_id"))
            self.document = doc_edits.move(
                self.document,
                target.id,
                x=params.get("x"),
                y=params.get("y"),
                dx=params.get("dx"),
                dy=params.get("dy"),
            )
        elif tool == "set_layer_opacity":
            target = self._resolve_image_layer(params.get("layer_id"))
            self.document = doc_edits.set_opacity(self.document, target.id, params["opacity"])
        elif tool == "set_layer_visible":
            target = self._resolve_image_layer(params.get("layer_id"))
            self.document = doc_edits.set_visible(self.document, target.id, params["visible"])
        elif tool == "reorder_layer":
            target = self._resolve_image_layer(params.get("layer_id"))
            self.document = doc_edits.reorder(self.document, target.id, params["place"])
        else:
            raise ValueError(f"未实现的文档工具：{tool}")

        self.revision += 1
        flat = self.current_canvas_bytes()
        art = self._register_artifact(
            tool=tool, step_index=step_index, kind=f"canvas:{tool}", data=flat
        )
        return {
            "artifact_refs": [art.ref],
            "variants": [{"ref": art.ref, **art.meta}],
            "canvas": self.describe_canvas(),
            "canvas_updated": True,
        }, [art.ref]
