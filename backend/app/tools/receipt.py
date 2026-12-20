"""统一工具执行回执（ToolReceipt）。

设计约束：
1. 仅在成功路径（_record）持久化到 ToolRun.result["receipt"] 与 EditHistory.result["receipt"]，
   保证 ToolRun、EditHistory 与崩溃恢复结果一致。
2. 失败路径严禁写入 ToolRun.result（services/agent.py 依赖 run.result 为空判断可否重试与重规划），
   统一通过 build_failure_receipt() 动态构造失败诊断。
3. 像素指标优先复用 assets.create_from_bytes 阶段 probe() 已缓存的结果，避免额外对象存储读取。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app import storage
from app.layers import LayerDocument, document_of
from app.models import Asset, EditSession, ToolRun
from app.services import assets as asset_service
from app.services.images import ImageMetrics, match_ratio, probe
from app.tools.context import FailureKind

RECEIPT_SCHEMA_VERSION = "1.0"
_EXPECTED_ALPHA_TOOLS = frozenset({"remove_background", "split_layers", "promote_object_to_layer"})


class CanvasReceipt(BaseModel):
    width: int
    height: int
    layer_count: int


class ArtifactReceipt(BaseModel):
    asset_id: str
    kind: str
    width: int
    height: int
    aspect_ratio: float
    matched_ratio: str | None = None
    image_format: str
    has_alpha: bool
    transparent_ratio: float | None = None
    white_border_ratio: float | None = None
    mean_luma: float | None = None
    adopted: bool = False
    meta: dict[str, Any] = Field(default_factory=dict)


class ToolReceipt(BaseModel):
    schema_version: str = RECEIPT_SCHEMA_VERSION
    tool: str
    run_id: str
    status: str
    failure_kind: str | None = None
    error: str | None = None
    source_ref: str = "canvas"
    canvas_mutated: bool = False
    canvas: CanvasReceipt | None = None
    artifacts: list[ArtifactReceipt] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


async def _metrics_for_asset(asset: Asset) -> ImageMetrics | None:
    cached = asset_service.get_cached_metrics(asset.id)
    if cached is not None:
        return cached
    try:
        data = await storage.get(asset.storage_key)
        return probe(data).metrics
    except Exception:
        return None


def _source_ref_of(run: ToolRun) -> str:
    params = run.params or {}
    if params.get("artifact_ref"):
        return str(params["artifact_ref"])
    if params.get("source") == "previous_marketing":
        return "previous_marketing"
    return "canvas"


async def build_success_receipt(
    run: ToolRun,
    record: EditSession | None,
    result: dict[str, Any],
    *,
    produced: list[Asset],
    document: LayerDocument | None,
    current: Asset | None,
) -> dict[str, Any]:
    """构建成功执行的结构化回执，写入 ToolRun.result["receipt"] 与 EditHistory。"""
    adopt_id = result.get("adopt_asset_id")
    variants_by_id: dict[str, dict[str, Any]] = {}
    for variant in result.get("variants") or []:
        if isinstance(variant, dict) and variant.get("asset_id"):
            variants_by_id[str(variant["asset_id"])] = {
                k: v for k, v in variant.items() if k != "asset_id"
            }

    artifacts: list[ArtifactReceipt] = []
    warnings: list[str] = []
    for asset in produced:
        metrics = await _metrics_for_asset(asset)
        aspect = (
            metrics.aspect_ratio
            if metrics is not None
            else (round(asset.width / asset.height, 4) if asset.height > 0 else 0.0)
        )
        matched = (
            metrics.matched_ratio
            if metrics is not None
            else match_ratio(asset.width, asset.height)
        )
        trans_ratio = metrics.transparent_ratio if metrics is not None else None
        if (
            trans_ratio is not None
            and trans_ratio >= 0.2
            and run.tool not in _EXPECTED_ALPHA_TOOLS
            and "unexpected_high_transparency" not in warnings
        ):
            warnings.append("unexpected_high_transparency")

        artifacts.append(
            ArtifactReceipt(
                asset_id=str(asset.id),
                kind=str(asset.kind.value if hasattr(asset.kind, "value") else asset.kind),
                width=asset.width,
                height=asset.height,
                aspect_ratio=aspect,
                matched_ratio=matched,
                image_format=asset.image_format,
                has_alpha=bool(asset.has_alpha),
                transparent_ratio=trans_ratio,
                white_border_ratio=metrics.white_border_ratio if metrics is not None else None,
                mean_luma=metrics.mean_luma if metrics is not None else None,
                adopted=str(asset.id) == adopt_id,
                meta=variants_by_id.get(str(asset.id), {}),
            )
        )

    effective_doc = document
    if (
        effective_doc is None
        and current is not None
        and (record is None or current.id != record.current_asset_id)
    ):
        effective_doc = document_of(current)
    elif effective_doc is None and record is not None and getattr(record, "document", None):
        try:
            effective_doc = LayerDocument.model_validate(record.document)
        except Exception:
            effective_doc = None
    canvas_receipt = (
        CanvasReceipt(
            width=effective_doc.width,
            height=effective_doc.height,
            layer_count=len(effective_doc.layers),
        )
        if effective_doc is not None
        else None
    )

    receipt = ToolReceipt(
        tool=run.tool,
        run_id=str(run.id),
        status="succeeded",
        source_ref=_source_ref_of(run),
        canvas_mutated=bool(document is not None or current is not None),
        canvas=canvas_receipt,
        artifacts=artifacts,
        warnings=warnings,
    )
    return receipt.model_dump(mode="json")


def build_failure_receipt(
    run: ToolRun,
    *,
    failure_kind: FailureKind | str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """动态构造失败诊断回执；严禁持久化到 ToolRun.result，以免干扰重试与重规划守卫。"""
    kind = failure_kind if failure_kind is not None else run.failure_kind
    receipt = ToolReceipt(
        tool=run.tool,
        run_id=str(run.id),
        status=str(run.status.value if hasattr(run.status, "value") else run.status),
        failure_kind=str(kind.value if isinstance(kind, FailureKind) else kind) if kind else None,
        error=error if error is not None else run.error,
        source_ref=_source_ref_of(run),
        canvas_mutated=False,
    )
    return receipt.model_dump(mode="json")
