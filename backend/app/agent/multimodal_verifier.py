"""Phase 2.3A 独立上下文多模态最终验收器与三层客观证据引擎。

核心设计：
1. 真实可交付物覆盖：校验全部显式 deliverables（canvas 必须基于与 /exports 一致的
   flatten_session 实际渲染快照，保证文字层、裁剪、旋转等修改完整可见）。
2. 上下文感知确定性检查：区分透明抠图、白底主图与铺满画面，区分近似比例与精确像素尺寸；
   20% 透明度作为异常信号进入证据链，绝不对所有工具和任务一刀切硬判。
3. 带状态 OCR：复用 `app.edits.ocr.detect_text_with_status`，严格区分 disabled /
   unavailable / error / empty / ok，防止无引擎时伪造 OCR 通过。
4. 独立上下文验收：以用户原始 `<user_goal>`、基准原图、全量真实交付图与客观证据为主，
   不盲从规划器清单；服务端硬守卫防止误报 `pass`，并严格分离执行完成与业务验收通过
   （`goal_achieved=True` 仅在 `verdict == "pass"` 时成立）。
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app.agent import plan as plan_mod
from app.agent.graph import PlanUsage
from app.agent.isolation import _wrap_data
from app.agent.multimodal_observer import DeliverableUpdate
from app.agent.multimodal_planner import (
    MultimodalChatCallable,
    PlannedStepIn,
    _default_model_client,
    _render_tool_catalog,
    _resolve_allowed_specs,
    encode_image_data_url,
)
from app.edits.ocr import OCRResult, OCRStatus, detect_text_with_status
from app.prompts import MULTIMODAL_VERIFIER_SYSTEM
from app.ratios import Ratio
from app.services.images import probe
from app.tools import ToolSpec

_VERIFY_TOOL_NAME = "submit_verification_verdict"

VerificationVerdict = Literal["pass", "repair", "reconfirm", "uncertain"]
BackgroundExpectation = Literal["transparent", "white", "full_bleed", "unspecified"]
SizePrecision = Literal["exact_pixels", "ratio_only", "unspecified"]

_TRANSPARENT_TOOLS = frozenset({"remove_background", "split_layers", "promote_object_to_layer"})
_EXACT_PIXEL_RE = re.compile(r"(?<!\d)(\d{3,4})\s*[xX×\*]\s*(\d{3,4})(?!\d)")
_TRANSPARENT_KEYWORDS = ("透明背景", "透明底", "抠图", "去底", "去背景", "png透明", "透明通道")
_WHITE_BG_KEYWORDS = ("白底", "纯白背景", "白色背景", "留白")
_FULL_BLEED_KEYWORDS = ("铺满", "无白边", "不要白边", "满屏", "壁纸", "海报", "场景图")
_OPAQUE_REQUIRED_KEYWORDS = ("不透明", "无透明", "完整背景", "保留背景", "白底")
_OCR_HINT_KEYWORDS = ("文字", "价格", "价签", "数字", "标题", "文案", "¥", "￥", "改成", "改为")


@dataclass(frozen=True)
class DeliverableExpectation:
    background_expectation: BackgroundExpectation
    size_precision: SizePrecision
    expected_pixels: tuple[int, int] | None = None
    declared_ratio: str | None = None


@dataclass(frozen=True)
class DeliverableImageInput:
    deliverable_id: str
    artifact_ref: str
    description: str
    declared_ratio: str | None = None
    asset_id: str | None = None
    image_bytes: bytes | None = None
    source_tool: str | None = None
    receipt: dict[str, Any] = field(default_factory=dict)
    is_canvas_snapshot: bool = False


@dataclass(frozen=True)
class DeterministicCheckResult:
    deliverable_id: str
    artifact_ref: str
    asset_id: str | None
    is_canvas_snapshot: bool
    background_expectation: BackgroundExpectation
    size_precision: SizePrecision
    width: int | None = None
    height: int | None = None
    matched_ratio: str | None = None
    declared_ratio: str | None = None
    expected_pixels: tuple[int, int] | None = None
    transparent_ratio: float | None = None
    white_border_ratio: float | None = None
    mean_luma: float | None = None
    hard_failures: list[str] = field(default_factory=list)
    anomaly_signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "deliverable_id": self.deliverable_id,
            "artifact_ref": self.artifact_ref,
            "asset_id": self.asset_id,
            "is_canvas_snapshot": self.is_canvas_snapshot,
            "background_expectation": self.background_expectation,
            "size_precision": self.size_precision,
            "width": self.width,
            "height": self.height,
            "matched_ratio": self.matched_ratio,
            "declared_ratio": self.declared_ratio,
            "expected_pixels": list(self.expected_pixels) if self.expected_pixels else None,
            "transparent_ratio": self.transparent_ratio,
            "white_border_ratio": self.white_border_ratio,
            "mean_luma": self.mean_luma,
            "hard_failures": list(self.hard_failures),
            "anomaly_signals": list(self.anomaly_signals),
        }


@dataclass(frozen=True)
class DeliverableOCREvidence:
    deliverable_id: str
    artifact_ref: str
    status: OCRStatus
    texts: list[str] = field(default_factory=list)
    box_count: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "deliverable_id": self.deliverable_id,
            "artifact_ref": self.artifact_ref,
            "status": self.status,
            "texts": list(self.texts),
            "box_count": self.box_count,
            "error": self.error,
        }


class CriterionVerdict(BaseModel):
    criterion_id: str = Field(min_length=1, max_length=32)
    status: Literal["pass", "fail", "uncertain"]
    evidence: str = Field(min_length=1, max_length=300)
    deliverable_ids: list[str] = Field(default_factory=list)


class DeliverableVerdict(BaseModel):
    deliverable_id: str = Field(pattern=r"^d\d+$")
    status: Literal["pass", "fail", "uncertain"]
    evidence: str = Field(min_length=1, max_length=300)
    defects: list[str] = Field(default_factory=list)


class RawVerificationVerdict(BaseModel):
    verdict: VerificationVerdict
    summary: str = Field(min_length=1, max_length=500)
    goal_direct_assessment: str = Field(min_length=1, max_length=500)
    criteria_results: list[CriterionVerdict] = Field(default_factory=list, max_length=16)
    deliverable_assessments: list[DeliverableVerdict] = Field(default_factory=list, max_length=12)
    uncertain_points: list[str] = Field(default_factory=list, max_length=12)
    repair_steps: list[PlannedStepIn] = Field(default_factory=list, max_length=plan_mod.MAX_STEPS)
    deliverable_updates: list[DeliverableUpdate] = Field(default_factory=list, max_length=12)
    ref_remap: dict[str, str] = Field(default_factory=dict)


@dataclass(frozen=True)
class VerificationRequest:
    goal: str
    deliverables: Sequence[DeliverableImageInput]
    acceptance: Sequence[dict[str, Any]]
    baseline_image: tuple[str, bytes] | None = None
    initial_draft_images: Sequence[tuple[str, bytes]] = ()
    verification_round: int = 1
    budget_hint: dict[str, Any] = field(default_factory=dict)
    next_batch_prefix: str = "r2_"
    vision_max_edge: int = 768
    force_ocr: bool = False


@dataclass(frozen=True)
class VerificationResult:
    verdict: VerificationVerdict
    model_verdict: VerificationVerdict
    goal_achieved: bool
    summary: str
    goal_direct_assessment: str
    verification_round: int
    criteria_results: list[dict[str, Any]] = field(default_factory=list)
    deliverable_assessments: list[dict[str, Any]] = field(default_factory=list)
    deterministic_checks: list[dict[str, Any]] = field(default_factory=list)
    ocr_evidence: list[dict[str, Any]] = field(default_factory=list)
    uncertain_points: list[str] = field(default_factory=list)
    guardrail_notes: list[str] = field(default_factory=list)
    repair_steps: list[dict[str, Any]] = field(default_factory=list)
    deliverable_updates: list[dict[str, Any]] = field(default_factory=list)
    ref_remap: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    usage: PlanUsage = PlanUsage()
    prompt_tag: str = MULTIMODAL_VERIFIER_SYSTEM.tag


def infer_deliverable_expectation(
    *,
    goal: str,
    description: str,
    source_tool: str | None,
    declared_ratio: str | None,
) -> DeliverableExpectation:
    """结合用户原始目标、交付物说明与来源工具推断背景与尺寸预期，避免统一硬判。"""
    combined = f"{goal} {description}".lower()
    if source_tool in _TRANSPARENT_TOOLS or any(k in combined for k in _TRANSPARENT_KEYWORDS):
        bg: BackgroundExpectation = "transparent"
    elif source_tool == "prepare_delivery_sizes" or any(k in combined for k in _WHITE_BG_KEYWORDS):
        bg = "white"
    elif any(k in combined for k in _FULL_BLEED_KEYWORDS) or source_tool in {
        "expand_canvas",
        "replace_background",
    }:
        bg = "full_bleed"
    else:
        bg = "unspecified"

    # 优先从单张交付物描述提取精确像素尺寸，其次当单交付物需求时从 goal 提取
    px_match = _EXACT_PIXEL_RE.search(description) or _EXACT_PIXEL_RE.search(goal)
    if px_match:
        expected_px = (int(px_match.group(1)), int(px_match.group(2)))
        size_prec: SizePrecision = "exact_pixels"
    elif declared_ratio:
        expected_px = None
        size_prec = "ratio_only"
    else:
        expected_px = None
        size_prec = "unspecified"

    return DeliverableExpectation(
        background_expectation=bg,
        size_precision=size_prec,
        expected_pixels=expected_px,
        declared_ratio=declared_ratio,
    )


def run_deterministic_check(
    item: DeliverableImageInput,
    *,
    goal: str,
    acceptance: Sequence[dict[str, Any]],
) -> DeterministicCheckResult:
    """对单张真实交付物执行确定性元数据检查与异常信号标注。"""
    exp = infer_deliverable_expectation(
        goal=goal,
        description=item.description,
        source_tool=item.source_tool,
        declared_ratio=item.declared_ratio,
    )
    if not item.image_bytes:
        return DeterministicCheckResult(
            deliverable_id=item.deliverable_id,
            artifact_ref=item.artifact_ref,
            asset_id=item.asset_id,
            is_canvas_snapshot=item.is_canvas_snapshot,
            background_expectation=exp.background_expectation,
            size_precision=exp.size_precision,
            declared_ratio=item.declared_ratio,
            expected_pixels=exp.expected_pixels,
            hard_failures=["missing_deliverable_asset"],
        )

    info = probe(item.image_bytes)
    m = info.metrics
    hard_failures: list[str] = []
    anomaly_signals: list[str] = []

    # 1) 尺寸与比例检查：区分精确像素与近似比例
    if exp.size_precision == "exact_pixels" and exp.expected_pixels is not None:
        if (info.width, info.height) != exp.expected_pixels:
            hard_failures.append(
                f"exact_size_mismatch:got={info.width}x{info.height},"
                f"expected={exp.expected_pixels[0]}x{exp.expected_pixels[1]}"
            )
    if item.declared_ratio and m.matched_ratio != item.declared_ratio:
        hard_failures.append(
            f"ratio_mismatch:got={m.matched_ratio or f'{info.width}x{info.height}'},"
            f"expected={item.declared_ratio}"
        )

    # 2) 背景与透明度检查：20% 透明度先作为异常信号，仅在上下文明确要求不透明时升级硬失败
    opaque_required_by_acceptance = any(
        bool(a.get("required"))
        and any(k in str(a.get("description") or "") for k in _OPAQUE_REQUIRED_KEYWORDS)
        for a in acceptance
    )
    receipt_warnings = list((item.receipt or {}).get("warnings") or [])
    for w in receipt_warnings:
        anomaly_signals.append(f"receipt_warning:{w}")

    if exp.background_expectation == "transparent":
        if m.transparent_ratio < 0.01:
            hard_failures.append("missing_transparency_for_cutout")
    else:
        if m.transparent_ratio >= 0.2:
            anomaly_signals.append(f"high_transparency_signal:{m.transparent_ratio:.4f}")
            if (
                exp.background_expectation in {"white", "full_bleed"}
                or opaque_required_by_acceptance
                or "unexpected_high_transparency" in receipt_warnings
            ):
                hard_failures.append(f"unexpected_high_transparency:{m.transparent_ratio:.4f}")

    if exp.background_expectation == "full_bleed" and m.white_border_ratio >= 0.08:
        anomaly_signals.append(f"white_border_signal:{m.white_border_ratio:.4f}")
    if (
        exp.background_expectation == "white"
        and m.white_border_ratio < 0.5
        and m.transparent_ratio < 0.05
    ):
        anomaly_signals.append(f"non_white_border_signal:{m.white_border_ratio:.4f}")

    return DeterministicCheckResult(
        deliverable_id=item.deliverable_id,
        artifact_ref=item.artifact_ref,
        asset_id=item.asset_id,
        is_canvas_snapshot=item.is_canvas_snapshot,
        background_expectation=exp.background_expectation,
        size_precision=exp.size_precision,
        width=info.width,
        height=info.height,
        matched_ratio=m.matched_ratio,
        declared_ratio=item.declared_ratio,
        expected_pixels=exp.expected_pixels,
        transparent_ratio=m.transparent_ratio,
        white_border_ratio=m.white_border_ratio,
        mean_luma=m.mean_luma,
        hard_failures=hard_failures,
        anomaly_signals=anomaly_signals,
    )


def _should_run_ocr(
    goal: str, acceptance: Sequence[dict[str, Any]], *, force_ocr: bool = False
) -> bool:
    if force_ocr:
        return True
    if any(str(a.get("check_by") or "") == "ocr" for a in acceptance):
        return True
    return any(k in goal for k in _OCR_HINT_KEYWORDS)


async def run_ocr_checks(
    items: Sequence[DeliverableImageInput],
    *,
    goal: str,
    acceptance: Sequence[dict[str, Any]],
    force_ocr: bool = False,
    ocr_fn: Callable[[bytes], OCRResult] = detect_text_with_status,
) -> list[DeliverableOCREvidence]:
    """按需运行带状态 OCR 检查，明确区分 disabled / unavailable / error / empty / ok。"""
    if not _should_run_ocr(goal, acceptance, force_ocr=force_ocr):
        return []
    evidences: list[DeliverableOCREvidence] = []
    for item in items:
        if not item.image_bytes:
            evidences.append(
                DeliverableOCREvidence(
                    deliverable_id=item.deliverable_id,
                    artifact_ref=item.artifact_ref,
                    status="error",
                    error="缺少可读取的交付物图片字节",
                )
            )
            continue
        res = await asyncio.to_thread(ocr_fn, item.image_bytes)
        evidences.append(
            DeliverableOCREvidence(
                deliverable_id=item.deliverable_id,
                artifact_ref=item.artifact_ref,
                status=res.status,
                texts=list(res.texts),
                box_count=len(res.boxes),
                error=res.error,
            )
        )
    return evidences


def _verifier_tool_schema(specs: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    tool_names = [spec.name for spec in specs]
    ratio_values = [ratio.value for ratio in Ratio]
    return [
        {
            "type": "function",
            "function": {
                "name": _VERIFY_TOOL_NAME,
                "description": (
                    "基于用户原始目标、全量真实交付物图片、确定性元数据与 OCR 证据，"
                    "输出最终验收裁决（pass / repair / reconfirm / uncertain）与逐项证据。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "verdict": {
                            "type": "string",
                            "enum": ["pass", "repair", "reconfirm", "uncertain"],
                        },
                        "summary": {"type": "string"},
                        "goal_direct_assessment": {
                            "type": "string",
                            "description": (
                                "直接对照 <user_goal> 原话的独立整体评估（含清单外漏项核查）"
                            ),
                        },
                        "criteria_results": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "criterion_id": {"type": "string"},
                                    "status": {
                                        "type": "string",
                                        "enum": ["pass", "fail", "uncertain"],
                                    },
                                    "evidence": {"type": "string"},
                                    "deliverable_ids": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                },
                                "required": ["criterion_id", "status", "evidence"],
                            },
                        },
                        "deliverable_assessments": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "deliverable_id": {"type": "string", "pattern": "^d\\d+$"},
                                    "status": {
                                        "type": "string",
                                        "enum": ["pass", "fail", "uncertain"],
                                    },
                                    "evidence": {"type": "string"},
                                    "defects": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                },
                                "required": ["deliverable_id", "status", "evidence"],
                            },
                        },
                        "uncertain_points": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "repair_steps": {
                            "type": "array",
                            "maxItems": plan_mod.MAX_STEPS,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "tool": {"type": "string", "enum": tool_names},
                                    "params": {"type": "object"},
                                    "observe_after": {"type": "boolean", "default": False},
                                    "observe_reason": {"type": "string"},
                                },
                                "required": ["tool", "params"],
                            },
                        },
                        "deliverable_updates": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "deliverable_id": {"type": "string", "pattern": "^d\\d+$"},
                                    "artifact_ref": {"type": "string"},
                                    "description": {"type": "string"},
                                    "ratio": {"type": "string", "enum": ratio_values},
                                },
                                "required": ["deliverable_id", "artifact_ref"],
                            },
                        },
                        "ref_remap": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                        },
                    },
                    "required": [
                        "verdict",
                        "summary",
                        "goal_direct_assessment",
                        "criteria_results",
                        "deliverable_assessments",
                    ],
                },
            },
        }
    ]


def _build_verifier_messages(
    request: VerificationRequest,
    specs: Sequence[ToolSpec],
    det_checks: Sequence[DeterministicCheckResult],
    ocr_evidences: Sequence[DeliverableOCREvidence],
) -> list[dict[str, Any]]:
    system_text = (
        f"{MULTIMODAL_VERIFIER_SYSTEM.template}\n\n"
        f"可用工具清单（仅当 verdict='repair' 或带建议的 'reconfirm' 时按需使用，"
        f"严禁传入隐藏参数）：\n{_render_tool_catalog(specs)}"
    )

    deliv_summary = [
        {
            "deliverable_id": d.deliverable_id,
            "artifact_ref": d.artifact_ref,
            "description": d.description,
            "declared_ratio": d.declared_ratio,
            "source_tool": d.source_tool,
            "is_canvas_snapshot": d.is_canvas_snapshot,
            "canvas_mutated": bool((d.receipt or {}).get("canvas_mutated")),
        }
        for d in request.deliverables
    ]

    text_parts = [
        _wrap_data("user_goal", request.goal),
        _wrap_data("verification_round", str(request.verification_round)),
        _wrap_data("deliverables", json.dumps(deliv_summary, ensure_ascii=False, indent=2)),
        _wrap_data(
            "deterministic_evidence",
            json.dumps([c.to_dict() for c in det_checks], ensure_ascii=False, indent=2),
        ),
        _wrap_data(
            "ocr_evidence",
            json.dumps([o.to_dict() for o in ocr_evidences], ensure_ascii=False, indent=2),
        ),
        _wrap_data(
            "planner_acceptance_reference",
            json.dumps(list(request.acceptance), ensure_ascii=False, indent=2),
        ),
        _wrap_data(
            "budget_state",
            json.dumps(request.budget_hint, ensure_ascii=False, indent=2),
        ),
        _wrap_data(
            "next_batch_prefix",
            f"{request.next_batch_prefix}（如 {request.next_batch_prefix}1、"
            f"{request.next_batch_prefix}2）",
        ),
        (
            "请直接以 <user_goal> 与下方真实图片和客观证据为首要依据，"
            "调用 `submit_verification_verdict`。"
        ),
    ]

    user_blocks: list[dict[str, Any]] = [{"type": "text", "text": "\n\n".join(text_parts)}]

    if request.baseline_image is not None:
        label, raw = request.baseline_image
        if raw:
            url = encode_image_data_url(raw, max_edge=request.vision_max_edge)
            user_blocks.append({"type": "text", "text": f"基准原图：{label}"})
            user_blocks.append({"type": "image_url", "image_url": {"url": url, "detail": "high"}})

    for label, raw in request.initial_draft_images:
        if raw:
            url = encode_image_data_url(raw, max_edge=request.vision_max_edge)
            user_blocks.append({"type": "text", "text": f"修复前初稿对照：{label}"})
            user_blocks.append({"type": "image_url", "image_url": {"url": url, "detail": "high"}})

    for d in request.deliverables:
        if not d.image_bytes:
            continue
        url = encode_image_data_url(d.image_bytes, max_edge=request.vision_max_edge)
        ratio_hint = f"，声明比例 {d.declared_ratio}" if d.declared_ratio else ""
        src_hint = "（导出渲染画布快照）" if d.is_canvas_snapshot else ""
        user_blocks.append(
            {
                "type": "text",
                "text": (
                    f"最终交付物 {d.deliverable_id}（{d.artifact_ref}{ratio_hint}）"
                    f"{src_hint}：{d.description}"
                ),
            }
        )
        user_blocks.append({"type": "image_url", "image_url": {"url": url, "detail": "high"}})

    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_blocks},
    ]


def _apply_verification_guardrails(
    parsed: RawVerificationVerdict,
    *,
    acceptance: Sequence[dict[str, Any]],
    det_checks: Sequence[DeterministicCheckResult],
    verification_round: int,
) -> tuple[VerificationVerdict, list[dict[str, Any]], list[str], list[str]]:
    """服务端硬守卫：补齐漏检必选条目、阻止硬失败/必选 uncertain 误判 pass、第 2 轮禁修。"""
    guardrail_notes: list[str] = []
    verdict: VerificationVerdict = parsed.verdict
    criteria_out = [c.model_dump(mode="json") for c in parsed.criteria_results]
    uncertain_points = list(parsed.uncertain_points)

    # 1) 补齐遗漏的 required=True 验收条目为 uncertain
    seen_cids = {str(c["criterion_id"]) for c in criteria_out}
    required_ids = {str(a["id"]) for a in acceptance if a.get("required")}
    for acc in acceptance:
        cid = str(acc["id"])
        if acc.get("required") and cid not in seen_cids:
            criteria_out.append(
                {
                    "criterion_id": cid,
                    "status": "uncertain",
                    "evidence": (
                        "验收模型未显式输出该必选条目的结论，服务端按保守原则标记为 uncertain。"
                    ),
                    "deliverable_ids": [],
                }
            )
            uncertain_points.append(f"必选验收条目 {cid} 缺少明确结论：{acc.get('description')}")
            guardrail_notes.append(f"missing_required_criterion:{cid}")

    # 2) 确定性硬失败不可被模型覆盖为 pass
    hard_fail_items = [c for c in det_checks if c.hard_failures]
    if hard_fail_items and verdict == "pass":
        reasons = "; ".join(
            f"{c.deliverable_id}({','.join(c.hard_failures)})" for c in hard_fail_items
        )
        guardrail_notes.append(f"blocked_pass_due_to_hard_failures:{reasons}")
        verdict = "reconfirm" if verification_round >= 2 else "uncertain"
        uncertain_points.append(f"确定性检查发现硬性不达标：{reasons}")

    # 3) 必选条目或任一交付物为 fail -> 禁止 pass
    req_failed = [
        c for c in criteria_out if c["criterion_id"] in required_ids and c["status"] == "fail"
    ]
    deliv_failed = [d for d in parsed.deliverable_assessments if d.status == "fail"]
    if (req_failed or deliv_failed) and verdict == "pass":
        guardrail_notes.append("blocked_pass_due_to_failed_required_or_deliverable")
        verdict = "reconfirm" if verification_round >= 2 else "uncertain"

    # 4) 存在必选 uncertain 或交付物 uncertain -> 禁止 pass，转 needs_human_review
    req_uncertain = [
        c for c in criteria_out if c["criterion_id"] in required_ids and c["status"] == "uncertain"
    ]
    deliv_uncertain = [d for d in parsed.deliverable_assessments if d.status == "uncertain"]
    if (req_uncertain or deliv_uncertain) and verdict == "pass":
        guardrail_notes.append("downgraded_pass_to_uncertain_due_to_uncertain_items")
        verdict = "uncertain"

    # 5) 第 2 轮复验（修复后）严格禁止再次自动 repair
    if verification_round >= 2 and verdict == "repair":
        guardrail_notes.append("blocked_second_round_auto_repair")
        verdict = "uncertain"
        uncertain_points.append("已达有界自动修复上限（1 轮），请对比初稿与修复版后人工裁决。")

    return verdict, criteria_out, uncertain_points, guardrail_notes


async def verify_multimodal(
    request: VerificationRequest,
    *,
    model_client: MultimodalChatCallable | None = None,
    provider: str | None = None,
    model: str | None = None,
    allowed_tools: Sequence[str] | None = None,
    ocr_fn: Callable[[bytes], OCRResult] = detect_text_with_status,
) -> VerificationResult:
    """运行独立上下文三层最终验收（确定性元数据 + 按需带状态 OCR + 真实多模态验收 + 硬守卫）。"""
    det_checks = [
        run_deterministic_check(item, goal=request.goal, acceptance=request.acceptance)
        for item in request.deliverables
    ]
    ocr_evidences = await run_ocr_checks(
        request.deliverables,
        goal=request.goal,
        acceptance=request.acceptance,
        force_ocr=request.force_ocr,
        ocr_fn=ocr_fn,
    )

    if not any(d.image_bytes for d in request.deliverables):
        return VerificationResult(
            verdict="reconfirm",
            model_verdict="reconfirm",
            goal_achieved=False,
            summary="缺少可读取的最终交付物图片，无法完成验收。",
            goal_direct_assessment="所有交付物均缺失有效图片资产。",
            verification_round=request.verification_round,
            deterministic_checks=[c.to_dict() for c in det_checks],
            ocr_evidence=[o.to_dict() for o in ocr_evidences],
            uncertain_points=["未找到任何可验收的交付物图片资产"],
            guardrail_notes=["no_deliverable_images"],
            error="no deliverable images available",
        )

    specs = _resolve_allowed_specs(allowed_tools)
    messages = _build_verifier_messages(request, specs, det_checks, ocr_evidences)
    client = model_client or _default_model_client(provider=provider, model=model)
    tool_schema = _verifier_tool_schema(specs)
    tool_choice = {"type": "function", "function": {"name": _VERIFY_TOOL_NAME}}

    resp = await client(messages, tool_schema, tool_choice)
    usage = PlanUsage(
        prompt_tokens=resp.prompt_tokens,
        cached_tokens=resp.cached_tokens,
        completion_tokens=resp.completion_tokens,
        total_tokens=resp.total_tokens,
        llm_calls=1,
    )

    call = next((tc for tc in resp.tool_calls if tc.get("name") == _VERIFY_TOOL_NAME), None)
    if call is None:
        return VerificationResult(
            verdict="uncertain",
            model_verdict="uncertain",
            goal_achieved=False,
            summary="最终验收模型未按结构化协议返回结论，已转为人工复核。",
            goal_direct_assessment="验收输出缺失工具调用，无法确认是否达标。",
            verification_round=request.verification_round,
            deterministic_checks=[c.to_dict() for c in det_checks],
            ocr_evidence=[o.to_dict() for o in ocr_evidences],
            uncertain_points=["验收模型未返回结构化验收结果"],
            guardrail_notes=["missing_verifier_tool_call"],
            error="missing submit_verification_verdict tool call",
            usage=usage,
        )

    try:
        parsed = RawVerificationVerdict.model_validate(call.get("args") or {})
    except ValidationError as exc:
        return VerificationResult(
            verdict="uncertain",
            model_verdict="uncertain",
            goal_achieved=False,
            summary="最终验收输出未通过结构校验，已转为人工复核。",
            goal_direct_assessment="验收结构校验失败，无法确认是否达标。",
            verification_round=request.verification_round,
            deterministic_checks=[c.to_dict() for c in det_checks],
            ocr_evidence=[o.to_dict() for o in ocr_evidences],
            uncertain_points=[f"验收输出格式异常：{exc}"],
            guardrail_notes=["invalid_verifier_schema"],
            error=str(exc),
            usage=usage,
        )

    effective_verdict, criteria_out, uncertain_points, guardrail_notes = (
        _apply_verification_guardrails(
            parsed,
            acceptance=request.acceptance,
            det_checks=det_checks,
            verification_round=request.verification_round,
        )
    )

    return VerificationResult(
        verdict=effective_verdict,
        model_verdict=parsed.verdict,
        # 严格分离执行完成与业务验收通过：仅 pass 才计入 goal_achieved=True
        goal_achieved=(effective_verdict == "pass"),
        summary=parsed.summary.strip(),
        goal_direct_assessment=parsed.goal_direct_assessment.strip(),
        verification_round=request.verification_round,
        criteria_results=criteria_out,
        deliverable_assessments=[d.model_dump(mode="json") for d in parsed.deliverable_assessments],
        deterministic_checks=[c.to_dict() for c in det_checks],
        ocr_evidence=[o.to_dict() for o in ocr_evidences],
        uncertain_points=uncertain_points,
        guardrail_notes=guardrail_notes,
        repair_steps=(
            [s.model_dump(mode="json") for s in parsed.repair_steps]
            if request.verification_round < 2
            else []
        ),
        deliverable_updates=[u.model_dump(mode="json") for u in parsed.deliverable_updates],
        ref_remap={str(k): str(v) for k, v in parsed.ref_remap.items()},
        usage=usage,
    )
