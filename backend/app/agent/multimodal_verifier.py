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
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app.agent import plan as plan_mod
from app.agent.graph import PlanUsage
from app.agent.isolation import _wrap_data
from app.agent.multimodal_observer import DeliverableUpdate
from app.agent.multimodal_planner import (
    BackgroundExpectation,
    MultimodalChatCallable,
    PlannedStepIn,
    _clean_text_list,
    _default_model_client,
    _render_tool_catalog,
    _resolve_allowed_specs,
    encode_image_data_url,
)
from app.edits.ocr import OCRResult, OCRStatus, detect_text_with_status
from app.prompts import MULTIMODAL_VERIFIER_SYSTEM
from app.ratios import Ratio, ratio_of
from app.services.images import probe
from app.tools import ToolSpec

_VERIFY_TOOL_NAME = "submit_verification_verdict"

VerificationVerdict = Literal["pass", "repair", "reconfirm", "uncertain"]
CandidateVersion = Literal["initial", "repaired"]
SizePrecision = Literal["exact_pixels", "ratio_only", "unspecified"]

_TRANSPARENT_TOOLS = frozenset({"remove_background", "split_layers", "promote_object_to_layer"})
_EXACT_PIXEL_RE = re.compile(r"(?<!\d)(\d{3,4})\s*[xX×\*]\s*(\d{3,4})(?!\d)")
_PRICE_REPLACE_RE = re.compile(
    r"([¥￥$€£]\s*\d+(?:\.\d+)?)\s*(?:改成|改为|换成|替换为|变为|修改为|调整为|->|→)\s*"
    r"([¥￥$€£]\s*\d+(?:\.\d+)?)"
)
_QUOTED_REPLACE_RE = re.compile(
    r"(?:把|将)?\s*[“\"'「『]([^”\"'」』]{1,32})[”\"'」』]\s*"
    r"(?:改成|改为|换成|替换为|变为|修改为|调整为|->|→)\s*"
    r"[“\"'「『]([^”\"'」』]{1,32})[”\"'」』]"
)
_NEGATED_PRICE_RE = re.compile(
    r"(?:不要|不含|无|去除|去掉|删除|严禁|不能有|旧价|原价)\s*"
    r"[“\"'「『]?([¥￥$€£]\s*\d+(?:\.\d+)?)[”\"'」』]?"
)
_PRICE_TOKEN_RE = re.compile(r"([¥￥$€£]\s*\d+(?:\.\d+)?)")
_TRANSPARENT_KEYWORDS = ("透明背景", "透明底", "抠图", "去底", "去背景", "png透明", "透明通道")
_WHITE_BG_KEYWORDS = ("白底", "纯白背景", "白色背景", "留白")
_FULL_BLEED_KEYWORDS = ("铺满", "无白边", "不要白边", "满屏", "壁纸", "海报", "场景图")
_OPAQUE_REQUIRED_KEYWORDS = ("不透明", "无透明", "完整背景", "保留背景", "白底")
_OCR_HINT_KEYWORDS = ("文字", "价格", "价签", "数字", "标题", "文案", "¥", "￥", "改成", "改为")
_OCR_NEGATION_HINTS = ("未启用", "不可用", "未运行", "失败", "异常", "肉眼", "目视", "视觉")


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
    expected_pixels: tuple[int, int] | None = None
    background_expectation: BackgroundExpectation | None = None
    required_texts: tuple[str, ...] = ()
    forbidden_texts: tuple[str, ...] = ()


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
    expected_texts: list[str] = field(default_factory=list)
    forbidden_texts: list[str] = field(default_factory=list)
    missing_texts: list[str] = field(default_factory=list)
    present_forbidden_texts: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "deliverable_id": self.deliverable_id,
            "artifact_ref": self.artifact_ref,
            "status": self.status,
            "texts": list(self.texts),
            "box_count": self.box_count,
            "error": self.error,
            "expected_texts": list(self.expected_texts),
            "forbidden_texts": list(self.forbidden_texts),
            "missing_texts": list(self.missing_texts),
            "present_forbidden_texts": list(self.present_forbidden_texts),
            "conflicts": list(self.conflicts),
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
    preferred_version: CandidateVersion | None = None
    selection_reason: str = Field(default="", max_length=400)


@dataclass(frozen=True)
class DraftEvidence:
    """Evidence bound to the exact first-round files and the same acceptance contract."""

    checks: list[DeterministicCheckResult]
    ocr: list[DeliverableOCREvidence]


@dataclass(frozen=True)
class VerificationRequest:
    goal: str
    deliverables: Sequence[DeliverableImageInput]
    acceptance: Sequence[dict[str, Any]]
    baseline_image: tuple[str, bytes] | None = None
    initial_draft_images: Sequence[tuple[str, bytes]] = ()
    verification_round: int = 1
    post_auth_replan: bool = False
    budget_hint: dict[str, Any] = field(default_factory=dict)
    next_batch_prefix: str = "r2_"
    vision_max_edge: int = 768
    force_ocr: bool = False
    draft_evidence: DraftEvidence | None = None


@dataclass(frozen=True)
class VerificationResult:
    verdict: VerificationVerdict
    model_verdict: VerificationVerdict
    goal_achieved: bool
    summary: str
    goal_direct_assessment: str
    verification_round: int
    model_summary: str = ""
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
    evaluated_version: CandidateVersion | None = None
    recommended_version: CandidateVersion | None = None
    selection_reason: str = ""
    repaired_evidence: dict[str, Any] | None = None


def _partition_acceptance(
    acceptance: Sequence[dict[str, Any]], deliverable_id: str | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    targeted: list[dict[str, Any]] = []
    global_acc: list[dict[str, Any]] = []
    for acc in acceptance:
        bound = [str(x).strip() for x in (acc.get("deliverable_ids") or []) if str(x).strip()]
        if not bound:
            global_acc.append(acc)
        elif deliverable_id and deliverable_id in bound:
            targeted.append(acc)
    return targeted, global_acc


def _extract_unique_pixel_sizes(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for w_s, h_s in _EXACT_PIXEL_RE.findall(text or ""):
        pair = (int(w_s), int(h_s))
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out


def _unambiguous_background_from_text(text: str) -> BackgroundExpectation | None:
    low = (text or "").lower()
    hits: set[BackgroundExpectation] = set()
    if any(k in low for k in _TRANSPARENT_KEYWORDS):
        hits.add("transparent")
    if any(k in low for k in _WHITE_BG_KEYWORDS):
        hits.add("white")
    if any(k in low for k in _FULL_BLEED_KEYWORDS):
        hits.add("full_bleed")
    if len(hits) == 1:
        return next(iter(hits))
    return None


def _normalize_ocr_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or "")).replace("￥", "¥")
    return re.sub(r"\s+", "", normalized).lower()


def _ocr_contains_token(normalized_haystack: str, raw_token: str) -> bool:
    token = _normalize_ocr_text(raw_token)
    if not token or not normalized_haystack:
        return False
    prefix = r"(?<!\d)" if token[0].isdigit() else ""
    suffix = r"(?!\d)" if token[-1].isdigit() else ""
    return re.search(f"{prefix}{re.escape(token)}{suffix}", normalized_haystack) is not None


def _extract_text_constraints_from_prose(text: str) -> tuple[list[str], list[str]]:
    """从自然语言描述中提取明确的价格/文案替换对（仅作为未提供结构化约束时的兜底）。"""
    raw = str(text or "")
    required: list[str] = []
    forbidden: list[str] = []

    for old_val, new_val in _PRICE_REPLACE_RE.findall(raw):
        forbidden.append(re.sub(r"\s+", "", old_val))
        required.append(re.sub(r"\s+", "", new_val))
    for old_val, new_val in _QUOTED_REPLACE_RE.findall(raw):
        forbidden.append(old_val.strip())
        required.append(new_val.strip())

    for neg_price in _NEGATED_PRICE_RE.findall(raw):
        forbidden.append(re.sub(r"\s+", "", neg_price))

    norm_forb = {_normalize_ocr_text(x) for x in forbidden}
    if not required:
        for tok in _PRICE_TOKEN_RE.findall(raw):
            cleaned = re.sub(r"\s+", "", tok)
            if _normalize_ocr_text(cleaned) not in norm_forb:
                required.append(cleaned)

    return _clean_text_list(required), _clean_text_list(forbidden)


def _resolve_text_constraints_for_deliverable(
    item: DeliverableImageInput,
    *,
    goal: str,
    acceptance: Sequence[dict[str, Any]],
    deliverable_count: int,
    any_targeted_text: bool,
) -> tuple[list[str], list[str]]:
    """按 逐图结构化 > 绑定条目结构化 > 全局条目结构化 > 安全自然语言兜底 合并文字约束。"""
    targeted_acc, global_acc = _partition_acceptance(acceptance, item.deliverable_id)

    req_list: list[str] = list(item.required_texts)
    forb_list: list[str] = list(item.forbidden_texts)
    for acc in targeted_acc:
        req_list.extend(acc.get("expected_texts") or [])
        forb_list.extend(acc.get("forbidden_texts") or [])
    for acc in global_acc:
        req_list.extend(acc.get("expected_texts") or [])
        forb_list.extend(acc.get("forbidden_texts") or [])

    req_clean = _clean_text_list(req_list)
    forb_clean = _clean_text_list(forb_list)
    if req_clean or forb_clean:
        return req_clean, forb_clean

    # 未显式填写结构化列表时，先检查逐图绑定描述，再在无逐图隔离冲突时检查全局 OCR 条目与 goal
    prose_req: list[str] = []
    prose_forb: list[str] = []
    for source_text in [*(str(a.get("description") or "") for a in targeted_acc), item.description]:
        r, f = _extract_text_constraints_from_prose(source_text)
        prose_req.extend(r)
        prose_forb.extend(f)
    if prose_req or prose_forb:
        return _clean_text_list(prose_req), _clean_text_list(prose_forb)

    if deliverable_count <= 1 or not any_targeted_text:
        for acc in global_acc:
            if str(acc.get("check_by") or "") == "ocr":
                r, f = _extract_text_constraints_from_prose(str(acc.get("description") or ""))
                prose_req.extend(r)
                prose_forb.extend(f)
        r_g, f_g = _extract_text_constraints_from_prose(goal)
        prose_req.extend(r_g)
        prose_forb.extend(f_g)

    norm_forb = {_normalize_ocr_text(x) for x in prose_forb}
    prose_req = [x for x in _clean_text_list(prose_req) if _normalize_ocr_text(x) not in norm_forb]
    return prose_req, _clean_text_list(prose_forb)


def infer_deliverable_expectation(
    *,
    goal: str,
    description: str,
    source_tool: str | None,
    declared_ratio: str | None,
    deliverable_id: str | None = None,
    deliverable_count: int = 1,
    acceptance: Sequence[dict[str, Any]] = (),
    expected_pixels: tuple[int, int] | None = None,
    background_expectation: BackgroundExpectation | None = None,
) -> DeliverableExpectation:
    """结合逐图结构化约束、绑定条目与全局约束推断单张交付物的背景与尺寸预期。

    严格避免多尺寸任务将 goal 中第一个像素尺寸误用到所有交付物，或将冲突背景词交叉污染。
    """
    targeted_acc, global_acc = _partition_acceptance(acceptance, deliverable_id)

    # 1) 背景预期：逐图结构化 > 绑定条目 > 强来源工具/逐图描述 > 全局条目 > 无冲突 goal > 弱来源工具
    bg: BackgroundExpectation | None = None
    if background_expectation and background_expectation != "unspecified":
        bg = background_expectation
    if bg is None:
        for acc in targeted_acc:
            acc_bg = acc.get("background")
            if acc_bg in {"transparent", "white", "full_bleed"}:
                bg = acc_bg
                break
            inferred = _unambiguous_background_from_text(str(acc.get("description") or ""))
            if inferred is not None:
                bg = inferred
                break
    if bg is None:
        if source_tool in _TRANSPARENT_TOOLS:
            bg = "transparent"
        elif source_tool == "prepare_delivery_sizes":
            bg = "white"
        else:
            bg = _unambiguous_background_from_text(description)
    if bg is None:
        for acc in global_acc:
            acc_bg = acc.get("background")
            if acc_bg in {"transparent", "white", "full_bleed"}:
                bg = acc_bg
                break
    if bg is None:
        goal_bg = _unambiguous_background_from_text(goal)
        if goal_bg is not None:
            bg = goal_bg
        elif source_tool in {"expand_canvas", "replace_background"}:
            bg = "full_bleed"
        else:
            bg = "unspecified"

    # 2) 精确像素尺寸 vs 比例：逐图结构化 > 绑定条目 > 逐图描述 > 兼容全局条目 > 单图 goal 兜底
    resolved_px: tuple[int, int] | None = expected_pixels
    if resolved_px is None:
        for acc in targeted_acc:
            ew, eh = acc.get("expected_width"), acc.get("expected_height")
            if isinstance(ew, int) and isinstance(eh, int):
                resolved_px = (ew, eh)
                break
            sizes = _extract_unique_pixel_sizes(str(acc.get("description") or ""))
            if len(sizes) == 1:
                resolved_px = sizes[0]
                break
    if resolved_px is None:
        desc_sizes = _extract_unique_pixel_sizes(description)
        if len(desc_sizes) == 1:
            resolved_px = desc_sizes[0]
    if resolved_px is None:
        for acc in global_acc:
            ew, eh = acc.get("expected_width"), acc.get("expected_height")
            if isinstance(ew, int) and isinstance(eh, int):
                matched = ratio_of(ew, eh)
                if (
                    deliverable_count <= 1
                    or declared_ratio is None
                    or (matched is not None and matched.value == declared_ratio)
                ):
                    resolved_px = (ew, eh)
                    break
    if resolved_px is None and deliverable_count <= 1:
        goal_sizes = _extract_unique_pixel_sizes(goal)
        if len(goal_sizes) == 1:
            resolved_px = goal_sizes[0]

    if resolved_px is not None:
        size_prec: SizePrecision = "exact_pixels"
    elif declared_ratio:
        size_prec = "ratio_only"
    else:
        size_prec = "unspecified"

    return DeliverableExpectation(
        background_expectation=bg,
        size_precision=size_prec,
        expected_pixels=resolved_px,
        declared_ratio=declared_ratio,
    )


def run_deterministic_check(
    item: DeliverableImageInput,
    *,
    goal: str,
    acceptance: Sequence[dict[str, Any]],
    deliverable_count: int = 1,
) -> DeterministicCheckResult:
    """对单张真实交付物执行确定性元数据检查与异常信号标注。"""
    exp = infer_deliverable_expectation(
        goal=goal,
        description=item.description,
        source_tool=item.source_tool,
        declared_ratio=item.declared_ratio,
        deliverable_id=item.deliverable_id,
        deliverable_count=deliverable_count,
        acceptance=acceptance,
        expected_pixels=item.expected_pixels,
        background_expectation=item.background_expectation,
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

    # 2) 背景与透明度检查：仅检查适用于当前交付物（绑定或全局）的不透明验收条目
    targeted_acc, global_acc = _partition_acceptance(acceptance, item.deliverable_id)
    applicable_acc = [*targeted_acc, *global_acc]
    opaque_required_by_acceptance = any(
        bool(a.get("required"))
        and (
            a.get("background") in {"white", "full_bleed"}
            or any(k in str(a.get("description") or "") for k in _OPAQUE_REQUIRED_KEYWORDS)
        )
        for a in applicable_acc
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
    items: Sequence[DeliverableImageInput],
    goal: str,
    acceptance: Sequence[dict[str, Any]],
    *,
    force_ocr: bool = False,
) -> bool:
    if force_ocr:
        return True
    if any(item.required_texts or item.forbidden_texts for item in items):
        return True
    if any(
        str(a.get("check_by") or "") == "ocr"
        or bool(a.get("expected_texts"))
        or bool(a.get("forbidden_texts"))
        for a in acceptance
    ):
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
    """按需运行带状态 OCR 检查与结构化文字/价格确定性比对。"""
    if not _should_run_ocr(items, goal, acceptance, force_ocr=force_ocr):
        return []

    deliverable_count = len(items)
    any_targeted_text = any(
        bool(item.required_texts or item.forbidden_texts) for item in items
    ) or any(
        bool(a.get("deliverable_ids"))
        and (
            bool(a.get("expected_texts"))
            or bool(a.get("forbidden_texts"))
            or str(a.get("check_by") or "") == "ocr"
        )
        for a in acceptance
    )

    evidences: list[DeliverableOCREvidence] = []
    for item in items:
        exp_texts, forb_texts = _resolve_text_constraints_for_deliverable(
            item,
            goal=goal,
            acceptance=acceptance,
            deliverable_count=deliverable_count,
            any_targeted_text=any_targeted_text,
        )
        if not item.image_bytes:
            evidences.append(
                DeliverableOCREvidence(
                    deliverable_id=item.deliverable_id,
                    artifact_ref=item.artifact_ref,
                    status="error",
                    error="缺少可读取的交付物图片字节",
                    expected_texts=exp_texts,
                    forbidden_texts=forb_texts,
                )
            )
            continue

        res = await asyncio.to_thread(ocr_fn, item.image_bytes)
        missing: list[str] = []
        present_forb: list[str] = []
        conflicts: list[str] = []
        if res.status in {"ok", "empty"} and (exp_texts or forb_texts):
            haystack = "".join(_normalize_ocr_text(t) for t in res.texts)
            for tok in exp_texts:
                if not _ocr_contains_token(haystack, tok):
                    missing.append(tok)
                    conflicts.append(f"ocr_required_text_missing:{tok}")
            for tok in forb_texts:
                if _ocr_contains_token(haystack, tok):
                    present_forb.append(tok)
                    conflicts.append(f"ocr_forbidden_text_present:{tok}")

        evidences.append(
            DeliverableOCREvidence(
                deliverable_id=item.deliverable_id,
                artifact_ref=item.artifact_ref,
                status=res.status,
                texts=list(res.texts),
                box_count=len(res.boxes),
                error=res.error,
                expected_texts=exp_texts,
                forbidden_texts=forb_texts,
                missing_texts=missing,
                present_forbidden_texts=present_forb,
                conflicts=conflicts,
            )
        )
    return evidences


def _verifier_tool_schema(
    specs: Sequence[ToolSpec], *, compare: bool = False
) -> list[dict[str, Any]]:
    tool_names = [spec.name for spec in specs]
    ratio_values = [ratio.value for ratio in Ratio]
    tools: list[dict[str, Any]] = [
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
    if compare:
        params = tools[0]["function"]["parameters"]
        params["properties"].update(
            {
                "preferred_version": {
                    "type": "string",
                    "enum": ["initial", "repaired"],
                    "description": "选一整套交付物。所有判定与逐项证据必须针对所选版本。",
                },
                "selection_reason": {"type": "string", "maxLength": 400},
            }
        )
        params["required"].extend(["preferred_version", "selection_reason"])
    return tools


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
            "expected_pixels": list(d.expected_pixels) if d.expected_pixels else None,
            "background_expectation": d.background_expectation,
            "required_texts": list(d.required_texts),
            "forbidden_texts": list(d.forbidden_texts),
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
    ]
    if request.draft_evidence is not None:
        draft = request.draft_evidence
        text_parts.append(
            _wrap_data(
                "initial_evidence",
                json.dumps(
                    {
                        "deterministic": [d.to_dict() for d in draft.checks],
                        "ocr": [o.to_dict() for o in draft.ocr],
                    },
                    ensure_ascii=False,
                ),
            )
        )
    if request.post_auth_replan:
        text_parts.append(
            _wrap_data(
                "authorization_update",
                "用户已同意追加修复授权并更新可用预算，请直接选择 verdict='repair' "
                "并给出完整可执行的 repair_steps、deliverable_updates 与 ref_remap。",
            )
        )
    text_parts.append(
        "请直接以 <user_goal> 与下方真实图片和客观证据为首要依据，"
        "调用 `submit_verification_verdict`。"
    )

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


def _build_guardrail_summary(
    *,
    effective_verdict: VerificationVerdict,
    model_verdict: VerificationVerdict,
    override_reasons: Sequence[str],
) -> str:
    joined = "；".join(dict.fromkeys(r for r in override_reasons if r))
    if model_verdict == "repair" and effective_verdict == "uncertain":
        return (
            f"已达有界自动修复上限（1 轮），未再次自动修复，已转为人工复核（未计入目标达成）："
            f"{joined or '请对比初稿与修复版后人工裁决'}。"
        )
    if effective_verdict == "reconfirm":
        return (
            f"服务端验收护栏已拦截模型判定（{model_verdict} -> reconfirm），"
            f"当前未计入目标达成，请确认后续处理：{joined or '存在客观检查未通过项'}。"
        )
    return (
        f"服务端验收护栏已拦截模型判定（{model_verdict} -> {effective_verdict}），"
        f"已转为人工复核（未计入目标达成）：{joined or '存在待核验或客观冲突项'}。"
    )


def _apply_verification_guardrails(
    parsed: RawVerificationVerdict,
    *,
    deliverables: Sequence[DeliverableImageInput],
    acceptance: Sequence[dict[str, Any]],
    det_checks: Sequence[DeterministicCheckResult],
    ocr_evidences: Sequence[DeliverableOCREvidence],
    verification_round: int,
) -> tuple[
    VerificationVerdict,
    str,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[str],
    list[str],
]:
    """服务端硬守卫：强制全量交付物覆盖、校验条目与引用合法性、拦截确定性/OCR 冲突并同步摘要。"""
    guardrail_notes: list[str] = []
    override_reasons: list[str] = []
    verdict: VerificationVerdict = parsed.verdict
    uncertain_points = list(parsed.uncertain_points)

    expected_deliv_ids = [d.deliverable_id for d in deliverables]
    expected_deliv_set = set(expected_deliv_ids)
    ocr_by_did = {o.deliverable_id: o for o in ocr_evidences}
    acc_by_cid = {str(a["id"]): a for a in acceptance}
    known_cids = set(acc_by_cid.keys())
    required_ids = {str(a["id"]) for a in acceptance if a.get("required")}

    structural_block = False

    # 1) 强制 deliverable_assessments 完整覆盖：拒绝未知 ID、重复 ID、空证据与遗漏
    deliv_by_id: dict[str, dict[str, Any]] = {}
    for d in parsed.deliverable_assessments:
        did = d.deliverable_id
        if did not in expected_deliv_set:
            structural_block = True
            guardrail_notes.append(f"unknown_deliverable_assessment:{did}")
            msg = f"验收结论包含未知交付物编号 {did}"
            uncertain_points.append(msg)
            override_reasons.append(msg)
            continue
        if did in deliv_by_id:
            structural_block = True
            guardrail_notes.append(f"duplicate_deliverable_assessment:{did}")
            msg = f"验收结论重复输出交付物 {did}"
            uncertain_points.append(msg)
            override_reasons.append(msg)
            deliv_by_id[did]["status"] = "uncertain"
            continue
        entry = d.model_dump(mode="json")
        if not str(entry.get("evidence") or "").strip():
            structural_block = True
            guardrail_notes.append(f"empty_deliverable_evidence:{did}")
            entry["status"] = "uncertain"
            msg = f"交付物 {did} 缺少有效验收证据"
            uncertain_points.append(msg)
            override_reasons.append(msg)
        deliv_by_id[did] = entry

    for did in expected_deliv_ids:
        if did not in deliv_by_id:
            structural_block = True
            guardrail_notes.append(f"missing_deliverable_assessment:{did}")
            msg = f"遗漏了交付物 {did} 的逐图验收结论"
            uncertain_points.append(msg)
            override_reasons.append(msg)
            deliv_by_id[did] = {
                "deliverable_id": did,
                "status": "uncertain",
                "evidence": "验收模型未输出该交付物的验收结论，服务端按保守原则标记为 uncertain。",
                "defects": ["missing_deliverable_assessment"],
            }

    # 2) 校验 criteria_results：拒绝未知/重复 ID、无效交付物引用、伪造 OCR 通过与遗漏必选条目
    criteria_out: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    for c in parsed.criteria_results:
        cid = str(c.criterion_id)
        if known_cids and cid not in known_cids:
            structural_block = True
            guardrail_notes.append(f"unknown_criterion_id:{cid}")
            msg = f"验收结论包含未知验收条目编号 {cid}"
            uncertain_points.append(msg)
            override_reasons.append(msg)
            continue
        if cid in seen_cids:
            structural_block = True
            guardrail_notes.append(f"duplicate_criterion_result:{cid}")
            msg = f"验收结论重复输出验收条目 {cid}"
            uncertain_points.append(msg)
            override_reasons.append(msg)
            continue
        seen_cids.add(cid)
        entry = c.model_dump(mode="json")
        ev_text = str(entry.get("evidence") or "").strip()
        if not ev_text:
            structural_block = True
            guardrail_notes.append(f"empty_criterion_evidence:{cid}")
            if entry["status"] == "pass":
                entry["status"] = "uncertain"
            msg = f"验收条目 {cid} 缺少有效证据"
            uncertain_points.append(msg)
            override_reasons.append(msg)

        ref_dids = [str(x).strip() for x in (entry.get("deliverable_ids") or []) if str(x).strip()]
        invalid_refs = [x for x in ref_dids if x not in expected_deliv_set]
        if invalid_refs:
            structural_block = True
            guardrail_notes.append(
                f"invalid_criterion_deliverable_ref:{cid}:{','.join(invalid_refs)}"
            )
            msg = f"验收条目 {cid} 引用了无效交付物编号 {', '.join(invalid_refs)}"
            uncertain_points.append(msg)
            override_reasons.append(msg)
            if entry["status"] == "pass":
                entry["status"] = "uncertain"
        elif len(ref_dids) != len(set(ref_dids)):
            structural_block = True
            guardrail_notes.append(f"duplicate_criterion_deliverable_ref:{cid}")
            msg = f"验收条目 {cid} 存在重复交付物引用"
            uncertain_points.append(msg)
            override_reasons.append(msg)
            if entry["status"] == "pass":
                entry["status"] = "uncertain"

        acc_spec = acc_by_cid.get(cid)
        bound_dids = [
            str(x).strip()
            for x in ((acc_spec or {}).get("deliverable_ids") or [])
            if str(x).strip()
        ]
        if acc_spec is not None and bound_dids:
            missing_bound = [did for did in bound_dids if did not in ref_dids]
            if missing_bound:
                structural_block = True
                guardrail_notes.append(
                    f"incomplete_criterion_evidence_coverage:{cid}:"
                    f"missing={','.join(missing_bound)}"
                )
                covered_text = "、".join(ref_dids) if ref_dids else "无"
                msg = (
                    f"验收条目 {cid} 绑定交付物 {', '.join(bound_dids)}，"
                    f"但验收结论仅提供了 {covered_text} 的证据，"
                    f"缺少 {', '.join(missing_bound)} 的验收证据"
                )
                uncertain_points.append(msg)
                override_reasons.append(msg)
                if entry["status"] == "pass":
                    entry["status"] = "uncertain"

        # 若 OCR 引擎未启用/不可用/异常，严禁模型在证据中声称 OCR 已通过
        if acc_spec and str(acc_spec.get("check_by") or "") == "ocr" and entry["status"] == "pass":
            target_dids = (
                ref_dids
                or [
                    str(x)
                    for x in (acc_spec.get("deliverable_ids") or [])
                    if str(x) in expected_deliv_set
                ]
                or expected_deliv_ids
            )
            unavailable_ocr = [
                did
                for did in target_dids
                if did in ocr_by_did
                and ocr_by_did[did].status in {"disabled", "unavailable", "error"}
            ]
            ev_low = ev_text.lower()
            if (
                unavailable_ocr
                and "ocr" in ev_low
                and not any(h in ev_low for h in _OCR_NEGATION_HINTS)
            ):
                structural_block = True
                guardrail_notes.append(f"invalid_ocr_evidence_claim:{cid}")
                entry["status"] = "uncertain"
                msg = f"验收条目 {cid} 在 OCR 不可用时声称 OCR 通过"
                uncertain_points.append(msg)
                override_reasons.append(msg)

        criteria_out.append(entry)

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
                    "deliverable_ids": list(acc.get("deliverable_ids") or []),
                }
            )
            msg = f"必选验收条目 {cid} 缺少明确结论：{acc.get('description')}"
            uncertain_points.append(msg)
            override_reasons.append(f"遗漏必选验收条目 {cid}")
            guardrail_notes.append(f"missing_required_criterion:{cid}")

    # 3) 确定性元数据硬失败 + OCR 明确冲突同步修正逐图/逐条状态，并阻止误判 pass
    hard_fail_items = [c for c in det_checks if c.hard_failures]
    ocr_conflict_items = [o for o in ocr_evidences if o.conflicts]

    for c in hard_fail_items:
        d_entry = deliv_by_id.get(c.deliverable_id)
        if d_entry is not None:
            if d_entry["status"] == "pass":
                d_entry["status"] = "fail"
            for hf in c.hard_failures:
                if hf not in d_entry["defects"]:
                    d_entry["defects"].append(hf)
            d_entry["evidence"] = (
                f"{d_entry['evidence']}（服务端确定性检查不通过：{', '.join(c.hard_failures)}）"
            )

    for o in ocr_conflict_items:
        d_entry = deliv_by_id.get(o.deliverable_id)
        if d_entry is not None:
            if d_entry["status"] == "pass":
                d_entry["status"] = "fail"
            for cf in o.conflicts:
                if cf not in d_entry["defects"]:
                    d_entry["defects"].append(cf)
            seen_txt = "、".join(o.texts) if o.texts else "（无文字）"
            d_entry["evidence"] = (
                f"{d_entry['evidence']}（服务端 OCR 冲突：识别到「{seen_txt}」，"
                f"冲突项 {', '.join(o.conflicts)}）"
            )

    ocr_conflict_dids = {o.deliverable_id for o in ocr_conflict_items}
    if ocr_conflict_dids:
        for entry in criteria_out:
            cid = str(entry["criterion_id"])
            acc_spec = acc_by_cid.get(cid)
            is_ocr_acc = bool(
                acc_spec
                and (
                    str(acc_spec.get("check_by") or "") == "ocr"
                    or acc_spec.get("expected_texts")
                    or acc_spec.get("forbidden_texts")
                )
            )
            bound_dids = (
                [str(x) for x in (acc_spec.get("deliverable_ids") or [])]
                if acc_spec
                else []
            ) or [str(x) for x in (entry.get("deliverable_ids") or [])]
            applies = (not bound_dids) or bool(set(bound_dids) & ocr_conflict_dids)
            if is_ocr_acc and applies and entry["status"] == "pass":
                entry["status"] = "fail"
                relevant = [
                    f"{o.deliverable_id}({','.join(o.conflicts)})"
                    for o in ocr_conflict_items
                    if not bound_dids or o.deliverable_id in bound_dids
                ]
                entry["evidence"] = (
                    f"{entry['evidence']}（服务端 OCR 确定性比对冲突：{'; '.join(relevant)}）"
                )

    if hard_fail_items and verdict == "pass":
        reasons = "; ".join(
            f"{c.deliverable_id}({','.join(c.hard_failures)})" for c in hard_fail_items
        )
        guardrail_notes.append(f"blocked_pass_due_to_hard_failures:{reasons}")
        verdict = "uncertain"
        msg = f"确定性检查发现硬性不达标：{reasons}"
        uncertain_points.append(msg)
        override_reasons.append(msg)

    if ocr_conflict_items and verdict == "pass":
        reasons = "; ".join(
            f"{o.deliverable_id}(识别={o.texts or ['空']}, 冲突={','.join(o.conflicts)})"
            for o in ocr_conflict_items
        )
        guardrail_notes.append(f"blocked_pass_due_to_ocr_conflict:{reasons}")
        verdict = "uncertain"
        msg = f"OCR 与视觉判断存在明确文字/价格冲突：{reasons}"
        uncertain_points.append(msg)
        override_reasons.append(msg)

    if structural_block and verdict == "pass":
        guardrail_notes.append("blocked_pass_due_to_incomplete_or_invalid_verification_output")
        verdict = "uncertain"

    deliv_out = [deliv_by_id[did] for did in expected_deliv_ids]

    # 4) 必选条目或任一交付物为 fail -> 禁止 pass
    req_failed = [
        c for c in criteria_out if c["criterion_id"] in required_ids and c["status"] == "fail"
    ]
    deliv_failed = [d for d in deliv_out if d["status"] == "fail"]
    if (req_failed or deliv_failed) and verdict == "pass":
        guardrail_notes.append("blocked_pass_due_to_failed_required_or_deliverable")
        verdict = "uncertain"
        override_reasons.append("存在未通过的必选验收条目或交付物")

    # 5) 存在必选 uncertain 或交付物 uncertain -> 禁止 pass，转 needs_human_review
    req_uncertain = [
        c for c in criteria_out if c["criterion_id"] in required_ids and c["status"] == "uncertain"
    ]
    deliv_uncertain = [d for d in deliv_out if d["status"] == "uncertain"]
    if (req_uncertain or deliv_uncertain) and verdict == "pass":
        guardrail_notes.append("downgraded_pass_to_uncertain_due_to_uncertain_items")
        verdict = "uncertain"
        override_reasons.append("存在未确认的必选验收条目或交付物")

    # 6) 第 2 轮复验（修复后）严格禁止再次自动 repair
    if verification_round >= 2 and verdict == "repair":
        guardrail_notes.append("blocked_second_round_auto_repair")
        verdict = "uncertain"
        msg = "已达有界自动修复上限（1 轮），请对比初稿与修复版后人工裁决"
        uncertain_points.append(f"{msg}。")
        override_reasons.append(msg)

    model_summary = parsed.summary.strip()
    if verdict != parsed.verdict:
        effective_summary = _build_guardrail_summary(
            effective_verdict=verdict,
            model_verdict=parsed.verdict,
            override_reasons=override_reasons,
        )
    else:
        effective_summary = model_summary

    return (
        verdict,
        effective_summary,
        criteria_out,
        deliv_out,
        uncertain_points,
        guardrail_notes,
    )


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
    deliv_count = len(request.deliverables)
    det_checks = [
        run_deterministic_check(
            item,
            goal=request.goal,
            acceptance=request.acceptance,
            deliverable_count=deliv_count,
        )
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
            model_summary="缺少可读取的最终交付物图片，无法完成验收。",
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
    draft = request.draft_evidence
    compare = (
        request.verification_round == 2
        and not request.post_auth_replan
        and draft is not None
        and len(request.initial_draft_images) == deliv_count
        and all(raw for _, raw in request.initial_draft_images)
        and [c.deliverable_id for c in draft.checks]
        == [d.deliverable_id for d in request.deliverables]
    )
    tool_schema = _verifier_tool_schema(specs, compare=compare)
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
            model_summary="",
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
            model_summary="",
            goal_direct_assessment="验收结构校验失败，无法确认是否达标。",
            verification_round=request.verification_round,
            deterministic_checks=[c.to_dict() for c in det_checks],
            ocr_evidence=[o.to_dict() for o in ocr_evidences],
            uncertain_points=[f"验收输出格式异常：{exc}"],
            guardrail_notes=["invalid_verifier_schema"],
            error=str(exc),
            usage=usage,
        )

    # A version is a server-owned set, never an arbitrary reference supplied by the model.
    reason = parsed.selection_reason.strip()
    preference = parsed.preferred_version
    # Objective regression alone can rank a candidate for review, never approve it.
    prefer_draft_for_review = (
        compare
        and draft is not None
        and not any(c.hard_failures for c in draft.checks)
        and not any(o.conflicts for o in draft.ocr)
        and (any(c.hard_failures for c in det_checks) or any(o.conflicts for o in ocr_evidences))
    )
    regression_reason = "修复版有明确的规格或文字冲突，建议优先复核初稿。"
    invalid_selection = (
        (not compare and preference is not None)
        or (compare and (not preference or not reason))
        or (preference == "initial" and parsed.verdict not in {"pass", "uncertain"})
    )
    if invalid_selection:
        return VerificationResult(
            verdict="uncertain",
            model_verdict=parsed.verdict,
            goal_achieved=False,
            summary=(
                regression_reason
                if prefer_draft_for_review
                else "复验未提供有效的整套版本选择及依据，已转人工复核。"
            ),
            model_summary=parsed.summary,
            goal_direct_assessment=parsed.goal_direct_assessment,
            verification_round=request.verification_round,
            deterministic_checks=[c.to_dict() for c in det_checks],
            ocr_evidence=[o.to_dict() for o in ocr_evidences],
            guardrail_notes=["invalid_version_selection"],
            recommended_version="initial" if prefer_draft_for_review else None,
            selection_reason=regression_reason if prefer_draft_for_review else "",
            usage=usage,
        )

    repaired_evidence = None
    if preference == "initial" and draft is not None:
        repaired_evidence = {
            "deterministic_checks": [c.to_dict() for c in det_checks],
            "ocr_evidence": [o.to_dict() for o in ocr_evidences],
        }
        det_checks, ocr_evidences = draft.checks, draft.ocr

    (
        effective_verdict,
        effective_summary,
        criteria_out,
        deliv_out,
        uncertain_points,
        guardrail_notes,
    ) = _apply_verification_guardrails(
        parsed,
        deliverables=request.deliverables,
        acceptance=request.acceptance,
        det_checks=det_checks,
        ocr_evidences=ocr_evidences,
        verification_round=request.verification_round,
    )

    if preference == "initial" and effective_verdict == "pass" and uncertain_points:
        effective_verdict = "uncertain"
        effective_summary = "初稿仍有待核实事项，已转人工复核。"
        guardrail_notes.append("unresolved_draft_uncertainty")
    if preference == "initial" and effective_verdict == "pass":
        effective_summary = f"已选用通过复验的初稿。{reason}"

    recommendation = None
    if effective_verdict == "uncertain":
        if prefer_draft_for_review and preference != "initial":
            recommendation, reason = "initial", regression_reason
        elif not any(c.hard_failures for c in det_checks) and not any(
            o.conflicts for o in ocr_evidences
        ):
            recommendation = preference

    return VerificationResult(
        verdict=effective_verdict,
        model_verdict=parsed.verdict,
        # 严格分离执行完成与业务验收通过：仅 pass 才计入 goal_achieved=True
        goal_achieved=(effective_verdict == "pass"),
        summary=effective_summary,
        model_summary=parsed.summary.strip(),
        goal_direct_assessment=parsed.goal_direct_assessment.strip(),
        verification_round=request.verification_round,
        criteria_results=criteria_out,
        deliverable_assessments=deliv_out,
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
        evaluated_version=preference,
        recommended_version=recommendation,
        selection_reason=reason if compare else "",
        repaired_evidence=repaired_evidence,
    )
