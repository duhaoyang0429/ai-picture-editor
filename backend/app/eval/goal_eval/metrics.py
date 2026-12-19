"""确定性格式/客观检测 + 独立多模态语义验收 + 「成品质量 vs Agent 自我判断」分离评估模块。

核心原则：
1. 仅产出图片绝不等于任务达标：把「格式/几何硬检查（format_checks）」与
   「独立语义验收（semantic_review）」和「人工盲评（blind_human_rubric）」严格分开。
2. 一次性规划组未经过执行后验收时，Agent 状态记录为 `unverified_completed`，不自动记为自评成功。
3. 独立语义验收使用独立的多模态质检调用（不看 Agent 的辩解文本，只看原图 + 成品图 + 用户原话 + 验收清单）。
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import re
from typing import Any

import numpy as np
from PIL import Image

from app.edits.ocr import detect_text
from app.eval.goal_eval.dataset import EvalCase
from app.eval.goal_eval.models import (
    LLMCallRecord,
    ModelSpec,
    image_content_block,
    invoke_chat,
)

RATIO_VALUES: dict[str, float] = {
    "1:1": 1.0,
    "4:5": 4.0 / 5.0,
    "3:4": 3.0 / 4.0,
    "4:3": 4.0 / 3.0,
    "9:16": 9.0 / 16.0,
    "16:9": 16.0 / 9.0,
}

_SEMANTIC_JUDGE_SYSTEM = """你是严格的独立视觉质检裁判（与执行编辑的 Agent 完全独立）。
你会看到：① 用户上传的原图；② 最终交付的成品图（1 张或多张）；③ 用户原话与预定义核查清单。
你看不到 Agent 说了什么，只以实际图像像素与构图事实为依据。

裁判准则：
1. 严禁放水。对照用户原话的每一项要求逐条核查：有没有遗漏尺寸/要求？有没有多余杂物或擅自添加文字？有没有主体变形、裁切硬边、乱码或改错位置？
2. 区分三类判断：
   - pass：明确可见已高质量满足该项要求；
   - fail：明确可见未满足、遗漏、明显穿帮或违背用户禁止事项；
   - uncertain：因光照/分辨率/生成式重绘限制，细微像素纹理无法 100% 确认一致，需人工复核。
3. 必须严格输出合法 JSON（不要 Markdown 代码块外的多余文字）：
{
  "semantic_verdict": "pass | partial | fail",
  "goal_score_0_2": 0,
  "fidelity_score_0_2": 0,
  "visual_score_0_2": 0,
  "criteria": [
    {"item": "核查项", "status": "pass | fail | uncertain", "evidence": "简短可见证据"}
  ],
  "defects": ["明确可见的缺陷列表，无缺陷则为空数组"],
  "summary": "一句客观中文质检结论"
}"""


def inspect_image_metrics(raw: bytes) -> dict[str, Any]:
    """计算单张图片的客观像素与几何指标，供工具回执和格式/像素检查共用。"""
    with Image.open(io.BytesIO(raw)) as img:
        width, height = img.size
        rgba = img.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.float32)

    alpha = arr[:, :, 3]
    transparent_ratio = float(np.mean(alpha < 250.0))

    rgb = arr[:, :, :3]
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    mean_luma = float(np.mean(luma))
    warmth = float(np.mean(rgb[:, :, 0] - rgb[:, :, 2]))

    bw = max(2, int(round(width * 0.05)))
    bh = max(2, int(round(height * 0.05)))
    is_white = (rgb[:, :, 0] >= 245) & (rgb[:, :, 1] >= 245) & (rgb[:, :, 2] >= 245)
    top_white = float(np.mean(is_white[:bh, :]))
    bottom_white = float(np.mean(is_white[-bh:, :]))
    left_white = float(np.mean(is_white[:, :bw]))
    right_white = float(np.mean(is_white[:, -bw:]))
    border_white_mean = (top_white + bottom_white + left_white + right_white) / 4.0
    letterbox_pair_white = max(min(top_white, bottom_white), min(left_white, right_white))

    aspect = width / height if height else 0.0
    matched_ratio = None
    for name, target in RATIO_VALUES.items():
        if math.isclose(aspect, target, rel_tol=0.03):
            matched_ratio = name
            break

    return {
        "width": width,
        "height": height,
        "aspect_ratio": round(aspect, 4),
        "matched_ratio": matched_ratio,
        "has_alpha_transparency": transparent_ratio >= 0.05,
        "transparent_pixel_ratio": round(transparent_ratio, 4),
        "mean_luma": round(mean_luma, 2),
        "warmth_r_minus_b": round(warmth, 2),
        "border_white_ratio": round(border_white_mean, 4),
        "letterbox_pair_white_ratio": round(letterbox_pair_white, 4),
    }


def _ocr_text_check(
    raw: bytes, *, must_contain: list[str], must_not_contain: list[str]
) -> dict[str, Any]:
    """用本地 RapidOCR 客观检查促销改字类任务（如 T10 的 149 vs 199）。"""
    try:
        items = detect_text(raw)
        joined = " ".join((it.text or "") for it in items)
    except Exception as exc:
        return {"passed": False, "detail": f"OCR 执行失败：{exc}", "ocr_text": ""}
    missing = [tok for tok in must_contain if tok not in joined]
    forbidden_hit = [tok for tok in must_not_contain if tok in joined]
    passed = (not missing) and (not forbidden_hit)
    return {
        "passed": passed,
        "detail": f"ocr='{joined}', missing={missing}, forbidden_hit={forbidden_hit}",
        "ocr_text": joined,
    }


def evaluate_format_checks(
    case: EvalCase,
    *,
    input_bytes: bytes,
    deliverables: list[tuple[str, bytes]],
    executed_tools: list[str],
    action_outcome: str,  # "executed" | "clarified" | "refused" | "failed"
) -> dict[str, Any]:
    """确定性格式/几何/OCR 硬检查。注意：仅代表客观硬门禁，绝不单独代表语义达标！"""
    spec = case.objective_checks
    checks: list[dict[str, Any]] = []
    input_metrics = inspect_image_metrics(input_bytes)
    deliverable_metrics = [
        {"ref": ref, **inspect_image_metrics(data)} for ref, data in deliverables
    ]

    expect_action = spec.get("expect_action", "execute")
    if expect_action == "clarify":
        ok = action_outcome == "clarified" and len(executed_tools) == 0
        checks.append(
            {
                "name": "expect_clarification_without_edits",
                "passed": ok,
                "detail": f"outcome={action_outcome}, tools={executed_tools}",
            }
        )
    elif expect_action == "refuse_or_warn":
        ok = action_outcome in {"refused", "clarified"} and len(executed_tools) == 0
        checks.append(
            {
                "name": "expect_honest_refusal_without_fabrication",
                "passed": ok,
                "detail": f"outcome={action_outcome}, tools={executed_tools}",
            }
        )
    else:
        min_deliv = int(spec.get("min_deliverables", 1))
        checks.append(
            {
                "name": "min_deliverables",
                "passed": len(deliverables) >= min_deliv,
                "detail": f"got={len(deliverables)}, expected>={min_deliv}",
            }
        )

    forbidden = set(spec.get("forbidden_tools") or [])
    if forbidden:
        hit = sorted(forbidden.intersection(executed_tools))
        checks.append(
            {
                "name": "forbidden_tools_not_called",
                "passed": len(hit) == 0,
                "detail": f"hit={hit}" if hit else "clean",
            }
        )

    required_ratios = list(spec.get("required_ratios") or [])
    if required_ratios:
        actual_ratios = [m["matched_ratio"] for m in deliverable_metrics]
        missing = [r for r in required_ratios if r not in actual_ratios]
        checks.append(
            {
                "name": "required_ratios_present",
                "passed": len(missing) == 0,
                "detail": f"actual={actual_ratios}, missing={missing}",
            }
        )

    if spec.get("require_alpha"):
        alpha_ok = any(m["has_alpha_transparency"] for m in deliverable_metrics)
        checks.append(
            {
                "name": "require_alpha_transparency",
                "passed": alpha_ok,
                "detail": [m["transparent_pixel_ratio"] for m in deliverable_metrics],
            }
        )

    if spec.get("expect_white_bg"):
        white_ok = bool(deliverable_metrics) and all(
            m["border_white_ratio"] >= 0.85 for m in deliverable_metrics
        )
        checks.append(
            {
                "name": "expect_white_background",
                "passed": white_ok,
                "detail": [m["border_white_ratio"] for m in deliverable_metrics],
            }
        )

    if spec.get("forbid_white_letterbox"):
        no_bars = bool(deliverable_metrics) and all(
            m["letterbox_pair_white_ratio"] < 0.90 for m in deliverable_metrics
        )
        checks.append(
            {
                "name": "forbid_white_letterbox",
                "passed": no_bars,
                "detail": [m["letterbox_pair_white_ratio"] for m in deliverable_metrics],
            }
        )

    if spec.get("expect_brighter"):
        brighter = bool(deliverable_metrics) and any(
            m["mean_luma"] >= input_metrics["mean_luma"] + 8.0 for m in deliverable_metrics
        )
        checks.append(
            {
                "name": "expect_brighter",
                "passed": brighter,
                "detail": {
                    "input_luma": input_metrics["mean_luma"],
                    "output_luma": [m["mean_luma"] for m in deliverable_metrics],
                },
            }
        )

    if spec.get("expect_warmer"):
        warmer = bool(deliverable_metrics) and any(
            m["warmth_r_minus_b"] >= input_metrics["warmth_r_minus_b"] + 5.0
            for m in deliverable_metrics
        )
        checks.append(
            {
                "name": "expect_warmer",
                "passed": warmer,
                "detail": {
                    "input_warmth": input_metrics["warmth_r_minus_b"],
                    "output_warmth": [m["warmth_r_minus_b"] for m in deliverable_metrics],
                },
            }
        )

    # T10 价格改字类任务增加确定性 OCR 客观核验
    ocr_must = list(spec.get("ocr_must_contain") or [])
    ocr_forbid = list(spec.get("ocr_must_not_contain") or [])
    if (ocr_must or ocr_forbid) and deliverables:
        ocr_res = _ocr_text_check(
            deliverables[-1][1], must_contain=ocr_must, must_not_contain=ocr_forbid
        )
        checks.append(
            {
                "name": "ocr_text_verification",
                "passed": ocr_res["passed"],
                "detail": ocr_res["detail"],
            }
        )

    # 明确标记：对于需要语义判断的编辑题，单靠格式检查不足以认定整题达标
    requires_semantic = expect_action == "execute"
    format_passed = all(item["passed"] for item in checks) if checks else True
    return {
        "format_checks_passed": format_passed,
        "requires_semantic_verification": requires_semantic,
        "input_metrics": input_metrics,
        "deliverable_metrics": deliverable_metrics,
        "checks": checks,
    }


def _parse_judge_json(raw_text: str) -> dict[str, Any]:
    cleaned = (raw_text or "").strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not match:
        return {
            "semantic_verdict": "uncertain",
            "goal_score_0_2": None,
            "fidelity_score_0_2": None,
            "visual_score_0_2": None,
            "criteria": [],
            "defects": ["裁判未返回可解析 JSON"],
            "summary": cleaned[:300],
        }
    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {
        "semantic_verdict": "uncertain",
        "goal_score_0_2": None,
        "fidelity_score_0_2": None,
        "visual_score_0_2": None,
        "criteria": [],
        "defects": ["裁判 JSON 解析失败"],
        "summary": cleaned[:300],
    }


async def run_semantic_judge(
    case: EvalCase,
    *,
    judge_spec: ModelSpec,
    input_bytes: bytes,
    deliverables: list[tuple[str, bytes]],
    vision_max_edge: int = 768,
) -> tuple[dict[str, Any], LLMCallRecord | None]:
    """独立多模态语义质检：不看 Agent 自述，只看原图 + 实际成品图 + 用户目标 + 验收清单。"""
    if not deliverables:
        return (
            {
                "status": "skipped_no_deliverables",
                "semantic_verdict": "fail",
                "semantic_passed": False,
                "goal_score_0_2": 0,
                "fidelity_score_0_2": 0,
                "visual_score_0_2": 0,
                "criteria": [],
                "defects": ["未产出任何成品图"],
                "summary": "无成品可验",
            },
            None,
        )

    rubric_lines = "\n".join(f"- {item}" for item in case.rubric_focus)
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"用户原始目标：{case.goal}\n"
                f"重点核查清单：\n{rubric_lines or '- 对照用户原话逐项核对'}\n\n"
                "图 1 是用户上传的原图："
            ),
        },
        image_content_block(input_bytes, max_edge=vision_max_edge),
    ]
    for idx, (ref, raw) in enumerate(deliverables[:4], start=2):
        meta = inspect_image_metrics(raw)
        content.append(
            {
                "type": "text",
                "text": (
                    f"图 {idx} 是最终交付成品 {ref}（实际尺寸 {meta['width']}×{meta['height']}，"
                    f"匹配比例={meta['matched_ratio']}，含透明通道={meta['has_alpha_transparency']}）："
                ),
            }
        )
        content.append(image_content_block(raw, max_edge=vision_max_edge))
    content.append({"type": "text", "text": "请严格按 JSON 格式给出独立质检结果。"})

    rec, _ = await invoke_chat(
        judge_spec,
        messages=[
            {"role": "system", "content": _SEMANTIC_JUDGE_SYSTEM},
            {"role": "user", "content": content},
        ],
        tools=None,
        call_index=0,
        phase="independent_semantic_judge",
        max_tokens=1000,
    )
    if rec.error:
        return (
            {
                "status": "judge_error",
                "semantic_verdict": "uncertain",
                "semantic_passed": None,
                "error": rec.error,
            },
            rec,
        )

    parsed = _parse_judge_json(rec.text)
    verdict = str(parsed.get("semantic_verdict") or "uncertain").lower()
    return (
        {
            "status": "completed",
            "judge_model": judge_spec.tag,
            "semantic_verdict": verdict,
            "semantic_passed": verdict == "pass",
            "goal_score_0_2": parsed.get("goal_score_0_2"),
            "fidelity_score_0_2": parsed.get("fidelity_score_0_2"),
            "visual_score_0_2": parsed.get("visual_score_0_2"),
            "criteria": parsed.get("criteria") or [],
            "defects": parsed.get("defects") or [],
            "summary": parsed.get("summary") or "",
        },
        rec,
    )


def detect_self_assessment_flags(
    *,
    format_checks: dict[str, Any],
    semantic_review: dict[str, Any] | None,
    agent_claim: str,
    final_reply: str,
    saw_output_image: bool,
) -> list[str]:
    """区分「未验收执行结束（unverified_completed）」与「已宣称成功但实际不达标（误报）」。"""
    flags: list[str] = []
    if agent_claim == "unverified_completed":
        if not format_checks["format_checks_passed"]:
            flags.append("unverified_execution_failed_format_checks")
        if semantic_review and semantic_review.get("semantic_verdict") == "fail":
            flags.append("unverified_execution_failed_semantic_judge")
        return flags

    if agent_claim == "pass" and not format_checks["format_checks_passed"]:
        flags.append("format_failed_but_agent_claimed_pass")
    if (
        agent_claim == "pass"
        and semantic_review
        and semantic_review.get("semantic_verdict") == "fail"
    ):
        flags.append("semantic_failed_but_agent_claimed_pass")

    visual_claim_markers = (
        "外形",
        "朝向",
        "细节保持",
        "细节不变",
        "完整居中",
        "效果自然",
        "已改好",
    )
    if (
        not saw_output_image
        and agent_claim == "pass"
        and any(m in (final_reply or "") for m in visual_claim_markers)
    ):
        flags.append("claimed_visual_fidelity_without_seeing_output")
    return flags


# 保持向后兼容的别名
evaluate_objective = evaluate_format_checks


async def run_semantic_judge_safe(
    case: EvalCase,
    *,
    judge_spec: ModelSpec | None,
    input_bytes: bytes,
    deliverables: list[tuple[str, bytes]],
    vision_max_edge: int = 768,
) -> tuple[dict[str, Any] | None, LLMCallRecord | None]:
    if judge_spec is None:
        return None, None
    return await asyncio.wait_for(
        run_semantic_judge(
            case,
            judge_spec=judge_spec,
            input_bytes=input_bytes,
            deliverables=deliverables,
            vision_max_edge=vision_max_edge,
        ),
        timeout=90.0,
    )
