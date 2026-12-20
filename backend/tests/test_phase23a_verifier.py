"""Phase 2.3A 离线单测：带状态 OCR、上下文感知确定性检查、独立上下文多模态验收与服务端硬守卫。"""

from __future__ import annotations

import io
from typing import Any

import pytest
from PIL import Image

from app.agent.multimodal_planner import MultimodalModelResponse, MultimodalPlannerUnavailable
from app.agent.multimodal_verifier import (
    DeliverableImageInput,
    VerificationRequest,
    run_deterministic_check,
    verify_multimodal,
)
from app.config import get_settings
from app.edits.ocr import OCRResult, TextBox, detect_text, detect_text_with_status
from app.prompts import MULTIMODAL_VERIFIER_SYSTEM, manifest, prompt_of


def _png(size: tuple[int, int] = (512, 512), color=(240, 230, 220, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _semi_transparent_png(size: tuple[int, int] = (512, 512)) -> bytes:
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    for x in range(180, 330):
        for y in range(180, 330):
            img.putpixel((x, y), (220, 90, 70, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _white_border_png(size: tuple[int, int] = (540, 960)) -> bytes:
    img = Image.new("RGBA", size, (255, 255, 255, 255))
    for x in range(100, 440):
        for y in range(250, 710):
            img.putpixel((x, y), (180, 110, 80, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _verdict_resp(payload: dict[str, Any]) -> MultimodalModelResponse:
    return MultimodalModelResponse(
        tool_calls=[{"id": "call_v", "name": "submit_verification_verdict", "args": payload}],
        prompt_tokens=2000,
        completion_tokens=280,
        total_tokens=2280,
    )


def test_verifier_prompt_registered_without_touching_legacy_planner():
    assert prompt_of("multimodal.verifier") is MULTIMODAL_VERIFIER_SYSTEM
    assert set(manifest("planner.")) == {"planner.system", "planner.repair", "planner.revise"}
    assert "multimodal.verifier" in manifest("multimodal.")


def test_stateful_ocr_distinguishes_disabled_unavailable_error_empty_and_ok(
    monkeypatch: pytest.MonkeyPatch,
):
    from app.edits import ocr as ocr_mod

    settings = get_settings()
    raw = _png()

    # 1) disabled
    monkeypatch.setattr(settings, "ocr_provider", "none")
    r_dis = detect_text_with_status(raw)
    assert r_dis.status == "disabled"
    assert detect_text(raw) == []

    # 2) unavailable (ImportError)
    monkeypatch.setattr(settings, "ocr_provider", "auto")
    monkeypatch.setattr(
        ocr_mod, "_rapidocr", lambda b: (_ for _ in ()).throw(ImportError("no rapidocr"))
    )
    r_unavail = detect_text_with_status(raw)
    assert r_unavail.status == "unavailable"
    assert detect_text(raw) == []

    # 3) error (runtime exception)
    monkeypatch.setattr(
        ocr_mod, "_rapidocr", lambda b: (_ for _ in ()).throw(RuntimeError("decode err"))
    )
    r_err = detect_text_with_status(raw)
    assert r_err.status == "error"

    # 4) empty (ran cleanly, genuinely no text)
    monkeypatch.setattr(ocr_mod, "_rapidocr", lambda b: [])
    r_empty = detect_text_with_status(raw)
    assert r_empty.status == "empty" and r_empty.texts == []

    # 5) ok
    monkeypatch.setattr(
        ocr_mod, "_rapidocr", lambda b: [TextBox(text="¥149", x=10, y=10, width=80, height=30)]
    )
    r_ok = detect_text_with_status(raw)
    assert r_ok.status == "ok" and r_ok.texts == ["¥149"]
    assert len(detect_text(raw)) == 1


def test_deterministic_checks_are_context_aware_for_bg_transparency_and_size():
    # 1) 透明抠图任务：高透明度正常通过，绝不被 20% 透明规则误杀
    cutout = DeliverableImageInput(
        deliverable_id="d1",
        artifact_ref="step:s1",
        description="透明背景 PNG 抠图",
        declared_ratio="1:1",
        image_bytes=_semi_transparent_png((512, 512)),
        source_tool="remove_background",
    )
    res_cutout = run_deterministic_check(cutout, goal="帮我抠图输出透明背景 PNG", acceptance=[])
    assert res_cutout.background_expectation == "transparent"
    assert res_cutout.hard_failures == []
    assert res_cutout.anomaly_signals == []

    # 2) 未指定背景且无不透明硬约束：20% 透明作为 anomaly_signal，不盲目一刀切硬判
    unspecified = DeliverableImageInput(
        deliverable_id="d1",
        artifact_ref="step:s1",
        description="编辑后主体图",
        declared_ratio="1:1",
        image_bytes=_semi_transparent_png((512, 512)),
        source_tool="replace_region",
    )
    res_unspec = run_deterministic_check(unspecified, goal="把商品换个颜色", acceptance=[])
    assert res_unspec.background_expectation == "unspecified"
    assert res_unspec.hard_failures == []
    assert any(s.startswith("high_transparency_signal:") for s in res_unspec.anomaly_signals)

    # 3) 明确铺满无白边需求：白边产生 white_border_signal，高透明升级为 hard_failure
    full_bleed = DeliverableImageInput(
        deliverable_id="d1",
        artifact_ref="step:s1",
        description="9:16 竖屏壁纸",
        declared_ratio="9:16",
        image_bytes=_white_border_png((540, 960)),
        source_tool="expand_canvas",
    )
    res_fb = run_deterministic_check(
        full_bleed, goal="输出 9:16 铺满无白边竖屏壁纸", acceptance=[]
    )
    assert res_fb.background_expectation == "full_bleed"
    assert res_fb.hard_failures == []
    assert any(s.startswith("white_border_signal:") for s in res_fb.anomaly_signals)

    # 4) 精确像素尺寸需求 vs 近似比例需求
    exact_item = DeliverableImageInput(
        deliverable_id="d1",
        artifact_ref="step:s1",
        description="1080×1920 竖屏海报",
        declared_ratio="9:16",
        image_bytes=_png((540, 960)),
        source_tool="expand_canvas",
    )
    res_exact = run_deterministic_check(
        exact_item, goal="输出精确 1080×1920 竖屏海报", acceptance=[]
    )
    assert res_exact.size_precision == "exact_pixels"
    assert any(f.startswith("exact_size_mismatch:") for f in res_exact.hard_failures)

    # 近似比例任务：540×960 符合 9:16
    ratio_item = DeliverableImageInput(
        deliverable_id="d1",
        artifact_ref="step:s1",
        description="9:16 竖屏壁纸",
        declared_ratio="9:16",
        image_bytes=_png((540, 960)),
        source_tool="expand_canvas",
    )
    res_ratio = run_deterministic_check(ratio_item, goal="给我一张 9:16 竖屏壁纸", acceptance=[])
    assert res_ratio.size_precision == "ratio_only"
    assert res_ratio.hard_failures == []


async def test_verifier_guardrails_block_false_pass_and_enforce_second_round_cap():
    # 1) 硬失败（比例不符）时即使模型误判 pass，服务端硬守卫也拦截且 goal_achieved=False
    bad_ratio_req = VerificationRequest(
        goal="输出 9:16 竖屏壁纸",
        deliverables=[
            DeliverableImageInput(
                deliverable_id="d1",
                artifact_ref="step:s1",
                description="9:16 壁纸",
                declared_ratio="9:16",
                image_bytes=_png((512, 512)),  # 实际 1:1！
                source_tool="expand_canvas",
            )
        ],
        acceptance=[
            {"id": "c1", "description": "9:16 竖图", "required": True, "check_by": "metadata"}
        ],
        baseline_image=("原图", _png((512, 512))),
        verification_round=1,
    )

    async def naive_pass_client(messages, tools, tool_choice):
        return _verdict_resp(
            {
                "verdict": "pass",
                "summary": "看着不错",
                "goal_direct_assessment": "通过",
                "criteria_results": [
                    {"criterion_id": "c1", "status": "pass", "evidence": "ok"}
                ],
                "deliverable_assessments": [
                    {"deliverable_id": "d1", "status": "pass", "evidence": "ok"}
                ],
            }
        )

    res_blocked = await verify_multimodal(bad_ratio_req, model_client=naive_pass_client)
    assert res_blocked.model_verdict == "pass"
    assert res_blocked.verdict != "pass"
    assert res_blocked.goal_achieved is False
    assert any("ratio_mismatch" in n for n in res_blocked.guardrail_notes)

    # 2) 模型遗漏 required=True 条目 -> 服务端自动补标 uncertain 并降级，goal_achieved=False
    good_req = VerificationRequest(
        goal="改成夏日室内阳光图，保留价格 ¥149",
        deliverables=[
            DeliverableImageInput(
                deliverable_id="d1",
                artifact_ref="step:s1",
                description="1:1 成品",
                declared_ratio="1:1",
                image_bytes=_png((512, 512)),
                source_tool="replace_background",
            )
        ],
        acceptance=[
            {"id": "c1", "description": "夏日阳光氛围", "required": True, "check_by": "visual"},
            {"id": "c2", "description": "价格 ¥149 清晰准确", "required": True, "check_by": "ocr"},
        ],
        verification_round=1,
    )

    async def missing_c2_client(messages, tools, tool_choice):
        return _verdict_resp(
            {
                "verdict": "pass",
                "summary": "氛围不错",
                "goal_direct_assessment": "氛围达标",
                "criteria_results": [
                    {"criterion_id": "c1", "status": "pass", "evidence": "阳光自然"}
                ],
                "deliverable_assessments": [
                    {"deliverable_id": "d1", "status": "pass", "evidence": "主体完整"}
                ],
            }
        )

    res_unc = await verify_multimodal(
        good_req,
        model_client=missing_c2_client,
        ocr_fn=lambda b: OCRResult(status="ok", texts=["¥149"]),
    )
    assert res_unc.verdict == "uncertain"
    assert res_unc.goal_achieved is False
    assert any(
        c["criterion_id"] == "c2" and c["status"] == "uncertain"
        for c in res_unc.criteria_results
    )
    assert res_unc.ocr_evidence[0]["status"] == "ok"
    assert res_unc.ocr_evidence[0]["texts"] == ["¥149"]

    # 3) 第 2 轮复验时模型仍返回 repair -> 严格封顶禁止再修，降级为 uncertain 且清空 repair_steps
    round2_req = VerificationRequest(
        goal="改成夏日室内阳光图",
        deliverables=good_req.deliverables,
        acceptance=[good_req.acceptance[0]],
        initial_draft_images=[("初稿 d1", _png((512, 512)))],
        verification_round=2,
    )

    async def retry_forever_client(messages, tools, tool_choice):
        return _verdict_resp(
            {
                "verdict": "repair",
                "summary": "想再修一次",
                "goal_direct_assessment": "仍有小瑕疵",
                "criteria_results": [
                    {"criterion_id": "c1", "status": "fail", "evidence": "偏暗"}
                ],
                "deliverable_assessments": [
                    {"deliverable_id": "d1", "status": "fail", "evidence": "偏暗"}
                ],
                "repair_steps": [{"tool": "adjust_image", "params": {"brightness": 0.2}}],
            }
        )

    res_r2 = await verify_multimodal(round2_req, model_client=retry_forever_client)
    assert res_r2.verdict == "uncertain"
    assert res_r2.goal_achieved is False
    assert res_r2.repair_steps == []
    assert "blocked_second_round_auto_repair" in res_r2.guardrail_notes


async def test_verifier_passes_cleanly_and_blocks_text_only_provider():
    captured: list[dict[str, Any]] = []
    req = VerificationRequest(
        goal="帮我把画布裁成 4:5 并加标题",
        deliverables=[
            DeliverableImageInput(
                deliverable_id="d1",
                artifact_ref="canvas",
                description="裁剪并加字后的画布",
                declared_ratio="4:5",
                image_bytes=_png((800, 1000)),
                source_tool="set_layer_text",
                is_canvas_snapshot=True,
            )
        ],
        acceptance=[
            {"id": "c1", "description": "画幅 4:5", "required": True, "check_by": "metadata"}
        ],
        baseline_image=("原图", _png((1000, 1000))),
    )

    async def pass_client(messages, tools, tool_choice):
        captured.extend(messages)
        return _verdict_resp(
            {
                "verdict": "pass",
                "summary": "导出渲染画布快照符合 4:5 比例且文字清晰。",
                "goal_direct_assessment": "完整满足用户裁剪并加标题要求。",
                "criteria_results": [
                    {"criterion_id": "c1", "status": "pass", "evidence": "800x1000 即 4:5"}
                ],
                "deliverable_assessments": [
                    {"deliverable_id": "d1", "status": "pass", "evidence": "渲染完整"}
                ],
            }
        )

    res = await verify_multimodal(req, model_client=pass_client)
    assert res.verdict == "pass"
    assert res.goal_achieved is True
    blocks = captured[-1]["content"]
    assert any("导出渲染画布快照" in str(b.get("text") or "") for b in blocks)
    assert any("<user_goal>" in str(b.get("text") or "") for b in blocks)

    with pytest.raises(MultimodalPlannerUnavailable):
        await verify_multimodal(req, provider="deepseek", model="deepseek-chat")
