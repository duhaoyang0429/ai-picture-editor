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


async def test_ocr_conflict_blocks_hallucinated_pass_and_rewrites_summary():
    """修复 1 & 3：OCR 检出旧价 ￥199 且缺失 ¥149 时，拦截模型误判 pass 并同步修正 summary。"""
    req = VerificationRequest(
        goal="把这张促销图里的价格 ¥199 改成 ¥149，商品和整体版式背景都不要变。",
        deliverables=[
            DeliverableImageInput(
                deliverable_id="d1",
                artifact_ref="step:s1",
                description="价格修改后的促销图",
                declared_ratio="1:1",
                image_bytes=_png((1080, 1080)),
                source_tool="replace_region",
                required_texts=("¥149",),
                forbidden_texts=("¥199",),
            )
        ],
        acceptance=[
            {
                "id": "c1",
                "description": "价格已改为 ¥149 且无旧价 ¥199",
                "required": True,
                "check_by": "ocr",
                "deliverable_ids": ["d1"],
                "expected_texts": ["¥149"],
                "forbidden_texts": ["¥199"],
            }
        ],
        verification_round=1,
    )

    async def hallucinating_pass_client(messages, tools, tool_choice):
        return _verdict_resp(
            {
                "verdict": "pass",
                "summary": "价格已改为 ¥149，全部达标。",
                "goal_direct_assessment": "全部达标。",
                "criteria_results": [
                    {
                        "criterion_id": "c1",
                        "status": "pass",
                        "evidence": "视觉上看价格是 ¥149",
                        "deliverable_ids": ["d1"],
                    }
                ],
                "deliverable_assessments": [
                    {"deliverable_id": "d1", "status": "pass", "evidence": "全部达标"}
                ],
            }
        )

    res = await verify_multimodal(
        req,
        model_client=hallucinating_pass_client,
        ocr_fn=lambda b: OCRResult(status="ok", texts=["限时特惠￥199"]),
    )
    assert res.model_verdict == "pass"
    assert res.verdict == "uncertain"
    assert res.goal_achieved is False
    assert res.ocr_evidence[0]["missing_texts"] == ["¥149"]
    assert res.ocr_evidence[0]["present_forbidden_texts"] == ["¥199"]
    assert any(n.startswith("blocked_pass_due_to_ocr_conflict:") for n in res.guardrail_notes)
    # 摘要必须同步修正，绝不可残留“全部达标”矛盾文案，同时保留原始模型摘要用于审计
    assert "全部达标" not in res.summary
    assert "未计入目标达成" in res.summary
    assert res.model_summary == "价格已改为 ¥149，全部达标。"
    # 逐图与逐条结论同步降级为 fail，无内部自相矛盾
    assert res.deliverable_assessments[0]["status"] == "fail"
    assert res.criteria_results[0]["status"] == "fail"


async def test_ocr_conflict_with_real_t10_original_image_if_present(
    monkeypatch: pytest.MonkeyPatch,
):
    """若本机存在真实 T10 原图且 RapidOCR 可用，端到端复现真实 OCR 拦截模型误判 pass。"""
    from pathlib import Path

    t10_path = (
        Path(__file__).resolve().parents[2]
        / ".data"
        / "goal-eval"
        / "assets"
        / "T10_price_poster.png"
    )
    if not t10_path.exists():
        pytest.skip("本机无 .data/goal-eval/assets/T10_price_poster.png")

    monkeypatch.setattr(get_settings(), "ocr_provider", "auto")
    raw = t10_path.read_bytes()
    ocr_probe = detect_text_with_status(raw)
    if ocr_probe.status != "ok":
        pytest.skip(f"当前环境 RapidOCR 不可用：{ocr_probe.status}")

    req = VerificationRequest(
        goal="把这张促销图里的价格 ¥199 改成 ¥149，商品和整体版式背景都不要变。",
        deliverables=[
            DeliverableImageInput(
                deliverable_id="d1",
                artifact_ref="step:s1",
                description="修改价格后的促销图",
                declared_ratio="1:1",
                image_bytes=raw,
                source_tool="replace_region",
            )
        ],
        acceptance=[
            {"id": "c1", "description": "价格显示 ¥149", "required": True, "check_by": "ocr"}
        ],
        verification_round=1,
    )

    async def hallucinating_pass_client(messages, tools, tool_choice):
        return _verdict_resp(
            {
                "verdict": "pass",
                "summary": "价格已改为 ¥149，全部达标。",
                "goal_direct_assessment": "通过",
                "criteria_results": [
                    {"criterion_id": "c1", "status": "pass", "evidence": "看到 ¥149"}
                ],
                "deliverable_assessments": [
                    {"deliverable_id": "d1", "status": "pass", "evidence": "通过"}
                ],
            }
        )

    res = await verify_multimodal(req, model_client=hallucinating_pass_client)
    assert res.verdict == "uncertain"
    assert res.goal_achieved is False
    assert any("199" in t for t in res.ocr_evidence[0]["texts"])
    assert "¥149" in res.ocr_evidence[0]["missing_texts"]
    assert "¥199" in res.ocr_evidence[0]["present_forbidden_texts"]
    assert "全部达标" not in res.summary


async def test_verifier_enforces_complete_deliverable_coverage_and_valid_references():
    """修复 2：拒绝遗漏交付物、重复 ID、未知 ID、无效证据引用与 OCR 不可用伪造通过。"""
    req = VerificationRequest(
        goal="输出方图和 9:16 竖图两张夏日饮品图",
        deliverables=[
            DeliverableImageInput(
                deliverable_id="d1",
                artifact_ref="step:s1",
                description="1:1 方图",
                declared_ratio="1:1",
                image_bytes=_png((512, 512)),
                source_tool="replace_background",
            ),
            DeliverableImageInput(
                deliverable_id="d2",
                artifact_ref="step:s2",
                description="9:16 竖图",
                declared_ratio="9:16",
                image_bytes=_png((540, 960)),
                source_tool="expand_canvas",
            ),
        ],
        acceptance=[
            {
                "id": "c1",
                "description": "两张尺寸比例准确",
                "required": True,
                "check_by": "metadata",
            }
        ],
        verification_round=1,
    )

    # Case A: 只输出 d1、遗漏 d2
    async def only_d1_client(messages, tools, tool_choice):
        return _verdict_resp(
            {
                "verdict": "pass",
                "summary": "全部达标。",
                "goal_direct_assessment": "达标",
                "criteria_results": [
                    {
                        "criterion_id": "c1",
                        "status": "pass",
                        "evidence": "尺寸匹配",
                        "deliverable_ids": ["d1", "d2"],
                    }
                ],
                "deliverable_assessments": [
                    {"deliverable_id": "d1", "status": "pass", "evidence": "方图达标"}
                ],
            }
        )

    res_missing = await verify_multimodal(req, model_client=only_d1_client)
    assert res_missing.verdict == "uncertain"
    assert res_missing.goal_achieved is False
    assert "missing_deliverable_assessment:d2" in res_missing.guardrail_notes
    assert len(res_missing.deliverable_assessments) == 2
    assert res_missing.deliverable_assessments[1]["deliverable_id"] == "d2"
    assert res_missing.deliverable_assessments[1]["status"] == "uncertain"
    assert "全部达标" not in res_missing.summary

    # Case B: 重复 d1、未知 d9、无效 criteria deliverable_ids 引用 d99、未知条目 c9
    async def bad_refs_client(messages, tools, tool_choice):
        return _verdict_resp(
            {
                "verdict": "pass",
                "summary": "全部达标。",
                "goal_direct_assessment": "达标",
                "criteria_results": [
                    {
                        "criterion_id": "c1",
                        "status": "pass",
                        "evidence": "ok",
                        "deliverable_ids": ["d1", "d99"],
                    },
                    {
                        "criterion_id": "c9",
                        "status": "pass",
                        "evidence": "编造条目",
                        "deliverable_ids": ["d1"],
                    },
                ],
                "deliverable_assessments": [
                    {"deliverable_id": "d1", "status": "pass", "evidence": "ok"},
                    {"deliverable_id": "d1", "status": "pass", "evidence": "dup"},
                    {"deliverable_id": "d2", "status": "pass", "evidence": "ok"},
                    {"deliverable_id": "d9", "status": "pass", "evidence": "ghost"},
                ],
            }
        )

    res_bad = await verify_multimodal(req, model_client=bad_refs_client)
    assert res_bad.verdict == "uncertain"
    assert res_bad.goal_achieved is False
    assert "duplicate_deliverable_assessment:d1" in res_bad.guardrail_notes
    assert "unknown_deliverable_assessment:d9" in res_bad.guardrail_notes
    assert "unknown_criterion_id:c9" in res_bad.guardrail_notes
    assert "invalid_criterion_deliverable_ref:c1:d99" in res_bad.guardrail_notes
    assert {d["deliverable_id"] for d in res_bad.deliverable_assessments} == {"d1", "d2"}


async def test_multi_deliverable_constraints_bind_per_deliverable_and_global_cleanly():
    """修复 4：多尺寸/异背景/异文字任务按 deliverable_id 绑定，不把首个像素尺寸误套全部图。"""
    goal = "做一张 800x800 白底方图和一张 9:16 铺满竖屏海报，都保留品牌词“星河”"
    d1 = DeliverableImageInput(
        deliverable_id="d1",
        artifact_ref="step:s1",
        description="白底主图",
        declared_ratio="1:1",
        image_bytes=_png((800, 800), (255, 255, 255, 255)),
        source_tool="prepare_delivery_sizes",
        expected_pixels=(800, 800),
        background_expectation="white",
        required_texts=("¥99",),
    )
    d2 = DeliverableImageInput(
        deliverable_id="d2",
        artifact_ref="step:s2",
        description="9:16 铺满海报",
        declared_ratio="9:16",
        image_bytes=_png((540, 960), (120, 160, 200, 255)),
        source_tool="expand_canvas",
        background_expectation="full_bleed",
    )
    acceptance = [
        {
            "id": "c1",
            "description": "d1 尺寸精确 800x800",
            "required": True,
            "check_by": "metadata",
            "deliverable_ids": ["d1"],
            "expected_width": 800,
            "expected_height": 800,
        },
        {
            "id": "c2",
            "description": "全局保留品牌词星河",
            "required": True,
            "check_by": "ocr",
            "deliverable_ids": [],
            "expected_texts": ["星河"],
        },
    ]

    # d1 精确匹配 800x800 + white；d2 保持 ratio_only (9:16) + full_bleed，不受 800x800 污染
    chk1 = run_deterministic_check(d1, goal=goal, acceptance=acceptance, deliverable_count=2)
    chk2 = run_deterministic_check(d2, goal=goal, acceptance=acceptance, deliverable_count=2)
    assert chk1.size_precision == "exact_pixels"
    assert chk1.expected_pixels == (800, 800)
    assert chk1.background_expectation == "white"
    assert chk1.hard_failures == []

    assert chk2.size_precision == "ratio_only"
    assert chk2.expected_pixels is None
    assert chk2.background_expectation == "full_bleed"
    assert chk2.hard_failures == []

    # OCR 约束检查：d1 需含全局“星河”+专属“¥99”；d2 仅需含全局“星河”（不含 d1 专属“¥99”）
    def fake_ocr(raw: bytes) -> OCRResult:
        w, _ = Image.open(io.BytesIO(raw)).size
        if w == 800:
            return OCRResult(status="ok", texts=["星河", "￥99"])
        return OCRResult(status="ok", texts=["星河"])

    async def pass_both(messages, tools, tool_choice):
        return _verdict_resp(
            {
                "verdict": "pass",
                "summary": "两张交付物均按各自约束达标。",
                "goal_direct_assessment": "完整满足。",
                "criteria_results": [
                    {
                        "criterion_id": "c1",
                        "status": "pass",
                        "evidence": "800x800",
                        "deliverable_ids": ["d1"],
                    },
                    {
                        "criterion_id": "c2",
                        "status": "pass",
                        "evidence": "均识别到星河",
                        "deliverable_ids": ["d1", "d2"],
                    },
                ],
                "deliverable_assessments": [
                    {"deliverable_id": "d1", "status": "pass", "evidence": "白底800x800达标"},
                    {"deliverable_id": "d2", "status": "pass", "evidence": "9:16铺满达标"},
                ],
            }
        )

    res = await verify_multimodal(
        VerificationRequest(goal=goal, deliverables=[d1, d2], acceptance=acceptance),
        model_client=pass_both,
        ocr_fn=fake_ocr,
    )
    assert res.verdict == "pass"
    assert res.goal_achieved is True
    assert set(res.ocr_evidence[0]["expected_texts"]) == {"¥99", "星河"}
    assert res.ocr_evidence[1]["expected_texts"] == ["星河"]
    assert res.ocr_evidence[0]["conflicts"] == []
    assert res.ocr_evidence[1]["conflicts"] == []


async def test_criterion_bound_evidence_must_cover_all_bound_deliverables():
    """验收标准绑定 d2 或 d1+d2 时，模型只给 d1 证据绝不能放行 pass。"""
    d1 = DeliverableImageInput(
        deliverable_id="d1",
        artifact_ref="step:s1:0",
        description="1:1 白底主图",
        declared_ratio="1:1",
        image_bytes=_png((512, 512)),
        source_tool="generate_marketing",
    )
    d2 = DeliverableImageInput(
        deliverable_id="d2",
        artifact_ref="step:s1:1",
        description="9:16 竖图",
        declared_ratio="9:16",
        image_bytes=_png((540, 960)),
        source_tool="generate_marketing",
    )

    def _client(refs: list[str]):
        async def _call(messages, tools, tool_choice):
            return _verdict_resp(
                {
                    "verdict": "pass",
                    "summary": "两张都达标。",
                    "goal_direct_assessment": "满足目标。",
                    "criteria_results": [
                        {
                            "criterion_id": "c1",
                            "status": "pass",
                            "evidence": "只核对了 d1",
                            "deliverable_ids": refs,
                        }
                    ],
                    "deliverable_assessments": [
                        {"deliverable_id": "d1", "status": "pass", "evidence": "d1 正常"},
                        {"deliverable_id": "d2", "status": "pass", "evidence": "d2 正常"},
                    ],
                }
            )

        return _call

    # 1) 绑定 d2，但只提供 d1 证据 -> 拦截 pass
    bound_d2 = [
        {
            "id": "c1",
            "description": "9:16 竖图无白边",
            "required": True,
            "check_by": "visual",
            "deliverable_ids": ["d2"],
        }
    ]
    res_wrong_ref = await verify_multimodal(
        VerificationRequest(
            goal="导出 1:1 和 9:16 两张图",
            deliverables=[d1, d2],
            acceptance=bound_d2,
        ),
        model_client=_client(["d1"]),
    )
    assert res_wrong_ref.model_verdict == "pass"
    assert res_wrong_ref.verdict != "pass"
    assert res_wrong_ref.goal_achieved is False
    assert res_wrong_ref.criteria_results[0]["status"] == "uncertain"
    assert (
        "incomplete_criterion_evidence_coverage:c1:missing=d2"
        in res_wrong_ref.guardrail_notes
    )
    assert "缺少 d2 的验收证据" in res_wrong_ref.summary

    # 2) 绑定 d1、d2，但只提供 d1 证据 -> 同样拦截
    bound_both = [
        {
            "id": "c1",
            "description": "两张图都符合各自比例",
            "required": True,
            "check_by": "metadata",
            "deliverable_ids": ["d1", "d2"],
        }
    ]
    res_partial = await verify_multimodal(
        VerificationRequest(
            goal="导出 1:1 和 9:16 两张图",
            deliverables=[d1, d2],
            acceptance=bound_both,
        ),
        model_client=_client(["d1"]),
    )
    assert res_partial.verdict != "pass"
    assert res_partial.goal_achieved is False
    assert (
        "incomplete_criterion_evidence_coverage:c1:missing=d2"
        in res_partial.guardrail_notes
    )

    # 3) 未提供任何交付物证据引用 -> 视为缺少全部绑定交付物证据
    res_empty_refs = await verify_multimodal(
        VerificationRequest(
            goal="导出 1:1 和 9:16 两张图",
            deliverables=[d1, d2],
            acceptance=bound_d2,
        ),
        model_client=_client([]),
    )
    assert res_empty_refs.verdict != "pass"
    assert "incomplete_criterion_evidence_coverage:c1:missing=d2" in res_empty_refs.guardrail_notes

    # 4) 完整覆盖全部绑定交付物（绑定 d2 提供 d1+d2，或绑定 d1+d2 提供 d1+d2）-> 正常 pass
    for acceptance in (bound_d2, bound_both):
        res_ok = await verify_multimodal(
            VerificationRequest(
                goal="导出 1:1 和 9:16 两张图",
                deliverables=[d1, d2],
                acceptance=acceptance,
            ),
            model_client=_client(["d1", "d2"]),
        )
        assert res_ok.verdict == "pass"
        assert res_ok.goal_achieved is True
        assert not any(
            n.startswith("incomplete_criterion_evidence_coverage:")
            for n in res_ok.guardrail_notes
        )
