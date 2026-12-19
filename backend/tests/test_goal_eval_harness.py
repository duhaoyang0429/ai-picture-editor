"""Phase 1 目标驱动评测脚手架的离线工程正确性单测（不计作 Agent 智能性证据）。"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from PIL import Image

from app.eval.goal_eval import dataset, models, runner, tools_sandbox


def _solid_png(size: tuple[int, int], color: tuple[int, int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_dataset_has_15_cases_and_t10_has_ocr_check():
    assert len(dataset.CASES) == 15
    assert len({c.id for c in dataset.CASES}) == 15
    t10 = dataset.get_case("T10")
    assert t10.objective_checks["ocr_must_contain"] == ["149"]
    assert t10.objective_checks["ocr_must_not_contain"] == ["199"]
    assert "ocr_must_contain" not in dataset.get_case("T07").objective_checks
    assert "ocr_must_contain" not in dataset.get_case("T11").objective_checks


def test_unknown_model_price_is_none_never_zero():
    assert (
        models.estimate_llm_cost_cny(
            "gpt-6.3-astra", prompt_tokens=5000, cached_tokens=0, completion_tokens=500
        )
        is None
    )
    assert models.estimate_image_cost_cny("unknown-image-model", 1) is None
    assert models.estimate_image_cost_cny("gpt-image-1.5", 1) == 0.3


def test_p02_prepare_delivery_sizes_has_honest_schema_without_fake_prompt():
    schemas = {s["function"]["name"]: s["function"] for s in tools_sandbox.sandbox_tool_schemas()}
    delivery = schemas["prepare_delivery_sizes"]
    props = delivery["parameters"]["properties"]
    assert "prompt" not in props
    assert "source_ref" in props
    assert "ratios" in props
    assert "纯白" in delivery["description"]


async def test_p03_symmetric_artifact_ref_chaining_and_budget():
    input_png = _solid_png((256, 256), (20, 20, 30, 255))
    generated_white = _solid_png((1080, 1080), (255, 255, 255, 255))
    fake_provider = SimpleNamespace(
        edit=AsyncMock(return_value=[generated_white]),
        generate=AsyncMock(return_value=[generated_white]),
        upscale=AsyncMock(return_value=generated_white),
    )
    session = tools_sandbox.SandboxSession(input_png, provider=fake_provider, max_image_gen_calls=2)

    step1 = await session.execute(
        "generate_marketing", {"kind": "product", "count": 1, "ratio": "1:1"}, step_index=1
    )
    assert step1.status == "succeeded"
    assert step1.produced_refs == ["a1"]

    step2 = await session.execute(
        "prepare_delivery_sizes",
        {"source_ref": "step:1", "ratios": ["1:1", "4:5", "9:16"]},
        step_index=2,
    )
    assert step2.status == "succeeded"
    assert step2.receipt["source_ref"] == "a1"

    step3 = await session.execute(
        "expand_canvas", {"source_ref": "a1", "ratio": "16:9", "prompt": "延展"}, step_index=3
    )
    assert step3.status == "succeeded"

    step4 = await session.execute(
        "expand_canvas", {"source_ref": "a1", "ratio": "4:5", "prompt": "延展"}, step_index=4
    )
    assert step4.status == "failed"
    assert "预算" in (step4.error or "")


async def test_prepare_delivery_sizes_composites_same_size_transparent_cutout_onto_white():
    cutout = Image.new("RGBA", (1080, 1080), (0, 0, 0, 0))
    cutout.paste(Image.new("RGBA", (400, 400), (20, 20, 25, 255)), (340, 340))
    buf = io.BytesIO()
    cutout.save(buf, format="PNG")
    session = tools_sandbox.SandboxSession(buf.getvalue())

    res = await session.execute(
        "prepare_delivery_sizes",
        {"source_ref": "canvas", "ratios": ["1:1", "4:5", "9:16"]},
        step_index=1,
    )
    assert res.status == "succeeded"
    for ref in res.produced_refs:
        art = session.artifacts[ref]
        with Image.open(io.BytesIO(art.data)) as out:
            rgba = out.convert("RGBA")
            assert rgba.getpixel((0, 0)) == (255, 255, 255, 255)
            assert rgba.getchannel("A").getextrema()[0] == 255


async def test_oneshot_records_unverified_completed_and_unpriced_model(monkeypatch, tmp_path: Path):
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    img = _solid_png((256, 256), (40, 50, 70, 255))
    case = dataset.get_case("T08")
    (assets_dir / case.asset.filename).write_bytes(img)

    async def fake_invoke(*args, **kwargs):
        return (
            models.LLMCallRecord(
                call_index=1,
                phase="oneshot_proposal_and_plan",
                provider="openai",
                model="gpt-6.3-astra",
                prompt_tokens=2000,
                completion_tokens=100,
                total_tokens=2100,
                estimated_cost_cny=None,
                pricing_status="unknown",
                text="调亮增暖",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "adjust_image",
                        "args": {"brightness": 0.3, "temperature": 0.3},
                    }
                ],
            ),
            {"role": "assistant", "content": "调亮增暖"},
        )

    monkeypatch.setattr(runner, "invoke_chat", fake_invoke)
    arm = runner.ArmConfig("M2", "oneshot", models.ModelSpec("openai", "gpt-6.3-astra"), "test-m2")
    trace = await runner.run_single(case, arm, assets_dir=assets_dir, run_dir=tmp_path / "run")

    assert trace["agent_self_assessment"]["agent_claim"] == "unverified_completed"
    assert trace["cost_accounting"]["cost_complete"] is False
    assert trace["cost_accounting"]["total_estimated_cost_cny"] is None
    assert "openai:gpt-6.3-astra" in trace["cost_accounting"]["unpriced_models"]


async def test_recovery_experiment_classifies_omission_without_leaking_reason(
    monkeypatch, tmp_path: Path
):
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    orig = _solid_png((512, 512), (90, 70, 50, 255))
    draft_1x1 = _solid_png((1024, 1024), (120, 80, 50, 255))
    fixed_4x5 = _solid_png((1024, 1280), (120, 80, 50, 255))
    case = dataset.get_case("T04")
    (assets_dir / case.asset.filename).write_bytes(orig)
    draft_path = tmp_path / "m2_draft.png"
    draft_path.write_bytes(draft_1x1)

    fake_provider = SimpleNamespace(
        edit=AsyncMock(return_value=[fixed_4x5]),
        generate=AsyncMock(return_value=[fixed_4x5]),
        upscale=AsyncMock(return_value=fixed_4x5),
    )

    seen_prompts: list[str] = []
    responses = [
        (
            models.LLMCallRecord(
                call_index=1,
                phase="recovery_turn_1",
                provider="openai",
                model="gpt-6.3-astra",
                prompt_tokens=1500,
                completion_tokens=80,
                total_tokens=1580,
                estimated_cost_cny=None,
                pricing_status="unknown",
                text="[FIX_OMISSION] 发现初稿 a0 是 1:1 而非用户要求的 4:5，基于 a0 扩成 4:5。",
                tool_calls=[
                    {
                        "id": "call_r1",
                        "name": "expand_canvas",
                        "args": {"ratio": "4:5", "source_ref": "a0", "prompt": "自然延展为4:5"},
                    }
                ],
            ),
            {
                "role": "assistant",
                "content": "[FIX_OMISSION] 发现初稿 a0 是 1:1 而非 4:5。",
                "tool_calls": [
                    {
                        "id": "call_r1",
                        "type": "function",
                        "function": {
                            "name": "expand_canvas",
                            "arguments": '{"ratio": "4:5", "source_ref": "a0", "prompt": "自然延展为4:5"}',
                        },
                    }
                ],
            },
        ),
        (
            models.LLMCallRecord(
                call_index=2,
                phase="recovery_turn_2",
                provider="openai",
                model="gpt-6.3-astra",
                prompt_tokens=1800,
                completion_tokens=60,
                total_tokens=1860,
                estimated_cost_cny=None,
                pricing_status="unknown",
                text="DELIVER_REFS: [a1]\nSELF_CHECK: uncertain\n已修正为 4:5 竖图。",
            ),
            {"role": "assistant", "content": "DELIVER_REFS: [a1]\nSELF_CHECK: uncertain"},
        ),
    ]
    it = iter(responses)

    async def fake_invoke(*args, **kwargs):
        for m in kwargs.get("messages") or []:
            c = m.get("content")
            if isinstance(c, str):
                seen_prompts.append(c)
            elif isinstance(c, list):
                seen_prompts.extend(b.get("text", "") for b in c if isinstance(b, dict))
        return next(it)

    monkeypatch.setattr(runner, "invoke_chat", fake_invoke)

    trace = await runner.run_recovery_case(
        case,
        draft_path=draft_path,
        model_spec=models.ModelSpec("openai", "gpt-6.3-astra"),
        assets_dir=assets_dir,
        run_dir=tmp_path / "run",
        image_provider=fake_provider,
    )

    # 确认没有向模型泄露“失败原因/比例错误”
    combined = "\n".join(seen_prompts)
    assert "错误比例" not in combined
    assert "M2" not in combined
    assert trace["first_attempt_refs"] == ["a0"]
    assert trace["final_deliverable_refs"] == ["a1"]
    assert not trace["summary"]["first_attempt_format_passed"]
    assert trace["summary"]["final_format_passed"]
    assert trace["summary"]["event_counts"]["omission_remediation"] == 1
    assert (
        tmp_path
        / "run"
        / "T04_recovery"
        / "RECOVER"
        / "images"
        / "corrections"
        / "step_01_omission_remediation_before_a0.png"
    ).exists()


def test_openai_image_size_mapping_and_gpt6_detection():
    from app.providers.openai_image import _openai_image_size

    assert _openai_image_size(1080, 1080) == "1024x1024"
    assert _openai_image_size(1920, 1080) == "1536x1024"
    assert _openai_image_size(1080, 1920) == "1024x1536"
    assert _openai_image_size(None, None) == "auto"

    assert models._is_openai_reasoning_family(models.ModelSpec("openai", "gpt-5"))
    assert models._is_openai_reasoning_family(models.ModelSpec("openai", "gpt-6.3-astra"))
    assert not models._is_openai_reasoning_family(models.ModelSpec("openai", "gpt-4.1"))
