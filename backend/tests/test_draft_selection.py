"""Whole-set selection after one repair. No real model calls."""

from dataclasses import replace
from hashlib import sha256

import pytest

from app.agent.goal_state import load_goal_state
from app.agent.multimodal_verifier import (
    DeliverableImageInput,
    DraftEvidence,
    VerificationRequest,
    run_deterministic_check,
    run_ocr_checks,
    verify_multimodal,
)
from app.edits.ocr import OCRResult
from app.services.goal_verify import _draft_evidence
from tests.test_phase23b_verification_flow import (
    _png,
    _setup_ready_to_verify_fixture,
    _verdict_resp,
)


def _response(*, preferred="initial", **patch):
    return _verdict_resp(
        {
            "verdict": "pass",
            "preferred_version": preferred,
            "selection_reason": "初稿价格正确，背景偏色轻微。修复版缺少末位数字。",
            "summary": "价格与背景均达标。",
            "goal_direct_assessment": "原图的商品保留，新价格可辨。",
            "criteria_results": [
                {
                    "criterion_id": "c1",
                    "status": "pass",
                    "evidence": "文字与原图清晰可辨。",
                    "deliverable_ids": ["d1"],
                }
            ],
            "deliverable_assessments": [
                {"deliverable_id": "d1", "status": "pass", "evidence": "显示活动价 ¥149。"}
            ],
            **patch,
        }
    )


@pytest.fixture
async def pair(monkeypatch):
    _, turn, _, _ = _setup_ready_to_verify_fixture(monkeypatch)
    state = load_goal_state(turn.goal_state)
    old = state.deliverables[0]
    old.required_texts = ["¥149"]
    raw = _png()
    first = DeliverableImageInput(
        "d1",
        old.artifact_ref,
        old.description,
        asset_id=old.resolved_asset_id,
        image_bytes=raw,
        required_texts=("¥149",),
    )
    goal = "将活动价改为 ¥149，商品不变"
    acc = [a.model_dump(mode="json") for a in state.acceptance]
    check = run_deterministic_check(first, goal=goal, acceptance=acc, deliverable_count=1)
    ocr = await run_ocr_checks(
        [first],
        goal=goal,
        acceptance=acc,
        ocr_fn=lambda _: OCRResult(status="ok", texts=["限时特惠￥149"]),
    )
    state.verification.initial_deliverables_snapshot = [old.model_dump(mode="json")]
    state.verification.history.append(
        {
            "round": 1,
            "acceptance": acc,
            "deliverables": [old.model_dump(mode="json")],
            "image_hashes": [sha256(raw).hexdigest()],
            "deterministic_checks": [check.to_dict()],
            "ocr_evidence": [o.to_dict() for o in ocr],
        }
    )
    second = replace(
        first,
        artifact_ref="step:r2_1",
        asset_id="after",
        image_bytes=_png(color=(230, 210, 208, 255)),
    )
    state.deliverables[0].artifact_ref = second.artifact_ref
    state.deliverables[0].resolved_asset_id = second.asset_id
    images = [("初稿 d1", raw)]
    draft = _draft_evidence(state, images)
    assert draft is not None
    return state, VerificationRequest(
        goal, [second], acc, initial_draft_images=images, verification_round=2, draft_evidence=draft
    )


async def _judge(req, response):
    calls = []

    async def client(messages, tools, tool_choice):
        calls.append(messages)
        if req.draft_evidence:
            assert "<initial_evidence>" in messages[-1]["content"][0]["text"]
        return response

    out = await verify_multimodal(
        req, model_client=client, ocr_fn=lambda _: OCRResult(status="ok", texts=["￥14"])
    )
    assert len(calls) == 1
    return out


async def test_clean_draft_uses_its_own_evidence_and_keeps_repair_conflict(pair):
    _, req = pair
    res = await _judge(req, _response())
    assert res.verdict == "pass" and res.evaluated_version == "initial"
    assert res.ocr_evidence[0]["artifact_ref"] == "step:s1"
    assert not res.ocr_evidence[0]["conflicts"]
    assert res.repaired_evidence["ocr_evidence"][0]["conflicts"]


@pytest.mark.parametrize(
    "patch",
    [
        {"preferred": "repaired"},
        {"criteria_results": []},
        {"selection_reason": "  "},
        {"preferred": "unknown"},
        {"preferred": None},
        {"uncertain_points": ["边缘无法看清"]},
        {"deliverable_assessments": []},
        {"verdict": "repair"},
    ],
)
async def test_relative_preference_does_not_bypass_verification(pair, patch):
    _, req = pair
    res = await _judge(req, _response(**patch))
    assert res.verdict == "uncertain"
    assert not res.goal_achieved
    assert not res.repair_steps
    if patch.get("preferred") in ("repaired", None) and "preferred" in patch:
        assert res.recommended_version == "initial"


async def test_initial_cannot_be_selected_without_provenance(pair):
    _, req = pair
    res = await _judge(replace(req, draft_evidence=None), _response())
    assert "invalid_version_selection" in res.guardrail_notes
    assert not res.goal_achieved


async def test_missing_member_cannot_approve_a_set(pair):
    _, req = pair
    extra = replace(req.deliverables[0], deliverable_id="d2", artifact_ref="step:r2_2")
    second_check = replace(
        req.draft_evidence.checks[0], deliverable_id="d2", artifact_ref="step:s2"
    )
    draft = DraftEvidence(
        [*req.draft_evidence.checks, second_check],
        [
            *req.draft_evidence.ocr,
            replace(req.draft_evidence.ocr[0], deliverable_id="d2", artifact_ref="step:s2"),
        ],
    )
    req = replace(
        req,
        deliverables=[*req.deliverables, extra],
        draft_evidence=draft,
        initial_draft_images=[*req.initial_draft_images, ("初稿 d2", _png())],
    )
    res = await _judge(req, _response())
    assert not res.goal_achieved
    assert "missing_deliverable_assessment:d2" in res.guardrail_notes


@pytest.mark.parametrize(
    "changed",
    [
        "image",
        "missing",
        "asset",
        "ocr",
        "disabled",
        "hard",
        "criteria",
        "size",
        "permission",
        "legacy",
    ],
)
async def test_reject_untrusted_or_inapplicable_snapshots(pair, changed):
    state, req = pair
    history = state.verification.history[-1]
    images = list(req.initial_draft_images)
    if changed == "image":
        images[0] = ("初稿 d1", _png((640, 640)))
    elif changed == "missing":
        images.clear()
    elif changed == "asset":
        history["deterministic_checks"][0]["asset_id"] = "other"
    elif changed == "ocr":
        history["ocr_evidence"][0]["conflicts"] = ["wrong_price"]
    elif changed == "disabled":
        history["ocr_evidence"][0]["status"] = "disabled"
    elif changed == "hard":
        history["deterministic_checks"][0]["hard_failures"] = ["wrong_ratio"]
    elif changed == "criteria":
        history["acceptance"] = []
    elif changed == "size":
        state.deliverables[0].expected_width = 888
    elif changed == "permission":
        state.authorization.confirmed = False
    elif changed == "legacy":
        del history["image_hashes"]
    assert _draft_evidence(state, images) is None
