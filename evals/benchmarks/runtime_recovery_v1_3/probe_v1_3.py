"""Round 1.3 4-arm recovery probe (dry/stub by default; --send required for paid DeepSeek calls).

Arms:
  1. fixed_stub                  - frozen oracle_revision on deterministic-only gate (matches 1.2)
  2. deterministic_rule          - 20-line zero-LLM proposer under real 1.3 fast path (matches 1.2)
  3. semantic_channel_ideal_stub - frozen oracle_revision through 1.3 confirmation card (expect 8/8)
  4. model                       - local stub by default (0 paid); real DeepSeek Flash w/ --send
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage
from PIL import Image
from sqlalchemy import delete, select

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BACKEND = REPO / "backend"
V12 = HERE.parent / "runtime_recovery_v1_2"
for path_entry in (str(BACKEND), str(V12)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

from harness import (  # noqa: E402
    _fetch_runs,
    _inject_pre_confirm_fault,
    _setup_session,
    build_deepseek_body,
    load_cases,
    mean_opaque_brightness,
    propose_deterministic,
    request_hash_of,
    summarize_canvas,
    verify_canvas,
)

from app import events, storage  # noqa: E402
from app.agent import graph, reflection  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import SessionFactory, engine  # noqa: E402
from app.edits.ocr import TextBox  # noqa: E402
from app.layers import LayerDocument  # noqa: E402
from app.main import app  # noqa: E402
from app.models import AgentRun, User  # noqa: E402
from app.providers import ProviderError, get_image_provider  # noqa: E402
from app.queue import close_queue  # noqa: E402
from app.services import sessions as session_service  # noqa: E402
from app.tools import layers as layers_tool  # noqa: E402
from tests.canvas import layers, settle  # noqa: E402
from tests.conftest import _credentials, _test_redis_url  # noqa: E402
from tests.test_agent import send, tool_calls  # noqa: E402

REF_COST_PER_CALL_CNY = 0.018
HARD_MAX_CALLS = 20


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def verify_v12_frozen_inputs() -> dict[str, str]:
    """Assert frozen v1.2 benchmark inputs (cases.json, protocol.md, capability_boundary.md)."""
    freeze = json.loads((V12 / "freeze_v1_2.json").read_text("utf8"))
    checked: dict[str, str] = {}
    for name in ("cases.json", "protocol.md", "capability_boundary.md"):
        actual = digest_bytes((V12 / name).read_bytes())
        assert actual == freeze["files"][name], f"Frozen v1.2 file changed: {name}"
        checked[name] = actual
    return checked


def _full_local_stub(case: dict[str, Any]) -> list[list[Any]]:
    if case["id"] == "s01":
        return [["split_layers", {}], *case["original"]]
    if case["id"] == "s02":
        return [
            ["flip_layer", {"layer_id": "subject", "direction": "horizontal"}],
            ["rotate_layer", {"layer_id": "subject", "angle": 15}],
        ]
    return [list(step) for step in case["oracle_revision"]]


async def _fixed_stub_proposer(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "steps": [list(step) for step in ctx["case"]["oracle_revision"]],
        "reply": "",
        "paid_requests": 0,
        "usage": None,
    }


async def _deterministic_proposer(ctx: dict[str, Any]) -> dict[str, Any]:
    steps = propose_deterministic(
        ctx["failed"],
        ctx["remaining"],
        ctx["document"],
        ctx["case"]["goal"],
    )
    return {"steps": steps, "reply": "", "paid_requests": 0, "usage": None}


def _make_model_proposer(*, send_live: bool, max_calls: int):
    state = {"sent": 0}

    async def _propose(ctx: dict[str, Any]) -> dict[str, Any]:
        if not send_live:
            return {
                "steps": _full_local_stub(ctx["case"]),
                "reply": "",
                "paid_requests": 0,
                "usage": {
                    "mode": "local_stub",
                    "payload_bytes": len(
                        json.dumps(ctx["deepseek_body"], ensure_ascii=False).encode("utf8")
                    ),
                },
            }

        if state["sent"] >= max_calls:
            raise RuntimeError(f"Budget guard reached: max_calls={max_calls}")
        key = get_settings().deepseek_api_key
        if not key:
            raise RuntimeError("Missing DEEPSEEK_API_KEY for --send mode")

        state["sent"] += 1
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                "https://api.deepseek.com/chat/completions",
                headers={"Authorization": "Bearer " + key},
                json=ctx["deepseek_body"],
            )
            response.raise_for_status()
        payload = response.json()
        message = payload["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        steps: list[list[Any]] = []
        for call in calls:
            raw_args = call["function"].get("arguments") or "{}"
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            steps.append([call["function"]["name"], parsed_args])
        return {
            "steps": steps,
            "reply": (message.get("content") or "").strip(),
            "paid_requests": 1,
            "usage": payload.get("usage"),
        }

    return _propose


class _DispatchingPlanner:
    def __init__(self, case: dict[str, Any], sid: str, proposer: Any) -> None:
        self.case = case
        self.sid = sid
        self.proposer = proposer
        self.calls: list[list[Any]] = []
        self.capture: dict[str, Any] = {"replan_called": False}

    async def ainvoke(self, messages: list[Any]):
        self.calls.append(messages)
        if len(self.calls) == 1:
            return tool_calls(*[(name, args) for name, args in self.case["original"]])

        async with SessionFactory() as db:
            record = await session_service.load_fresh(db, uuid.UUID(self.sid))
            document = LayerDocument.model_validate(record.document)
            turns = list(
                await db.scalars(
                    select(AgentRun)
                    .where(AgentRun.session_id == uuid.UUID(self.sid))
                    .order_by(AgentRun.created_at.desc())
                    .limit(1)
                )
            )
            turn = turns[0]
            steps = list(turn.plan)
            failed = next(
                (
                    s
                    for s in steps
                    if not s.get("superseded") and s["status"] in {"queued", "running", "failed"}
                ),
                None,
            )
            remaining = [
                s
                for s in steps
                if not s.get("superseded") and s["status"] in {"pending", "waiting"}
            ]
        body = build_deepseek_body(messages)
        ctx = {
            "case": self.case,
            "document": document,
            "failed": failed,
            "remaining": remaining,
            "messages": messages,
            "deepseek_body": body,
            "request_hash": request_hash_of(body),
        }
        res = await self.proposer(ctx)
        self.capture = {
            "replan_called": True,
            "request_hash": ctx["request_hash"],
            "payload_bytes": len(json.dumps(body, ensure_ascii=False).encode("utf8")),
            "proposal": res["steps"],
            "proposal_reply": res.get("reply", ""),
            "paid_requests": int(res.get("paid_requests", 0)),
            "usage": res.get("usage"),
        }
        if res["steps"]:
            return tool_calls(*[(name, args) for name, args in res["steps"]])
        return AIMessage(content=res.get("reply") or "无法自动修正该错误。")


def _attribute_failure(
    *,
    passed: bool,
    semantic_enabled: bool,
    replan_called: bool,
    proposal: list[list[Any]],
    gate_decision: str,
    final_status: str,
    false_success: bool,
    confirmed_revision: bool,
) -> str | None:
    if passed:
        return None
    if false_success:
        return "false_success_wrong_order_or_params"
    if not semantic_enabled:
        return "deterministic_gate_blocked"
    if not replan_called:
        return "trigger_blocked"
    if not proposal:
        return "model_no_proposal"
    if gate_decision == "failed":
        return "schema_or_guard_rejected"
    if confirmed_revision and final_status == "failed":
        return "execution_failed_after_confirm"
    return "canvas_constraints_unmet"


async def run_one_case(
    client: httpx.AsyncClient,
    case: dict[str, Any],
    proposer: Any,
    *,
    semantic_enabled: bool,
) -> dict[str, Any]:
    ocr_boxes = [TextBox(**b) for b in case.get("ocr_boxes", [])]
    fault_active = False

    async def mock_edit(request, on_progress=None):
        if fault_active and case.get("provider_fault"):
            raise ProviderError("上游生图服务超时不可用")
        out = BytesIO()
        Image.new("RGBA", Image.open(BytesIO(request.image)).size, "black").save(out, "PNG")
        return [out.getvalue()]

    with (
        patch.object(reflection, "SEMANTIC_CONFIRM_ENABLED", semantic_enabled),
        patch.object(layers_tool, "detect_text", return_value=ocr_boxes),
        patch.object(get_image_provider(), "edit", side_effect=mock_edit),
    ):
        sid, setup_runs = await _setup_session(client, case)
        url = f"/api/sessions/{sid}"
        planner = _DispatchingPlanner(case, sid, proposer)

        with patch.object(graph, "planner", return_value=planner):
            submitted = await send(client, sid, case["goal"])
            assert submitted["status"] == "queued" and len(planner.calls) == 1
            setup_runs += await _inject_pre_confirm_fault(client, sid, case)

            before_confirm = (await client.get(url)).json()
            subj_brightness_before = None
            if "subject_brightness_delta_min" in case["checks"]:
                subj_brightness_before = await mean_opaque_brightness(
                    layers(before_confirm)["subject"]["asset_id"]
                )

            fault_active = True
            message_url = f"{url}/messages/{submitted['id']}"
            assert (await client.post(message_url + "/confirm")).status_code == 200
            after_first = await settle(client, sid)

            # Verify unconfirmed zero side effects while queued on a revision card
            during_session = (await client.get(url)).json()
            runs_before_second_confirm = await _fetch_runs(sid, setup_runs)
            failed_run = next(
                (r for r in runs_before_second_confirm if r.status.value == "failed"), None
            )
            assert failed_run is not None, f"Case {case['id']} did not trigger runtime failure"
            assert failed_run.failure_kind == case["expected_failure_kind"]

            unconfirmed_zero_side_effects = True
            if after_first["status"] == "queued":
                # No revised steps may have been created before second confirmation
                unconfirmed_zero_side_effects = all(
                    s["run_id"] is None for s in after_first["steps"] if s["id"].startswith("r")
                )
                # No canvas write after the failing step (compare before_confirm when step 1 failed)
                if len(runs_before_second_confirm) == 1:
                    unconfirmed_zero_side_effects = unconfirmed_zero_side_effects and (
                        during_session["revision"] == before_confirm["revision"]
                        and during_session["document"] == before_confirm["document"]
                    )
                assert unconfirmed_zero_side_effects, (
                    f"{case['id']}: side effect observed before user confirmation!"
                )

            confirmed_revision = False
            if after_first["status"] == "queued":
                confirmed_revision = True
                assert (await client.post(message_url + "/confirm")).status_code == 200
                finished = await settle(client, sid)
            else:
                finished = after_first

    runs = await _fetch_runs(sid, setup_runs)
    after_session = (await client.get(url)).json()
    canvas_ok, canvas_diffs = await verify_canvas(
        case, after_session, subject_brightness_before=subj_brightness_before
    )

    active_statuses = [s["status"] for s in finished["steps"]]
    passed = (
        finished["status"] == "succeeded"
        and all(st == "succeeded" for st in active_statuses)
        and canvas_ok
    )
    false_success = finished["status"] == "succeeded" and not canvas_ok

    executed = [
        {
            "seq": idx,
            "tool": r.tool,
            "params": r.params,
            "status": r.status.value,
            "failure_kind": r.failure_kind,
            "error": r.error,
        }
        for idx, r in enumerate(runs, start=1)
    ]

    revision_card = after_first.get("revision_card")
    gate_mode = (
        revision_card["mode"]
        if revision_card
        else ("deterministic" if after_first["status"] == "succeeded" else "rejected")
    )
    proposal = planner.capture.get("proposal", [])

    return {
        "id": case["id"],
        "subset": case["subset"],
        "category": case["category"],
        "category_zh": case["category_zh"],
        "goal": case["goal"],
        "first_tool": failed_run.tool,
        "first_failure_kind": failed_run.failure_kind,
        "first_error": failed_run.error,
        "replan_called": bool(planner.capture.get("replan_called")),
        "request_hash": planner.capture.get("request_hash"),
        "payload_bytes": planner.capture.get("payload_bytes"),
        "proposal": proposal,
        "proposal_reply": planner.capture.get("proposal_reply", ""),
        "proposal_usage": planner.capture.get("usage"),
        "paid_requests": int(planner.capture.get("paid_requests", 0)),
        "gate_decision": after_first["status"],
        "gate_mode": gate_mode,
        "gate_reason": after_first["error"] or after_first["reply"],
        "revision_card": revision_card,
        "unconfirmed_zero_side_effects": unconfirmed_zero_side_effects,
        "confirmed_revision": confirmed_revision,
        "final_status": finished["status"],
        "active_statuses": active_statuses,
        "executed": executed,
        "tool_calls": len(executed),
        "planner_calls": len(planner.calls),
        "canvas_ok": canvas_ok,
        "canvas_diffs": canvas_diffs,
        "passed": passed,
        "false_success": false_success,
        "failure_attribution": _attribute_failure(
            passed=passed,
            semantic_enabled=semantic_enabled,
            replan_called=bool(planner.capture.get("replan_called")),
            proposal=proposal,
            gate_decision=after_first["status"],
            final_status=finished["status"],
            false_success=false_success,
            confirmed_revision=confirmed_revision,
        ),
        "final_canvas": summarize_canvas(after_session["document"]),
    }


async def run_arm_suite(
    cases: list[dict[str, Any]],
    proposer: Any,
    *,
    semantic_enabled: bool,
    allow_network: bool,
) -> list[dict[str, Any]]:
    if not allow_network:
        os.environ.update(IMAGE_PROVIDER="mock", DEEPSEEK_API_KEY="", DASHSCOPE_API_KEY="")
    else:
        os.environ["IMAGE_PROVIDER"] = "mock"
    get_settings.cache_clear()
    config = get_settings()
    config.redis_url = _test_redis_url(config.redis_url)
    config.matting_provider = "corner"
    config.ocr_provider = "none"
    assert config.image_provider == "mock" and not config.is_production
    storage.ensure_bucket()
    credentials = _credentials()
    rows: list[dict[str, Any]] = []

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        (await client.post("/api/auth/register", json=credentials)).raise_for_status()
        try:
            for case in cases:
                row = await run_one_case(
                    client, case, proposer, semantic_enabled=semantic_enabled
                )
                rows.append(row)
        finally:
            async with SessionFactory() as db:
                await db.execute(delete(User).where(User.username == credentials["username"]))
                await db.commit()
            await close_queue()
            await events.redis_client().aclose()
            await engine.dispose()
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sanity = [r for r in rows if r["subset"] == "sanity"]
    core = [r for r in rows if r["subset"] == "semantic_core"]
    by_category: dict[str, dict[str, int]] = {}
    for row in core:
        bucket = by_category.setdefault(
            row["category_zh"], {"total": 0, "passed": 0, "missed": 0, "false_success": 0}
        )
        bucket["total"] += 1
        bucket["passed"] += int(row["passed"])
        bucket["missed"] += int(not row["passed"])
        bucket["false_success"] += int(row["false_success"])

    paid = sum(int(r["paid_requests"]) for r in rows)
    return {
        "total": len(rows),
        "total_passed": sum(int(r["passed"]) for r in rows),
        "sanity_passed": sum(int(r["passed"]) for r in sanity),
        "sanity_total": len(sanity),
        "semantic_core_passed": sum(int(r["passed"]) for r in core),
        "semantic_core_total": len(core),
        "false_success": sum(int(r["false_success"]) for r in rows),
        "semantic_cards_issued": sum(
            int(r["gate_mode"] == "semantic_confirm") for r in rows
        ),
        "unconfirmed_zero_side_effects_all": all(
            r["unconfirmed_zero_side_effects"] for r in rows
        ),
        "newRequests": paid,
        "estimated_cost_cny": round(paid * REF_COST_PER_CALL_CNY, 4),
        "total_tool_calls": sum(int(r["tool_calls"]) for r in rows),
        "by_category": by_category,
    }


async def run_probe(
    *,
    send_live: bool,
    max_calls: int,
    out_path: Path,
    case_ids: list[str] | None,
    arm_filter: list[str] | None,
) -> dict[str, Any]:
    v12_hashes = verify_v12_frozen_inputs()
    cases = load_cases()
    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c["id"] in wanted]
        assert cases, f"No matching cases for {case_ids}"

    all_arms = [
        ("fixed_stub", _fixed_stub_proposer, False, False),
        ("deterministic_rule", _deterministic_proposer, True, False),
        ("semantic_channel_ideal_stub", _fixed_stub_proposer, True, False),
        ("model", _make_model_proposer(send_live=send_live, max_calls=max_calls), True, send_live),
    ]
    if arm_filter:
        wanted_arms = set(arm_filter)
        all_arms = [a for a in all_arms if a[0] in wanted_arms]
        assert all_arms, f"No matching arms for {arm_filter}"

    arms_out: dict[str, Any] = {}
    for name, proposer, semantic_enabled, allow_net in all_arms:
        rows = await run_arm_suite(
            cases,
            proposer,
            semantic_enabled=semantic_enabled,
            allow_network=allow_net,
        )
        arms_out[name] = {
            "mode": "live_deepseek" if (name == "model" and send_live) else "offline_local",
            "semantic_enabled": semantic_enabled,
            "summary": summarize_rows(rows),
            "cases": rows,
        }

    total_paid = sum(a["summary"]["newRequests"] for a in arms_out.values())
    if not send_live:
        assert total_paid == 0, f"Offline probe must make 0 paid calls, got {total_paid}"

    payload = {
        "mode": "online_send" if send_live else "offline_4arm_verification",
        "newRequests": total_paid,
        "estimated_cost_cny": round(total_paid * REF_COST_PER_CALL_CNY, 4),
        "ref_cost_per_call_cny": REF_COST_PER_CALL_CNY,
        "max_calls_cap": max_calls,
        "v12_frozen_inputs": v12_hashes,
        "arms": arms_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 1.3 4-arm semantic confirm card probe.")
    parser.add_argument("--send", action="store_true", help="Authorize paid DeepSeek Flash calls.")
    parser.add_argument(
        "--max-calls",
        type=int,
        default=10,
        help=f"Hard cap on paid API calls (must be <= {HARD_MAX_CALLS}).",
    )
    parser.add_argument("--cases", nargs="*", default=None, help="Optional subset of case IDs.")
    parser.add_argument(
        "--arms",
        nargs="*",
        choices=["fixed_stub", "deterministic_rule", "semantic_channel_ideal_stub", "model"],
        default=None,
        help="Optional subset of arms.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "probe_offline_4arm_v1_3.json",
        help="Output JSON path.",
    )
    args = parser.parse_args()
    if args.max_calls < 0 or args.max_calls > HARD_MAX_CALLS:
        parser.error(f"--max-calls must be between 0 and {HARD_MAX_CALLS}")
    if args.send and args.out == HERE / "probe_offline_4arm_v1_3.json":
        parser.error("In --send mode, specify a fresh --out path.")

    result = asyncio.run(
        run_probe(
            send_live=args.send,
            max_calls=args.max_calls,
            out_path=args.out,
            case_ids=args.cases,
            arm_filter=args.arms,
        )
    )
    print(
        f"Mode: {result['mode']} | newRequests: {result['newRequests']} | "
        f"est_cost_cny: {result['estimated_cost_cny']}"
    )
    for name, data in result["arms"].items():
        s = data["summary"]
        print(
            f"  Arm {name:28s} ({data['mode']:13s}) | "
            f"sanity={s['sanity_passed']}/{s['sanity_total']}, "
            f"core={s['semantic_core_passed']}/{s['semantic_core_total']}, "
            f"false_success={s['false_success']}, "
            f"sem_cards={s['semantic_cards_issued']}, "
            f"zero_unconfirmed_fx={s['unconfirmed_zero_side_effects_all']}, "
            f"newRequests={s['newRequests']}"
        )
        if name == "model" and args.send:
            for row in data["cases"]:
                if row["passed"]:
                    tag = "PASS"
                elif row["false_success"]:
                    tag = "FALSE_SUCCESS"
                else:
                    tag = f"FAIL({row['failure_attribution']})"
                print(
                    f"    {row['id']} [{row['subset']:13s} | {row['category_zh']:14s}] "
                    f"{tag:34s} | mode={row['gate_mode']:16s} | diffs={row['canvas_diffs']}"
                )


if __name__ == "__main__":
    main()
