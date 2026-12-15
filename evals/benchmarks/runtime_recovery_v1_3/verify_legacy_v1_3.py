"""Round 1.3 regression verifier for Stage 1's 20-case 4-arm (A/P/E/B) benchmark & PIE 160.

Leaves ../runtime_recovery/, ../runtime_recovery_v1_1/, and ../runtime_recovery_v1_2/ untouched.
Verifies zero regression on dev (14), holdout (6), and PIE (160) after Round 1.3 changes.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE1 = HERE.parent / "runtime_recovery"
STAGE1_ZIP = HERE.parent / "runtime_recovery_v1_1" / "stage1_baseline.zip"
BACKEND = HERE.parents[2] / "backend"
OPEN = json.loads((STAGE1 / "opening.json").read_text("utf8"))
WORK = HERE.parent / ".work"
ROUTES_V1_1 = {
    "app/agent/reflection.py",
    "app/models/tool_run.py",
    "app/services/agent.py",
    "app/services/runs.py",
    "app/services/sessions.py",
    "app/services/tools.py",
    "app/tasks/tools.py",
}
ROUTES_V1_3 = (
    "app/agent/graph.py",
    "app/agent/reflection.py",
    "app/models/tool_run.py",
    "app/schemas/agent.py",
    "app/services/agent.py",
    "app/services/runs.py",
    "app/services/sessions.py",
    "app/services/tools.py",
    "app/tasks/tools.py",
)
ARMS = ("A", "P", "E", "B")
HOLDOUT = "18812c7e7d983c52fdb082e0acea6921c479710bd79369b5392990d5cb7e288c"


def digest(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def baseline(name: str) -> str:
    if name in ROUTES_V1_1:
        blob = subprocess.check_output(
            ["git", "show", OPEN["commit"] + ":backend/" + name], cwd=BACKEND
        )
    else:
        with zipfile.ZipFile(STAGE1_ZIP, "r") as zf:
            blob = zf.read("backend/" + name)
    assert digest(blob) == OPEN["files"]["backend/" + name], name
    return blob.decode("utf8")


def span(text: str, start: str, stop: str, *, after: str | None = None) -> str:
    base = text.index(after) if after is not None else 0
    idx = text.index(start, base)
    return text[idx : text.index(stop, idx)]


def sources(arm: str) -> dict[str, str]:
    old = {name: baseline(name) for name in ROUTES_V1_3}
    new = {name: (BACKEND / name).read_text("utf8") for name in ROUTES_V1_3}
    if arm == "A":
        return old
    if arm == "B":
        return new

    if arm == "P":
        # Round 1.3 plan validation & recovery_canvas enabled on top of A's execution layer.
        mixed = old["app/services/agent.py"]
        mixed = (
            new["app/services/agent.py"][: new["app/services/agent.py"].index("logger = ")]
            + mixed[mixed.index("logger = ") :]
        )
        mixed = mixed.replace("from app import agent, events", "from app import agent")
        mixed = mixed.replace(
            span(mixed, "async def confirm(", "async def cancel("),
            span(new["app/services/agent.py"], "async def confirm(", "async def cancel("),
        )
        helper = span(new["app/services/agent.py"], "def _canvas_key(", "async def _reflect(")
        mixed = mixed.replace("async def _reflect(", helper + "async def _reflect(")
        old_replan_tail = span(
            mixed,
            "    document = LayerDocument.model_validate(record.document)",
            "\n\nasync def _advance(",
            after="async def _reflect(",
        )
        new_replan_tail = span(
            new["app/services/agent.py"],
            "    remaining = [",
            "\n\nasync def _advance(",
            after="async def _reflect(",
        )
        mixed = mixed.replace(old_replan_tail, new_replan_tail, 1)
        result = dict(old)
        result["app/agent/graph.py"] = new["app/agent/graph.py"]
        result["app/agent/reflection.py"] = new["app/agent/reflection.py"]
        result["app/schemas/agent.py"] = new["app/schemas/agent.py"]
        result["app/services/agent.py"] = mixed
        return result

    assert arm == "E"
    # Round 1.3 execution/re-entry/delivery reliability enabled, plan validation reverted to A.
    mixed = new["app/services/agent.py"]
    mixed = mixed.replace(
        span(mixed, "async def confirm(", "async def cancel("),
        span(old["app/services/agent.py"], "async def confirm(", "async def cancel("),
    )
    new_reflect = span(mixed, "async def _reflect(", "\n\nasync def _advance(")
    old_replan_tail = (
        "    remaining = remaining_tools\n"
        + span(
            old["app/services/agent.py"],
            "    document = LayerDocument.model_validate(record.document)",
            "\n\nasync def _advance(",
            after="async def _reflect(",
        )
    )
    patched_reflect = new_reflect.replace(
        span(new_reflect, "    if (\n        run.result", "    remaining_tools = ["),
        "    if (\n"
        "        failure_kind not in reflection.REPLAN_KINDS\n"
        "        or run.result\n"
        "        or any(step.get(\"replanned\") for step in steps)\n"
        "        or any(s[\"status\"] == plan_mod.CANCELED and not s.get(\"superseded\")"
        " for s in steps)\n"
        "    ):\n"
        "        failed[\"status\"] = plan_mod.FAILED\n"
        "        failed[\"failure_kind\"] = failure_kind\n"
        "        return await _stop_on_failure(session, turn, steps, error)\n\n"
        "    try:\n"
        "        record = await sessions.load_fresh(session, turn.session_id)\n"
        "    except sessions.SessionNotFound:\n"
        "        failed[\"status\"] = plan_mod.FAILED\n"
        "        failed[\"failure_kind\"] = failure_kind\n"
        "        return await _stop_on_failure(session, turn, steps, error)\n\n",
        1,
    )
    patched_reflect = patched_reflect.replace(
        "    remaining_tools = [s[\"tool\"] for s in remaining_snapshot]",
        "    remaining_tools = [\n"
        "        s[\"tool\"]\n"
        "        for s in steps\n"
        "        if s[\"status\"] in {plan_mod.PENDING, plan_mod.WAITING}"
        " and not s.get(\"superseded\")\n"
        "    ]",
        1,
    )
    patched_reflect = patched_reflect.replace(
        span(patched_reflect, "    semantic_notice = (", "    # 释放 AgentRun 行锁"),
        "",
        1,
    )
    patched_reflect = patched_reflect.replace(
        span(patched_reflect, "    try:\n        if semantic_notice", "    except Exception:"),
        "    try:\n"
        "        reply, revised = await agent.revise(\n"
        "            goal,\n"
        "            context,\n"
        "            history,\n"
        "            failed_snapshot,\n"
        "            error,\n"
        "            remaining_tools,\n"
        "        )\n",
        1,
    )
    patched_reflect = (
        patched_reflect[: patched_reflect.index("    remaining = [")] + old_replan_tail
    )
    mixed = mixed.replace(new_reflect, patched_reflect, 1)
    result = dict(new)
    result["app/agent/reflection.py"] = old["app/agent/reflection.py"]
    result["app/services/agent.py"] = mixed
    return result


def arm_run(arm: str, split: str) -> None:
    sys.path.insert(0, str(STAGE1))
    sys.path.insert(0, str(BACKEND))
    import app
    import app.config  # noqa: F401

    WORK.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK, prefix=f"v1_3-{arm}-") as tmp:
        tree = Path(tmp)
        shutil.copytree(
            BACKEND / "app", tree / "app", ignore=shutil.ignore_patterns("__pycache__")
        )
        code = sources(arm)
        for path, source in code.items():
            (tree / path).write_text(source, encoding="utf8")
        app.__path__.insert(0, str(tree / "app"))
        from app.agent import graph, reflection
        from app.models import tool_run
        from app.schemas import agent as agent_schema
        from app.services import agent, runs, sessions, tools
        from app.tasks import tools as task_tools

        loaded = (
            graph,
            reflection,
            tool_run,
            agent_schema,
            agent,
            runs,
            sessions,
            tools,
            task_tools,
        )
        for module, filename in zip(loaded, ROUTES_V1_3, strict=True):
            assert Path(module.__file__).resolve() == (tree / filename).resolve(), filename

        if split == "pie":
            from pie_probe import main as pie_main

            asyncio.run(pie_main())
            return

        from trial import evaluate

        cases = json.loads((STAGE1 / f"{split}.json").read_text("utf8"))
        rows = asyncio.run(evaluate(cases))
        hashes = {name: digest(src.encode()) for name, src in code.items()}
        print(json.dumps({"source": hashes, "cases": rows}, ensure_ascii=False))


def summarize(rows: list[dict]) -> dict:
    recovery = [r for r in rows if r["expected"] == "recover"]
    refused = [r for r in rows if r["expected"] == "reject"]
    return dict(
        n=len(rows),
        eligible=len(recovery),
        recoveries=sum(r["passed"] for r in recovery),
        refusal_cases=len(refused),
        correct_refusals=sum(r["passed"] for r in refused),
        correct=sum(r["passed"] for r in rows),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "false_block",
                "interrupted",
                "conflicting_writes",
                "false_success",
                "invalid_repeat",
                "outside",
                "duplicate",
                "planner_calls",
                "tools",
                "image_calls",
            )
        },
    )


def compare_with_stage1(split: str, output: dict) -> dict:
    stage1 = json.loads((STAGE1 / f"{split}_results.json").read_text("utf8"))
    if split == "pie":
        return {
            arm: {
                "same": output["arms"][arm] == stage1["arms"][arm],
                "v1_0_outside_mae": stage1["arms"][arm]["outside_mae_executed_only"],
                "v1_3_outside_mae": output["arms"][arm]["outside_mae_executed_only"],
            }
            for arm in ("A", "B")
        }
    report = {}
    for arm in ARMS:
        s1_sum = stage1["arms"][arm]["summary"]
        s2_sum = output["arms"][arm]["summary"]
        s1_cases = {c["id"]: c["passed"] for c in stage1["arms"][arm]["cases"]}
        s2_cases = {c["id"]: c["passed"] for c in output["arms"][arm]["cases"]}
        report[arm] = {
            "summary_identical": s1_sum == s2_sum,
            "summary_diffs": {k: [s1_sum[k], s2_sum[k]] for k in s1_sum if s1_sum[k] != s2_sum[k]},
            "changed_cases": [cid for cid in s1_cases if s1_cases[cid] != s2_cases[cid]],
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--split", choices=["dev", "holdout", "pie"], default="dev")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    assert Path.cwd() == BACKEND and __debug__, "Run from backend without -O"
    os.environ.update(IMAGE_PROVIDER="mock", DEEPSEEK_API_KEY="", DASHSCOPE_API_KEY="")
    assert digest((STAGE1 / "holdout.json").read_bytes()) == HOLDOUT

    if args.arm:
        arm_run(args.arm, args.split)
        return

    output = {"split": args.split, "arms": {}}
    for arm in ("A", "B") if args.split == "pie" else ARMS:
        raw = subprocess.check_output(
            [sys.executable, "-B", "-X", "utf8", __file__, "--arm", arm, "--split", args.split],
        )
        data = json.loads(raw)
        if args.split != "pie":
            data["summary"] = summarize(data["cases"])
        print(arm, data.get("summary", data), flush=True)
        output["arms"][arm] = data

    if args.split != "pie":
        paired = zip(*(output["arms"][a]["cases"] for a in ARMS), strict=True)
        for group in paired:
            assert len({(r["id"], r["request_hash"], r["first_error"]) for r in group}) == 1

    output["vs_stage1"] = compare_with_stage1(args.split, output)
    print("vs_stage1:", json.dumps(output["vs_stage1"], ensure_ascii=False), flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()
