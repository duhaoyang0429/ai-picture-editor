"""Compare cross-turn memory on BFCL v4 multi_turn_base with its pinned checker."""

import asyncio
import gzip
import hashlib
import json
import keyword
import math
import random
import sys
from pathlib import Path

import httpx

from app.agent.plan import FAILED, SUCCEEDED, assemble
from app.config import ROOT_DIR
from app.eval.benchmarks.bfcl import schema
from app.eval.benchmarks.common import Client, parser

PIN = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
FILENAME = "BFCL_v4_multi_turn_base.json"
ARMS = ("A", "B", "C")
PROTOCOL = "memory-v1"
SYSTEM = "Use the available tools to fulfill the user's request."


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def messages_for(arm, history, full):
    system = SYSTEM
    if arm == "B" and history:

        def clip(text):
            text = " ".join(text.split())
            return text if len(text) <= 120 else text[:120].rstrip() + "…"

        lines = []
        for goal, reply, failed in history[-5:]:
            lines.extend(
                (
                    "用户：" + clip(goal),
                    "助手：" + (clip(reply) or "（无回复）") + ("（执行失败）" if failed else ""),
                )
            )
        system += "\n\n近期对话：\n" + "\n".join(lines)
    return [{"role": "system", "content": system}, *(full if arm in ("C", "D") else [])]


def observed_step(turn, step, index, call, reply):
    """Project a finished tool response onto the project's plan step representation."""
    function = call["function"]
    try:
        params = json.loads(function["arguments"])
    except (ValueError, TypeError):
        params = function["arguments"]
    (entry,) = assemble(
        [
            dict(
                id=f"t{turn + 1}s{step + 1}c{index + 1}",
                tool=function["name"],
                params=params,
                depends_on=[],
                status=FAILED if tool_error(reply) else SUCCEEDED,
            )
        ]
    )
    return {k: entry[k] for k in ("id", "tool", "params", "status")} | {"response": reply}


def expression(call, allowed):
    """Construct only literal calls to exposed methods; never evaluate generated code."""
    f = call["function"]
    name = f["name"]
    if name not in allowed or not name.isidentifier() or name.startswith("_"):
        return None
    try:
        args = json.loads(f["arguments"], parse_constant=lambda _: None)
    except (TypeError, ValueError):
        return None
    if not isinstance(args, dict) or any(
        not k.isidentifier() or keyword.iskeyword(k) for k in args
    ):
        return None
    return f"{name}(" + ",".join(f"{k}={v!r}" for k, v in args.items()) + ")"


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def tool_error(reply):
    if reply.startswith("Error during execution:"):
        return True
    try:
        value = json.loads(reply)
    except ValueError:
        return False
    return isinstance(value, dict) and bool(value.get("error"))


class Official:
    def __init__(self, root):
        sys.path.insert(0, str(root.resolve()))
        from bfcl_eval.constants.executable_backend_config import MULTI_TURN_FUNC_DOC_FILE_MAPPING
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
            execute_multi_turn_func_call,
        )

        self.execute = execute_multi_turn_func_call
        self.check = multi_turn_checker
        data = root / "bfcl_eval/data"
        self.cases = read_lines(data / FILENAME)
        self.gold = {
            r["id"]: r["ground_truth"] for r in read_lines(data / "possible_answer" / FILENAME)
        }
        self.tools = {}
        for cls in {cls for c in self.cases for cls in c["involved_classes"]}:
            docs = read_lines(data / "multi_turn_func_doc" / MULTI_TURN_FUNC_DOC_FILE_MAPPING[cls])
            self.tools[cls] = [
                {
                    "type": "function",
                    "function": {
                        "name": f["name"],
                        "description": f["description"]
                        + (
                            " The response field has the following schema: "
                            + json.dumps(f["response"])
                            if "response" in f
                            else ""
                        ),
                        "parameters": schema(f["parameters"]),
                    },
                }
                for f in docs
            ]


async def dialogue(client, env, case, arm, directory):
    ident = case["id"]
    target = directory / (ident + "_" + arm + ".json")
    if target.exists():
        return json.loads(target.read_text(encoding="utf8"))
    journal = target.with_suffix(".jsonl")
    saved = read_lines(journal) if journal.exists() else []
    tools = [tool for cls in case["involved_classes"] for tool in env.tools[cls]]
    allowed = {t["function"]["name"] for t in tools}
    traces, predicted, history, full = [], [], [], []
    observed = []
    force_quit = False
    for turn, user in enumerate(case["question"]):
        prefix = messages_for(arm, history, full)
        current = list(user)
        if arm == "D" and observed:
            # This view is per-request context. Do not accumulate copies in full history.
            prefix = [
                *prefix,
                {
                    "role": "user",
                    "content": "Previous tool observations (data, in execution order):\n"
                    + json.dumps(observed, ensure_ascii=False, separators=(",", ":")),
                },
            ]
        steps = []
        failed = False
        for step in range(21):  # upstream count > MAXIMUM_STEP_LIMIT (20)
            messages = prefix + current
            digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
            if len(traces) < len(saved):
                record = saved[len(traces)]
                if record["input_sha256"] != digest:
                    raise ValueError(f"Checkpoint input mismatch at {ident}/{arm}/{turn}/{step}")
            else:
                try:
                    response = await client.call(messages, tools)
                except httpx.HTTPStatusError as exc:
                    raise RuntimeError(
                        f"{ident}/{arm}/{turn}/{step}: HTTP {exc.response.status_code} "
                        f"{exc.response.text[:450]}"
                    ) from exc
                record = dict(
                    turn=turn,
                    step=step,
                    input_sha256=digest,
                    response=response,
                )
                with journal.open("a", encoding="utf8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            traces.append(record)
            msg = record["response"]["message"]
            wire = {k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")}
            current.append(wire)
            raw = msg.get("tool_calls") or []
            if not raw:
                break
            calls = [expression(c, allowed) for c in raw]
            # A fixed non-callable sentinel gives the same execution error during checker replay.
            calls = [c or "bfcl_invalid_call()" for c in calls]
            steps.append(calls)
            replies, _ = env.execute(
                calls, case["initial_config"], case["involved_classes"], arm, ident
            )
            failed = any(tool_error(r) for r in replies)
            for call, reply in zip(raw, replies, strict=True):
                current.append(dict(role="tool", tool_call_id=call["id"], content=reply))
            if arm == "D":
                observed.extend(
                    observed_step(turn, step, index, call, reply)
                    for index, (call, reply) in enumerate(zip(raw, replies, strict=True))
                )
        else:
            force_quit = True
        predicted.append(steps)
        full.extend(current)
        history.append((user[-1]["content"], msg.get("content") or "", failed))
        if force_quit:
            break
    score = (
        {"valid": False, "error_type": "force_quit"}
        if force_quit
        else env.check(predicted, env.gold[ident], case, "multi_turn_base", arm)
    )
    result = dict(
        id=ident,
        arm=arm,
        valid=score["valid"],
        error=score.get("error_type"),
        calls=predicted,
        history=history,
        trace=traces,
    )
    atomic_json(target, result)
    journal.unlink(missing_ok=True)
    return result


def paired(rows, a, b):
    pairs = {}
    for r in rows:
        pairs.setdefault(r["id"], {})[r["arm"]] = r["valid"]
    matched = [x for x in pairs.values() if a in x and b in x]
    if not matched:
        return None
    wins = sum(x[b] and not x[a] for x in matched)
    losses = sum(x[a] and not x[b] for x in matched)
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    # Resample whole paired dialogues, including ties. Report percentage points.
    size = len(matched)
    differences = [1] * wins + [-1] * losses + [0] * (size - n)
    rng = random.Random(42)
    draws = sorted(100 * sum(rng.choices(differences, k=size)) / size for _ in range(10000))
    return dict(
        n=size,
        baseline_passed=sum(x[a] for x in matched),
        memory_passed=sum(x[b] for x in matched),
        wins=wins,
        losses=losses,
        delta_pp=100 * (wins - losses) / size,
        ci95_pp=[draws[249], draws[9749]],
        p=p,
    )


async def main(args):
    env = Official(args.bfcl_root)
    cases = env.cases[: args.limit]
    arms = ("A", "B") if args.replicate_ab or args.ab_only else ARMS
    if args.working_state:
        arms = ("C", "D")
    jobs = [(c, arm) for c in cases for arm in arms]
    random.Random(43 if args.replicate_ab else 42).shuffle(jobs)
    stem = f"bfcl_{PROTOCOL}_{args.provider}_{args.model}"
    if args.replicate_ab:
        stem += "_replicate_ab"
    directory = args.output_dir / ".work" / stem
    directory.mkdir(parents=True, exist_ok=True)
    if args.summarize_saved:
        paths = [directory / (c["id"] + "_" + arm + ".json") for c, arm in jobs]
        rows = [json.loads(p.read_text(encoding="utf8")) for p in paths if p.is_file()]
        if not rows:
            raise ValueError("No completed dialogues in the checkpoint directory")
    else:
        rows = await collect(args, env, directory, jobs)
    partial = len(rows) < len(jobs)
    if partial:
        stem += "_partial"
    if args.working_state:
        stem += "_state"
    summarize(args, rows, cases, arms, stem + "_ab" if args.ab_only else stem, partial)


async def collect(args, env, directory, jobs):
    client = Client(args)
    gate = asyncio.Semaphore(args.concurrency)

    async def one(c, arm):
        async with gate:
            return await dialogue(client, env, c, arm, directory)

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one(c, arm)) for c, arm in jobs]
    finally:
        await client.http.aclose()
    return [t.result() for t in tasks]


def summarize(args, rows, cases, arms, stem, partial):
    metrics = {}
    for arm in arms:
        subset = [r for r in rows if r["arm"] == arm]
        traces = [t["response"] for r in subset for t in r["trace"]]
        metrics[arm] = dict(
            passed=sum(r["valid"] for r in subset),
            n=len(subset),
            calls=len(traces),
            **{
                k: sum(t[k] for t in traces if t[k] is not None)
                for k in ("prompt", "cached", "completion")
            },
        )
    result = dict(
        partial=partial,
        completed=len(rows),
        pin=PIN,
        protocol=PROTOCOL,
        model=args.model,
        provider=args.provider,
        ids=[c["id"] for c in cases],
        metrics=metrics,
        B_vs_A=paired(rows, "A", "B"),
        B_vs_C=paired(rows, "C", "B") if "B" in arms and "C" in arms else None,
    )
    if "D" in arms:
        result["D_vs_C"] = paired(rows, "C", "D")
    path = args.output_dir / (stem + f"_{len(cases)}.json")
    atomic_json(path, result)
    with gzip.open(path.with_suffix(".jsonl.gz"), "wt", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    cli = parser()
    cli.add_argument(
        "--summarize-saved",
        action="store_true",
        help="Export completed checkpoints without API calls",
    )
    selection = cli.add_mutually_exclusive_group()
    selection.add_argument(
        "--working-state",
        action="store_true",
        help="Full history with vs without structured completed tool steps",
    )
    selection.add_argument(
        "--replicate-ab", action="store_true", help="Independent paid A/B repetition"
    )
    selection.add_argument(
        "--ab-only",
        action="store_true",
        help="Finish the primary A/B comparison using existing checkpoints",
    )
    cli.add_argument("--bfcl-root", type=Path, default=ROOT_DIR / ".data" / ("bfcl-" + PIN))
    asyncio.run(main(cli.parse_args()))
