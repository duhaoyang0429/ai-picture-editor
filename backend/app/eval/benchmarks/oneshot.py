"""Transfer the domain-independent single-turn rule from commit 097e506 to BFCL."""

import asyncio
import json
import math
import random

from app.agent.guard import verify
from app.eval.benchmarks.bfcl import (
    BASE_PROMPT,
    CATEGORIES,
    SOURCE,
    ast_score,
    decode,
    strata,
    tool_catalog,
)
from app.eval.benchmarks.common import cost, parser, run, sample

CONTRACT = (
    " You are a single-turn planner. The server will not return tool results for another "
    "planning turn. When the request requires multiple actions, emit all necessary tool calls "
    "in this response, in the requested order. Do not stop after the first action to wait "
    "for its result."
)


def dataset(limit=None):
    groups = strata()
    previous = sample(groups, 50, None)
    seen = {json.dumps(c["question"], sort_keys=True) for c in previous}
    fresh = {
        k: [c for c in rows if json.dumps(c["question"], sort_keys=True) not in seen]
        for k, rows in groups.items()
    }
    cases = sample(fresh, 50, None)
    # Counterbalance which arm runs first within each category.
    rng = random.Random(42)
    for group in groups:
        order = ["P0", "P1"] * 25
        rng.shuffle(order)
        for case, first in zip((c for c in cases if c["category"] == group), order, strict=True):
            case["first"] = first
    return cases[:limit]


async def evaluate(client, case):
    order = ("P0", "P1") if case["first"] == "P0" else ("P1", "P0")
    return await evaluate_arms(
        client, case, order, {"P0": BASE_PROMPT, "P1": BASE_PROMPT + CONTRACT}
    )


async def evaluate_arms(client, case, order, prompts):
    tools, schemas, names = tool_catalog(case)
    gold = case["gold"]
    row = dict(category=case["category"], first=order[0], expected_count=len(gold))
    for arm in order:
        system = prompts[arm]
        messages = [{"role": "system", "content": system}, *case["question"][0]]
        reply = await client.call(messages, tools)
        calls = decode(reply, names)
        ok = (
            reply["finish"] in ("tool_calls", "stop")
            and not verify(calls, schemas)
            and ast_score(calls, gold)
        )
        row[arm] = dict(ok=ok, count=len(calls), calls=calls, trace=reply, system=system)
    return row


def summary(rows):
    out = {}
    for group in ("overall", *CATEGORIES):
        subset = [r for r in rows if group == "overall" or r["category"] == group]
        if not subset:
            continue
        out[group + ".n"] = len(subset)
        for arm in ("P0", "P1"):
            prefix = group + "." + arm
            out[prefix + ".correct"] = sum(r[arm]["ok"] for r in subset)
            out[prefix + ".too_few"] = sum(r[arm]["count"] < r["expected_count"] for r in subset)
            out[prefix + ".too_many"] = sum(r[arm]["count"] > r["expected_count"] for r in subset)
        gain = sum(r["P1"]["ok"] and not r["P0"]["ok"] for r in subset)
        loss = sum(r["P0"]["ok"] and not r["P1"]["ok"] for r in subset)
        n = gain + loss
        out[group + ".gain"] = gain
        out[group + ".loss"] = loss
        out[group + ".mcnemar_p"] = min(
            1.0, 2 * sum(math.comb(n, i) for i in range(min(gain, loss) + 1)) / 2**n
        )
    for arm in ("P0", "P1"):
        out.update({arm + "." + k: v for k, v in cost([[r[arm]["trace"]] for r in rows]).items()})
    return out


if __name__ == "__main__":
    args = parser().parse_args()
    asyncio.run(run(args, "bfcl_oneshot", dataset(args.limit), evaluate, summary, SOURCE))
