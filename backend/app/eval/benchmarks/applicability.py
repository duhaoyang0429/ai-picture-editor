"""Held-out 2×2 ablation of applicability and the single-turn contract."""

import asyncio
import json
import random

from app.eval.benchmarks import bfcl, oneshot
from app.eval.benchmarks.common import cost, parser, run, sample

APPLICABILITY = (
    " Select a tool only if its documented purpose accomplishes a requested action or a "
    "necessary prerequisite. A shared topic alone is insufficient. If one call suffices, "
    "use it alone. Ground required arguments in the request, available context, or documented "
    "defaults. If a critical value is missing, ask for it. If no tool fits, answer without tools."
)
PROMPTS = {
    "base": bfcl.BASE_PROMPT,
    "selection": bfcl.BASE_PROMPT + APPLICABILITY,
    "contract": bfcl.BASE_PROMPT + oneshot.CONTRACT,
    "both": bfcl.BASE_PROMPT + APPLICABILITY + oneshot.CONTRACT,
}


def dataset(limit=None):
    groups = bfcl.strata()
    previous = sample(groups, 50, None) + oneshot.dataset()
    seen = {json.dumps(c["question"], sort_keys=True) for c in previous}
    fresh = {
        g: [c for c in rows if json.dumps(c["question"], sort_keys=True) not in seen]
        for g, rows in groups.items()
    }
    cases = sample(fresh, 50, None)
    rng = random.Random(42)
    arms = list(PROMPTS)
    for index, category in enumerate(groups):
        subset = [case for case in cases if case["category"] == category]
        rng.shuffle(subset)
        for position, case in enumerate(subset):
            offset = (position + index) % len(arms)
            case["order"] = arms[offset:] + arms[:offset]
    return cases[:limit]


async def evaluate(client, case):
    return await oneshot.evaluate_arms(client, case, case["order"], PROMPTS)


def summary(rows):
    out = {}
    for name, group in [
        ("overall", rows),
        ("multi_call", [r for r in rows if r["expected_count"] > 1]),
        *((g, [r for r in rows if r["category"] == g]) for g in bfcl.CATEGORIES),
    ]:
        out[name + ".n"] = len(group)
        for arm in PROMPTS:
            prefix = name + "." + arm
            out[prefix + ".correct"] = sum(r[arm]["ok"] for r in group)
            out[prefix + ".too_many"] = sum(r[arm]["count"] > r["expected_count"] for r in group)
            out[prefix + ".too_few"] = sum(r[arm]["count"] < r["expected_count"] for r in group)
            out[prefix + ".gains_vs_base"] = sum(
                r[arm]["ok"] and not r["base"]["ok"] for r in group
            )
            out[prefix + ".losses_vs_base"] = sum(
                r["base"]["ok"] and not r[arm]["ok"] for r in group
            )
    for arm in PROMPTS:
        out.update({arm + "." + k: v for k, v in cost([[r[arm]["trace"]] for r in rows]).items()})
    return out


if __name__ == "__main__":
    args = parser().parse_args()
    asyncio.run(
        run(args, "bfcl_applicability", dataset(args.limit), evaluate, summary, bfcl.SOURCE)
    )
