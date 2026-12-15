"""Paired native-function-calling evaluation on the BFCL static Python subset."""

import asyncio
import json
import re
import time
from collections import Counter
from dataclasses import asdict

from app.agent.guard import drifted, repair_prompt, verify
from app.eval.benchmarks.common import cost, data, parser, run, sample

SOURCE = (
    "https://raw.githubusercontent.com/ShishirPatil/gorilla/"
    "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data"
)
CATEGORIES = ("multiple", "parallel", "parallel_multiple", "irrelevance")
BASE_PROMPT = (
    "Select all tool calls needed to answer the user. "
    "If none are suitable, respond without calling a tool."
)


def strata():
    groups = {}
    for category in CATEGORIES:
        name = f"BFCL_v4_{category}.json"
        gold = (
            {}
            if category == "irrelevance"
            else {r["id"]: r["ground_truth"] for r in data(SOURCE, "possible_answer/" + name)}
        )
        groups[category] = [
            dict(r, category=category, gold=[] if category == "irrelevance" else gold[r["id"]])
            for r in data(SOURCE, name)
        ]
    return groups


def dataset(limit):
    return sample(strata(), 50, limit)


def schema(raw):
    typ = raw.get("type", "any")
    converted = {
        k: v for k, v in raw.items() if k in {"description", "enum", "required", "default"}
    }
    if typ != "any":
        converted["type"] = {"dict": "object", "tuple": "array", "float": "number"}.get(typ, typ)
    if "properties" in raw:
        converted["properties"] = {k: schema(v) for k, v in raw["properties"].items()}
        converted["additionalProperties"] = False
    if "items" in raw:
        converted["items"] = schema(raw["items"])
    return converted


def equal(actual, expected):
    if isinstance(actual, str) and isinstance(expected, str):

        def norm(s):
            return re.sub(r"[ ,./_*^\-]", "", s.lower()).replace("'", '"')

        return norm(actual) == norm(expected)
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            equal(a, b) for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(actual, dict) and isinstance(expected, dict):
        return matches_params(actual, expected)
    if type(actual) is bool or type(expected) is bool:
        return actual is expected
    return actual == expected


def matches_params(params, options):
    if not isinstance(params, dict) or params.keys() - options.keys():
        return False
    for k, allowed in options.items():
        if k not in params:
            if "" not in allowed:
                return False
        elif not any(equal(params[k], v) for v in allowed):
            return False
    return True


def ast_score(calls, gold):
    """Perfect one-to-one matching, including repeated uses of the same function."""
    if len(calls) != len(gold):
        return False
    edges = [
        [
            i
            for i, g in enumerate(gold)
            if c["tool"] in g and matches_params(c["params"], g[c["tool"]])
        ]
        for c in calls
    ]
    owner = {}

    def assign(j, seen):
        for i in edges[j]:
            if i not in seen:
                seen.add(i)
                if i not in owner or assign(owner[i], seen):
                    owner[i] = j
                    return True
        return False

    return all(assign(j, set()) for j in range(len(calls)))


def decode(reply, names):
    calls = []
    for raw in reply["message"].get("tool_calls") or []:
        f = raw["function"]
        try:
            args = json.loads(f["arguments"])
        except (ValueError, TypeError):
            args = f["arguments"]
        calls.append({"tool": names.get(f["name"], f["name"]), "params": args})
    return calls


def mismatch(calls, gold):
    if not gold:
        return "irrelevant_tool_call"
    if len(calls) != len(gold):
        return "call_count"
    if Counter(c["tool"] for c in calls) != Counter(next(iter(g)) for g in gold):
        return "tool_selection"
    return "argument_value_or_reference"


def tool_catalog(case):
    tools, schemas, names = [], {}, {}
    for f in case["function"]:
        name = f["name"]
        alias = re.sub(r"[^A-Za-z0-9_-]", "_", name)
        if alias in names:
            raise ValueError("Function alias collision")
        names[alias] = name
        schemas[name] = schema(f["parameters"])
        tools.append(
            {
                "type": "function",
                "function": dict(
                    name=alias, description=f["description"], parameters=schemas[name]
                ),
            }
        )
    return tools, schemas, names


async def evaluate(client, case):
    tools, schemas, names = tool_catalog(case)
    messages = [{"role": "system", "content": BASE_PROMPT}, *case["question"][0]]
    trace = [await client.call(messages, tools)]
    original = decode(trace[0], names)
    start_verify = time.perf_counter()
    issues = verify(original, schemas)
    accepted = original
    block = None
    if trace[0]["finish"] not in ("stop", "tool_calls"):
        accepted, block = [], "incomplete"
    elif any(e.kind == "unknown_tool" for e in issues):
        accepted, block = [], "unknown_tool"
    elif issues:
        prompt = repair_prompt(original, issues)
        trace.append(await client.call([*messages, {"role": "user", "content": prompt}], tools))
        revised = decode(trace[-1], names)
        if trace[-1]["finish"] not in ("stop", "tool_calls") or verify(revised, schemas):
            accepted, block = [], "failed_repair"
        elif drifted(original, revised, issues):
            accepted, block = [], "drift"
        else:
            accepted = revised
    overhead_ms = (time.perf_counter() - start_verify) * 1000
    final_kinds = [e.kind for e in verify(accepted, schemas)]
    a0 = (
        not issues
        and ast_score(original, case["gold"])
        and trace[0]["finish"] in ("stop", "tool_calls")
    )
    a1 = not final_kinds and ast_score(accepted, case["gold"]) and block != "incomplete"
    return dict(
        category=case["category"],
        trace=trace,
        original=original,
        accepted=accepted,
        issues=[asdict(e) for e in issues],
        block=block,
        A0=a0,
        A1=a1,
        final_kinds=final_kinds,
        overhead_ms=overhead_ms,
        residual=None
        if a1
        else block or mismatch(accepted, case["gold"]),
    )


def summary(rows):
    out = {}
    for arm, field in (("A0", "original"), ("A1", "accepted")):
        for c in ("overall", *CATEGORIES):
            group = [r for r in rows if c == "overall" or r["category"] == c]
            if group:
                out[f"{arm}.{c}"] = sum(r[arm] for r in group) / len(group)
        irr = [r for r in rows if r["category"] == "irrelevance"]
        out[f"{arm}.FPR"] = sum(bool(r[field]) for r in irr) / len(irr) if irr else None
        traces = [r["trace"][:1] if arm == "A0" else r["trace"] for r in rows]
        out.update({f"{arm}.{k}": v for k, v in cost(traces).items()})
    for kind in ("schema", "type", "unknown_tool"):
        group = [r for r in rows if any(kind == "schema" or e["kind"] == kind for e in r["issues"])]
        remaining = sum(any(kind == "schema" or k == kind for k in r["final_kinds"]) for r in group)
        out[kind + ".eliminated"] = 1 - remaining / len(group) if group else None
        out[kind + ".affected"] = len(group)
        out[kind + ".repaired"] = sum(r["block"] is None for r in group)
    out["drift_blocks"] = sum(r["block"] == "drift" for r in rows)
    out["latency_delta_ms"] = sum(r["overhead_ms"] for r in rows) / len(rows)
    out["A1.ms"] = out["A0.ms"] + out["latency_delta_ms"]
    out["residual"] = dict(Counter(r["residual"] for r in rows if r["residual"]))
    return out


if __name__ == "__main__":
    args = parser().parse_args()
    asyncio.run(run(args, "bfcl", dataset(args.limit), evaluate, summary, SOURCE))
