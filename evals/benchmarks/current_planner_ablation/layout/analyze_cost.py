"""Reconcile the collector's retained provider responses. No API client or credentials."""

import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cost_report import HERE, write_json
from cost_stats import aggregate

BASE = HERE.parent
SHARED = BASE / "shared"
ROOT = HERE.parents[3]
BEIJING = timezone(timedelta(hours=8))
PRICE = json.loads((HERE / "pricing_terms.json").read_text(encoding="utf-8-sig"))


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def price_usage(usage, model, started):
    if model != "deepseek-flash":
        raise ValueError(f"No verified rate for {model!r}")
    local = datetime.fromisoformat(started.replace("Z", "+00:00"))
    if local.tzinfo is None:
        raise ValueError(f"Missing billing timezone {started}")
    local = local.astimezone(BEIJING)
    if local.date().isoformat() != PRICE["retrieved_beijing_date"]:
        raise ValueError(f"Verify historical rate for {started}")
    peak = local.weekday() < 5 and (9 <= local.hour < 12 or 14 <= local.hour < 18)
    tariff = "peak" if peak else "off_peak"
    rate = PRICE[tariff]
    hit = usage.get("prompt_cache_hit_tokens")
    nested = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if hit is not None and nested is not None and hit != nested:
        raise ValueError("cache-hit fields disagree")
    if hit is None:
        hit = nested
    miss = usage.get("prompt_cache_miss_tokens")
    prompt = usage.get("prompt_tokens")
    output = usage.get("completion_tokens")
    for v in (hit, miss, prompt, output):
        if v is not None and (type(v) is not int or v < 0):
            raise ValueError("Invalid token count")
    if None not in (hit, miss, prompt) and hit + miss != prompt:
        raise ValueError("Cache partitions do not sum to prompt_tokens")
    if (
        None not in (prompt, output, usage.get("total_tokens"))
        and prompt + output != usage["total_tokens"]
    ):
        raise ValueError("Token total mismatch")
    cny = (
        None
        if None in (hit, miss, output)
        else (
            hit * rate["cache_hit"]
            + miss * rate["cache_miss"]
            + output * rate["completion"]
        )
        / 1e6
    )
    return dict(
        hit=hit, miss=miss, prompt=prompt, output=output, tariff=tariff, cny=cny
    )


def check_smoke(tasks):
    paired = {r["id"] for r in tasks if r["arm"] == "A"} & {
        r["id"] for r in tasks if r["arm"] == "C"
    }
    if not paired:
        raise ValueError("Smoke has no paired A/C IDs")
    checks = []
    for ident in sorted(paired):
        first = [
            next(r for r in tasks if (r["arm"], r["id"]) == (a, ident))["calls"][0]
            for a in "AC"
        ]
        assert first[0]["id"] != first[1]["id"], (
            f"{ident}: smoke response IDs not independent"
        )
        for c in first:
            if not (c["id"] and c["has_output"] and c["raw_usage"]):
                raise ValueError(
                    f"{ident}/{c['arm']}: incomplete smoke provider response"
                )
        checks.append(
            dict(
                id=ident,
                response_ids=[c["id"] for c in first],
                usage=[c["raw_usage"] for c in first],
                output_sha256=[c["output_sha256"] for c in first],
            )
        )
    return checks


def digest_obj(value):
    raw = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def require(condition, location, field):
    if not condition:
        raise ValueError(f"{location}: inconsistent or missing {field}")


def reconcile(manifest_path, partial=False):
    import importlib.util
    import sys

    man = load(manifest_path)
    pins = man["pins_sha256"]
    for name, expected in pins.items():
        require(fingerprint(BASE / name) == expected, name, "pinned SHA256")
    snap = load(SHARED / "snapshot.json")
    sys.path.insert(0, str(ROOT / snap["snapshot_root"] / "backend"))
    scorer_path = BASE / man["scorer"]
    spec = importlib.util.spec_from_file_location("layout_window2_scorer", scorer_path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    import random
    from app.agent.isolation import _wrap_data
    from verify import verify_pair

    legacy = load(BASE / man["legacy_manifest"])
    public = load(BASE / man["public_cases"])
    cases = public + load(BASE / legacy["cases"])
    raw_source = load(SHARED / "magicbrush_edit_sessions.json")
    require(
        fingerprint(SHARED / "magicbrush_edit_sessions.json")
        == "8c0f1f232124dc148e777381e492fdc104970829f619e69b4f0ddf8fd2a46615",
        "MagicBrush",
        "official revision metadata hash",
    )
    rng = random.Random(970506)
    selected = {
        k
        for n in (1, 2, 3)
        for k in rng.sample(sorted(k for k, v in raw_source.items() if len(v) == n), 12)
    }
    require(
        {r["source_id"] for r in public} == selected and len(public) == 36,
        "public",
        "official stratified sample",
    )
    for case in public:
        turns = raw_source[case["source_id"]]
        require(
            case["goal"] == turns[-1]["instruction"]
            and case["memory"] == [[t["instruction"], ""] for t in turns[:-1]],
            case["id"],
            "verbatim goal and natural history",
        )
        require(
            case["original_assets"]
            == {k: turns[-1][k] for k in ("input", "output", "mask")}
            and case["turn"] == len(turns),
            case["id"],
            "assets and turn",
        )
    initial = {}
    request_templates = {a: load(BASE / f"contract/requests/{a}.json") for a in "ABCD"}
    require(len({r["id"] for r in cases}) == len(cases), man["cases"], "distinct IDs")
    require(
        man["snapshot_sha256"] == snap["snapshot_sha256"], manifest_path, "source pin"
    )
    rows = []
    ids = set()
    files = dict(pins)
    files[manifest_path.relative_to(BASE).as_posix()] = fingerprint(manifest_path)
    interrupted = []
    roots = set()
    found = set()
    smoke = []
    unknown = []
    for case in cases:
        input_key = {k: case[k] for k in ("goal", "context", "memory", "document")}
        require(
            digest_obj(input_key) == case["input_sha256"], case["id"], "input_sha256"
        )
        for arm in "ABCD":
            loc = f"{case['id']}/{arm}"
            path = BASE / man["records"].format(**case, arm=arm)
            roots.add(path.parents[4])
            if not path.exists() and (partial or case["split"] == "holdout"):
                continue
            require(path.is_file(), loc, str(path.relative_to(BASE)))
            row = load(path)
            for key in ("id", "split", "input_sha256", "order", "block"):
                require(row[key] == case[key], loc, key)
            require(
                row["arm"] == arm and row["history_turns"] == len(case["memory"]),
                loc,
                "arm/history",
            )
            require(row["score"] == scorer.score(case, row["result"]), loc, "rescore")
            names = row["calls"]
            require(
                names
                == [
                    f"call-{i}.json"
                    for i in range(1 + row["repair_calls"] + row["revise_calls"])
                ],
                loc,
                "call count",
            )
            require(
                set(names) == {p.name for p in path.parent.glob("call-*.json")},
                loc,
                "all persisted calls",
            )
            calls = []
            files[path.relative_to(BASE).as_posix()] = fingerprint(path)
            found.add(path)
            for j, name in enumerate(names):
                rawpath = path.parent / name
                raw = load(rawpath)
                files[rawpath.relative_to(BASE).as_posix()] = fingerprint(rawpath)
                found.add(rawpath)
                body = raw["request_body"]
                require(
                    digest_obj(body) == raw["request_sha256"],
                    loc,
                    name + "/request_sha256",
                )
                require(
                    body["model"] == "deepseek-flash"
                    and body["temperature"] == 0
                    and body["thinking"] == {"type": "disabled"},
                    loc,
                    "backend options",
                )
                template = request_templates[arm]
                require(
                    {k: v for k, v in body.items() if k != "messages"}
                    == {k: v for k, v in template.items() if k != "messages"},
                    loc,
                    "full non-message fields including ordered tools",
                )
                if j == 0:
                    initial[case["id"], arm] = body
                    if arm in "AB":
                        tail = (
                            _wrap_data("canvas_state", case["context"])
                            + "\n\n"
                            + _wrap_data("user_goal", case["goal"])
                        )
                        require(
                            body["messages"][-1] == {"role": "user", "content": tail}
                            and body["messages"][0] == template["messages"][0],
                            loc,
                            "native rules, canvas and goal",
                        )
                if case["split"] == "public":
                    require(
                        raw["started"] >= man["public_frozen_at"],
                        loc,
                        "public protocol precedes charging",
                    )
                response = raw["response"]
                require(
                    response.get("id") and response["id"] not in ids,
                    loc,
                    name + "/response.id",
                )
                ids.add(response["id"])
                require(
                    response.get("choices") and response["choices"][0].get("message"),
                    loc,
                    name + "/response.choices",
                )
                msg = response["choices"][0]["message"]
                started = datetime.fromtimestamp(raw["started"], BEIJING).isoformat()
                usage = response.get("usage") or {}
                billing = price_usage(usage, response["model"], started)
                rates = PRICE[billing["tariff"]]
                require(
                    man["rates_per_million"]
                    == {
                        "hit": rates["cache_hit"],
                        "miss": rates["cache_miss"],
                        "completion": rates["completion"],
                    },
                    loc,
                    "price terms",
                )
                if billing["cny"] is None:
                    unknown.append(
                        {
                            "case_arm": loc,
                            "file": name,
                            "missing": [
                                k
                                for k in ("hit", "miss", "output")
                                if billing[k] is None
                            ],
                        }
                    )
                expected = (
                    "plan"
                    if j == 0
                    else "repair_plan"
                    if j <= row["repair_calls"]
                    else "revise"
                )
                require(raw["stage"] == expected, loc, "stage")
                calls.append(
                    dict(
                        **billing,
                        id=response["id"],
                        arm=arm,
                        path=expected,
                        ms=raw["latency_ms"],
                        started=started,
                        has_output=bool(msg.get("content") or msg.get("tool_calls")),
                        raw_usage=usage,
                        output_sha256=digest_obj(msg),
                    )
                )
            known = aggregate(c["cny"] for c in calls)
            if known is not None:
                require(abs(known - row["cost_cny"]) < 1e-10, loc, "cost_cny")
            attempt_path = path.parent / "attempts.jsonl"
            if attempt_path.exists():
                files[attempt_path.relative_to(BASE).as_posix()] = fingerprint(
                    attempt_path
                )
                for line in attempt_path.read_text(encoding="utf8").splitlines():
                    interrupted.append(
                        {
                            "case_arm": loc,
                            "phase": case["phase"],
                            "attempt": json.loads(line),
                            "cny": None,
                        }
                    )
            normalized = dict(
                id=row["id"],
                arm=arm,
                split=case["split"],
                source_class=case["source"],
                type=case["type"],
                order=case["order"],
                history=row["history_turns"],
                block=case["block"],
                passed=row["score"]["passed"],
                ms=row["elapsed_ms"],
                started=row["started"],
                calls=calls,
                source=path.relative_to(BASE).as_posix(),
            )
            (rows if case["phase"] == "formal" else smoke).append(normalized)
    for case in cases:
        for on, off in (("A", "C"), ("B", "D")):
            key = case["id"]
            if (key, on) in initial and (key, off) in initial:
                try:
                    verify_pair(initial[key, on], initial[key, off], case)
                except AssertionError as exc:
                    raise ValueError(
                        f"{key}/{on}-{off}: actual layout pair mismatch"
                    ) from exc
    if not partial:
        require(
            len(smoke) == man["expected_smoke"]
            and sum(r["split"] in ("public", "golden") for r in rows)
            == man["expected_formal"],
            manifest_path,
            "expected counts",
        )
        for directory in roots:
            extra = {
                p
                for pattern in ("call-*.json", "result.json")
                for p in directory.rglob(pattern)
            } - found
            require(
                not extra,
                manifest_path,
                f"unmapped records {sorted(map(str, extra))[:6]}",
            )
    return man, cases, rows, smoke, interrupted, files, unknown


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check completed records without publishing final numbers",
    )
    parser.add_argument("--manifest", type=Path, default=SHARED / "run_manifest.json")
    args = parser.parse_args()
    if not args.check and not (SHARED / "COLLECTION_DONE.json").exists():
        raise SystemExit("Final collection marker pending.")
    man, cases, rows, smoke, interrupts, files, unknown = reconcile(
        args.manifest, args.check
    )
    smoke_checks = check_smoke(smoke)
    write_json(
        HERE / "smoke_audit.json",
        dict(snapshot_sha256=man["snapshot_sha256"], cases=smoke_checks),
    )
    if unknown:
        write_json(SHARED / "layout_usage_gaps.json", unknown)
    print(
        f"Reconciled {len(smoke)} smoke, {len(rows)} formal records; {len(interrupts)} interrupted attempts; {len(unknown)} missing usages."
    )
    # The public-planner analysis was superseded by BFCL200. This command only reconciles the earlier records.


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, AssertionError) as exc:
        write_json(SHARED / "layout_reconciliation_issue.json", {"error": str(exc)})
        raise
