"""Independent offline replay and the full-sample paired BFCL token estimate."""

import asyncio
import csv
import json
from datetime import datetime

import numpy as np
from scipy.stats import beta

from native_run import (
    BASE,
    HERE,
    OUT,
    PREVIOUS,
    SHARED,
    dialogue,
    digest,
    environment,
    load,
    save,
    schedule,
    sha,
)


def quant(v):
    values = np.asarray(v, dtype=float)
    good = values[np.isfinite(values)]
    return list(np.percentile(good, [2.5, 97.5])) if len(good) else [None, None]


def cp(k, n):
    return (
        beta.ppf(0.0125, k, n - k + 1) if k else 0.0,
        beta.ppf(0.9875, k + 1, n - k) if k < n else 1.0,
    )


def group(pairs):
    n = len(pairs)
    idx = np.random.default_rng(42).integers(n, size=(10000, n))
    sums, draws = {}, {}
    for arm in "AC":
        rows = [p[arm] for p in pairs]
        calls = [v for r in rows for v in r["request_ms"]]
        passed = np.array([r["passed"] for r in rows], dtype=int)
        tokens = np.array([r["total_tokens"] for r in rows])
        denominator = passed[idx].sum(axis=1)
        draws[arm] = np.divide(tokens[idx].sum(axis=1), denominator,
            out=np.full(len(denominator), np.nan), where=denominator != 0)
        sums[arm] = {
            "tasks": n,
            "passed": int(passed.sum()),
            "success_rate": float(passed.mean()),
            "unknown_attempts": sum(r["unknown_attempts"] for r in rows),
            "total_tokens": int(tokens.sum()),
            "tokens_per_task": float(tokens.mean()),
            "tokens_per_pass": float(tokens.sum()/passed.sum()) if passed.sum() else None,
            "calls": sum(r["calls"] for r in rows),
            "force_quit": sum(r["force_quit"] for r in rows),
            "hit": sum(r["hit"] for r in rows)
            if all(r["hit"] is not None for r in rows)
            else None,
            "miss": sum(r["miss"] for r in rows)
            if all(r["miss"] is not None for r in rows)
            else None,
            "prompt": sum(r["prompt"] for r in rows)
            if all(r["prompt"] is not None for r in rows)
            else None,
            "completion": sum(r["completion"] for r in rows)
            if all(r["completion"] is not None for r in rows)
            else None,
            "request_ms_p50_p95": list(np.percentile(calls, [50, 95])),
            "task_request_seconds_p50_p95": list(
                np.percentile([sum(r["request_ms"]) / 1000 for r in rows], [50, 95])
            ),
        }
    wins = sum(p["A"]["passed"] and not p["C"]["passed"] for p in pairs)
    losses = sum(p["C"]["passed"] and not p["A"]["passed"] for p in pairs)
    lo, hi = cp(wins, n)
    l2, h2 = cp(losses, n)
    aa, cc = [sums[k]["tokens_per_pass"] for k in "AC"]
    delta = draws["C"] - draws["A"]
    return {
        "n": n,
        "arms": sums,
        "tokens_per_pass_delta_C_minus_A": cc - aa if None not in (aa, cc) else None,
        "tokens_per_pass_delta_ci95": quant(delta),
        "bootstrap_undefined_fraction": float(sum(~np.isfinite(delta)) / len(delta)),
        "tokens_per_pass_reduction_vs_C": 1 - aa / cc if cc and aa is not None else None,
        "quality_A_minus_C": (wins - losses) / n,
        "quality_ci95": [lo - h2, hi - l2],
        "noninferior_5pp": bool(lo - h2 >= -0.05),
        "A_only": wins,
        "C_only": losses,
    }


async def audit():
    plan = load(OUT / "manifest.json")
    pin = load(OUT / "source_pin.json")
    assert pin["native_run_sha256"] == digest(
        (HERE / "native_run.py").read_bytes()
    ) and pin["manifest_sha256"] == sha(plan)
    files = {}
    seen = set()
    pairs = []
    ledger = []
    gate = SHARED / "W2_COLLECTION_DONE.json"
    assert gate.is_file()
    gate_info = load(gate)
    assert gate_info["ready_for_window3_timing"] and gate_info["status"] == "complete"
    earliest = datetime.fromisoformat(gate_info["completed_utc"])
    old_ids = set()
    for prev in (PREVIOUS / "run").rglob("*.jsonl"):
        for line in prev.read_text(encoding="utf8").splitlines():
            old_ids.add(json.loads(line).get("request_id"))
    epochs = []
    for p in [
        OUT / "manifest.json",
        OUT / "source_pin.json",
        OUT / "smoke_input.json",
        gate,
    ]:
        files[p.relative_to(BASE).as_posix()] = digest(p.read_bytes())
    for arm in "AC":
        p = OUT / "smoke" / (arm + ".json")
        r = load(p)
        assert r["request_sha256"] == plan["smoke_body_hashes"][arm]
        assert (
            r["response"]["id"] not in old_ids
            and datetime.fromisoformat(r["start"]) >= earliest
        )
        seen.add(r["response"]["id"])
        files[p.relative_to(BASE).as_posix()] = digest(p.read_bytes())
    assert len(seen) == 2
    with environment() as ctx:
        env = ctx[0]
        by_id = {c["id"]: c for c in env.cases}
        assert len(by_id) == 200 and plan["jobs"] == schedule(env)
        for job in plan["jobs"]:
            pair = {}
            for arm in "AC":
                folder = OUT / "formal" / job["id"] / arm
                result = await dialogue(
                    ctx, None, by_id[job["id"]], arm, sha(plan), offline=True
                )
                require_files = set(result["calls"])
                assert {p.name for p in folder.glob("t*-s*.json")} == require_files
                files[(folder / "result.json").relative_to(BASE).as_posix()] = digest(
                    (folder / "result.json").read_bytes()
                )
                usages = []
                times = []
                for name in result["calls"]:
                    p = folder / name
                    r = load(p)
                    raw = r["response"]
                    assert (
                        raw["id"]
                        and raw["id"] not in seen
                        and raw["model"] == "deepseek-flash"
                    )
                    assert (
                        raw["id"] not in old_ids
                        and datetime.fromisoformat(r["start"]) >= earliest
                    )
                    epochs.append(r["start"])
                    seen.add(raw["id"])
                    assert r["tools_sha256"] == plan["tools_sha256"][job["id"]]
                    usage = raw["usage"]
                    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
                    times.append(r["ms"])
                    usages.append(raw.get("usage", {}))
                    files[p.relative_to(BASE).as_posix()] = digest(p.read_bytes())
                attempts = folder / "attempts.jsonl"
                missing_attempts = 0
                if attempts.is_file():
                    missing_attempts = sum(
                        1
                        for l in attempts.read_text(encoding="utf8").splitlines()
                        if not json.loads(l).get("usage")
                    )
                    files[attempts.relative_to(BASE).as_posix()] = digest(
                        attempts.read_bytes()
                    )
                row = dict(
                    id=job["id"],
                    arm=arm,
                    subset="原24题" if job["original24"] else "其余176题",
                    order=job["order"],
                    passed=result["passed"],
                    force_quit=result["force_quit"],
                    official_valid=result["official_valid"],
                    calls=len(times),
                    reached_turns=len(result["predicted"]),
                    expected_turns=len(by_id[job["id"]]["question"]),
                    total_tokens=sum(u["total_tokens"] for u in usages),
                    unknown_attempts=missing_attempts,
                    source=(folder / "result.json").relative_to(BASE).as_posix(),
                )
                for key, field in [
                    ("prompt", "prompt_tokens"),
                    ("completion", "completion_tokens"),
                    ("hit", "prompt_cache_hit_tokens"),
                    ("miss", "prompt_cache_miss_tokens"),
                ]:
                    row[key] = (
                        sum(u[field] for u in usages)
                        if all(u.get(field) is not None for u in usages)
                        else None
                    )
                ledger.append(row)
                pair[arm] = dict(row, request_ms=times)
            pairs.append(pair)
    assert len(list((OUT / "formal").glob("*/*/result.json"))) == 400
    with (HERE / "tasks.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ledger[0])
        writer.writeheader()
        writer.writerows(ledger)
    groups = {"全部200题": group(pairs)}
    print("Verified dataset", len(pairs), "unique responses", len(seen), flush=True)
    save(HERE / "file_hashes.json", files)
    save(
        HERE / "summary.json",
        dict(
            fingerprint=sha(files),
            groups=groups,
            first_formal_request=min(epochs),
            last_formal_request=max(epochs),
            measurement="All formal responses with reported usage. Total tokens = prompt + completion. Cached input is included in prompt.",
            unique_responses=len(seen),
            completed_pairs=200,
        ),
    )
    total = groups["全部200题"]
    a, c = total["arms"].values()
    # The reviewed report cites this machine-readable audit and public reference data.
    # Replaying the simulator refreshes the evidence without replacing the report.
    save(
        SHARED / "W3_DONE.json",
        dict(
            status="complete",
            dataset="BFCL_v4_multi_turn_base",
            snapshot=plan["snapshot_sha256"],
            bfcl_pin=plan["bfcl_pin"],
            data_fingerprint=sha(files),
            arms={"A": 200, "C": 200},
            completed_dialogues=400,
            smoke_responses=2,
            unique_responses=len(seen),
            attempts_without_usage={"A": a["unknown_attempts"], "C": c["unknown_attempts"]},
            estimates_basis="Unweighted prompt + completion tokens, recorded DeepSeek usage",
            finished_at=datetime.now().astimezone().isoformat(),
            report=(HERE.parent / "final_report.md").relative_to(BASE).as_posix(),
            tasks=(HERE / "tasks.csv").relative_to(BASE).as_posix(),
            summary=(HERE / "summary.json").relative_to(BASE).as_posix(),
            limitations=[
                "BFCL adapters and shared provider cache",
                "One C attempt returned no token usage.",
            ],
        ),
    )


if __name__ == "__main__":
    asyncio.run(audit())
