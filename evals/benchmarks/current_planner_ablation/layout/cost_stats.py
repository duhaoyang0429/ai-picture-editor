"""Paired task-level estimates. Currency is CNY; durations are milliseconds."""

import numpy as np
from scipy.stats import beta


def aggregate(values):
    values = list(values)
    return None if None in values else sum(values)


def percentile(values, q):
    return float(np.percentile(values, q)) if len(values) else None


def ci(values):
    valid = values[np.isfinite(values)]
    return {
        "ci95": [percentile(valid, 2.5), percentile(valid, 97.5)],
        "undefined_fraction": 1 - len(valid) / len(values),
    }


def cp(k, n):
    return (
        float(beta.ppf(0.0125, k, n - k + 1)) if k else 0.0,
        float(beta.ppf(0.9875, k + 1, n - k)) if k < n else 1.0,
    )


def call_metrics(calls):
    return {
        "calls": len(calls),
        "unknown_fees": sum(c["cny"] is None for c in calls),
        "known_cny": sum(c["cny"] for c in calls if c["cny"] is not None),
        **{
            key: aggregate(c[key] for c in calls)
            for key in ("cny", "hit", "miss", "output", "prompt")
        },
        "request_ms_p50": percentile([c["ms"] for c in calls], 50),
        "request_ms_p95": percentile([c["ms"] for c in calls], 95),
    }


def arm_metrics(rows):
    calls = [c for r in rows for c in r["calls"]]
    m = call_metrics(calls)
    passed = sum(r["passed"] for r in rows)
    m.update(
        tasks=len(rows),
        passed=passed,
        pass_rate=passed / len(rows),
        avg_cny=m["cny"] / len(rows) if m["cny"] is not None else None,
        cny_per_pass=m["cny"] / passed if m["cny"] is not None and passed else None,
        task_ms_p50=percentile([r["ms"] for r in rows], 50),
        task_ms_p95=percentile([r["ms"] for r in rows], 95),
        failed_tasks_cny=aggregate(
            c["cny"] for r in rows if not r["passed"] for c in r["calls"]
        ),
        by_path={
            stage: call_metrics([c for c in calls if c["path"] == stage])
            for stage in ("plan", "repair_plan", "revise")
        },
    )
    return m


def estimate(rows):
    """All four arms share one task resampling matrix, including failed tasks."""
    grouped = {
        a: sorted((r for r in rows if r["arm"] == a), key=lambda r: r["id"])
        for a in "ABCD"
    }
    ids = [r["id"] for r in grouped["A"]]
    n = len(ids)
    if (
        not n
        or len(set(ids)) != n
        or any([r["id"] for r in g] != ids for g in grouped.values())
    ):
        raise ValueError("Incomplete or duplicate task pairing")
    idx = np.random.default_rng(42).integers(n, size=(10000, n))
    metrics = {a: arm_metrics(g) for a, g in grouped.items()}
    draws = {}
    passed = {}
    durations = {}
    for a, g in grouped.items():
        cost = np.array(
            [aggregate(c["cny"] for c in r["calls"]) for r in g], dtype=float
        )
        if np.isnan(cost).any():
            cost[:] = np.nan
        passed[a] = np.array([r["passed"] for r in g], dtype=int)
        durations[a] = np.array([r["ms"] for r in g])
        denominator = passed[a][idx].sum(axis=1)
        draws[a] = np.divide(
            cost[idx].sum(axis=1),
            denominator,
            out=np.full(len(idx), np.nan),
            where=denominator != 0,
        )
    comparisons = {}
    differences = []
    for on, off in [("A", "C"), ("B", "D")]:
        a, b = metrics[on], metrics[off]
        delta = passed[on] - passed[off]
        wins, losses = int(sum(delta == 1)), int(sum(delta == -1))
        lo, hi = cp(wins, n)
        l2, h2 = cp(losses, n)
        cost_a, cost_b = a["cny_per_pass"], b["cny_per_pass"]
        diff = draws[off] - draws[on]
        differences.append(diff)
        relative = np.divide(
            diff, draws[off], out=np.full(len(idx), np.nan), where=draws[off] != 0
        )
        comparisons[off + "-" + on] = {
            "pairs": n,
            "off_minus_on_cny_per_pass": None
            if None in (cost_a, cost_b)
            else cost_b - cost_a,
            "cost_interval": ci(diff),
            "relative_saving_vs_off": None
            if cost_a is None or not cost_b
            else 1 - cost_a / cost_b,
            "relative_interval": ci(relative),
            "on_only_pass": wins,
            "off_only_pass": losses,
            "on_minus_off_pass_rate": float(delta.mean()),
            "quality_ci95": [lo - h2, hi - l2],
            "noninferior": lo - h2 >= -0.05,
            "task_ms_on_minus_off_p50": a["task_ms_p50"] - b["task_ms_p50"],
            "task_ms_on_minus_off_p95": a["task_ms_p95"] - b["task_ms_p95"],
            "latency_p50_interval": ci(
                np.median(durations[on][idx], axis=1)
                - np.median(durations[off][idx], axis=1)
            ),
            "latency_p95_interval": ci(
                np.percentile(durations[on][idx], 95, axis=1)
                - np.percentile(durations[off][idx], 95, axis=1)
            ),
        }
    effects = [x["off_minus_on_cny_per_pass"] for x in comparisons.values()]
    return {
        "arms": metrics,
        "comparisons": comparisons,
        "cost_difference_of_differences": {
            "estimate": effects[0] - effects[1] if None not in effects else None,
            **ci(differences[0] - differences[1]),
        },
    }
