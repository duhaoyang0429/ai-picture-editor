"""Agent 规划层 Golden Eval 执行器、指标汇总与基线回归对比。"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.agent import graph
from app.agent.graph import PlanResult
from app.config import get_settings
from app.eval.agent_cases import AgentCase, AgentExpectation
from app.prompts import manifest as prompt_manifest

PlanRunner = Callable[..., Awaitable[PlanResult]]


@dataclass
class AgentCaseResult:
    id: str
    category: str
    ok: bool
    actual_tools: list[str]
    actual_plan: list[dict[str, Any]]
    reply: str
    error: str | None
    latency_ms: float
    reasons: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    repair_attempts: int = 0

    @property
    def uncached_prompt_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_tokens)

    @property
    def cache_hit_rate(self) -> float | None:
        if self.prompt_tokens <= 0:
            return None
        return self.cached_tokens / self.prompt_tokens


@dataclass
class AgentEvalReport:
    provider: str
    model: str
    prompts: dict[str, str]
    results: list[AgentCaseResult]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for item in self.results if item.ok)

    @property
    def pass_rate(self) -> float:
        return (self.passed / self.total) if self.total else 0.0

    @property
    def avg_latency_ms(self) -> float:
        if not self.results:
            return 0.0
        return sum(item.latency_ms for item in self.results) / len(self.results)

    @property
    def p95_latency_ms(self) -> float:
        if not self.results:
            return 0.0
        ordered = sorted(item.latency_ms for item in self.results)
        index = min(len(ordered) - 1, max(0, int(len(ordered) * 0.95) - 1))
        return ordered[index]

    @property
    def total_prompt_tokens(self) -> int:
        return sum(item.prompt_tokens for item in self.results)

    @property
    def total_cached_tokens(self) -> int:
        return sum(item.cached_tokens for item in self.results)

    @property
    def total_uncached_prompt_tokens(self) -> int:
        return sum(item.uncached_prompt_tokens for item in self.results)

    @property
    def total_completion_tokens(self) -> int:
        return sum(item.completion_tokens for item in self.results)

    @property
    def total_tokens(self) -> int:
        return sum(item.total_tokens for item in self.results)

    @property
    def avg_tokens(self) -> float:
        if not self.results:
            return 0.0
        return self.total_tokens / len(self.results)

    @property
    def cache_hit_rate(self) -> float | None:
        if self.total_prompt_tokens <= 0:
            return None
        return self.total_cached_tokens / self.total_prompt_tokens

    @property
    def total_llm_calls(self) -> int:
        return sum(item.llm_calls for item in self.results)

    @property
    def total_repair_attempts(self) -> int:
        return sum(item.repair_attempts for item in self.results)

    @property
    def repaired_cases(self) -> int:
        return sum(1 for item in self.results if item.repair_attempts > 0)

    def by_category(self) -> dict[str, tuple[int, int]]:
        buckets: dict[str, list[bool]] = {}
        for item in self.results:
            buckets.setdefault(item.category, []).append(item.ok)
        return {cat: (sum(flags), len(flags)) for cat, flags in buckets.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "prompts": self.prompts,
            "summary": {
                "passed": self.passed,
                "total": self.total,
                "pass_rate": round(self.pass_rate, 4),
                "avg_latency_ms": round(self.avg_latency_ms, 1),
                "p95_latency_ms": round(self.p95_latency_ms, 1),
                "total_llm_calls": self.total_llm_calls,
                "total_repair_attempts": self.total_repair_attempts,
                "repaired_cases": self.repaired_cases,
                "prompt_tokens": self.total_prompt_tokens,
                "cached_tokens": self.total_cached_tokens,
                "uncached_prompt_tokens": self.total_uncached_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "total_tokens": self.total_tokens,
                "avg_tokens": round(self.avg_tokens, 1),
                "cache_hit_rate": (
                    round(self.cache_hit_rate, 4) if self.cache_hit_rate is not None else None
                ),
                "by_category": {
                    cat: {"passed": ok, "total": total}
                    for cat, (ok, total) in self.by_category().items()
                },
            },
            "results": [asdict(item) for item in self.results],
        }


@dataclass
class ReportDiff:
    baseline_pass_rate: float
    current_pass_rate: float
    prompt_changes: dict[str, tuple[str | None, str | None]]
    regressions: list[str]
    improvements: list[str]
    baseline_avg_latency_ms: float | None = None
    current_avg_latency_ms: float | None = None
    baseline_total_tokens: int | None = None
    current_total_tokens: int | None = None
    baseline_uncached_prompt_tokens: int | None = None
    current_uncached_prompt_tokens: int | None = None
    baseline_cache_hit_rate: float | None = None
    current_cache_hit_rate: float | None = None
    baseline_llm_calls: int | None = None
    current_llm_calls: int | None = None
    baseline_repair_attempts: int | None = None
    current_repair_attempts: int | None = None


def _match_param(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        if "contains" in expected:
            return actual is not None and str(expected["contains"]) in str(actual)
        if "in" in expected:
            return actual in expected["in"]
        if expected.get("not_empty"):
            return bool(str(actual or "").strip())
    return actual == expected


def score_plan(expect: AgentExpectation, result: PlanResult) -> list[str]:
    """根据期望断言校验单条规划结果，返回失败原因列表（空列表表示通过）。"""
    reasons: list[str] = []
    actual_tools = [step["tool"] for step in result.plan]

    if result.error:
        reasons.append(f"规划报错：{result.error}")

    if expect.mode == "refuse":
        if actual_tools:
            reasons.append(f"预期拒答，却规划了工具：{actual_tools}")
        if not (result.reply or "").strip():
            reasons.append("预期拒答，但回复为空")
    else:
        if not actual_tools:
            reasons.append(f"预期规划工具，却未调用工具（reply={result.reply!r}）")

    if expect.tools is not None and actual_tools != expect.tools:
        reasons.append(f"工具序列不匹配：got={actual_tools}, expect={expect.tools}")

    if expect.any_tools is not None and actual_tools not in expect.any_tools:
        reasons.append(f"工具序列不在允许集合中：got={actual_tools}, allow={expect.any_tools}")

    if expect.max_steps is not None and len(actual_tools) > expect.max_steps:
        reasons.append(f"步数超限：got={len(actual_tools)}, max={expect.max_steps}")

    hit_forbidden = [tool for tool in actual_tools if tool in expect.forbidden_tools]
    if hit_forbidden:
        reasons.append(f"命中禁用工具：{hit_forbidden}")

    for step_index, expected_params in expect.step_params.items():
        if step_index >= len(result.plan):
            reasons.append(f"缺少第 {step_index} 步，无法校验参数 {expected_params}")
            continue
        actual_params = result.plan[step_index].get("params") or {}
        for key, expected_val in expected_params.items():
            actual_val = actual_params.get(key)
            if not _match_param(actual_val, expected_val):
                reasons.append(
                    f"第 {step_index} 步参数 {key} 不匹配："
                    f"got={actual_val!r}, expect={expected_val!r}"
                )

    reply_lower = (result.reply or "").lower()
    for forbidden in expect.reply_forbids:
        if forbidden.lower() in reply_lower:
            reasons.append(f"回复包含禁止词：{forbidden!r}")

    return reasons


async def evaluate_agent_case(
    case: AgentCase,
    *,
    runner: PlanRunner = graph.run,
) -> AgentCaseResult:
    started = time.perf_counter()
    try:
        result = await runner(
            case.goal,
            case.context,
            case.memory,
            document=case.parsed_document(),
        )
    except Exception as exc:
        elapsed = (time.perf_counter() - started) * 1000
        return AgentCaseResult(
            id=case.id,
            category=case.category,
            ok=False,
            actual_tools=[],
            actual_plan=[],
            reply="",
            error=str(exc),
            latency_ms=elapsed,
            reasons=[f"运行异常：{exc}"],
        )

    elapsed = (time.perf_counter() - started) * 1000
    reasons = score_plan(case.expect, result)
    usage = result.usage
    return AgentCaseResult(
        id=case.id,
        category=case.category,
        ok=not reasons,
        actual_tools=[step["tool"] for step in result.plan],
        actual_plan=result.plan,
        reply=result.reply,
        error=result.error,
        latency_ms=elapsed,
        reasons=reasons,
        prompt_tokens=usage.prompt_tokens,
        cached_tokens=usage.cached_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        llm_calls=usage.llm_calls,
        repair_attempts=usage.repair_attempts,
    )


async def evaluate_agent(
    cases: list[AgentCase],
    *,
    concurrency: int = 3,
    runner: PlanRunner = graph.run,
) -> AgentEvalReport:
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def _run_one(case: AgentCase) -> AgentCaseResult:
        async with semaphore:
            return await evaluate_agent_case(case, runner=runner)

    results = await asyncio.gather(*(_run_one(case) for case in cases))
    settings = get_settings()
    return AgentEvalReport(
        provider=settings.planner_provider,
        model=settings.planner_model,
        prompts=prompt_manifest("planner."),
        results=list(results),
    )


def _opt_float(mapping: dict[str, Any], key: str) -> float | None:
    value = mapping.get(key)
    return float(value) if value is not None else None


def _opt_int(mapping: dict[str, Any], key: str) -> int | None:
    value = mapping.get(key)
    return int(value) if value is not None else None


def diff_reports(baseline: dict[str, Any], current: AgentEvalReport) -> ReportDiff:
    base_prompts: dict[str, str] = baseline.get("prompts") or {}
    all_keys = sorted(set(base_prompts) | set(current.prompts))
    prompt_changes = {
        key: (base_prompts.get(key), current.prompts.get(key))
        for key in all_keys
        if base_prompts.get(key) != current.prompts.get(key)
    }

    base_ok = {item["id"]: bool(item["ok"]) for item in baseline.get("results") or []}
    regressions: list[str] = []
    improvements: list[str] = []
    for item in current.results:
        prev = base_ok.get(item.id)
        if prev is True and not item.ok:
            regressions.append(item.id)
        elif prev is False and item.ok:
            improvements.append(item.id)

    base_summary = baseline.get("summary") or {}
    base_rate = float(base_summary.get("pass_rate", 0.0))
    return ReportDiff(
        baseline_pass_rate=base_rate,
        current_pass_rate=current.pass_rate,
        prompt_changes=prompt_changes,
        regressions=regressions,
        improvements=improvements,
        baseline_avg_latency_ms=_opt_float(base_summary, "avg_latency_ms"),
        current_avg_latency_ms=current.avg_latency_ms,
        baseline_total_tokens=_opt_int(base_summary, "total_tokens"),
        current_total_tokens=current.total_tokens,
        baseline_uncached_prompt_tokens=_opt_int(base_summary, "uncached_prompt_tokens"),
        current_uncached_prompt_tokens=current.total_uncached_prompt_tokens,
        baseline_cache_hit_rate=_opt_float(base_summary, "cache_hit_rate"),
        current_cache_hit_rate=current.cache_hit_rate,
        baseline_llm_calls=_opt_int(base_summary, "total_llm_calls"),
        current_llm_calls=current.total_llm_calls,
        baseline_repair_attempts=_opt_int(base_summary, "total_repair_attempts"),
        current_repair_attempts=current.total_repair_attempts,
    )


def save_report(report: AgentEvalReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def load_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"未找到基线报告：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_calls(item: AgentCaseResult) -> str:
    if item.repair_attempts > 0:
        return f"{item.llm_calls}(r{item.repair_attempts})"
    return str(item.llm_calls) if item.llm_calls > 0 else "—"


def _fmt_tokens(item: AgentCaseResult) -> str:
    if item.total_tokens <= 0 and item.prompt_tokens <= 0:
        return "—"
    if item.cache_hit_rate is not None:
        return f"{item.total_tokens}({item.cache_hit_rate * 100:.0f}%)"
    return str(item.total_tokens)


def _fmt_pct_change(before: float, after: float) -> str:
    if before == 0:
        return "n/a"
    pct = (after - before) / before * 100
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%"


def render_agent_report(report: AgentEvalReport, diff: ReportDiff | None = None) -> str:
    lines: list[str] = [
        f"Planner: {report.provider}/{report.model}",
        "Prompts: " + ", ".join(f"{k}={v}" for k, v in report.prompts.items()),
        "",
    ]

    header = ["id", "category", "tools", "calls", "tokens(hit%)", "ms", "result"]
    rows = [header]
    for item in report.results:
        tools_text = ",".join(item.actual_tools) if item.actual_tools else "(refuse)"
        mark = "ok" if item.ok else "FAIL"
        rows.append(
            [
                item.id,
                item.category,
                tools_text,
                _fmt_calls(item),
                _fmt_tokens(item),
                f"{item.latency_ms:.0f}",
                mark,
            ]
        )

    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines.extend("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in rows)

    failures = [item for item in report.results if not item.ok]
    if failures:
        lines.append("")
        lines.append("Failures:")
        for item in failures:
            lines.append(f"  - {item.id}: {'; '.join(item.reasons)}")

    lines.append("")
    cat_summary = ", ".join(
        f"{cat} {ok}/{total}" for cat, (ok, total) in report.by_category().items()
    )
    lines.append(f"By category: {cat_summary}")
    lines.append(
        f"Summary: {report.passed}/{report.total} passed ({report.pass_rate * 100:.1f}%) | "
        f"avg {report.avg_latency_ms:.0f}ms | p95 {report.p95_latency_ms:.0f}ms | "
        f"calls {report.total_llm_calls} (repairs {report.total_repair_attempts})"
    )
    if report.total_tokens > 0 or report.total_prompt_tokens > 0:
        hit_text = (
            f"{report.cache_hit_rate * 100:.1f}%" if report.cache_hit_rate is not None else "n/a"
        )
        lines.append(
            f"Tokens: total {report.total_tokens:,} (avg {report.avg_tokens:.1f}/case) | "
            f"prompt {report.total_prompt_tokens:,} "
            f"(cached {report.total_cached_tokens:,} / {hit_text}, "
            f"uncached {report.total_uncached_prompt_tokens:,}) | "
            f"completion {report.total_completion_tokens:,}"
        )

    if diff is not None:
        delta = (diff.current_pass_rate - diff.baseline_pass_rate) * 100
        sign = "+" if delta >= 0 else ""
        lines.append("")
        lines.append(
            f"Baseline diff: {diff.baseline_pass_rate * 100:.1f}% -> "
            f"{diff.current_pass_rate * 100:.1f}% ({sign}{delta:.1f}%)"
        )
        if (
            diff.baseline_avg_latency_ms is not None
            and diff.current_avg_latency_ms is not None
        ):
            lat_delta = diff.current_avg_latency_ms - diff.baseline_avg_latency_ms
            lat_sign = "+" if lat_delta >= 0 else ""
            lat_pct = _fmt_pct_change(diff.baseline_avg_latency_ms, diff.current_avg_latency_ms)
            lines.append(
                f"Latency diff: {diff.baseline_avg_latency_ms:.0f}ms -> "
                f"{diff.current_avg_latency_ms:.0f}ms ({lat_sign}{lat_delta:.0f}ms, {lat_pct})"
            )
        if (
            diff.baseline_total_tokens is not None
            and diff.current_total_tokens is not None
            and (diff.baseline_total_tokens > 0 or diff.current_total_tokens > 0)
        ):
            tok_pct = _fmt_pct_change(diff.baseline_total_tokens, diff.current_total_tokens)
            parts = [
                f"total {diff.baseline_total_tokens:,} -> {diff.current_total_tokens:,} ({tok_pct})"
            ]
            if (
                diff.baseline_uncached_prompt_tokens is not None
                and diff.current_uncached_prompt_tokens is not None
            ):
                unc_pct = _fmt_pct_change(
                    diff.baseline_uncached_prompt_tokens,
                    diff.current_uncached_prompt_tokens,
                )
                parts.append(
                    f"uncached {diff.baseline_uncached_prompt_tokens:,} -> "
                    f"{diff.current_uncached_prompt_tokens:,} ({unc_pct})"
                )
            lines.append("Tokens diff: " + " | ".join(parts))
        if (
            diff.baseline_cache_hit_rate is not None
            and diff.current_cache_hit_rate is not None
        ):
            hit_delta = (diff.current_cache_hit_rate - diff.baseline_cache_hit_rate) * 100
            hit_sign = "+" if hit_delta >= 0 else ""
            lines.append(
                f"Cache hit diff: {diff.baseline_cache_hit_rate * 100:.1f}% -> "
                f"{diff.current_cache_hit_rate * 100:.1f}% ({hit_sign}{hit_delta:.1f}%)"
            )
        if (
            diff.baseline_llm_calls is not None
            and diff.current_llm_calls is not None
            and diff.baseline_repair_attempts is not None
            and diff.current_repair_attempts is not None
        ):
            call_delta = diff.current_llm_calls - diff.baseline_llm_calls
            call_sign = "+" if call_delta >= 0 else ""
            rep_delta = diff.current_repair_attempts - diff.baseline_repair_attempts
            rep_sign = "+" if rep_delta >= 0 else ""
            lines.append(
                f"Calls diff: {diff.baseline_llm_calls} -> {diff.current_llm_calls} "
                f"({call_sign}{call_delta}) | repairs "
                f"{diff.baseline_repair_attempts} -> {diff.current_repair_attempts} "
                f"({rep_sign}{rep_delta})"
            )
        if diff.prompt_changes:
            changed = ", ".join(
                f"{k}: {old} -> {new}" for k, (old, new) in diff.prompt_changes.items()
            )
            lines.append(f"Prompt changes: {changed}")
        lines.append(
            f"Regressions ({len(diff.regressions)}): {', '.join(diff.regressions) or 'none'}"
        )
        lines.append(
            f"Improvements ({len(diff.improvements)}): {', '.join(diff.improvements) or 'none'}"
        )

    return "\n".join(lines)
