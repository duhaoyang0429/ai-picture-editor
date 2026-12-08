"""Agent 规划层 Golden Eval 命令行入口：uv run python -m app.eval.agent"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from app.agent import PlannerUnavailable
from app.eval.agent_cases import DEFAULT_AGENT_DATASET, load_agent_cases
from app.eval.agent_runner import (
    diff_reports,
    evaluate_agent,
    load_report,
    render_agent_report,
    save_report,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 Agent 规划层 Golden Eval 回归评测")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_AGENT_DATASET,
        help=f"评测集 JSON 路径（默认：{DEFAULT_AGENT_DATASET.name}）",
    )
    parser.add_argument("--category", type=str, default=None, help="仅运行指定类别用例")
    parser.add_argument(
        "--case",
        action="append",
        dest="cases",
        default=None,
        help="仅运行指定 ID 的用例（可重复传入）",
    )
    parser.add_argument("--concurrency", type=int, default=3, help="并发调用数（默认 3）")
    parser.add_argument("--out", type=Path, default=None, help="将评测报告保存为 JSON 文件")
    parser.add_argument("--baseline", type=Path, default=None, help="与历史基线 JSON 对比回归")
    args = parser.parse_args(argv)

    try:
        cases = load_agent_cases(
            args.dataset.expanduser().resolve(),
            category=args.category,
            case_ids=set(args.cases) if args.cases else None,
        )
        baseline = load_report(args.baseline.expanduser().resolve()) if args.baseline else None
        report = asyncio.run(evaluate_agent(cases, concurrency=args.concurrency))
    except (FileNotFoundError, ValueError, PlannerUnavailable) as exc:
        print(exc, file=sys.stderr)
        return 2

    if args.out:
        save_report(report, args.out.expanduser().resolve())

    diff = diff_reports(baseline, report) if baseline is not None else None
    print(render_agent_report(report, diff))
    if diff is not None and diff.regressions:
        return 1
    return 0 if report.passed == report.total else 1


if __name__ == "__main__":
    raise SystemExit(main())
