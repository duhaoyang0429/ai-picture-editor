"""CLI 入口：准备评测素材、运行对照矩阵、运行失败成品恢复实验。

示例（从 backend 目录运行）：
  python -m app.eval.goal_eval prepare
  python -m app.eval.goal_eval run --cases T06,T10 --arms M2,M4 --strong-model openai:gpt-6.3-astra --judge-model openai:gpt-6.3-astra --image-provider openai --image-model gpt-image-1.5 --live
  python -m app.eval.goal_eval recover --case T04 --draft ../.data/goal-eval/runs/single_case_T04_gpt/T04/M2/images/final_deliverables/01_a1.png --model openai:gpt-6.3-astra --judge-model openai:gpt-6.3-astra --image-provider openai --image-model gpt-image-1.5 --live
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from app.config import get_settings
from app.eval.goal_eval.dataset import CASES, DEFAULT_ASSETS_DIR, get_case, prepare_assets
from app.eval.goal_eval.models import ModelSpec
from app.eval.goal_eval.runner import BudgetConfig, run_matrix, run_recovery_case
from app.providers import get_image_provider


def _apply_image_overrides(provider: str | None, model: str | None) -> None:
    settings = get_settings()
    if provider:
        settings.image_provider = provider
        get_image_provider.cache_clear()
    if model:
        settings.image_edit_model = model
        settings.text_to_image_model = model
        get_image_provider.cache_clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 目标驱动多模态图像编辑 Agent 评测脚手架")
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="物化全部 15 道题目的本地原图与 SHA-256 清单")
    prep.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)

    run = sub.add_parser("run", help="运行真实模型 + 真实图像工具端到端评测（需 --live）")
    run.add_argument("--cases", type=str, default="T06,T10", help="逗号分隔题号，如 T06,T10")
    run.add_argument("--smoke-round1", action="store_true", help="运行第一轮 5 题")
    run.add_argument("--all-cases", action="store_true", help="运行全部 15 题")
    run.add_argument("--arms", type=str, default="M2,M4", help="逗号分隔实验臂")
    run.add_argument("--weak-model", type=str, default="openai:gpt-5.6-luna")
    run.add_argument("--strong-model", type=str, default="openai:gpt-6.3-astra")
    run.add_argument("--b0-model", type=str, default="deepseek:deepseek-flash")
    run.add_argument("--judge-model", type=str, default=None, help="独立多模态语义质检模型")
    run.add_argument("--image-provider", type=str, default=None)
    run.add_argument("--image-model", type=str, default=None)
    run.add_argument("--out-dir", type=Path, default=None)
    run.add_argument("--max-steps", type=int, default=6)
    run.add_argument("--max-image-calls", type=int, default=3)
    run.add_argument("--max-llm-calls", type=int, default=8)
    run.add_argument("--live", action="store_true", help="确认调用真实在线模型并产生费用")

    rec = sub.add_parser("recover", help="运行失败成品自主恢复实验（不泄露失败原因，需 --live）")
    rec.add_argument("--case", type=str, required=True, help="对应题号，如 T04")
    rec.add_argument("--draft", type=Path, required=True, help="上一轮生成的失败初稿图片路径")
    rec.add_argument("--model", type=str, default="openai:gpt-6.3-astra")
    rec.add_argument("--judge-model", type=str, default=None)
    rec.add_argument("--image-provider", type=str, default="openai")
    rec.add_argument("--image-model", type=str, default="gpt-image-1.5")
    rec.add_argument("--out-dir", type=Path, default=None)
    rec.add_argument("--max-steps", type=int, default=4)
    rec.add_argument("--max-image-calls", type=int, default=2)
    rec.add_argument("--max-llm-calls", type=int, default=6)
    rec.add_argument("--live", action="store_true")

    args = parser.parse_args()
    if args.command == "prepare":
        manifest = prepare_assets(args.assets_dir)
        print(f"已准备 {len(manifest['cases'])} 道题素材 -> {args.assets_dir}")
        return

    if not args.live:
        parser.error("为防止误消费 API 额度，真实实验必须显式添加 --live 参数。")

    _apply_image_overrides(args.image_provider, args.image_model)

    if args.command == "recover":
        budget = BudgetConfig(
            max_steps=args.max_steps,
            max_image_gen_calls=args.max_image_calls,
            max_llm_calls=args.max_llm_calls,
        )
        trace = asyncio.run(
            run_recovery_case(
                get_case(args.case),
                draft_path=args.draft,
                model_spec=ModelSpec.parse(args.model),
                run_dir=args.out_dir,
                budget=budget,
                judge_spec=ModelSpec.parse(args.judge_model) if args.judge_model else None,
            )
        )
        print(json.dumps(trace["summary"], ensure_ascii=False, indent=2))
        return

    if args.all_cases:
        case_ids = [c.id for c in CASES]
    elif args.smoke_round1:
        case_ids = [c.id for c in CASES if c.smoke_round1]
    else:
        case_ids = [x.strip().upper() for x in args.cases.split(",") if x.strip()]

    arm_ids = [x.strip().upper() for x in args.arms.split(",") if x.strip()]
    budget = BudgetConfig(
        max_steps=args.max_steps,
        max_image_gen_calls=args.max_image_calls,
        max_llm_calls=args.max_llm_calls,
    )
    summary = asyncio.run(
        run_matrix(
            case_ids=case_ids,
            arm_ids=arm_ids,
            weak_model=args.weak_model,
            strong_model=args.strong_model,
            b0_model=args.b0_model,
            judge_model=args.judge_model,
            run_dir=args.out_dir,
            budget=budget,
        )
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
