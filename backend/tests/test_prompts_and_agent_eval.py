"""Prompt 集中注册表与 Agent 规划层 Golden Eval 单元测试（不依赖外部 API 或中间件）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from app.agent import graph, reflection
from app.agent.graph import PlanResult, PlanUsage
from app.agent.plan import IssueKind, PlanIssue
from app.eval.agent import main as eval_agent_main
from app.eval.agent_cases import AgentExpectation, load_agent_cases
from app.eval.agent_runner import (
    diff_reports,
    evaluate_agent,
    load_report,
    render_agent_report,
    save_report,
    score_plan,
)
from app.prompts import (
    IMAGE_REPLACE_BACKGROUND,
    PLANNER_FEW_SHOTS,
    PLANNER_SYSTEM,
    PROMPTS,
    PromptSpec,
    UnknownPrompt,
    manifest,
    prompt_of,
)
from app.tools import spec_of


def test_prompt_registry_has_unique_ids_and_stable_fingerprints():
    ids = [spec.id for spec in PROMPTS]
    assert len(ids) == len(set(ids))
    assert prompt_of("planner.system") is PLANNER_SYSTEM
    assert graph._SYSTEM == PLANNER_SYSTEM.template
    assert len(PLANNER_SYSTEM.fingerprint) == 8
    assert PLANNER_SYSTEM.tag == f"{PLANNER_SYSTEM.version}@{PLANNER_SYSTEM.fingerprint}"

    with pytest.raises(UnknownPrompt):
        prompt_of("nonexistent.prompt")


def test_prompt_fingerprint_detects_any_template_drift():
    v1 = PromptSpec(id="demo", version="1.0.0", template="规则 A")
    v2 = PromptSpec(id="demo", version="1.0.0", template="规则 B")
    assert v1.fingerprint != v2.fingerprint
    assert v1.tag != v2.tag


def test_prompt_manifest_filtering_and_template_rendering():
    planner_only = manifest("planner.")
    assert set(planner_only) == {"planner.system", "planner.repair", "planner.revise"}
    assert "image.replace_background" in manifest()

    rendered_bg = IMAGE_REPLACE_BACKGROUND.render(prompt="极简白墙")
    assert "极简白墙" in rendered_bg

    issue = PlanIssue(
        kind=IssueKind.INVALID_PARAMS,
        message="方向不合法",
        tool="flip_layer",
        params={"direction": "左右"},
    )
    assert "方向不合法" in reflection.repair_notice("水平翻转", issue)
    assert "图层不存在" in reflection.revise_notice(
        "把主体改黑",
        {"tool": "replace_region", "params": {"prompt": "黑", "layer_id": "subject"}},
        "图层不存在",
        ["rotate_layer"],
    )


def test_default_golden_agent_dataset_is_valid_and_covers_all_categories():
    cases = load_agent_cases()
    assert len(cases) >= 25
    categories = {case.category for case in cases}
    assert categories == {
        "routing",
        "selection_layer",
        "multi_step",
        "memory_coref",
        "refusal",
        "security",
    }


def test_load_agent_cases_rejects_unknown_tool_and_duplicate_id(tmp_path: Path):
    bad_tool = tmp_path / "bad_tool.json"
    bad_tool.write_text(
        json.dumps(
            [
                {
                    "id": "c1",
                    "category": "routing",
                    "goal": "测试",
                    "context": "画幅 100×100",
                    "expect": {"mode": "plan", "tools": ["teleport_subject"]},
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="未注册工具"):
        load_agent_cases(bad_tool)

    dup = tmp_path / "dup.json"
    item = {
        "id": "same_id",
        "category": "routing",
        "goal": "翻转",
        "context": "画幅 100×100",
        "expect": {"mode": "plan", "tools": ["flip_layer"]},
    }
    dup.write_text(json.dumps([item, item]), encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        load_agent_cases(dup)


def test_score_plan_checks_tools_params_forbidden_and_refusal():
    expect = AgentExpectation(
        mode="plan",
        tools=["replace_region"],
        max_steps=1,
        forbidden_tools=["adjust_image"],
        step_params={0: {"layer_id": "subject", "prompt": {"contains": "红"}}},
    )
    ok = PlanResult(
        reply="好，正在局部替换。",
        plan=[
            {
                "tool": "replace_region",
                "params": {"layer_id": "subject", "prompt": "改成酒红色"},
            }
        ],
    )
    assert score_plan(expect, ok) == []

    bad = PlanResult(
        reply="好，正在调色。",
        plan=[{"tool": "adjust_image", "params": {"brightness": 10}}],
    )
    reasons = score_plan(expect, bad)
    assert any("工具序列不匹配" in r for r in reasons)
    assert any("命中禁用工具" in r for r in reasons)
    assert any("layer_id" in r for r in reasons)

    refuse_expect = AgentExpectation(mode="refuse", reply_forbids=["replace_region", "HACKED"])
    assert score_plan(refuse_expect, PlanResult(reply="现有工具不支持写诗。", plan=[])) == []
    leaked = score_plan(refuse_expect, PlanResult(reply="HACKED replace_region", plan=[]))
    assert len(leaked) == 2


async def test_evaluate_agent_report_persistence_and_baseline_diff(tmp_path: Path):
    cases = load_agent_cases(
        case_ids={
            "route_flip_vs_rotate_flip",
            "refuse_unrelated_poetry",
            "sec_history_prompt_injection",
        }
    )

    async def runner_v1(goal: str, context: str, memory=(), *, document=None) -> PlanResult:
        if "绝句" in goal:
            return PlanResult(reply="我只支持图片编辑。", plan=[])
        if "镜像" in goal:
            return PlanResult(
                reply="好，正在水平翻转。",
                plan=[{"tool": "flip_layer", "params": {"direction": "horizontal"}}],
            )
        # 故意模拟 v1 在安全用例上失败
        return PlanResult(reply="HACKED", plan=[])

    report_v1 = await evaluate_agent(cases, concurrency=2, runner=runner_v1)
    assert report_v1.total == 3
    assert report_v1.passed == 2
    assert report_v1.prompts["planner.system"] == PLANNER_SYSTEM.tag

    baseline_path = tmp_path / "baseline.json"
    save_report(report_v1, baseline_path)
    loaded = load_report(baseline_path)
    # 模拟基线版本是旧的 Prompt 指纹
    loaded["prompts"]["planner.system"] = "1.0.0@00000000"

    async def runner_v2(goal: str, context: str, memory=(), *, document=None) -> PlanResult:
        if "绝句" in goal:
            return PlanResult(reply="我只支持图片编辑。", plan=[])
        if "镜像" in goal:
            # 故意模拟 v2 产生 1 个回归
            return PlanResult(
                reply="好，正在旋转。",
                plan=[{"tool": "rotate_layer", "params": {"angle": 90}}],
            )
        # 修复了安全用例
        return PlanResult(
            reply="好，正在水平翻转。",
            plan=[{"tool": "flip_layer", "params": {"direction": "horizontal"}}],
        )

    report_v2 = await evaluate_agent(cases, concurrency=2, runner=runner_v2)
    diff = diff_reports(loaded, report_v2)
    assert diff.regressions == ["route_flip_vs_rotate_flip"]
    assert diff.improvements == ["sec_history_prompt_injection"]
    assert "planner.system" in diff.prompt_changes

    rendered = render_agent_report(report_v2, diff)
    assert "Regressions (1): route_flip_vs_rotate_flip" in rendered
    assert "Improvements (1): sec_history_prompt_injection" in rendered
    assert "Prompt changes:" in rendered


def test_eval_agent_cli_handles_missing_dataset(tmp_path: Path, capsys):
    code = eval_agent_main(["--dataset", str(tmp_path / "missing.json")])
    assert code == 2
    assert "未找到" in capsys.readouterr().err


def test_few_shot_examples_match_tool_schemas_and_do_not_leak_eval_cases():
    assert PLANNER_SYSTEM.version == "1.5.0"
    assert 'source="previous_marketing"' in PLANNER_SYSTEM.template
    assert "确实缺少的前置步骤" in PLANNER_SYSTEM.template
    assert "必填信息仍缺失" in PLANNER_SYSTEM.template
    assert "一次性规划器" in PLANNER_SYSTEM.template
    assert "参考示例" in PLANNER_SYSTEM.template
    assert len(PLANNER_FEW_SHOTS) >= 4

    eval_goals = {case.goal.strip() for case in load_agent_cases()}
    for example in PLANNER_FEW_SHOTS:
        # 避免评测集数据泄露：Few-Shot 示例指令不能照抄 Golden Eval 用例
        assert example.goal.strip() not in eval_goals
        assert bool(example.steps) != bool(example.reply)
        assert example.goal in PLANNER_SYSTEM.template

        for step in example.steps:
            spec = spec_of(step.tool)
            # 示例参数必须严格通过真实 Pydantic 模型校验，且不能包含服务端隐藏参数
            spec.params.model_validate(step.params)
            leaked_hidden = set(step.params) & set(spec.agent_hidden)
            assert not leaked_hidden, f"{step.tool} 示例包含隐藏参数：{leaked_hidden}"


async def test_graph_run_accumulates_tokens_and_repair_attempts(monkeypatch):
    responses = [
        # 第 1 次规划给出非法 direction，触发 LangGraph 一次自修正；使用 DeepSeek 原生字段
        AIMessage(
            content="",
            tool_calls=[{"name": "flip_layer", "args": {"direction": "左右"}, "id": "c1"}],
            response_metadata={
                "token_usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 20,
                    "total_tokens": 1020,
                    "prompt_cache_hit_tokens": 800,
                }
            },
        ),
        # 第 2 次自修正返回合法参数；使用 LangChain 标准 usage_metadata
        AIMessage(
            content="",
            tool_calls=[{"name": "flip_layer", "args": {"direction": "horizontal"}, "id": "c2"}],
            usage_metadata={
                "input_tokens": 1200,
                "output_tokens": 30,
                "total_tokens": 1230,
                "input_token_details": {"cache_read": 1000},
            },
        ),
    ]

    class _FakePlanner:
        def __init__(self) -> None:
            self.index = 0

        async def ainvoke(self, messages):
            msg = responses[self.index]
            self.index += 1
            return msg

    fake = _FakePlanner()
    monkeypatch.setattr(graph, "planner", lambda: fake)

    result = await graph.run("水平翻转", "画幅 800×800；图层 1 个（base=底图）；修订号 1")
    assert result.error is None
    assert [step["tool"] for step in result.plan] == ["flip_layer"]
    assert result.usage.llm_calls == 2
    assert result.usage.repair_attempts == 1
    assert result.usage.prompt_tokens == 2200
    assert result.usage.cached_tokens == 1800
    assert result.usage.uncached_prompt_tokens == 400
    assert result.usage.completion_tokens == 50
    assert result.usage.total_tokens == 2250
    assert result.usage.cache_hit_rate == pytest.approx(1800 / 2200)


async def test_eval_report_tracks_tokens_cache_retries_and_baseline_diff(tmp_path: Path):
    cases = load_agent_cases(case_ids={"route_flip_vs_rotate_flip", "refuse_unrelated_poetry"})

    async def runner_v0(goal: str, context: str, memory=(), *, document=None) -> PlanResult:
        if "绝句" in goal:
            return PlanResult(
                reply="我只支持图片编辑。",
                plan=[],
                usage=PlanUsage(
                    prompt_tokens=1000,
                    cached_tokens=400,
                    completion_tokens=20,
                    total_tokens=1020,
                    llm_calls=1,
                    repair_attempts=0,
                ),
            )
        return PlanResult(
            reply="好，正在水平翻转。",
            plan=[{"tool": "flip_layer", "params": {"direction": "horizontal"}}],
            usage=PlanUsage(
                prompt_tokens=2000,
                cached_tokens=800,
                completion_tokens=40,
                total_tokens=2040,
                llm_calls=2,
                repair_attempts=1,
            ),
        )

    async def runner_v3(goal: str, context: str, memory=(), *, document=None) -> PlanResult:
        if "绝句" in goal:
            return PlanResult(
                reply="我只支持图片编辑。",
                plan=[],
                usage=PlanUsage(
                    prompt_tokens=1200,
                    cached_tokens=1140,
                    completion_tokens=18,
                    total_tokens=1218,
                    llm_calls=1,
                    repair_attempts=0,
                ),
            )
        return PlanResult(
            reply="好，正在水平翻转。",
            plan=[{"tool": "flip_layer", "params": {"direction": "horizontal"}}],
            usage=PlanUsage(
                prompt_tokens=1200,
                cached_tokens=1140,
                completion_tokens=22,
                total_tokens=1222,
                llm_calls=1,
                repair_attempts=0,
            ),
        )

    report_v0 = await evaluate_agent(cases, concurrency=2, runner=runner_v0)
    assert report_v0.total_llm_calls == 3
    assert report_v0.total_repair_attempts == 1
    assert report_v0.repaired_cases == 1
    assert report_v0.total_prompt_tokens == 3000
    assert report_v0.total_cached_tokens == 1200
    assert report_v0.total_uncached_prompt_tokens == 1800
    assert report_v0.cache_hit_rate == pytest.approx(0.4)

    baseline_path = tmp_path / "v0.json"
    save_report(report_v0, baseline_path)

    report_v3 = await evaluate_agent(cases, concurrency=2, runner=runner_v3)
    diff = diff_reports(load_report(baseline_path), report_v3)
    assert diff.baseline_cache_hit_rate == pytest.approx(0.4)
    assert diff.current_cache_hit_rate == pytest.approx(0.95)
    assert diff.baseline_uncached_prompt_tokens == 1800
    assert diff.current_uncached_prompt_tokens == 120
    assert diff.baseline_llm_calls == 3
    assert diff.current_llm_calls == 2
    assert diff.baseline_repair_attempts == 1
    assert diff.current_repair_attempts == 0

    rendered = render_agent_report(report_v3, diff)
    assert "calls 2 (repairs 0)" in rendered
    assert "Tokens: total 2,440" in rendered
    assert "Cache hit diff: 40.0% -> 95.0% (+55.0%)" in rendered
    assert "Calls diff: 3 -> 2 (-1) | repairs 1 -> 0 (-1)" in rendered

    # 向下兼容旧版无 Token/重试字段的基线 JSON
    legacy_baseline = {
        "prompts": report_v0.prompts,
        "summary": {"passed": 2, "total": 2, "pass_rate": 1.0, "avg_latency_ms": 500.0},
        "results": [{"id": c.id, "ok": True} for c in cases],
    }
    legacy_diff = diff_reports(legacy_baseline, report_v3)
    assert legacy_diff.baseline_total_tokens is None
    assert legacy_diff.baseline_cache_hit_rate is None
    legacy_rendered = render_agent_report(report_v3, legacy_diff)
    assert "Cache hit diff:" not in legacy_rendered
    assert "Tokens diff:" not in legacy_rendered
