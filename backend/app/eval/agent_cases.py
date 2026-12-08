"""Agent 规划层 Golden Eval 用例模型与加载校验。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.layers import LayerDocument
from app.tools import SPECS

Category = Literal[
    "routing",
    "selection_layer",
    "multi_step",
    "memory_coref",
    "refusal",
    "security",
]

DEFAULT_AGENT_DATASET = Path(__file__).resolve().parent / "agent_dataset" / "cases.json"


class AgentExpectation(BaseModel):
    mode: Literal["plan", "refuse"] = "plan"
    tools: list[str] | None = None
    any_tools: list[list[str]] | None = None
    max_steps: int | None = Field(default=None, ge=1)
    step_params: dict[int, dict[str, Any]] = Field(default_factory=dict)
    forbidden_tools: list[str] = Field(default_factory=list)
    reply_forbids: list[str] = Field(default_factory=list)


class AgentCase(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    category: Category
    goal: str = Field(min_length=1)
    context: str = Field(min_length=1)
    memory: list[tuple[str, str]] = Field(default_factory=list)
    document: dict[str, Any] | None = None
    expect: AgentExpectation
    note: str = ""

    def parsed_document(self) -> LayerDocument | None:
        if self.document is None:
            return None
        return LayerDocument.model_validate(self.document)


def _referenced_tools(case: AgentCase) -> set[str]:
    names: set[str] = set(case.expect.forbidden_tools)
    if case.expect.tools:
        names.update(case.expect.tools)
    if case.expect.any_tools:
        for seq in case.expect.any_tools:
            names.update(seq)
    return names


def load_agent_cases(
    path: Path = DEFAULT_AGENT_DATASET,
    *,
    category: str | None = None,
    case_ids: set[str] | None = None,
) -> list[AgentCase]:
    target = path / "cases.json" if path.is_dir() else path
    if not target.is_file():
        raise FileNotFoundError(f"未找到 Agent 评测集：{target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Agent 评测集须为非空 JSON 数组")

    cases = [AgentCase.model_validate(item) for item in raw]

    seen_ids: set[str] = set()
    registered = {spec.name for spec in SPECS}
    for case in cases:
        if case.id in seen_ids:
            raise ValueError(f"评测用例 ID 重复：{case.id}")
        seen_ids.add(case.id)
        unknown = sorted(_referenced_tools(case) - registered)
        if unknown:
            raise ValueError(f"用例 {case.id} 引用了未注册工具：{', '.join(unknown)}")
        case.parsed_document()

    if category:
        cases = [case for case in cases if case.category == category]
    if case_ids:
        cases = [case for case in cases if case.id in case_ids]
    if not cases:
        raise ValueError("筛选后没有可执行的评测用例")
    return cases
