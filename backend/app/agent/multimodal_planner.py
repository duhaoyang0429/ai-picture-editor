"""Phase 2.1 多模态结构化规划器。

职责边界：
- 真正读取画布/原图视觉内容，输出结构化 `steps`（含自主观察节点 `observe_after`）、
  显式最终交付物 `deliverables`、分维度验收标准 `acceptance` 及用户可读规模预览 `scope`。
- 所有新增观察字段均在本模块内完成校验、归一化与回填，保持 `agent/plan.py`、`agent/graph.py`、
  `agent/reflection.py` 与旧纯文本规划器零改动、零退化。
- 默认多模态客户端严格校验视觉模型能力，绝不静默退化为纯文本规划。
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.utils.function_calling import convert_to_openai_function
from openai import AsyncOpenAI
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from app.agent import plan as plan_mod
from app.agent import reflection
from app.agent.graph import PlanUsage
from app.agent.isolation import _wrap_data
from app.agent.llm import PlannerUnavailable
from app.config import get_settings
from app.edits.split import already_split
from app.layers import LayerDocument, LayerKind
from app.prompts import MULTIMODAL_PLANNER_REPAIR, MULTIMODAL_PLANNER_SYSTEM
from app.ratios import Ratio
from app.services import tools as tool_service
from app.tools import SPECS, ToolSpec, UnknownTool, spec_of
from app.tools.artifacts import parse_artifact_ref

_SUBMIT_TOOL_NAME = "submit_goal_plan"
_CLOUD_IMAGE_TOOLS = frozenset(
    {
        "generate_image",
        "generate_marketing",
        "replace_background",
        "expand_canvas",
        "upscale_image",
        "erase_region",
        "replace_region",
        "split_layers",
        "promote_object_to_layer",
    }
)
_ALWAYS_WALL_TOOLS = frozenset(
    {"generate_marketing", "prepare_delivery_sizes", "generate_image", "batch_process"}
)
_ALWAYS_CANVAS_TOOLS = frozenset(
    {
        "crop_canvas",
        "flip_layer",
        "move_layer",
        "reorder_layer",
        "rotate_layer",
        "scale_layer",
        "set_layer_opacity",
        "set_layer_text",
        "set_layer_visible",
        "split_layers",
        "promote_object_to_layer",
        "erase_region",
        "replace_region",
    }
)
# 支持 OpenAI 兼容多模态 image_url 的已知提供方；纯文本提供方显式报错绝不静默降级
_MULTIMODAL_PROVIDERS = frozenset({"openai", "dashscope"})
_TEXT_ONLY_MODEL_PREFIXES = ("deepseek", "qwen-turbo", "qwen-plus", "qwen-max", "qwen-long")


class MultimodalPlannerUnavailable(PlannerUnavailable):
    """当前配置不支持多模态视觉输入或缺少对应 API Key（禁止静默退化为纯文本）。"""


@dataclass(frozen=True)
class MultimodalPlanRequest:
    goal: str
    canvas_summary: str
    image_bytes: bytes
    history: Sequence[tuple[str, str]] = ()
    document: LayerDocument | None = None
    vision_max_edge: int = 768


class DeliverableSpec(BaseModel):
    artifact_ref: str = Field(
        min_length=1,
        max_length=64,
        description="最终交付物句柄：如 step:s1、step:s2:0、step:s2:1 或 canvas",
    )
    description: str = Field(min_length=1, max_length=120, description="该交付物的简短中文说明")
    ratio: Ratio | None = Field(default=None, description="可选目标比例")


class AcceptanceCriterion(BaseModel):
    id: str = Field(pattern=r"^c\d+$", description="验收条目编号，如 c1、c2")
    description: str = Field(min_length=2, max_length=160, description="具体可核查的验收描述")
    required: bool = Field(default=True, description="是否必须满足（含用户明确要求的视觉风格）")
    check_by: Literal["metadata", "ocr", "visual"] = Field(
        description="核验方式：metadata 尺寸比例透明度 / ocr 文字数字 / visual 主体构图氛围风格"
    )


class PlannedStepIn(BaseModel):
    tool: str = Field(min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)
    observe_after: bool = Field(default=False)
    observe_reason: str | None = Field(default=None, max_length=120)


class RawGoalPlan(BaseModel):
    action: Literal["execute", "clarify", "refuse"]
    visual_observation: str = Field(default="", max_length=400)
    summary: str = Field(min_length=1, max_length=500)
    steps: list[PlannedStepIn] = Field(default_factory=list, max_length=plan_mod.MAX_STEPS)
    deliverables: list[DeliverableSpec] = Field(default_factory=list, max_length=12)
    acceptance: list[AcceptanceCriterion] = Field(default_factory=list, max_length=10)


@dataclass(frozen=True)
class ExecutionScopePreview:
    tool_call_count: int
    estimated_image_calls: int
    estimated_deliverable_count: int
    mid_checkpoints: int
    final_verification: bool
    max_auto_revisions: int = 1


@dataclass(frozen=True)
class MultimodalPlanResult:
    action: Literal["execute", "clarify", "refuse", "failed"]
    reply: str
    visual_observation: str = ""
    plan: list[dict[str, Any]] = ()  # type: ignore[assignment]
    deliverables: list[dict[str, Any]] = ()  # type: ignore[assignment]
    acceptance: list[dict[str, Any]] = ()  # type: ignore[assignment]
    scope: ExecutionScopePreview | None = None
    error: str | None = None
    usage: PlanUsage = PlanUsage()
    prompt_tag: str = MULTIMODAL_PLANNER_SYSTEM.tag


@dataclass(frozen=True)
class MultimodalModelResponse:
    tool_calls: list[dict[str, Any]]
    text: str = ""
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


MultimodalChatCallable = Callable[
    [list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]],
    Awaitable[MultimodalModelResponse],
]


def encode_image_data_url(raw: bytes, *, max_edge: int = 768) -> str:
    """将图片缩放到可控视觉尺寸并编码为 data URL，用于多模态模型感知（不改动原图）。"""
    if not raw:
        raise ValueError("多模态规划需要非空图片字节，禁止退化为纯文本规划")
    with Image.open(io.BytesIO(raw)) as img:
        has_alpha = "A" in img.getbands()
        w, h = img.size
        long_edge = max(w, h)
        if long_edge > max_edge:
            scale = max_edge / long_edge
            img = img.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        if has_alpha:
            img.convert("RGBA").save(buf, format="PNG", optimize=True)
            mime = "image/png"
        else:
            img.convert("RGB").save(buf, format="JPEG", quality=88)
            mime = "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode()}"


def _resolve_allowed_specs(allowed_tools: Sequence[str] | None) -> tuple[ToolSpec, ...]:
    if allowed_tools is None:
        return SPECS
    resolved: list[ToolSpec] = []
    seen: set[str] = set()
    for name in allowed_tools:
        if name in seen:
            continue
        resolved.append(spec_of(name))
        seen.add(name)
    if not resolved:
        raise ValueError("allowed_tools 不能为空")
    return tuple(resolved)


def _visible_tool_schema(spec: ToolSpec) -> dict[str, Any]:
    fn = convert_to_openai_function(spec.params)
    params = fn.get("parameters") or {}
    props = dict(params.get("properties") or {})
    for hidden in spec.agent_hidden:
        props.pop(hidden, None)
    required = [k for k in (params.get("required") or []) if k not in spec.agent_hidden]
    return {
        "name": spec.name,
        "description": spec.description,
        "parameters": props,
        "required": required,
    }


def _render_tool_catalog(specs: Sequence[ToolSpec]) -> str:
    lines: list[str] = []
    for spec in specs:
        visible = _visible_tool_schema(spec)
        lines.append(
            f"- {visible['name']}: {visible['description']} | "
            f"参数: {json.dumps(visible['parameters'], ensure_ascii=False)}"
        )
    return "\n".join(lines)


def _submit_plan_tool_schema(specs: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    tool_names = [spec.name for spec in specs]
    ratio_values = [ratio.value for ratio in Ratio]
    return [
        {
            "type": "function",
            "function": {
                "name": _SUBMIT_TOOL_NAME,
                "description": (
                    "提交多模态图像编辑的结构化计划、最终交付物列表与验收标准，"
                    "或输出澄清/拒答决策。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["execute", "clarify", "refuse"],
                        },
                        "visual_observation": {
                            "type": "string",
                            "description": "对当前图片的真实视觉观察（主体/背景/文字/比例/瑕疵）",
                        },
                        "summary": {
                            "type": "string",
                            "description": "给用户的 2~4 句中文方案、澄清或拒答说明",
                        },
                        "steps": {
                            "type": "array",
                            "maxItems": plan_mod.MAX_STEPS,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "tool": {"type": "string", "enum": tool_names},
                                    "params": {"type": "object"},
                                    "observe_after": {"type": "boolean", "default": False},
                                    "observe_reason": {"type": "string"},
                                },
                                "required": ["tool", "params"],
                            },
                        },
                        "deliverables": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "artifact_ref": {"type": "string"},
                                    "description": {"type": "string"},
                                    "ratio": {"type": "string", "enum": ratio_values},
                                },
                                "required": ["artifact_ref", "description"],
                            },
                        },
                        "acceptance": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string", "pattern": "^c\\d+$"},
                                    "description": {"type": "string"},
                                    "required": {"type": "boolean"},
                                    "check_by": {
                                        "type": "string",
                                        "enum": ["metadata", "ocr", "visual"],
                                    },
                                },
                                "required": ["id", "description", "required", "check_by"],
                            },
                        },
                    },
                    "required": [
                        "action",
                        "visual_observation",
                        "summary",
                        "steps",
                        "deliverables",
                        "acceptance",
                    ],
                },
            },
        }
    ]


def _build_messages(
    request: MultimodalPlanRequest,
    specs: Sequence[ToolSpec],
    *,
    image_data_url: str,
    repair_body: str | None = None,
) -> list[dict[str, Any]]:
    """三层隔离多模态消息：静态 System → 历史轮次 → 尾部带边界标签的画布摘要、目标与图片。"""
    system_text = (
        f"{MULTIMODAL_PLANNER_SYSTEM.template}\n\n"
        f"可用工具清单（仅可从中选择，严禁传入未列出的隐藏参数）：\n"
        f"{_render_tool_catalog(specs)}"
    )
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_text}]
    for user_turn, assistant_turn in request.history:
        messages.append({"role": "user", "content": user_turn})
        messages.append({"role": "assistant", "content": assistant_turn or "（无回复）"})

    body = (
        repair_body
        if repair_body is not None
        else _wrap_data("user_goal", request.goal)
    )
    user_text = (
        f"{_wrap_data('canvas_state', request.canvas_summary)}\n\n"
        f"{body}\n\n"
        "请仔细观察下方图片后调用 `submit_goal_plan`。"
    )
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": image_data_url, "detail": "high"}},
            ],
        }
    )
    return messages


def _verify_multimodal_capable(provider: str, model: str) -> None:
    normalized_provider = provider.strip().lower()
    normalized_model = model.strip().lower()
    if normalized_provider not in _MULTIMODAL_PROVIDERS:
        raise MultimodalPlannerUnavailable(
            f"提供方 {provider} 不支持多模态视觉输入，多模态规划器禁止静默退化为纯文本。"
        )
    if normalized_provider == "dashscope" and any(
        normalized_model.startswith(prefix) for prefix in _TEXT_ONLY_MODEL_PREFIXES
    ):
        raise MultimodalPlannerUnavailable(
            f"模型 {model} 为纯文本模型，不支持多模态视觉输入，"
            "请配置视觉模型（如 qwen3-vl-plus / qwen3.5+）。"
        )


def _default_model_client(
    *, provider: str | None = None, model: str | None = None
) -> MultimodalChatCallable:
    settings = get_settings()
    chosen_provider = (provider or settings.planner_provider).strip().lower()
    chosen_model = (model or settings.planner_model).strip()
    _verify_multimodal_capable(chosen_provider, chosen_model)

    if chosen_provider == "openai":
        api_key = settings.openai_api_key
        if not api_key:
            raise MultimodalPlannerUnavailable("未配置 OPENAI_API_KEY，多模态规划不可用")
        base = (settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        base_url = f"{base}/v1" if base.count("/") == 2 else base
    else:
        api_key = settings.dashscope_api_key
        if not api_key:
            raise MultimodalPlannerUnavailable("未配置 DASHSCOPE_API_KEY，多模态规划不可用")
        base_url = f"{settings.dashscope_base_url}/compatible-mode/v1"

    is_reasoning = chosen_provider == "openai" and chosen_model.startswith(
        ("gpt-5", "gpt-6", "o1", "o3", "o4")
    )

    async def _invoke(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: dict[str, Any],
    ) -> MultimodalModelResponse:
        client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=120.0)
        kwargs: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
        }
        if is_reasoning:
            kwargs["max_completion_tokens"] = 2048
        else:
            kwargs["max_tokens"] = 1600
            kwargs["temperature"] = 0.0
        try:
            response = await client.chat.completions.create(**kwargs)
        finally:
            await client.close()

        choice = response.choices[0]
        msg = choice.message
        parsed_calls: list[dict[str, Any]] = []
        for tc in msg.tool_calls or []:
            raw_args = tc.function.arguments or "{}"
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    args = {}
            except json.JSONDecodeError:
                args = {}
            parsed_calls.append({"id": tc.id, "name": tc.function.name, "args": args})

        raw_usage = response.usage.model_dump() if response.usage is not None else {}
        prompt_t = int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0)
        comp_t = int(raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0)
        total_t = int(raw_usage.get("total_tokens") or (prompt_t + comp_t))
        details = raw_usage.get("prompt_tokens_details") or {}
        cached_t = int(
            details.get("cached_tokens") or raw_usage.get("prompt_cache_hit_tokens") or 0
        )
        if prompt_t > 0:
            cached_t = min(cached_t, prompt_t)
        return MultimodalModelResponse(
            tool_calls=parsed_calls,
            text=(msg.content or "").strip() if isinstance(msg.content, str) else "",
            prompt_tokens=prompt_t,
            cached_tokens=cached_t,
            completion_tokens=comp_t,
            total_tokens=total_t,
        )

    return _invoke


def _check_allowed_and_hidden(
    steps_in: Sequence[PlannedStepIn],
    *,
    allowed_names: frozenset[str],
) -> None:
    for idx, step in enumerate(steps_in):
        if step.tool not in allowed_names:
            raise plan_mod.PlanValidationError(
                plan_mod.PlanIssue(
                    kind=plan_mod.IssueKind.UNKNOWN_TOOL,
                    message=f"工具 {step.tool} 不在允许的工具清单中。",
                    step_index=idx,
                    tool=step.tool,
                    params=dict(step.params),
                )
            )
        spec = spec_of(step.tool)
        for hidden_key in spec.agent_hidden:
            if hidden_key in step.params and step.params[hidden_key] is not None:
                raise plan_mod.PlanValidationError(
                    plan_mod.PlanIssue(
                        kind=plan_mod.IssueKind.INVALID_PARAMS,
                        message=f"参数 {hidden_key} 由服务端管理，模型不得传入。",
                        step_index=idx,
                        tool=step.tool,
                        params=dict(step.params),
                        invalid_fields=(hidden_key,),
                    )
                )


def _plan_can_mutate_canvas(
    validated_steps: list[dict[str, Any]],
    document: LayerDocument | None,
) -> bool:
    """判断计划中是否存在会修改画布的步骤；纯图片墙流程禁止将 canvas 声明为最终交付物。"""
    layered = False
    if document is not None:
        layered = (
            already_split(document)
            or sum(1 for layer in document.layers if layer.kind is LayerKind.IMAGE) > 1
        )
    for step in validated_steps:
        tool = step["tool"]
        params = step.get("params") or {}
        if tool in _ALWAYS_WALL_TOOLS:
            continue
        if tool in _ALWAYS_CANVAS_TOOLS:
            if tool in {"split_layers", "promote_object_to_layer"}:
                layered = True
            return True
        if params.get("artifact_ref") not in (None, "canvas"):
            continue
        if tool in {"remove_background", "adjust_image"}:
            return True
        if tool in {"expand_canvas", "upscale_image"} and not layered:
            return True
        if tool == "replace_background" and int(params.get("count") or 1) == 1 and not layered:
            return True
    return False


def _known_step_output_ratio(target: dict[str, Any], index: int | None) -> str | None:
    """能由步骤参数与索引静态确定比例的工具返回目标比例，其余留给运行期验收。"""
    tool = target["tool"]
    params = target.get("params") or {}
    if tool == "prepare_delivery_sizes":
        ratios = list(dict.fromkeys(params.get("ratios") or []))
        idx = 0 if index is None else index
        return str(ratios[idx]) if 0 <= idx < len(ratios) else None
    if tool in {"generate_marketing", "generate_image", "expand_canvas"}:
        ratio = params.get("ratio")
        return str(ratio) if ratio else None
    return None


def _known_canvas_output_ratio(validated_steps: list[dict[str, Any]]) -> str | None:
    for step in reversed(validated_steps):
        tool = step["tool"]
        params = step.get("params") or {}
        if tool == "crop_canvas":
            ratio = params.get("ratio")
            return str(ratio) if ratio else None
        if tool == "expand_canvas" and params.get("artifact_ref") in (None, "canvas"):
            ratio = params.get("ratio")
            return str(ratio) if ratio else None
    return None


def _validate_single_deliverable(
    item: DeliverableSpec,
    *,
    by_id: dict[str, dict[str, Any]],
    validated_steps: list[dict[str, Any]],
    can_mutate_canvas: bool,
) -> dict[str, Any]:
    try:
        parsed = parse_artifact_ref(item.artifact_ref)
    except ValueError as exc:
        raise plan_mod.PlanValidationError(
            plan_mod.PlanIssue(
                kind=plan_mod.IssueKind.INVALID_PARAMS,
                message=f"交付物引用非法：{exc}",
                invalid_fields=("deliverables",),
            )
        ) from exc

    if parsed.kind == "original":
        raise plan_mod.PlanValidationError(
            plan_mod.PlanIssue(
                kind=plan_mod.IssueKind.INVALID_PARAMS,
                message="执行计划不能以未修改的 original 作为最终交付物。",
                invalid_fields=("deliverables",),
            )
        )

    canonical_ref = parsed.canonical
    known_ratio: str | None = None

    if parsed.kind == "canvas":
        if not can_mutate_canvas:
            raise plan_mod.PlanValidationError(
                plan_mod.PlanIssue(
                    kind=plan_mod.IssueKind.INVALID_PARAMS,
                    message=(
                        "当前计划仅产出图片墙资产且未修改画布，不允许将 canvas 声明为最终交付物，"
                        "请改用对应步骤的 step:<id>[:idx] 引用。"
                    ),
                    invalid_fields=("deliverables",),
                )
            )
        known_ratio = _known_canvas_output_ratio(validated_steps)
    elif parsed.kind == "step":
        assert parsed.step_id is not None
        target_id = parsed.step_id
        if target_id not in by_id and target_id.isdigit() and f"s{target_id}" in by_id:
            target_id = f"s{target_id}"
        target = by_id.get(target_id)
        if target is None:
            raise plan_mod.PlanValidationError(
                plan_mod.PlanIssue(
                    kind=plan_mod.IssueKind.INVALID_PARAMS,
                    message=f"交付物引用了不存在的步骤 {parsed.step_id}。",
                    invalid_fields=("deliverables",),
                )
            )
        if target["tool"] not in plan_mod._ARTIFACT_PRODUCERS:
            raise plan_mod.PlanValidationError(
                plan_mod.PlanIssue(
                    kind=plan_mod.IssueKind.INVALID_PARAMS,
                    message=(
                        f"步骤 {target_id}（{target['tool']}）不会产出独立图片资产，"
                        "若需交付修改后的画布请使用 canvas。"
                    ),
                    invalid_fields=("deliverables",),
                )
            )
        expected = plan_mod._expected_artifact_count(target)
        if expected == 1:
            if parsed.index is not None and parsed.index >= 1:
                raise plan_mod.PlanValidationError(
                    plan_mod.PlanIssue(
                        kind=plan_mod.IssueKind.INVALID_PARAMS,
                        message=(
                            f"步骤 {target_id} 预期产出 1 张图，交付物索引 {parsed.index} 越界。"
                        ),
                        invalid_fields=("deliverables",),
                    )
                )
            # 单产出步骤的 step:s1 与 step:s1:0 指向同一资产，统一归一化为 step:s1 以便去重
            canonical_ref = f"step:{target_id}"
            known_ratio = _known_step_output_ratio(target, 0)
        elif parsed.index is None:
            raise plan_mod.PlanValidationError(
                plan_mod.PlanIssue(
                    kind=plan_mod.IssueKind.INVALID_PARAMS,
                    message=(
                        f"步骤 {target_id} 预期产出 {expected} 张图，"
                        f"deliverables 必须使用 step:{target_id}:0 等带索引引用逐张声明。"
                    ),
                    invalid_fields=("deliverables",),
                )
            )
        elif parsed.index >= expected:
            raise plan_mod.PlanValidationError(
                plan_mod.PlanIssue(
                    kind=plan_mod.IssueKind.INVALID_PARAMS,
                    message=(
                        f"步骤 {target_id} 预期产出 {expected} 张图，"
                        f"交付物索引 {parsed.index} 越界。"
                    ),
                    invalid_fields=("deliverables",),
                )
            )
        else:
            canonical_ref = f"step:{target_id}:{parsed.index}"
            known_ratio = _known_step_output_ratio(target, parsed.index)

    if item.ratio is not None and known_ratio is not None and item.ratio.value != known_ratio:
        raise plan_mod.PlanValidationError(
            plan_mod.PlanIssue(
                kind=plan_mod.IssueKind.INVALID_PARAMS,
                message=(
                    f"交付物 {canonical_ref} 声明比例为 {item.ratio.value}，"
                    f"但对应步骤实际产出比例为 {known_ratio}。"
                ),
                invalid_fields=("deliverables",),
            )
        )

    return {
        "artifact_ref": canonical_ref,
        "description": item.description.strip(),
        "ratio": item.ratio.value if item.ratio is not None else None,
    }


def _validate_deliverables(
    deliverables_in: Sequence[DeliverableSpec],
    validated_steps: list[dict[str, Any]],
    *,
    document: LayerDocument | None = None,
) -> list[dict[str, Any]]:
    """校验显式最终交付物清单：规范化去重、画布修改资格、静态比例一致性。"""
    if not deliverables_in:
        raise plan_mod.PlanValidationError(
            plan_mod.PlanIssue(
                kind=plan_mod.IssueKind.INVALID_PARAMS,
                message="执行计划必须显式声明至少一项最终交付物 deliverables。",
                invalid_fields=("deliverables",),
            )
        )

    by_id = {step["id"]: step for step in validated_steps}
    can_mutate_canvas = _plan_can_mutate_canvas(validated_steps, document)
    normalized: list[dict[str, Any]] = []
    seen_refs: set[str] = set()

    for item in deliverables_in:
        entry = _validate_single_deliverable(
            item,
            by_id=by_id,
            validated_steps=validated_steps,
            can_mutate_canvas=can_mutate_canvas,
        )
        ref = entry["artifact_ref"]
        if ref in seen_refs:
            raise plan_mod.PlanValidationError(
                plan_mod.PlanIssue(
                    kind=plan_mod.IssueKind.INVALID_PARAMS,
                    message=f"交付物清单存在重复引用 {ref}。",
                    invalid_fields=("deliverables",),
                )
            )
        seen_refs.add(ref)
        normalized.append(entry)

    return normalized


def _collect_valid_deliverables(
    deliverables_in: Sequence[DeliverableSpec],
    validated_steps: list[dict[str, Any]],
    *,
    document: LayerDocument | None = None,
) -> list[dict[str, Any]]:
    """提取首版计划中已合法的交付物（去重），供自修正防漂移核查保护不被删除。"""
    by_id = {step["id"]: step for step in validated_steps}
    can_mutate_canvas = _plan_can_mutate_canvas(validated_steps, document)
    valid: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in deliverables_in:
        try:
            entry = _validate_single_deliverable(
                item,
                by_id=by_id,
                validated_steps=validated_steps,
                can_mutate_canvas=can_mutate_canvas,
            )
        except plan_mod.PlanValidationError:
            continue
        if entry["artifact_ref"] not in seen:
            seen.add(entry["artifact_ref"])
            valid.append(entry)
    return valid


def _attach_observation_metadata(
    validated_steps: list[dict[str, Any]],
    steps_in: Sequence[PlannedStepIn],
) -> list[dict[str, Any]]:
    """在本模块内挂载 observe_after / observe_reason，并强制归一化末步与非观察步。"""
    last_idx = len(validated_steps) - 1
    attached: list[dict[str, Any]] = []
    for idx, step in enumerate(validated_steps):
        src = steps_in[idx] if idx < len(steps_in) else None
        is_last = idx == last_idx
        observe_after = False if is_last else bool(src.observe_after if src is not None else False)
        raw_reason = (src.observe_reason or "").strip() if src is not None else ""
        observe_reason = raw_reason or None if observe_after else None
        attached.append(
            {
                **step,
                "observe_after": observe_after,
                "observe_reason": observe_reason,
            }
        )
    return attached


def _estimate_scope(
    steps: list[dict[str, Any]], deliverables: list[dict[str, Any]]
) -> ExecutionScopePreview:
    image_calls = 0
    for step in steps:
        tool = step["tool"]
        if tool not in _CLOUD_IMAGE_TOOLS:
            continue
        params = step.get("params") or {}
        if tool in {"generate_image", "generate_marketing", "replace_background"}:
            image_calls += int(params.get("count") or 1)
        else:
            image_calls += 1
    mid_checkpoints = sum(1 for step in steps if step.get("observe_after"))
    return ExecutionScopePreview(
        tool_call_count=len(steps),
        estimated_image_calls=image_calls,
        estimated_deliverable_count=len(deliverables),
        mid_checkpoints=mid_checkpoints,
        final_verification=True,
        max_auto_revisions=1,
    )


def _extract_raw_plan(resp: MultimodalModelResponse) -> RawGoalPlan:
    call = next((tc for tc in resp.tool_calls if tc.get("name") == _SUBMIT_TOOL_NAME), None)
    if call is None:
        raise ValueError("模型未调用 submit_goal_plan 输出结构化规划")
    return RawGoalPlan.model_validate(call.get("args") or {})


def _validate_execute_plan(
    raw_plan: RawGoalPlan,
    *,
    request: MultimodalPlanRequest,
    allowed_names: frozenset[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if not raw_plan.steps:
        raise plan_mod.PlanValidationError(
            plan_mod.PlanIssue(
                kind=plan_mod.IssueKind.INVALID_PARAMS,
                message="action='execute' 时 steps 不能为空。",
                invalid_fields=("steps",),
            )
        )
    _check_allowed_and_hidden(raw_plan.steps, allowed_names=allowed_names)
    core_steps = [{"tool": s.tool, "params": dict(s.params)} for s in raw_plan.steps]
    checked = plan_mod.validate(core_steps, document=request.document, goal=request.goal)
    deliverables = _validate_deliverables(
        raw_plan.deliverables, checked, document=request.document
    )
    enriched = _attach_observation_metadata(checked, raw_plan.steps)
    acceptance = [item.model_dump(mode="json") for item in raw_plan.acceptance]
    return enriched, deliverables, acceptance


def _sanitize_plan_for_repair(raw_plan: RawGoalPlan) -> dict[str, Any]:
    """脱敏首版结构化计划（移除服务端隐藏参数），作为外部隔离数据传给自修正调用。"""
    sanitized_steps: list[dict[str, Any]] = []
    for idx, step in enumerate(raw_plan.steps, start=1):
        try:
            hidden = set(spec_of(step.tool).agent_hidden)
        except UnknownTool:
            hidden = set()
        visible_params = {k: v for k, v in step.params.items() if k not in hidden}
        sanitized_steps.append(
            {
                "id": f"s{idx}",
                "tool": step.tool,
                "params": visible_params,
                "observe_after": step.observe_after,
                "observe_reason": step.observe_reason,
            }
        )
    return {
        "action": raw_plan.action,
        "summary": raw_plan.summary,
        "steps": sanitized_steps,
        "deliverables": [d.model_dump(mode="json") for d in raw_plan.deliverables],
        "acceptance": [a.model_dump(mode="json") for a in raw_plan.acceptance],
    }


def _check_repair_drift(
    original_steps: list[dict[str, Any]],
    original_issue: plan_mod.PlanIssue,
    repaired_steps: list[dict[str, Any]],
    *,
    original_valid_deliverables: Sequence[dict[str, Any]],
    repaired_deliverables: Sequence[dict[str, Any]],
    original_required_acceptance: Sequence[tuple[str, str]],
    repaired_acceptance: Sequence[dict[str, Any]],
    document: LayerDocument | None,
    goal: str,
) -> str | None:
    if original_issue.step_index is not None and original_issue.tool is not None:
        step_drift = reflection.check_plan_repair(
            original_steps, original_issue, repaired_steps, document, goal
        )
        if step_drift is not None:
            return step_drift
    elif "deliverables" in original_issue.invalid_fields and original_steps:
        orig_sig = [(s["tool"], s.get("params") or {}) for s in original_steps]
        new_sig = [(s["tool"], s.get("params") or {}) for s in repaired_steps]
        if orig_sig != new_sig:
            return "修正交付物引用时擅自改动了已校验通过的步骤或参数，已停止执行。"

    # 保护原计划中其他有效交付物不被悄悄删除
    if original_valid_deliverables:
        repaired_refs = {d["artifact_ref"] for d in repaired_deliverables}
        if len(repaired_steps) == len(original_steps):
            missing_refs = [
                d["artifact_ref"]
                for d in original_valid_deliverables
                if d["artifact_ref"] not in repaired_refs
            ]
            if missing_refs:
                return (
                    f"自修正删除了首版计划中原本有效的交付物（{'、'.join(missing_refs)}），"
                    "已停止执行。"
                )
        elif len(repaired_deliverables) < len(original_valid_deliverables):
            return "自修正减少了首版计划中原本有效的交付物数量，已停止执行。"

    # 保护原计划中全部 required=true 的验收标准不被删除、降级或篡改
    if original_required_acceptance:
        repaired_req = {
            (str(a["check_by"]), str(a["description"]).strip())
            for a in repaired_acceptance
            if a.get("required")
        }
        missing_req = [
            desc for pair in original_required_acceptance if pair not in repaired_req
            for desc in (pair[1],)
        ]
        if missing_req:
            return "自修正删除、降级或改动了首版计划中的必选验收标准，已停止执行。"

    return None


def _build_repair_notice(
    goal: str, issue: plan_mod.PlanIssue, raw_plan: RawGoalPlan
) -> str:
    where = (
        f"第 {issue.step_index + 1} 步（{issue.tool}）"
        if issue.step_index is not None and issue.tool
        else "、".join(issue.invalid_fields) or "计划结构"
    )
    sanitized = _sanitize_plan_for_repair(raw_plan)
    previous_plan_block = _wrap_data(
        "previous_plan", json.dumps(sanitized, ensure_ascii=False, indent=2)
    )
    return MULTIMODAL_PLANNER_REPAIR.render(
        goal=goal,
        where=where,
        params_json=json.dumps(issue.params, ensure_ascii=False),
        error=issue.message,
        previous_plan_block=previous_plan_block,
    )


async def plan_multimodal(
    request: MultimodalPlanRequest,
    *,
    model_client: MultimodalChatCallable | None = None,
    provider: str | None = None,
    model: str | None = None,
    allowed_tools: Sequence[str] | None = None,
) -> MultimodalPlanResult:
    """运行多模态结构化规划（含单次有界自修正与防漂移复检）。"""
    specs = _resolve_allowed_specs(allowed_tools)
    allowed_names = frozenset(spec.name for spec in specs)
    image_data_url = encode_image_data_url(request.image_bytes, max_edge=request.vision_max_edge)
    client = model_client or _default_model_client(provider=provider, model=model)
    tool_schema = _submit_plan_tool_schema(specs)
    tool_choice = {"type": "function", "function": {"name": _SUBMIT_TOOL_NAME}}

    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    llm_calls = 0
    repair_attempts = 0

    def _usage() -> PlanUsage:
        return PlanUsage(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            llm_calls=llm_calls,
            repair_attempts=repair_attempts,
        )

    messages = _build_messages(request, specs, image_data_url=image_data_url)
    first_resp = await client(messages, tool_schema, tool_choice)
    llm_calls += 1
    prompt_tokens += first_resp.prompt_tokens
    cached_tokens += first_resp.cached_tokens
    completion_tokens += first_resp.completion_tokens
    total_tokens += first_resp.total_tokens

    try:
        raw_plan = _extract_raw_plan(first_resp)
    except (ValueError, ValidationError) as exc:
        msg = f"多模态规划输出格式无效：{exc}"
        return MultimodalPlanResult(
            action="failed",
            reply=msg,
            plan=[],
            deliverables=[],
            acceptance=[],
            error=msg,
            usage=_usage(),
        )

    if raw_plan.action in {"clarify", "refuse"}:
        return MultimodalPlanResult(
            action=raw_plan.action,
            reply=raw_plan.summary.strip(),
            visual_observation=raw_plan.visual_observation.strip(),
            plan=[],
            deliverables=[],
            acceptance=[],
            scope=None,
            usage=_usage(),
        )

    original_core_steps = [{"tool": s.tool, "params": dict(s.params)} for s in raw_plan.steps]
    original_issue: plan_mod.PlanIssue | None = None

    try:
        enriched, deliverables, acceptance = _validate_execute_plan(
            raw_plan, request=request, allowed_names=allowed_names
        )
        return MultimodalPlanResult(
            action="execute",
            reply=raw_plan.summary.strip(),
            visual_observation=raw_plan.visual_observation.strip(),
            plan=enriched,
            deliverables=deliverables,
            acceptance=acceptance,
            scope=_estimate_scope(enriched, deliverables),
            usage=_usage(),
        )
    except plan_mod.PlanValidationError as exc:
        issue = exc.issue
        if issue.needs_clarification:
            return MultimodalPlanResult(
                action="clarify",
                reply=issue.message,
                visual_observation=raw_plan.visual_observation.strip(),
                plan=[],
                deliverables=[],
                acceptance=[],
                usage=_usage(),
            )
        if not issue.repairable:
            msg = f"规划未通过校验：{issue.message}"
            return MultimodalPlanResult(
                action="failed",
                reply=msg,
                visual_observation=raw_plan.visual_observation.strip(),
                plan=[],
                deliverables=[],
                acceptance=[],
                error=msg,
                usage=_usage(),
            )
        original_issue = issue
    except (UnknownTool, tool_service.InvalidParams, plan_mod.PlanError) as exc:
        msg = f"规划未通过校验：{exc}"
        return MultimodalPlanResult(
            action="failed",
            reply=msg,
            visual_observation=raw_plan.visual_observation.strip(),
            plan=[],
            deliverables=[],
            acceptance=[],
            error=msg,
            usage=_usage(),
        )

    # 仅在首次遇到可修正校验问题时允许单次自修正，且修正后必须重新做完整校验与防漂移检查
    assert original_issue is not None
    # 若原问题仅在 deliverables，锁定已通过 plan.validate 的规范步骤与有效交付物用于防漂移对比
    baseline_steps = original_core_steps
    original_valid_deliverables: list[dict[str, Any]] = []
    try:
        validated_baseline = plan_mod.validate(
            original_core_steps, document=request.document, goal=request.goal
        )
    except Exception:
        validated_baseline = None
    if validated_baseline is not None:
        if "deliverables" in original_issue.invalid_fields:
            baseline_steps = validated_baseline
        original_valid_deliverables = _collect_valid_deliverables(
            raw_plan.deliverables, validated_baseline, document=request.document
        )
    original_required_acceptance = [
        (item.check_by, item.description.strip()) for item in raw_plan.acceptance if item.required
    ]

    repair_messages = _build_messages(
        request,
        specs,
        image_data_url=image_data_url,
        repair_body=_build_repair_notice(request.goal, original_issue, raw_plan),
    )
    repair_attempts += 1
    second_resp = await client(repair_messages, tool_schema, tool_choice)
    llm_calls += 1
    prompt_tokens += second_resp.prompt_tokens
    cached_tokens += second_resp.cached_tokens
    completion_tokens += second_resp.completion_tokens
    total_tokens += second_resp.total_tokens

    try:
        repaired_plan = _extract_raw_plan(second_resp)
    except (ValueError, ValidationError) as exc:
        msg = f"规划自修正输出格式无效：{exc}"
        return MultimodalPlanResult(
            action="failed",
            reply=msg,
            visual_observation=raw_plan.visual_observation.strip(),
            plan=[],
            deliverables=[],
            acceptance=[],
            error=msg,
            usage=_usage(),
        )

    if repaired_plan.action in {"clarify", "refuse"}:
        return MultimodalPlanResult(
            action=repaired_plan.action,
            reply=repaired_plan.summary.strip(),
            visual_observation=repaired_plan.visual_observation.strip(),
            plan=[],
            deliverables=[],
            acceptance=[],
            usage=_usage(),
        )

    try:
        repaired_enriched, repaired_deliverables, repaired_acceptance = _validate_execute_plan(
            repaired_plan, request=request, allowed_names=allowed_names
        )
    except plan_mod.PlanValidationError as exc:
        if exc.issue.needs_clarification:
            return MultimodalPlanResult(
                action="clarify",
                reply=exc.issue.message,
                visual_observation=repaired_plan.visual_observation.strip(),
                plan=[],
                deliverables=[],
                acceptance=[],
                usage=_usage(),
            )
        msg = f"规划自修正仍未通过校验：{exc.issue.message}"
        return MultimodalPlanResult(
            action="failed",
            reply=msg,
            visual_observation=repaired_plan.visual_observation.strip(),
            plan=[],
            deliverables=[],
            acceptance=[],
            error=msg,
            usage=_usage(),
        )
    except (UnknownTool, tool_service.InvalidParams, plan_mod.PlanError) as exc:
        msg = f"规划自修正仍未通过校验：{exc}"
        return MultimodalPlanResult(
            action="failed",
            reply=msg,
            visual_observation=repaired_plan.visual_observation.strip(),
            plan=[],
            deliverables=[],
            acceptance=[],
            error=msg,
            usage=_usage(),
        )

    drift = _check_repair_drift(
        baseline_steps,
        original_issue,
        repaired_enriched,
        original_valid_deliverables=original_valid_deliverables,
        repaired_deliverables=repaired_deliverables,
        original_required_acceptance=original_required_acceptance,
        repaired_acceptance=repaired_acceptance,
        document=request.document,
        goal=request.goal,
    )
    if drift is not None:
        return MultimodalPlanResult(
            action="failed",
            reply=drift,
            visual_observation=repaired_plan.visual_observation.strip(),
            plan=[],
            deliverables=[],
            acceptance=[],
            error=drift,
            usage=_usage(),
        )

    return MultimodalPlanResult(
        action="execute",
        reply=repaired_plan.summary.strip(),
        visual_observation=repaired_plan.visual_observation.strip(),
        plan=repaired_enriched,
        deliverables=repaired_deliverables,
        acceptance=repaired_acceptance,
        scope=_estimate_scope(repaired_enriched, repaired_deliverables),
        usage=_usage(),
    )
