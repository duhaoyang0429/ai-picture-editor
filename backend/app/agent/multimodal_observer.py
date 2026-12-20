"""Phase 2.2B 中途视觉观察模块、失败类型分流与选区继承兼容性校验。

职责边界：
- 保留 GPT 多模态视觉自主决策能力，明确 `continue` / `revise` / `reconfirm` / `stop` 四种行动。
- 仅在存在真实视觉产物（或画布变更结果）时调用视觉模型；对网络、限流、配置、权限等无视觉产物的
  工具失败走确定性分流，绝不盲目调用视觉模型。
- 继承选区前严格校验画布几何尺寸、遮罩有效性与目标图层兼容性。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app.agent import plan as plan_mod
from app.agent.goal_state import SelectionSnapshot
from app.agent.graph import PlanUsage
from app.agent.isolation import _wrap_data
from app.agent.multimodal_planner import (
    MultimodalChatCallable,
    PlannedStepIn,
    _default_model_client,
    _render_tool_catalog,
    _resolve_allowed_specs,
    encode_image_data_url,
)
from app.layers import LayerDocument, LayerKind
from app.prompts import MULTIMODAL_OBSERVER_SYSTEM
from app.ratios import Ratio
from app.tools import ToolSpec, spec_of
from app.tools.context import FailureKind

_OBSERVE_TOOL_NAME = "submit_observation_decision"

ObserverAction = Literal["continue", "revise", "reconfirm", "stop"]
FailureRouteKind = Literal[
    "retryable_infra",
    "user_action_stop",
    "non_visual_stop",
    "hard_fail",
    "unknown_fail",
]


@dataclass(frozen=True)
class FailureRoute:
    route: FailureRouteKind
    call_vlm: bool
    retryable: bool
    user_message: str


def classify_failure_route(
    failure_kind: FailureKind | None,
    *,
    error: str | None = None,
    has_visual_artifact: bool = False,
) -> FailureRoute:
    """按失败类型确定性分流：无视觉产物的网络、限流、配置与缺层错误绝不盲目调用 VLM。"""
    detail = (error or "").strip()
    if failure_kind is FailureKind.INFRA:
        return FailureRoute(
            route="retryable_infra",
            call_vlm=False,
            retryable=True,
            user_message=detail or "上游模型或网络服务暂时不可用，可直接重试当前步骤。",
        )
    if failure_kind is FailureKind.USER_ACTION:
        return FailureRoute(
            route="user_action_stop",
            call_vlm=False,
            retryable=False,
            user_message=detail or "当前步骤需要你补充或重新确认素材/选区后再继续。",
        )
    if failure_kind is FailureKind.TARGET_MISSING:
        return FailureRoute(
            route="non_visual_stop",
            call_vlm=False,
            retryable=False,
            user_message=detail or "找不到目标图层，已停止执行，请核对画布图层后重试。",
        )
    if failure_kind is FailureKind.NON_RECOVERABLE:
        return FailureRoute(
            route="hard_fail",
            call_vlm=False,
            retryable=False,
            user_message=detail or "工具参数或环境约束不可恢复，已停止执行。",
        )
    # failure_kind is None（未知中断/状态不明）：不调用 VLM，保守停下等待人工核对
    _ = has_visual_artifact
    return FailureRoute(
        route="unknown_fail",
        call_vlm=False,
        retryable=False,
        user_message=detail or "步骤执行结果未知，请核对画布后决定是否重新发起。",
    )


@dataclass(frozen=True)
class SelectionCompatibility:
    compatible: bool
    needs_mask: bool
    reason: str = ""


def check_selection_compatibility(
    snapshot: SelectionSnapshot | None,
    document: LayerDocument,
    steps: Sequence[dict[str, Any]],
    *,
    mask_exists_and_valid: bool = True,
) -> SelectionCompatibility:
    """在修订步骤继承原选区前，核验画布几何尺寸、遮罩有效性与目标图层兼容性。"""
    mask_steps = [
        step
        for step in steps
        if "mask_asset_id" in spec_of(step["tool"]).params.model_fields
        and not (step.get("params") or {}).get("mask_asset_id")
    ]
    if not mask_steps:
        return SelectionCompatibility(compatible=True, needs_mask=False)
    if snapshot is None:
        return SelectionCompatibility(compatible=True, needs_mask=False)
    if not mask_exists_and_valid:
        return SelectionCompatibility(
            compatible=False,
            needs_mask=True,
            reason="原选区遮罩素材已失效或不可访问，无法自动继承选区，请重新框选后再确认。",
        )
    if document.width != snapshot.canvas_width or document.height != snapshot.canvas_height:
        return SelectionCompatibility(
            compatible=False,
            needs_mask=True,
            reason=(
                f"画布尺寸已从 {snapshot.canvas_width}×{snapshot.canvas_height} 变为 "
                f"{document.width}×{document.height}，原选区几何不再匹配，请重新框选或确认整层编辑。"
            ),
        )
    by_id = {layer.id: layer for layer in document.layers}
    for step in mask_steps:
        target_layer_id = (step.get("params") or {}).get("layer_id")
        if target_layer_id:
            layer = by_id.get(str(target_layer_id))
            if layer is None or layer.kind is not LayerKind.IMAGE:
                return SelectionCompatibility(
                    compatible=False,
                    needs_mask=True,
                    reason=(
                        f"原选区对应的目标图像图层 {target_layer_id} 已不存在或类型已变化，"
                        "无法自动继承选区，请确认后再继续。"
                    ),
                )
        elif not any(layer.kind is LayerKind.IMAGE and layer.visible for layer in document.layers):
            return SelectionCompatibility(
                compatible=False,
                needs_mask=True,
                reason="当前画布已无可见图像图层，无法自动继承原选区。",
            )
    return SelectionCompatibility(compatible=True, needs_mask=True)


class DeliverableUpdate(BaseModel):
    deliverable_id: str = Field(pattern=r"^d\d+$")
    artifact_ref: str = Field(min_length=1, max_length=64)
    description: str | None = Field(default=None, max_length=120)
    ratio: Ratio | None = None


class RawObservationDecision(BaseModel):
    action: ObserverAction
    visual_assessment: str = Field(min_length=1, max_length=500)
    reason: str = Field(min_length=1, max_length=300)
    user_message: str = Field(default="", max_length=500)
    revised_steps: list[PlannedStepIn] = Field(default_factory=list, max_length=plan_mod.MAX_STEPS)
    deliverable_updates: list[DeliverableUpdate] = Field(default_factory=list, max_length=12)
    ref_remap: dict[str, str] = Field(default_factory=dict)


@dataclass(frozen=True)
class ObservationRequest:
    goal: str
    completed_step: dict[str, Any]
    receipt: dict[str, Any]
    remaining_steps: list[dict[str, Any]]
    deliverables: list[dict[str, Any]]
    acceptance: list[dict[str, Any]]
    canvas_summary: str
    artifact_images: Sequence[tuple[str, bytes]]
    trigger: Literal["observe_after", "receipt_warning", "tool_failure"] = "observe_after"
    budget_hint: dict[str, Any] = field(default_factory=dict)
    next_batch_prefix: str = "r2_"
    authorization_note: str | None = None
    vision_max_edge: int = 768


@dataclass(frozen=True)
class ObservationResult:
    action: ObserverAction
    visual_assessment: str
    reason: str
    user_message: str = ""
    revised_steps: list[dict[str, Any]] = field(default_factory=list)
    deliverable_updates: list[dict[str, Any]] = field(default_factory=list)
    ref_remap: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    usage: PlanUsage = PlanUsage()
    prompt_tag: str = MULTIMODAL_OBSERVER_SYSTEM.tag


def _observer_tool_schema(specs: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    tool_names = [spec.name for spec in specs]
    ratio_values = [ratio.value for ratio in Ratio]
    return [
        {
            "type": "function",
            "function": {
                "name": _OBSERVE_TOOL_NAME,
                "description": (
                    "根据当前步骤的真实图片产物、工具回执与用户目标，输出中途观察决策"
                    "（continue / revise / reconfirm / stop）。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["continue", "revise", "reconfirm", "stop"],
                        },
                        "visual_assessment": {
                            "type": "string",
                            "description": "对刚完成步骤产出图片的真实视觉检查结论",
                        },
                        "reason": {
                            "type": "string",
                            "description": "做出该行动决策的简明中文理由",
                        },
                        "user_message": {
                            "type": "string",
                            "description": "当 action 为 reconfirm 或 stop 时展示给用户的说明",
                        },
                        "revised_steps": {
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
                        "deliverable_updates": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "deliverable_id": {"type": "string", "pattern": "^d\\d+$"},
                                    "artifact_ref": {"type": "string"},
                                    "description": {"type": "string"},
                                    "ratio": {"type": "string", "enum": ratio_values},
                                },
                                "required": ["deliverable_id", "artifact_ref"],
                            },
                        },
                        "ref_remap": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                            "description": (
                                "旧产物引用到新产物引用的显式映射（如 step:s2 -> step:r2_1）"
                            ),
                        },
                    },
                    "required": ["action", "visual_assessment", "reason"],
                },
            },
        }
    ]


def _build_observer_messages(
    request: ObservationRequest,
    specs: Sequence[ToolSpec],
) -> list[dict[str, Any]]:
    if not request.artifact_images:
        raise ValueError("中途视觉观察必须附带至少一张真实图片，禁止无图盲调视觉模型")

    system_text = (
        f"{MULTIMODAL_OBSERVER_SYSTEM.template}\n\n"
        f"可用工具清单（仅可从中选择，严禁传入未列出的隐藏参数）：\n"
        f"{_render_tool_catalog(specs)}"
    )

    step_id = request.completed_step.get("id")
    step_summary = {
        "id": step_id,
        "tool": request.completed_step.get("tool"),
        "params": request.completed_step.get("params") or {},
        "observe_reason": request.completed_step.get("observe_reason"),
        "trigger": request.trigger,
        "clean_rollback_ref": (
            f"pre_step:{step_id}"
            if step_id and (request.receipt or {}).get("canvas_mutated")
            else None
        ),
    }
    remaining_summary = [
        {
            "id": s.get("id"),
            "tool": s.get("tool"),
            "params": s.get("params") or {},
            "depends_on": s.get("depends_on") or [],
            "observe_after": bool(s.get("observe_after")),
        }
        for s in request.remaining_steps
    ]

    text_parts = [
        _wrap_data("user_goal", request.goal),
        _wrap_data("canvas_state", request.canvas_summary),
        _wrap_data(
            "completed_step_and_receipt",
            json.dumps(
                {"step": step_summary, "receipt": request.receipt},
                ensure_ascii=False,
                indent=2,
            ),
        ),
        _wrap_data(
            "remaining_steps",
            json.dumps(remaining_summary, ensure_ascii=False, indent=2),
        ),
        _wrap_data(
            "deliverables",
            json.dumps(request.deliverables, ensure_ascii=False, indent=2),
        ),
        _wrap_data(
            "acceptance",
            json.dumps(request.acceptance, ensure_ascii=False, indent=2),
        ),
        _wrap_data(
            "budget_state",
            json.dumps(request.budget_hint, ensure_ascii=False, indent=2),
        ),
        _wrap_data(
            "next_batch_prefix",
            f"{request.next_batch_prefix}（如 {request.next_batch_prefix}1、"
            f"{request.next_batch_prefix}2）",
        ),
    ]
    if request.authorization_note:
        text_parts.append(_wrap_data("authorization_update", request.authorization_note))
    text_parts.append(
        "请结合下方真实图片与回执核验当前步骤结果，并调用 `submit_observation_decision`。"
    )
    text_body = "\n\n".join(text_parts)

    user_blocks: list[dict[str, Any]] = [{"type": "text", "text": text_body}]
    for label, raw_bytes in request.artifact_images:
        data_url = encode_image_data_url(raw_bytes, max_edge=request.vision_max_edge)
        user_blocks.append({"type": "text", "text": f"图片：{label}"})
        user_blocks.append(
            {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}}
        )

    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_blocks},
    ]


async def observe_multimodal(
    request: ObservationRequest,
    *,
    model_client: MultimodalChatCallable | None = None,
    provider: str | None = None,
    model: str | None = None,
    allowed_tools: Sequence[str] | None = None,
) -> ObservationResult:
    """调用多模态视觉模型观察刚完成的步骤并自主给出 continue/revise/reconfirm/stop 决策。"""
    specs = _resolve_allowed_specs(allowed_tools)
    messages = _build_observer_messages(request, specs)
    client = model_client or _default_model_client(provider=provider, model=model)
    tool_schema = _observer_tool_schema(specs)
    tool_choice = {"type": "function", "function": {"name": _OBSERVE_TOOL_NAME}}

    resp = await client(messages, tool_schema, tool_choice)
    usage = PlanUsage(
        prompt_tokens=resp.prompt_tokens,
        cached_tokens=resp.cached_tokens,
        completion_tokens=resp.completion_tokens,
        total_tokens=resp.total_tokens,
        llm_calls=1,
    )

    call = next((tc for tc in resp.tool_calls if tc.get("name") == _OBSERVE_TOOL_NAME), None)
    if call is None:
        return ObservationResult(
            action="reconfirm",
            visual_assessment="模型未按结构化观察协议返回决策。",
            reason="中途观察输出格式无效，暂停等待人工核对。",
            user_message="中途视觉观察未能解析出有效决策，请核对当前图片后决定继续或取消。",
            error="missing submit_observation_decision tool call",
            usage=usage,
        )

    try:
        parsed = RawObservationDecision.model_validate(call.get("args") or {})
    except ValidationError as exc:
        return ObservationResult(
            action="reconfirm",
            visual_assessment="模型观察决策字段未通过校验。",
            reason=f"中途观察输出格式校验失败：{exc}",
            user_message="中途视觉观察输出格式异常，请核对当前图片后决定继续或取消。",
            error=str(exc),
            usage=usage,
        )

    return ObservationResult(
        action=parsed.action,
        visual_assessment=parsed.visual_assessment.strip(),
        reason=parsed.reason.strip(),
        user_message=parsed.user_message.strip(),
        revised_steps=[s.model_dump(mode="json") for s in parsed.revised_steps],
        deliverable_updates=[u.model_dump(mode="json") for u in parsed.deliverable_updates],
        ref_remap={str(k): str(v) for k, v in parsed.ref_remap.items()},
        usage=usage,
    )
