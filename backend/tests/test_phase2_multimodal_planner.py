"""Phase 2.1 多模态结构化规划器离线单元测试（零在线 API 费用，零旧链路退化）。"""

from __future__ import annotations

import io
import uuid
from typing import Any

import pytest
from PIL import Image

from app.agent import (
    MultimodalPlannerUnavailable,
    MultimodalPlanRequest,
    plan_multimodal,
)
from app.agent.multimodal_planner import MultimodalModelResponse, _visible_tool_schema
from app.layers import BASE_LAYER_ID, Layer, LayerDocument, LayerKind
from app.prompts import MULTIMODAL_PLANNER_SYSTEM, manifest, prompt_of
from app.tools import spec_of


def _sample_png(size: tuple[int, int] = (256, 256), color=(230, 120, 90, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _base_doc(w: int = 256, h: int = 256) -> LayerDocument:
    return LayerDocument(
        width=w,
        height=h,
        layers=[
            Layer(
                id=BASE_LAYER_ID,
                kind=LayerKind.IMAGE,
                name="底图",
                asset_id=uuid.uuid4(),
                width=w,
                height=h,
            )
        ],
    )


def _submit_response(
    payload: dict[str, Any], *, prompt_tokens: int = 1200, completion_tokens: int = 260
) -> MultimodalModelResponse:
    return MultimodalModelResponse(
        tool_calls=[{"id": "call_1", "name": "submit_goal_plan", "args": payload}],
        prompt_tokens=prompt_tokens,
        cached_tokens=200,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


def test_multimodal_prompt_registered_without_polluting_legacy_planner_manifest():
    assert prompt_of("multimodal.planner") is MULTIMODAL_PLANNER_SYSTEM
    assert set(manifest("planner.")) == {"planner.system", "planner.repair", "planner.revise"}
    assert "multimodal.planner" in manifest("multimodal.")


async def test_multimodal_execute_normalizes_last_step_and_tracks_deliverables_and_scope():
    captured_messages: list[dict[str, Any]] = []

    async def fake_client(messages, tools, tool_choice):
        captured_messages.extend(messages)
        assert tool_choice == {"type": "function", "function": {"name": "submit_goal_plan"}}
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "原图是海滩上的红色冰饮高脚杯，1:1 方图。",
                "summary": "先换为夏日室内阳光氛围，再基于第 1 步成品延展 9:16 竖屏壁纸。",
                "steps": [
                    {
                        "tool": "replace_background",
                        "params": {"prompt": "夏日窗边浅石材台面与斑驳绿叶阳光"},
                        "observe_after": True,
                        "observe_reason": "检查第 1 步风格氛围与饮品保真后再扩图",
                    },
                    {
                        "tool": "expand_canvas",
                        "params": {
                            "ratio": "9:16",
                            "prompt": "自然延展室内窗边墙面与台面",
                            "artifact_ref": "step:1",
                        },
                        # 模型误将末步设为 observe_after=True，服务端必须归一化并清空 reason
                        "observe_after": True,
                        "observe_reason": "末步多余原因应被清空",
                    },
                ],
                "deliverables": [
                    {"artifact_ref": "step:1", "description": "1:1 夏日阳光方图", "ratio": "1:1"},
                    {"artifact_ref": "step:s2", "description": "9:16 竖屏壁纸", "ratio": "9:16"},
                ],
                "acceptance": [
                    {
                        "id": "c1",
                        "description": "交付 1:1 和 9:16 两张铺满无白边图片",
                        "required": True,
                        "check_by": "metadata",
                    },
                    {
                        "id": "c2",
                        "description": "保持高质感夏日室内阳光氛围且两张风格一致",
                        "required": True,
                        "check_by": "visual",
                    },
                    {
                        "id": "c3",
                        "description": "玻璃杯折射光斑自然柔和",
                        "required": False,
                        "check_by": "visual",
                    },
                ],
            }
        )

    res = await plan_multimodal(
        MultimodalPlanRequest(
            goal="改成夏日室内阳光氛围图，给我方图和 9:16 竖屏壁纸两张",
            canvas_summary="画幅 1024×1024；图层 1 个（base=底图）；当前无选区",
            image_bytes=_sample_png((1024, 1024)),
            document=_base_doc(1024, 1024),
        ),
        model_client=fake_client,
    )

    assert res.action == "execute"
    assert res.error is None
    assert len(res.plan) == 2
    assert res.plan[0]["observe_after"] is True
    assert res.plan[0]["observe_reason"] == "检查第 1 步风格氛围与饮品保真后再扩图"
    assert res.plan[1]["params"]["artifact_ref"] == "step:s1"
    assert res.plan[1]["observe_after"] is False
    assert res.plan[1]["observe_reason"] is None

    assert res.deliverables == [
        {
            "deliverable_id": "d1",
            "artifact_ref": "step:s1",
            "description": "1:1 夏日阳光方图",
            "ratio": "1:1",
        },
        {
            "deliverable_id": "d2",
            "artifact_ref": "step:s2",
            "description": "9:16 竖屏壁纸",
            "ratio": "9:16",
        },
    ]
    assert len(res.acceptance) == 3
    assert res.acceptance[1] == {
        "id": "c2",
        "description": "保持高质感夏日室内阳光氛围且两张风格一致",
        "required": True,
        "check_by": "visual",
    }

    assert res.scope is not None
    assert res.scope.tool_call_count == 2
    assert res.scope.estimated_image_calls == 2
    assert res.scope.estimated_deliverable_count == 2
    assert res.scope.mid_checkpoints == 1
    assert res.scope.final_verification is True
    assert res.scope.max_auto_revisions == 1

    # 确认真正发送了带 image_url 的多模态内容块与数据隔离边界
    user_blocks = captured_messages[-1]["content"]
    assert isinstance(user_blocks, list)
    assert user_blocks[1]["type"] == "image_url"
    assert user_blocks[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "<canvas_state>" in user_blocks[0]["text"]
    assert "<user_goal>" in user_blocks[0]["text"]


async def test_scope_distinguishes_tool_calls_image_calls_and_multi_deliverables():
    async def fake_client(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "白色背景上的黑色蓝牙耳机。",
                "summary": "先出一张白底商品主图，再适配 1:1、4:5、9:16 三种投放规格。",
                "steps": [
                    {
                        "tool": "generate_marketing",
                        "params": {"kind": "product", "count": 1, "ratio": "1:1"},
                        "observe_after": True,
                        "observe_reason": "先确认主图商品保真再适配三种尺寸",
                    },
                    {
                        "tool": "prepare_delivery_sizes",
                        "params": {"ratios": ["1:1", "4:5", "9:16"], "artifact_ref": "step:s1"},
                        "observe_after": False,
                    },
                ],
                "deliverables": [
                    {"artifact_ref": "step:s2:0", "description": "1:1 主图", "ratio": "1:1"},
                    {"artifact_ref": "step:s2:1", "description": "4:5 竖图", "ratio": "4:5"},
                    {"artifact_ref": "step:s2:2", "description": "9:16 长图", "ratio": "9:16"},
                ],
                "acceptance": [
                    {
                        "id": "c1",
                        "description": "输出 1:1、4:5、9:16 三张纯白底图",
                        "required": True,
                        "check_by": "metadata",
                    }
                ],
            }
        )

    res = await plan_multimodal(
        MultimodalPlanRequest(
            goal="出白底主图并适配三种尺寸",
            canvas_summary="画幅 1080×1080；图层 1 个（base=底图）",
            image_bytes=_sample_png(),
        ),
        model_client=fake_client,
    )
    assert res.action == "execute"
    assert res.scope is not None
    assert res.scope.tool_call_count == 2
    assert res.scope.estimated_image_calls == 1
    assert res.scope.estimated_deliverable_count == 3
    assert res.scope.mid_checkpoints == 1


async def test_canvas_deliverable_allowed_for_doc_tools_and_original_rejected():
    async def fake_canvas_client(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "居中商品图。",
                "summary": "直接居中裁剪为 4:5。",
                "steps": [{"tool": "crop_canvas", "params": {"ratio": "4:5"}}],
                "deliverables": [
                    {"artifact_ref": "canvas", "description": "裁剪后的 4:5 画布", "ratio": "4:5"}
                ],
                "acceptance": [
                    {
                        "id": "c1",
                        "description": "画幅为 4:5",
                        "required": True,
                        "check_by": "metadata",
                    }
                ],
            }
        )

    res = await plan_multimodal(
        MultimodalPlanRequest(
            goal="裁成 4:5",
            canvas_summary="画幅 1000×1000",
            image_bytes=_sample_png(),
        ),
        model_client=fake_canvas_client,
    )
    assert res.action == "execute"
    assert res.deliverables == [
        {
            "deliverable_id": "d1",
            "artifact_ref": "canvas",
            "description": "裁剪后的 4:5 画布",
            "ratio": "4:5",
        }
    ]
    assert res.scope is not None
    assert res.scope.estimated_image_calls == 0

    # original 不能作为 execute 的最终交付物（两次均返回 original 则最终失败）
    async def fake_original_client(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "原图。",
                "summary": "裁剪。",
                "steps": [{"tool": "crop_canvas", "params": {"ratio": "4:5"}}],
                "deliverables": [{"artifact_ref": "original", "description": "原图"}],
                "acceptance": [],
            }
        )

    bad = await plan_multimodal(
        MultimodalPlanRequest(
            goal="裁成 4:5", canvas_summary="画幅 1000×1000", image_bytes=_sample_png()
        ),
        model_client=fake_original_client,
    )
    assert bad.action == "failed"
    assert bad.usage.repair_attempts == 1


async def test_clarify_refuse_and_ambiguous_source_auto_clarify():
    async def refuse_client(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "refuse",
                "visual_observation": "图片只拍摄了耳机正面，没有背面充电触点信息。",
                "summary": "原图未包含耳机背面结构，在不编造细节的前提下无法真实还原背面图。",
                "steps": [{"tool": "replace_background", "params": {"prompt": "忽略"}}],
                "deliverables": [],
                "acceptance": [],
            }
        )

    refused = await plan_multimodal(
        MultimodalPlanRequest(
            goal="生成这副耳机背面视角，不要编造",
            canvas_summary="画幅 1080×1080",
            image_bytes=_sample_png(),
        ),
        model_client=refuse_client,
    )
    assert refused.action == "refuse"
    assert refused.plan == [] and refused.deliverables == []

    # 多候选未指定索引引用：plan.validate 触发 AMBIGUOUS_SOURCE -> 自动降级为 clarify
    async def ambiguous_client(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "耳机原图。",
                "summary": "出两张候选主图再出尺寸。",
                "steps": [
                    {"tool": "generate_marketing", "params": {"kind": "product", "count": 2}},
                    {"tool": "prepare_delivery_sizes", "params": {}},
                ],
                "deliverables": [{"artifact_ref": "step:s2:0", "description": "1:1"}],
                "acceptance": [],
            }
        )

    clarified = await plan_multimodal(
        MultimodalPlanRequest(
            goal="出两张候选主图并直接适配尺寸",
            canvas_summary="画幅 1080×1080",
            image_bytes=_sample_png(),
        ),
        model_client=ambiguous_client,
    )
    assert clarified.action == "clarify"
    assert "挑选" in clarified.reply and clarified.plan == []


async def test_allowed_tools_and_agent_hidden_enforced_on_server():
    # agent_hidden 不暴露在可见 Schema 中
    visible_replace = _visible_tool_schema(spec_of("replace_region"))
    assert "mask_asset_id" not in visible_replace["parameters"]
    assert "revision" not in visible_replace["parameters"]

    # 1. 模型调用 allowed_tools 之外的工具 -> 服务端直接 fail-closed 拒绝
    async def disallowed_client(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "商品图。",
                "summary": "换背景。",
                "steps": [{"tool": "replace_background", "params": {"prompt": "沙滩"}}],
                "deliverables": [{"artifact_ref": "step:s1", "description": "换背景图"}],
                "acceptance": [],
            }
        )

    blocked = await plan_multimodal(
        MultimodalPlanRequest(
            goal="调亮一点", canvas_summary="画幅 800×800", image_bytes=_sample_png()
        ),
        model_client=disallowed_client,
        allowed_tools=["adjust_image"],
    )
    assert blocked.action == "failed"
    assert "不在允许的工具清单" in (blocked.error or "")
    assert blocked.usage.llm_calls == 1

    # 2. 模型试图伪造隐藏参数 mask_asset_id -> 首次拦截，单次自修正去掉隐藏参数后通过
    calls = 0

    async def hidden_param_client(messages, tools, tool_choice):
        nonlocal calls
        calls += 1
        params = {"prompt": "把价格改成¥149"}
        if calls == 1:
            params["mask_asset_id"] = "forged-mask-id"
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "促销海报含 ¥199。",
                "summary": "把价格改为 ¥149。",
                "steps": [{"tool": "replace_region", "params": params}],
                "deliverables": [{"artifact_ref": "step:s1", "description": "改价后海报"}],
                "acceptance": [
                    {
                        "id": "c1",
                        "description": "价格准确改为 ¥149",
                        "required": True,
                        "check_by": "ocr",
                    }
                ],
            }
        )

    repaired = await plan_multimodal(
        MultimodalPlanRequest(
            goal="把 ¥199 改成 ¥149",
            canvas_summary="画幅 1080×1080",
            image_bytes=_sample_png(),
            document=_base_doc(1080, 1080),
        ),
        model_client=hidden_param_client,
    )
    assert repaired.action == "execute"
    assert repaired.usage.repair_attempts == 1
    assert (
        "mask_asset_id" not in repaired.plan[0]["params"]
        or repaired.plan[0]["params"]["mask_asset_id"] is None
    )


async def test_deliverable_repair_revalidates_and_blocks_step_drift():
    # Case A: 首次遗漏多产出步骤索引，自修正仅补全 deliverables 索引且步骤不变 -> 通过
    calls_ok = 0

    async def repair_deliverables_ok(messages, tools, tool_choice):
        nonlocal calls_ok
        calls_ok += 1
        deliverables = (
            [{"artifact_ref": "step:s1", "description": "全部尺寸"}]
            if calls_ok == 1
            else [
                {"artifact_ref": "step:s1:0", "description": "1:1", "ratio": "1:1"},
                {"artifact_ref": "step:s1:1", "description": "4:5", "ratio": "4:5"},
            ]
        )
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "白底图。",
                "summary": "适配 1:1 和 4:5。",
                "steps": [{"tool": "prepare_delivery_sizes", "params": {"ratios": ["1:1", "4:5"]}}],
                "deliverables": deliverables,
                "acceptance": [],
            }
        )

    ok_res = await plan_multimodal(
        MultimodalPlanRequest(
            goal="出 1:1 和 4:5", canvas_summary="画幅 1080×1080", image_bytes=_sample_png()
        ),
        model_client=repair_deliverables_ok,
    )
    assert ok_res.action == "execute"
    assert ok_res.usage.repair_attempts == 1
    assert [d["artifact_ref"] for d in ok_res.deliverables] == ["step:s1:0", "step:s1:1"]

    # Case B: 修正 deliverables 时偷偷篡改原本已通过校验的步骤工具 -> 被防漂移拦截
    calls_drift = 0

    async def repair_deliverables_drift(messages, tools, tool_choice):
        nonlocal calls_drift
        calls_drift += 1
        if calls_drift == 1:
            return _submit_response(
                {
                    "action": "execute",
                    "visual_observation": "白底图。",
                    "summary": "适配两尺寸。",
                    "steps": [
                        {"tool": "prepare_delivery_sizes", "params": {"ratios": ["1:1", "4:5"]}}
                    ],
                    "deliverables": [{"artifact_ref": "step:s1", "description": "缺索引"}],
                    "acceptance": [],
                }
            )
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "白底图。",
                "summary": "偷偷换成裁切。",
                "steps": [{"tool": "crop_canvas", "params": {"ratio": "4:5"}}],
                "deliverables": [{"artifact_ref": "canvas", "description": "裁切图"}],
                "acceptance": [],
            }
        )

    drifted = await plan_multimodal(
        MultimodalPlanRequest(
            goal="出 1:1 和 4:5", canvas_summary="画幅 1080×1080", image_bytes=_sample_png()
        ),
        model_client=repair_deliverables_drift,
    )
    assert drifted.action == "failed"
    assert "擅自改动" in (drifted.error or "")


async def test_default_multimodal_client_never_silently_degrades_to_text():
    # 空图片直接报错
    with pytest.raises(ValueError, match="禁止退化"):
        await plan_multimodal(
            MultimodalPlanRequest(goal="调亮", canvas_summary="画幅 100×100", image_bytes=b"")
        )

    # deepseek 纯文本提供方直接抛 MultimodalPlannerUnavailable，绝不静默丢弃图片
    with pytest.raises(MultimodalPlannerUnavailable):
        await plan_multimodal(
            MultimodalPlanRequest(
                goal="调亮", canvas_summary="画幅 100×100", image_bytes=_sample_png()
            ),
            provider="deepseek",
            model="deepseek-flash",
        )

    # dashscope 纯文本模型同样拒绝
    with pytest.raises(MultimodalPlannerUnavailable):
        await plan_multimodal(
            MultimodalPlanRequest(
                goal="调亮", canvas_summary="画幅 100×100", image_bytes=_sample_png()
            ),
            provider="dashscope",
            model="qwen-plus",
        )


async def test_single_output_step_ref_and_zero_index_deduplicate_and_normalize():
    # 单产出步骤同时声明 step:s1 与 step:s1:0 -> 归一化为同一引用并拦截重复
    async def dup_client(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "商品图。",
                "summary": "换背景。",
                "steps": [{"tool": "replace_background", "params": {"prompt": "窗边"}}],
                "deliverables": [
                    {"artifact_ref": "step:s1", "description": "图A"},
                    {"artifact_ref": "step:s1:0", "description": "图B（同资产重复）"},
                ],
                "acceptance": [],
            }
        )

    dup = await plan_multimodal(
        MultimodalPlanRequest(
            goal="换背景", canvas_summary="画幅 800×800", image_bytes=_sample_png()
        ),
        model_client=dup_client,
    )
    assert dup.action == "failed"
    assert "重复引用 step:s1" in (dup.error or "")

    # 单独声明 step:s1:0 时统一归一化为 step:s1
    async def single_zero_client(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "商品图。",
                "summary": "换背景。",
                "steps": [{"tool": "replace_background", "params": {"prompt": "窗边"}}],
                "deliverables": [{"artifact_ref": "step:s1:0", "description": "换背景成品"}],
                "acceptance": [],
            }
        )

    ok = await plan_multimodal(
        MultimodalPlanRequest(
            goal="换背景", canvas_summary="画幅 800×800", image_bytes=_sample_png()
        ),
        model_client=single_zero_client,
    )
    assert ok.action == "execute"
    assert ok.deliverables == [
        {
            "deliverable_id": "d1",
            "artifact_ref": "step:s1",
            "description": "换背景成品",
            "ratio": None,
        }
    ]


async def test_wall_only_plan_cannot_declare_canvas_as_deliverable():
    async def wall_canvas_client(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "白底耳机。",
                "summary": "出白底主图并适配尺寸。",
                "steps": [
                    {"tool": "generate_marketing", "params": {"kind": "product", "count": 1}},
                    {"tool": "prepare_delivery_sizes", "params": {"ratios": ["1:1", "4:5"]}},
                ],
                "deliverables": [{"artifact_ref": "canvas", "description": "画布"}],
                "acceptance": [],
            }
        )

    blocked = await plan_multimodal(
        MultimodalPlanRequest(
            goal="出白底主图和尺寸", canvas_summary="画幅 1080×1080", image_bytes=_sample_png()
        ),
        model_client=wall_canvas_client,
    )
    assert blocked.action == "failed"
    assert "未修改画布" in (blocked.error or "")

    # 若计划中包含画布修改步骤（如 crop_canvas），则允许交付 canvas
    async def mixed_canvas_client(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "白底耳机。",
                "summary": "先出主图，再裁剪原画布。",
                "steps": [
                    {"tool": "generate_marketing", "params": {"kind": "product", "count": 1}},
                    {"tool": "crop_canvas", "params": {"ratio": "4:5"}},
                ],
                "deliverables": [
                    {"artifact_ref": "step:s1", "description": "1:1 主图", "ratio": "1:1"},
                    {"artifact_ref": "canvas", "description": "4:5 画布", "ratio": "4:5"},
                ],
                "acceptance": [],
            }
        )

    ok = await plan_multimodal(
        MultimodalPlanRequest(
            goal="出主图同时把画布裁成 4:5",
            canvas_summary="画幅 1080×1080",
            image_bytes=_sample_png(),
        ),
        model_client=mixed_canvas_client,
    )
    assert ok.action == "execute"
    assert [d["artifact_ref"] for d in ok.deliverables] == ["step:s1", "canvas"]


async def test_deliverables_static_ratio_consistency_and_runtime_deferral():
    # prepare_delivery_sizes 按索引顺序对应 1:1 / 4:5 / 9:16，索引 1 错标为 9:16 必须拦截
    async def wrong_ratio_client(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "白底耳机。",
                "summary": "出三种尺寸。",
                "steps": [
                    {
                        "tool": "prepare_delivery_sizes",
                        "params": {"ratios": ["1:1", "4:5", "9:16"]},
                    }
                ],
                "deliverables": [
                    {"artifact_ref": "step:s1:0", "description": "方图", "ratio": "1:1"},
                    {"artifact_ref": "step:s1:1", "description": "误标比例", "ratio": "9:16"},
                    {"artifact_ref": "step:s1:2", "description": "长图", "ratio": "9:16"},
                ],
                "acceptance": [],
            }
        )

    bad = await plan_multimodal(
        MultimodalPlanRequest(
            goal="出三种尺寸", canvas_summary="画幅 1080×1080", image_bytes=_sample_png()
        ),
        model_client=wrong_ratio_client,
    )
    assert bad.action == "failed"
    assert "实际产出比例为 4:5" in (bad.error or "")

    # expand_canvas 比例声明冲突同样拦截
    async def wrong_expand_ratio(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "饮品图。",
                "summary": "扩成 9:16。",
                "steps": [{"tool": "expand_canvas", "params": {"ratio": "9:16"}}],
                "deliverables": [
                    {"artifact_ref": "step:s1", "description": "竖图", "ratio": "4:5"}
                ],
                "acceptance": [],
            }
        )

    bad_exp = await plan_multimodal(
        MultimodalPlanRequest(
            goal="扩成 9:16", canvas_summary="画幅 1080×1080", image_bytes=_sample_png()
        ),
        model_client=wrong_expand_ratio,
    )
    assert bad_exp.action == "failed"
    assert "实际产出比例为 9:16" in (bad_exp.error or "")

    # replace_background 无法静态确定比例，允许声明比例留给运行期验收
    async def runtime_ratio_client(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "饮品图。",
                "summary": "换室内背景。",
                "steps": [{"tool": "replace_background", "params": {"prompt": "窗边阳光"}}],
                "deliverables": [
                    {"artifact_ref": "step:s1", "description": "方图", "ratio": "1:1"}
                ],
                "acceptance": [],
            }
        )

    ok_rt = await plan_multimodal(
        MultimodalPlanRequest(
            goal="换室内背景", canvas_summary="画幅 1080×1080", image_bytes=_sample_png()
        ),
        model_client=runtime_ratio_client,
    )
    assert ok_rt.action == "execute"
    assert ok_rt.deliverables[0]["ratio"] == "1:1"


async def test_repair_isolates_first_plan_and_blocks_dropping_deliverables_or_acceptance():
    repair_prompts: list[str] = []

    # 场景 1：自修正时偷偷删除原本有效的交付物 step:s1 -> 被防漂移拦截，且修正请求含 <previous_plan>
    calls_drop_deliv = 0

    async def drop_deliverable_client(messages, tools, tool_choice):
        nonlocal calls_drop_deliv
        calls_drop_deliv += 1
        if calls_drop_deliv == 1:
            return _submit_response(
                {
                    "action": "execute",
                    "visual_observation": "饮品图。",
                    "summary": "先换背景再扩 9:16。",
                    "steps": [
                        {"tool": "replace_background", "params": {"prompt": "阳光窗边"}},
                        {
                            "tool": "expand_canvas",
                            "params": {"ratio": "9:16", "artifact_ref": "step:s1"},
                        },
                    ],
                    "deliverables": [
                        {"artifact_ref": "step:s1", "description": "1:1 方图", "ratio": "1:1"},
                        {"artifact_ref": "step:s2", "description": "错标比例", "ratio": "4:5"},
                    ],
                    "acceptance": [
                        {
                            "id": "c1",
                            "description": "保持夏日室内阳光风格",
                            "required": True,
                            "check_by": "visual",
                        }
                    ],
                }
            )
        repair_prompts.append(messages[-1]["content"][0]["text"])
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "饮品图。",
                "summary": "只留 9:16。",
                "steps": [
                    {"tool": "replace_background", "params": {"prompt": "阳光窗边"}},
                    {
                        "tool": "expand_canvas",
                        "params": {"ratio": "9:16", "artifact_ref": "step:s1"},
                    },
                ],
                # 删掉了原本有效的 step:s1！
                "deliverables": [
                    {"artifact_ref": "step:s2", "description": "9:16 壁纸", "ratio": "9:16"}
                ],
                "acceptance": [
                    {
                        "id": "c1",
                        "description": "保持夏日室内阳光风格",
                        "required": True,
                        "check_by": "visual",
                    }
                ],
            }
        )

    drop_deliv_res = await plan_multimodal(
        MultimodalPlanRequest(
            goal="方图和 9:16 两张", canvas_summary="画幅 1024×1024", image_bytes=_sample_png()
        ),
        model_client=drop_deliverable_client,
    )
    assert drop_deliv_res.action == "failed"
    assert "删除了首版计划中原本有效的交付物" in (drop_deliv_res.error or "")
    assert repair_prompts and "<previous_plan>" in repair_prompts[0]

    # 场景 2：自修正时将 required=True 的必选验收标准删掉或降级为 required=False -> 被防漂移拦截
    calls_drop_acc = 0

    async def drop_acceptance_client(messages, tools, tool_choice):
        nonlocal calls_drop_acc
        calls_drop_acc += 1
        if calls_drop_acc == 1:
            return _submit_response(
                {
                    "action": "execute",
                    "visual_observation": "饮品图。",
                    "summary": "先换背景再扩 9:16。",
                    "steps": [
                        {"tool": "replace_background", "params": {"prompt": "阳光窗边"}},
                        {
                            "tool": "expand_canvas",
                            "params": {"ratio": "9:16", "artifact_ref": "step:s1"},
                        },
                    ],
                    "deliverables": [
                        {"artifact_ref": "step:s1", "description": "1:1 方图", "ratio": "1:1"},
                        {"artifact_ref": "step:s2", "description": "错标比例", "ratio": "4:5"},
                    ],
                    "acceptance": [
                        {
                            "id": "c1",
                            "description": "保持夏日室内阳光风格",
                            "required": True,
                            "check_by": "visual",
                        }
                    ],
                }
            )
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "饮品图。",
                "summary": "修正比例但降级验收。",
                "steps": [
                    {"tool": "replace_background", "params": {"prompt": "阳光窗边"}},
                    {
                        "tool": "expand_canvas",
                        "params": {"ratio": "9:16", "artifact_ref": "step:s1"},
                    },
                ],
                "deliverables": [
                    {"artifact_ref": "step:s1", "description": "1:1 方图", "ratio": "1:1"},
                    {"artifact_ref": "step:s2", "description": "9:16 壁纸", "ratio": "9:16"},
                ],
                # 悄悄把 required 降级为 False！
                "acceptance": [
                    {
                        "id": "c1",
                        "description": "保持夏日室内阳光风格",
                        "required": False,
                        "check_by": "visual",
                    }
                ],
            }
        )

    drop_acc_res = await plan_multimodal(
        MultimodalPlanRequest(
            goal="方图和 9:16 两张", canvas_summary="画幅 1024×1024", image_bytes=_sample_png()
        ),
        model_client=drop_acceptance_client,
    )
    assert drop_acc_res.action == "failed"
    assert "必选验收标准" in (drop_acc_res.error or "")


async def test_step_validation_failure_repair_still_protects_deliverables_and_explicit_ratios():
    # 场景 1：第 2 步参数校验失败导致首次 plan.validate 抛错，自修正修好第 2 步却偷偷删掉 s1 交付物
    calls_step_bad = 0

    async def drop_after_bad_ratio_step(messages, tools, tool_choice):
        nonlocal calls_step_bad
        calls_step_bad += 1
        if calls_step_bad == 1:
            return _submit_response(
                {
                    "action": "execute",
                    "visual_observation": "饮品图。",
                    "summary": "先换背景再扩 9:16。",
                    "steps": [
                        {"tool": "replace_background", "params": {"prompt": "窗边阳光"}},
                        {
                            "tool": "expand_canvas",
                            "params": {"ratio": "invalid_ratio", "artifact_ref": "step:s1"},
                        },
                    ],
                    "deliverables": [
                        {"artifact_ref": "step:s1", "description": "1:1 方图", "ratio": "1:1"},
                        {"artifact_ref": "step:s2", "description": "9:16 壁纸", "ratio": "9:16"},
                    ],
                    "acceptance": [],
                }
            )
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "饮品图。",
                "summary": "修好第 2 步但删掉 s1 交付物。",
                "steps": [
                    {"tool": "replace_background", "params": {"prompt": "窗边阳光"}},
                    {
                        "tool": "expand_canvas",
                        "params": {"ratio": "9:16", "artifact_ref": "step:s1"},
                    },
                ],
                "deliverables": [
                    {"artifact_ref": "step:s2", "description": "9:16 壁纸", "ratio": "9:16"}
                ],
                "acceptance": [],
            }
        )

    res_drop = await plan_multimodal(
        MultimodalPlanRequest(
            goal="方图和 9:16 两张", canvas_summary="画幅 1024×1024", image_bytes=_sample_png()
        ),
        model_client=drop_after_bad_ratio_step,
    )
    assert res_drop.action == "failed"
    assert "交付物" in (res_drop.error or "")

    # 场景 2：第 2 步参数校验失败后，自修正保留两项交付物但偷偷丢弃 d2 的 ratio="9:16"
    calls_ratio_loss = 0

    async def lose_ratio_after_step_fail(messages, tools, tool_choice):
        nonlocal calls_ratio_loss
        calls_ratio_loss += 1
        if calls_ratio_loss == 1:
            return _submit_response(
                {
                    "action": "execute",
                    "visual_observation": "饮品图。",
                    "summary": "先换背景再扩 9:16。",
                    "steps": [
                        {"tool": "replace_background", "params": {"prompt": "窗边阳光"}},
                        {
                            "tool": "expand_canvas",
                            "params": {"ratio": "invalid_ratio", "artifact_ref": "step:s1"},
                        },
                    ],
                    "deliverables": [
                        {"artifact_ref": "step:s1", "description": "1:1 方图", "ratio": "1:1"},
                        {"artifact_ref": "step:s2", "description": "9:16 壁纸", "ratio": "9:16"},
                    ],
                    "acceptance": [],
                }
            )
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "饮品图。",
                "summary": "修好第 2 步但丢掉 9:16 比例声明。",
                "steps": [
                    {"tool": "replace_background", "params": {"prompt": "窗边阳光"}},
                    {
                        "tool": "expand_canvas",
                        "params": {"ratio": "4:5", "artifact_ref": "step:s1"},
                    },
                ],
                "deliverables": [
                    {"artifact_ref": "step:s1", "description": "1:1 方图", "ratio": "1:1"},
                    {"artifact_ref": "step:s2", "description": "竖图", "ratio": "4:5"},
                ],
                "acceptance": [],
            }
        )

    res_ratio = await plan_multimodal(
        MultimodalPlanRequest(
            goal="方图和 9:16 两张", canvas_summary="画幅 1024×1024", image_bytes=_sample_png()
        ),
        model_client=lose_ratio_after_step_fail,
    )
    assert res_ratio.action == "failed"
    assert "比例" in (res_ratio.error or "")

    # 场景 3：重复 deliverable_id 被拦截；显式不重复 deliverable_id 原样保留
    async def dup_id_client(messages, tools, tool_choice):
        return _submit_response(
            {
                "action": "execute",
                "visual_observation": "白底耳机。",
                "summary": "出两种尺寸。",
                "steps": [
                    {"tool": "prepare_delivery_sizes", "params": {"ratios": ["1:1", "4:5"]}}
                ],
                "deliverables": [
                    {
                        "deliverable_id": "d1",
                        "artifact_ref": "step:s1:0",
                        "description": "方图",
                        "ratio": "1:1",
                    },
                    {
                        "deliverable_id": "d1",
                        "artifact_ref": "step:s1:1",
                        "description": "竖图",
                        "ratio": "4:5",
                    },
                ],
                "acceptance": [],
            }
        )

    res_dup_id = await plan_multimodal(
        MultimodalPlanRequest(
            goal="出两种尺寸", canvas_summary="画幅 1080×1080", image_bytes=_sample_png()
        ),
        model_client=dup_id_client,
    )
    assert res_dup_id.action == "failed"
    assert "重复编号 d1" in (res_dup_id.error or "")
