"""集中式 Prompt 注册表：统一管理版本与内容指纹，支撑 Eval 回归追踪。"""

from app.prompts.base import PromptSpec, UnknownPrompt
from app.prompts.image import (
    IMAGE_ERASE_SCOPED,
    IMAGE_ERASE_WHOLE,
    IMAGE_MARKETING_MODEL,
    IMAGE_MARKETING_POSTER,
    IMAGE_MARKETING_PRODUCT,
    IMAGE_MARKETING_SCENE,
    IMAGE_PROMPTS,
    IMAGE_RECONSTRUCT_HOLE,
    IMAGE_REPLACE_BACKGROUND,
    IMAGE_REPLACE_REGION_SCOPED,
    IMAGE_REPLACE_REGION_WHOLE,
    IMAGE_REPLACE_REGION_WHOLE_OPAQUE,
    IMAGE_UPSCALE,
    MARKETING_PROMPTS,
)
from app.prompts.multimodal import (
    MULTIMODAL_OBSERVER_SYSTEM,
    MULTIMODAL_PLANNER_REPAIR,
    MULTIMODAL_PLANNER_SYSTEM,
    MULTIMODAL_PROMPTS,
    MULTIMODAL_VERIFIER_SYSTEM,
)
from app.prompts.planner import (
    PLANNER_FEW_SHOTS,
    PLANNER_PROMPTS,
    PLANNER_REPAIR,
    PLANNER_REVISE,
    PLANNER_SYSTEM,
    FewShotExample,
    FewShotStep,
    render_few_shots,
)

PROMPTS: tuple[PromptSpec, ...] = (*PLANNER_PROMPTS, *IMAGE_PROMPTS, *MULTIMODAL_PROMPTS)

_BY_ID: dict[str, PromptSpec] = {spec.id: spec for spec in PROMPTS}


def prompt_of(prompt_id: str) -> PromptSpec:
    spec = _BY_ID.get(prompt_id)
    if spec is None:
        raise UnknownPrompt(f"未注册的 Prompt：{prompt_id}")
    return spec


def manifest(prefix: str | None = None) -> dict[str, str]:
    """返回 {prompt_id: version@fingerprint} 清单，写入 Eval 报告用于版本对比。"""
    return {
        spec.id: spec.tag
        for spec in PROMPTS
        if prefix is None or spec.id.startswith(prefix)
    }


__all__ = [
    "FewShotExample",
    "FewShotStep",
    "IMAGE_ERASE_SCOPED",
    "IMAGE_ERASE_WHOLE",
    "IMAGE_MARKETING_MODEL",
    "IMAGE_MARKETING_POSTER",
    "IMAGE_MARKETING_PRODUCT",
    "IMAGE_MARKETING_SCENE",
    "IMAGE_PROMPTS",
    "IMAGE_RECONSTRUCT_HOLE",
    "IMAGE_REPLACE_BACKGROUND",
    "IMAGE_REPLACE_REGION_SCOPED",
    "IMAGE_REPLACE_REGION_WHOLE",
    "IMAGE_REPLACE_REGION_WHOLE_OPAQUE",
    "IMAGE_UPSCALE",
    "MARKETING_PROMPTS",
    "MULTIMODAL_OBSERVER_SYSTEM",
    "MULTIMODAL_PLANNER_REPAIR",
    "MULTIMODAL_PLANNER_SYSTEM",
    "MULTIMODAL_PROMPTS",
    "MULTIMODAL_VERIFIER_SYSTEM",
    "PLANNER_FEW_SHOTS",
    "PLANNER_PROMPTS",
    "PLANNER_REPAIR",
    "PLANNER_REVISE",
    "PLANNER_SYSTEM",
    "PROMPTS",
    "PromptSpec",
    "UnknownPrompt",
    "manifest",
    "prompt_of",
    "render_few_shots",
]
