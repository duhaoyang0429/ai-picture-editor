"""统一多模态 LLM 客户端（支持 dashscope / openai / deepseek）与费用估算。"""

from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from openai import AsyncOpenAI
from PIL import Image

from app.config import get_settings

# 公开参考单价（人民币 / 百万 tokens），仅用于实验对比估算；最终费用以账单为准。
# (uncached_input_cny_per_1m, cached_input_cny_per_1m, output_cny_per_1m)
MODEL_PRICING_CNY_PER_1M: dict[str, tuple[float, float, float]] = {
    "deepseek-flash": (1.0, 0.02, 4.0),
    "deepseek-chat": (2.0, 0.2, 3.0),
    "qwen3.5-flash": (0.2, 0.04, 1.2),
    "qwen3.6-flash": (0.2, 0.04, 1.2),
    "qwen3-vl-plus": (1.5, 0.3, 4.5),
    "qwen3.5-plus": (0.8, 0.16, 4.8),
    "qwen3.6-plus": (0.8, 0.16, 4.8),
    "qwen3.7-plus": (1.2, 0.24, 6.0),
    "qwen3.8-flash": (0.3, 0.06, 1.8),
    "qwen3.8-max": (3.2, 0.64, 12.8),
    "gpt-4.1-mini": (2.9, 0.72, 11.6),
    "gpt-4.1": (14.5, 3.6, 58.0),
    "gpt-5-nano": (0.36, 0.04, 2.9),
    "gpt-5-mini": (1.8, 0.18, 14.5),
    "gpt-5": (9.1, 0.91, 72.5),
    "gpt-5.2": (12.7, 1.27, 101.5),
    "gpt-5.4-mini": (2.9, 0.29, 23.2),
    "gpt-5.4": (18.0, 1.8, 108.0),
}

# 图像生成/编辑参考单价（人民币 / 张，medium 质量估算）
IMAGE_EDIT_PRICE_CNY: dict[str, float] = {
    "qwen-image-2.1-turbo": 0.15,
    "qwen-image-2.1-pro": 0.25,
    "qwen-image-edit-max": 0.25,
    "qwen-image-3.0-pro": 0.30,
    "gpt-image-1-mini": 0.12,
    "gpt-image-1": 0.30,
    "gpt-image-1.5": 0.30,
}


@dataclass(frozen=True)
class ModelSpec:
    provider: str  # "dashscope" | "openai" | "deepseek"
    model: str
    thinking: bool = False

    @classmethod
    def parse(cls, raw: str, *, thinking: bool = False) -> ModelSpec:
        if ":" not in raw:
            raise ValueError(f"模型标识需为 provider:model 格式，收到：{raw}")
        provider, model = raw.split(":", 1)
        provider = provider.strip().lower()
        model = model.strip()
        if provider not in {"dashscope", "openai", "deepseek"}:
            raise ValueError(f"不支持的 provider：{provider}")
        return cls(provider=provider, model=model, thinking=thinking)

    @property
    def tag(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass
class LLMCallRecord:
    call_index: int
    phase: str
    provider: str
    model: str
    response_id: str | None = None
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    image_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_cny: float | None = None
    pricing_status: str = "unknown"  # "estimated" | "unknown"
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_llm_cost_cny(
    model: str, *, prompt_tokens: int, cached_tokens: int, completion_tokens: int
) -> float | None:
    """仅对已知官方公开价的模型估算费用；未知模型/自定义中转别名返回 None，绝不按 0 元计。"""
    rates = MODEL_PRICING_CNY_PER_1M.get(model)
    if rates is None:
        return None
    uncached_rate, cached_rate, out_rate = rates
    cached = min(max(cached_tokens, 0), max(prompt_tokens, 0))
    uncached = max(0, prompt_tokens - cached)
    cost = (
        uncached * uncached_rate + cached * cached_rate + max(completion_tokens, 0) * out_rate
    ) / 1_000_000.0
    return round(cost, 6)


def estimate_image_cost_cny(model: str, count: int = 1) -> float | None:
    """仅对已知参考单价的图像模型估算费用；未知型号返回 None，绝不按 0 元计。"""
    if count <= 0:
        return 0.0
    unit = IMAGE_EDIT_PRICE_CNY.get(model)
    if unit is None:
        return None
    return round(unit * count, 4)


def encode_image_for_vision(raw: bytes, *, max_edge: int = 768) -> str:
    """将图片缩放至可控视觉尺寸并编码为 data URL，用于多模态模型感知（不改动原图）。"""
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


def image_content_block(raw: bytes, *, max_edge: int = 768, detail: str = "high") -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {"url": encode_image_for_vision(raw, max_edge=max_edge), "detail": detail},
    }


def _make_client(spec: ModelSpec) -> AsyncOpenAI:
    settings = get_settings()
    if spec.provider == "dashscope":
        if not settings.dashscope_api_key:
            raise RuntimeError("未配置 DASHSCOPE_API_KEY")
        return AsyncOpenAI(
            api_key=settings.dashscope_api_key,
            base_url=f"{settings.dashscope_base_url}/compatible-mode/v1",
            timeout=120.0,
        )
    if spec.provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError(
                "未配置 OPENAI_API_KEY（可在 .env 中补充 OPENAI_API_KEY / OPENAI_BASE_URL）"
            )
        base = (settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        if base.count("/") == 2:
            base = f"{base}/v1"
        return AsyncOpenAI(
            api_key=settings.openai_api_key,
            base_url=base,
            timeout=120.0,
        )
    if spec.provider == "deepseek":
        if not settings.deepseek_api_key:
            raise RuntimeError("未配置 DEEPSEEK_API_KEY")
        return AsyncOpenAI(
            api_key=settings.deepseek_api_key,
            base_url="https://api.deepseek.com",
            timeout=120.0,
        )
    raise ValueError(f"未知 provider：{spec.provider}")


def _extract_usage(raw_usage: Any) -> tuple[int, int, int, int, int]:
    if raw_usage is None:
        return 0, 0, 0, 0, 0
    data = raw_usage.model_dump() if hasattr(raw_usage, "model_dump") else dict(raw_usage)
    prompt_tokens = int(data.get("prompt_tokens") or data.get("input_tokens") or 0)
    completion_tokens = int(data.get("completion_tokens") or data.get("output_tokens") or 0)
    total_tokens = int(data.get("total_tokens") or (prompt_tokens + completion_tokens))
    details = data.get("prompt_tokens_details") or {}
    cached_tokens = int(details.get("cached_tokens") or data.get("prompt_cache_hit_tokens") or 0)
    image_tokens = int(details.get("image_tokens") or 0)
    if prompt_tokens > 0:
        cached_tokens = min(cached_tokens, prompt_tokens)
    return prompt_tokens, cached_tokens, image_tokens, completion_tokens, total_tokens


def _is_openai_reasoning_family(spec: ModelSpec) -> bool:
    return spec.provider == "openai" and spec.model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


async def invoke_chat(
    spec: ModelSpec,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    call_index: int,
    phase: str,
    temperature: float = 0.0,
    max_tokens: int = 1200,
    parallel_tool_calls: bool | None = None,
    tool_choice: Any = "auto",
) -> tuple[LLMCallRecord, dict[str, Any]]:
    """发起一次真实 OpenAI 兼容多模态/工具对话请求并完整记录指标与原始工具调用。"""
    client = _make_client(spec)
    kwargs: dict[str, Any] = {
        "model": spec.model,
        "messages": messages,
    }
    if _is_openai_reasoning_family(spec):
        # GPT-5 / o 系列使用 max_completion_tokens，且部分型号不支持自定义 temperature
        kwargs["max_completion_tokens"] = max(max_tokens, 2048)
    else:
        kwargs["max_tokens"] = max_tokens
        kwargs["temperature"] = temperature
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            kwargs["parallel_tool_calls"] = parallel_tool_calls

    extra_body: dict[str, Any] = {}
    if spec.provider == "dashscope" and spec.model.startswith("qwen3."):
        extra_body["enable_thinking"] = spec.thinking
    elif spec.provider == "deepseek" and not spec.thinking:
        extra_body["thinking"] = {"type": "disabled"}
    if extra_body:
        kwargs["extra_body"] = extra_body

    started = time.perf_counter()
    try:
        response = await client.chat.completions.create(**kwargs)
    except Exception as exc:
        elapsed = (time.perf_counter() - started) * 1000.0
        rec = LLMCallRecord(
            call_index=call_index,
            phase=phase,
            provider=spec.provider,
            model=spec.model,
            latency_ms=round(elapsed, 1),
            error=f"{type(exc).__name__}: {exc}",
        )
        return rec, {"role": "assistant", "content": ""}
    finally:
        await client.close()

    elapsed = (time.perf_counter() - started) * 1000.0
    choice = response.choices[0]
    msg = choice.message
    text = (msg.content or "").strip() if isinstance(msg.content, str) else ""
    parsed_calls: list[dict[str, Any]] = []
    raw_tool_calls: list[dict[str, Any]] = []
    for tc in msg.tool_calls or []:
        raw_args = tc.function.arguments or "{}"
        try:
            args = json.loads(raw_args)
            if not isinstance(args, dict):
                args = {"_raw": args}
        except json.JSONDecodeError:
            args = {"_parse_error": raw_args}
        parsed_calls.append({"id": tc.id, "name": tc.function.name, "args": args})
        raw_tool_calls.append(
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": raw_args},
            }
        )

    prompt_t, cached_t, image_t, comp_t, total_t = _extract_usage(response.usage)
    cost = estimate_llm_cost_cny(
        spec.model,
        prompt_tokens=prompt_t,
        cached_tokens=cached_t,
        completion_tokens=comp_t,
    )
    record = LLMCallRecord(
        call_index=call_index,
        phase=phase,
        provider=spec.provider,
        model=spec.model,
        response_id=getattr(response, "id", None),
        latency_ms=round(elapsed, 1),
        prompt_tokens=prompt_t,
        cached_tokens=cached_t,
        image_tokens=image_t,
        completion_tokens=comp_t,
        total_tokens=total_t,
        estimated_cost_cny=cost,
        pricing_status="estimated" if cost is not None else "unknown",
        text=text,
        tool_calls=parsed_calls,
        finish_reason=choice.finish_reason,
    )
    assistant_msg: dict[str, Any] = {"role": "assistant", "content": text or None}
    if raw_tool_calls:
        assistant_msg["tool_calls"] = raw_tool_calls
    return record, assistant_msg
