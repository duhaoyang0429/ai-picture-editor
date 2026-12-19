"""OpenAI GPT Image 图像生成与编辑适配器（gpt-image-1 / gpt-image-1.5 / gpt-image-1-mini）。"""

from __future__ import annotations

import base64
import io

import httpx
from openai import AsyncOpenAI
from PIL import Image

from app.config import get_settings
from app.prompts import IMAGE_UPSCALE
from app.providers.base import (
    EditRequest,
    GenerateRequest,
    ImageProvider,
    ProgressCallback,
    ProviderError,
)


def _openai_image_size(width: int | None, height: int | None) -> str:
    """将目标宽高映射到 GPT Image 支持的标准尺寸，后续由工具按精确比例拟合。"""
    if not width or not height:
        return "auto"
    ratio = width / height
    if ratio > 1.15:
        return "1536x1024"
    if ratio < 0.87:
        return "1024x1536"
    return "1024x1024"


def _as_png_bytes(data: bytes) -> bytes:
    with Image.open(io.BytesIO(data)) as img:
        buf = io.BytesIO()
        img.convert("RGBA").save(buf, format="PNG")
        return buf.getvalue()


class OpenAIImageProvider(ImageProvider):
    """OpenAI Images API（支持官方与兼容中转 OPENAI_BASE_URL）。"""

    name = "openai"

    def __init__(self) -> None:
        settings = get_settings()
        if not settings.openai_api_key:
            raise ProviderError("未配置 OPENAI_API_KEY")
        self._api_key = settings.openai_api_key
        base = (settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        self._base_url = f"{base}/v1" if base.count("/") == 2 else base
        self._gen_model = settings.text_to_image_model
        self._edit_model = settings.image_edit_model
        self._quality = settings.openai_image_quality
        self._fidelity = settings.openai_image_fidelity

    def _client(self) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=180.0,
        )

    async def _decode_response(self, response) -> list[bytes]:
        items = getattr(response, "data", None) or []
        if not items:
            raise ProviderError("OpenAI 图像接口未返回图片数据")
        results: list[bytes] = []
        for item in items:
            if getattr(item, "b64_json", None):
                results.append(base64.b64decode(item.b64_json))
            elif getattr(item, "url", None):
                async with httpx.AsyncClient(timeout=60.0) as http:
                    resp = await http.get(item.url)
                if resp.status_code != httpx.codes.OK:
                    raise ProviderError(f"下载生成图失败 HTTP {resp.status_code}")
                results.append(resp.content)
        if not results:
            raise ProviderError("OpenAI 图像接口响应中缺少 b64_json 或 url")
        return results

    async def generate(
        self, request: GenerateRequest, on_progress: ProgressCallback | None = None
    ) -> list[bytes]:
        if on_progress:
            await on_progress(20, "提交 GPT 生图")
        prompt = request.prompt
        if request.negative_prompt:
            prompt = f"{prompt}\nAvoid: {request.negative_prompt}"

        client = self._client()
        try:
            kwargs = {
                "model": self._gen_model,
                "prompt": prompt,
                "n": request.count,
                "size": _openai_image_size(request.width, request.height),
            }
            if self._gen_model.startswith("gpt-image"):
                kwargs["quality"] = self._quality
                kwargs["output_format"] = "png"
            response = await client.images.generate(**kwargs)
        except Exception as exc:
            raise ProviderError(f"OpenAI 生图失败：{exc}") from exc
        finally:
            await client.close()

        if on_progress:
            await on_progress(85, "解析结果")
        return await self._decode_response(response)

    async def edit(
        self, request: EditRequest, on_progress: ProgressCallback | None = None
    ) -> list[bytes]:
        if on_progress:
            await on_progress(20, "提交 GPT 图像编辑")
        prompt = request.prompt
        if request.negative_prompt:
            prompt = f"{prompt}\nAvoid: {request.negative_prompt}"

        png_bytes = _as_png_bytes(request.image)
        file_obj = io.BytesIO(png_bytes)
        file_obj.name = "input.png"

        client = self._client()
        try:
            kwargs = {
                "model": self._edit_model,
                "image": file_obj,
                "prompt": prompt,
                "n": request.count,
                "size": _openai_image_size(request.width, request.height),
            }
            if self._edit_model.startswith("gpt-image"):
                kwargs["quality"] = self._quality
                kwargs["output_format"] = "png"
                if self._fidelity in {"high", "low"}:
                    kwargs["input_fidelity"] = self._fidelity
                if request.background != "auto":
                    kwargs["background"] = request.background
            response = await client.images.edit(**kwargs)
        except Exception as exc:
            raise ProviderError(f"OpenAI 图像编辑失败：{exc}") from exc
        finally:
            await client.close()

        if on_progress:
            await on_progress(85, "解析结果")
        return await self._decode_response(response)

    async def upscale(
        self, image: bytes, scale: int, on_progress: ProgressCallback | None = None
    ) -> bytes:
        with Image.open(io.BytesIO(image)) as source:
            w, h = source.size
        results = await self.edit(
            EditRequest(
                prompt=IMAGE_UPSCALE.template,
                image=image,
                width=w * scale,
                height=h * scale,
            ),
            on_progress=on_progress,
        )
        return results[0]
