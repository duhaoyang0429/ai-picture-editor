import io
from dataclasses import dataclass, field
from typing import Literal

from PIL import Image

from app.config import get_settings

OCRStatus = Literal["ok", "empty", "disabled", "unavailable", "error"]


@dataclass(frozen=True)
class TextBox:
    text: str
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class OCRResult:
    status: OCRStatus
    boxes: list[TextBox] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    error: str | None = None


_engine = None


def detect_text_with_status(data: bytes) -> OCRResult:
    """带明确状态的 OCR 识别：严格区分已关闭、引擎未安装、识别异常、无文字与识别成功。"""
    provider = get_settings().ocr_provider
    if provider == "none":
        return OCRResult(status="disabled", error="OCR 已配置为关闭（ocr_provider=none）")
    try:
        boxes = _rapidocr(data)
    except (ImportError, ModuleNotFoundError) as exc:
        if provider == "rapidocr":
            raise
        return OCRResult(status="unavailable", error=f"OCR 引擎不可用：{exc}")
    except Exception as exc:
        if provider == "rapidocr":
            raise
        return OCRResult(status="error", error=f"OCR 识别异常：{exc}")

    filtered = [box for box in boxes if box.text.strip() and box.width > 2 and box.height > 2]
    if not filtered:
        return OCRResult(status="empty", boxes=[], texts=[])
    return OCRResult(
        status="ok",
        boxes=filtered,
        texts=[box.text for box in filtered],
    )


def detect_text(data: bytes) -> list[TextBox]:
    """兼容旧接口：识别画面中的文字框，不可用或关闭时返回空列表。"""
    return detect_text_with_status(data).boxes


def _rapidocr(data: bytes) -> list[TextBox]:
    import numpy as np
    from rapidocr_onnxruntime import RapidOCR

    global _engine
    if _engine is None:
        _engine = RapidOCR()

    image = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
    result, _ = _engine(image)
    if not result:
        return []

    boxes: list[TextBox] = []
    for item in result:
        quad, text, _score = item[0], item[1], item[2]
        xs = [point[0] for point in quad]
        ys = [point[1] for point in quad]
        left, top = int(min(xs)), int(min(ys))
        boxes.append(
            TextBox(
                text=str(text).strip(),
                x=left,
                y=top,
                width=max(1, int(max(xs) - left)),
                height=max(1, int(max(ys) - top)),
            )
        )
    return boxes
