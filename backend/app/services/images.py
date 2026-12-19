import io
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

from app.ratios import Ratio

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 50_000_000
MIN_SIDE = 32

ALLOWED_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}
_METRICS_MAX_EDGE = 256
_RATIO_TOLERANCE = 0.03


class ImageRejected(Exception):
    pass


@dataclass(frozen=True)
class ImageMetrics:
    aspect_ratio: float
    matched_ratio: str | None
    transparent_ratio: float
    white_border_ratio: float
    mean_luma: float


@dataclass(frozen=True)
class ImageMeta:
    image_format: str
    content_type: str
    extension: str
    width: int
    height: int
    size_bytes: int
    has_alpha: bool
    metrics: ImageMetrics | None = None


def match_ratio(width: int, height: int) -> str | None:
    if width <= 0 or height <= 0:
        return None
    actual = width / height
    for ratio in Ratio:
        rw, rh = (int(part) for part in ratio.value.split(":"))
        target = rw / rh
        if abs(actual - target) / target <= _RATIO_TOLERANCE:
            return ratio.value
    return None


def measure_image(image: Image.Image) -> ImageMetrics:
    """基于已解码的 PIL Image 计算轻量客观像素指标（用于统一工具回执）。"""
    width, height = image.size
    aspect = round(width / height, 4) if height > 0 else 0.0
    matched = match_ratio(width, height)

    has_alpha_channel = "A" in image.getbands() or "transparency" in image.info
    if has_alpha_channel:
        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        hist = alpha.histogram()
        total = max(1, alpha.width * alpha.height)
        transparent_ratio = round(sum(hist[:250]) / total, 4)
        # 计算亮度与白边时把透明区域铺成非白或保持 RGB 统计，避免透明黑被误判为纯白边
        rgb = rgba.convert("RGB")
    else:
        transparent_ratio = 0.0
        rgb = image.convert("RGB")

    # 降采样到 <=256px 估算亮度与四边白边占比，控制单图耗时在毫秒级
    sample = rgb.copy()
    if max(sample.size) > _METRICS_MAX_EDGE:
        sample.thumbnail((_METRICS_MAX_EDGE, _METRICS_MAX_EDGE), Image.Resampling.BILINEAR)
    sw, sh = sample.size
    gray = sample.convert("L")
    gray_hist = gray.histogram()
    gray_total = max(1, sw * sh)
    mean_luma = round(sum(level * count for level, count in enumerate(gray_hist)) / gray_total, 2)

    strip = max(1, int(round(min(sw, sh) * 0.04)))
    raw = sample.tobytes()
    border_total = 0
    border_white = 0
    stride = sw * 3
    for y in range(sh):
        row_off = y * stride
        is_tb = y < strip or y >= sh - strip
        if is_tb:
            for x in range(sw):
                off = row_off + x * 3
                border_total += 1
                if raw[off] >= 245 and raw[off + 1] >= 245 and raw[off + 2] >= 245:
                    border_white += 1
        else:
            for x in (*range(strip), *range(max(strip, sw - strip), sw)):
                off = row_off + x * 3
                border_total += 1
                if raw[off] >= 245 and raw[off + 1] >= 245 and raw[off + 2] >= 245:
                    border_white += 1
    white_border_ratio = round(border_white / max(1, border_total), 4)

    return ImageMetrics(
        aspect_ratio=aspect,
        matched_ratio=matched,
        transparent_ratio=transparent_ratio,
        white_border_ratio=white_border_ratio,
        mean_luma=mean_luma,
    )


def probe(data: bytes) -> ImageMeta:
    """校验图片并提取元信息。格式以实际解码结果为准，不采信文件扩展名。"""
    if not data:
        raise ImageRejected("文件为空")
    if len(data) > MAX_FILE_BYTES:
        raise ImageRejected(f"文件超过 {MAX_FILE_BYTES // 1024 // 1024} MB 上限")

    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = image.format or ""
            width, height = image.size
            has_alpha = image.mode in {"RGBA", "LA", "PA"} or "transparency" in image.info
            # 触发完整解码以暴露截断或损坏的数据
            image.load()
            metrics = measure_image(image)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageRejected("文件已损坏或不是受支持的图片") from exc

    if image_format not in ALLOWED_FORMATS:
        raise ImageRejected("仅支持 JPG、PNG 与 WebP")
    if min(width, height) < MIN_SIDE:
        raise ImageRejected(f"图片过小，最短边需不小于 {MIN_SIDE} 像素")
    if width * height > MAX_PIXELS:
        raise ImageRejected("图片像素总量过大")

    return ImageMeta(
        image_format=image_format,
        content_type=ALLOWED_FORMATS[image_format],
        extension=EXTENSIONS[image_format],
        width=width,
        height=height,
        size_bytes=len(data),
        has_alpha=has_alpha,
        metrics=metrics,
    )
