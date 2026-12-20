import io
import math

from PIL import Image, ImageChops, ImageEnhance, ImageFilter

_CORNER_TOLERANCE = 28


def remove_background(data: bytes) -> bytes:
    """auto 模式下优先 rembg；corner 仅用四角颜色，避免测试下载模型。"""
    from app.config import get_settings

    provider = get_settings().matting_provider
    if provider != "corner":
        try:
            from rembg import remove
        except ImportError:
            if provider == "rembg":
                raise
        else:
            return bytes(remove(data))
    return _corner_matte(data)


def adjust(
    data: bytes,
    *,
    brightness: float = 0,
    contrast: float = 0,
    highlights: float = 0,
    shadows: float = 0,
    temperature: float = 0,
    tint: float = 0,
    saturation: float = 0,
    vibrance: float = 0,
    sharpness: float = 0,
    clarity: float = 0,
    vignette: float = 0,
) -> bytes:
    image = Image.open(io.BytesIO(data)).convert("RGBA")
    red, green, blue, alpha = image.split()
    rgb = Image.merge("RGB", (red, green, blue))

    if brightness:
        rgb = ImageEnhance.Brightness(rgb).enhance(1 + brightness)
    if contrast:
        rgb = ImageEnhance.Contrast(rgb).enhance(1 + contrast)
    if saturation:
        rgb = ImageEnhance.Color(rgb).enhance(1 + saturation)
    if sharpness:
        rgb = ImageEnhance.Sharpness(rgb).enhance(1 + sharpness)
    if highlights or shadows:
        rgb = _tone(rgb, highlights, shadows)
    if temperature or tint:
        rgb = _white_balance(rgb, temperature, tint)
    if vibrance:
        rgb = _vibrance(rgb, vibrance)
    if clarity:
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=2, percent=int(80 * clarity), threshold=2))
    if vignette:
        rgb = ImageChops.multiply(rgb, _vignette_mask(rgb.size, vignette))

    image = rgb.convert("RGBA")
    image.putalpha(alpha)
    return _png(image)


def _tone(image: Image.Image, highlights: float, shadows: float) -> Image.Image:
    def curve(value: int) -> int:
        unit = value / 255
        value += shadows * (1 - unit) * 64
        value += highlights * unit * 64
        return max(0, min(255, int(value)))

    return image.point(curve)


def _white_balance(image: Image.Image, temperature: float, tint: float) -> Image.Image:
    r, g, b = image.split()
    r = r.point(lambda value: _clip(value + temperature * 28 + tint * 12))
    g = g.point(lambda value: _clip(value - tint * 20))
    b = b.point(lambda value: _clip(value - temperature * 28 + tint * 12))
    return Image.merge("RGB", (r, g, b))


def _vibrance(image: Image.Image, amount: float) -> Image.Image:
    """少饱和的像素多加一点，避免已鲜艳的颜色过曝。"""
    pixels = image.load()
    width, height = image.size
    for y in range(height):
        for x in range(width):
            red, green, blue = pixels[x, y]
            average = (red + green + blue) / 3
            chroma = (abs(red - average) + abs(green - average) + abs(blue - average)) / 3
            weight = amount * (1 - chroma / 128)
            pixels[x, y] = (
                _clip(red + (red - average) * weight),
                _clip(green + (green - average) * weight),
                _clip(blue + (blue - average) * weight),
            )
    return image


def _vignette_mask(size: tuple[int, int], amount: float) -> Image.Image:
    overlay = Image.new("RGB", size)
    pixels = overlay.load()
    cx, cy = size[0] / 2, size[1] / 2
    farthest = math.hypot(cx, cy) or 1
    for y in range(size[1]):
        for x in range(size[0]):
            shade = 1 - amount * min(1.0, (math.hypot(x - cx, y - cy) / farthest) ** 1.6)
            level = int(255 * shade)
            pixels[x, y] = (level, level, level)
    return overlay


def _corner_matte(data: bytes) -> bytes:
    image = Image.open(io.BytesIO(data)).convert("RGBA")
    samples = [
        image.getpixel((0, 0)),
        image.getpixel((image.width - 1, 0)),
        image.getpixel((0, image.height - 1)),
        image.getpixel((image.width - 1, image.height - 1)),
    ]
    key = tuple(sum(channel[i] for channel in samples) // 4 for i in range(3))
    pixels = image.load()
    for y in range(image.height):
        for x in range(image.width):
            red, green, blue, alpha = pixels[x, y]
            if _distance((red, green, blue), key) <= _CORNER_TOLERANCE:
                pixels[x, y] = (red, green, blue, 0)
            else:
                pixels[x, y] = (red, green, blue, alpha)
    return _png(image)


def _distance(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))


def _clip(value: float) -> int:
    return max(0, min(255, int(value)))


def resize_to(data: bytes, width: int, height: int) -> bytes:
    """缩放到指定像素。已是目标尺寸则只保证输出 PNG。"""
    image = Image.open(io.BytesIO(data)).convert("RGBA")
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    return _png(image)


def fit_cover(data: bytes, width: int, height: int) -> bytes:
    """等比缩放并居中裁切到目标尺寸，避免非等比拉伸造成商品变形。"""
    image = Image.open(io.BytesIO(data)).convert("RGBA")
    if image.size == (width, height):
        return _png(image)
    scale = max(width / image.width, height / image.height)
    scaled_w = max(width, int(round(image.width * scale)))
    scaled_h = max(height, int(round(image.height * scale)))
    resized = image.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
    left = (scaled_w - width) // 2
    top = (scaled_h - height) // 2
    cropped = resized.crop((left, top, left + width, top + height))
    return _png(cropped)


def transparent_pixel_ratio(data: bytes, *, alpha_threshold: int = 250) -> float:
    """统计 alpha 低于阈值的像素占比，用于区分透明抠图与近不透明边缘像素。"""
    with Image.open(io.BytesIO(data)) as raw:
        if "A" not in raw.getbands() and "transparency" not in raw.info:
            return 0.0
        alpha = raw.convert("RGBA").getchannel("A")
        hist = alpha.histogram()
        total = alpha.width * alpha.height
        if total <= 0:
            return 0.0
        return sum(hist[:alpha_threshold]) / total


def encode(data: bytes, image_format: str) -> bytes:
    """按格式输出。JPG 铺白底，去掉透明通道。"""
    image = Image.open(io.BytesIO(data)).convert("RGBA")
    if image_format.lower() in {"jpg", "jpeg"}:
        canvas = Image.new("RGB", image.size, (255, 255, 255))
        canvas.paste(image, mask=image.getchannel("A"))
        buffer = io.BytesIO()
        canvas.save(buffer, format="JPEG", quality=92)
        return buffer.getvalue()
    return _png(image)


def letterbox(
    data: bytes,
    width: int,
    height: int,
    fill: tuple[int, int, int, int] = (255, 255, 255, 255),
    *,
    preserve_alpha: bool = False,
) -> bytes:
    """完整放入目标画幅，不裁切，空白居中留白。

    - preserve_alpha=False（默认）：使用标准 Porter-Duff alpha_composite 合成到 fill 上，
      消除透明与半透明边缘残影（含同尺寸透明/半透明图）；
    - preserve_alpha=True：保留原图内部 alpha 像素，不与 fill 二次混合
      （适合近不透明营销图或显式保留透明的场景）。
    """
    source = Image.open(io.BytesIO(data)).convert("RGBA")
    min_alpha = source.getchannel("A").getextrema()[0]
    if source.size == (width, height):
        if preserve_alpha or min_alpha == 255:
            return _png(source)
        canvas = Image.new("RGBA", (width, height), fill)
        canvas.alpha_composite(source, (0, 0))
        return _png(canvas)
    scale = min(width / source.width, height / source.height)
    size = (
        max(1, int(round(source.width * scale))),
        max(1, int(round(source.height * scale))),
    )
    placed = source.resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (width, height), fill)
    # 沿用已生成的近不透明营销图时只填边框，避免把图内的半透明边缘像素再次与白底混合。
    offset = ((width - size[0]) // 2, (height - size[1]) // 2)
    if preserve_alpha:
        canvas.paste(placed, offset)
    else:
        canvas.alpha_composite(placed, offset)
    return _png(canvas)


def prepare_delivery_frame(
    data: bytes,
    width: int,
    height: int,
    *,
    preserve_near_opaque: bool = False,
) -> bytes:
    """投放尺寸统一适配入口：含透明或半透明像素时强制白底合成，仅近不透明图保留原边缘像素。"""
    with Image.open(io.BytesIO(data)) as raw:
        has_alpha = "A" in raw.getbands() or "transparency" in raw.info
        min_alpha = raw.convert("RGBA").getchannel("A").getextrema()[0] if has_alpha else 255
    preserve_alpha = preserve_near_opaque and min_alpha >= 240
    return letterbox(data, width, height, preserve_alpha=preserve_alpha)


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
