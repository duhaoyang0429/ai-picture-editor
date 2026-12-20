"""图像生成与编辑模型的二次提示词模板。"""

from app.prompts.base import PromptSpec

IMAGE_REPLACE_BACKGROUND = PromptSpec(
    id="image.replace_background",
    version="1.0.0",
    description="换背景（单图与批量共用）",
    template="只替换背景，保持主体、光线和边缘不变。新背景：{prompt}",
)

IMAGE_ERASE_SCOPED = PromptSpec(
    id="image.erase_scoped",
    version="1.0.0",
    description="局部消除（有选区默认提示词）",
    template="移除选中物体，用周围背景自然填补，不要改变选区以外的画面。",
)

IMAGE_ERASE_WHOLE = PromptSpec(
    id="image.erase_whole",
    version="1.0.0",
    description="局部消除（无选区整层默认提示词）",
    template="移除画面中的物体，用周围背景自然填补。",
)

IMAGE_REPLACE_REGION_SCOPED = PromptSpec(
    id="image.replace_region_scoped",
    version="1.0.0",
    description="局部替换（有选区）",
    template="只改选中区域：{prompt}。选区外的主体、光线和背景必须保持原样。",
)

IMAGE_REPLACE_REGION_WHOLE = PromptSpec(
    id="image.replace_region_whole",
    version="1.0.0",
    description="局部替换（无选区整层，含透明通道图层）",
    template="{prompt}。保持构图、透视与画幅不变，透明区域仍然透明。",
)

IMAGE_REPLACE_REGION_WHOLE_OPAQUE = PromptSpec(
    id="image.replace_region_whole_opaque",
    version="1.0.0",
    description="局部替换（无选区整层，不透明图层）",
    template=(
        "{prompt}。保持构图、透视与画幅不变，"
        "未修改区域及原有不透明背景必须完整保留，不要移除背景或变为透明。"
    ),
)

IMAGE_RECONSTRUCT_HOLE = PromptSpec(
    id="image.reconstruct_hole",
    version="1.0.0",
    description="拆层/提层后背景挖空区域自然修补",
    template=(
        "画面中已有一块被修补过的区域。只把这块修补处修得和周围景物衔接自然，"
        "不要新增人物、动物或物体，也不要改变未修补的部分。"
    ),
)

IMAGE_UPSCALE = PromptSpec(
    id="image.upscale",
    version="1.0.0",
    description="DashScope 超分保真提示词",
    template="提高清晰度，保持主体、构图和颜色不变，不要添加新元素。",
)

IMAGE_MARKETING_PRODUCT = PromptSpec(
    id="image.marketing.product",
    version="1.0.0",
    description="营销图：商品主图",
    template=(
        "把商品放在纯白背景上，居中构图，柔和顶光，边缘干净，"
        "保留商品原有材质与颜色，输出电商主图。"
    ),
)

IMAGE_MARKETING_SCENE = PromptSpec(
    id="image.marketing.scene",
    version="1.0.0",
    description="营销图：场景氛围图",
    template=(
        "把商品放到真实生活场景中，侧逆光、浅景深，氛围自然，"
        "保留商品原有材质与颜色。"
    ),
)

IMAGE_MARKETING_MODEL = PromptSpec(
    id="image.marketing.model",
    version="1.0.0",
    description="营销图：模特展示图",
    template=(
        "生成模特手持或佩戴该商品的半身展示图，简洁室内背景、自然光，"
        "商品细节清晰可辨。"
    ),
)

IMAGE_MARKETING_POSTER = PromptSpec(
    id="image.marketing.poster",
    version="1.0.0",
    description="营销图：促销海报",
    template="做一张促销海报，突出商品，右侧或下方留出文字区，构图干净有冲击力。",
)

MARKETING_PROMPTS: dict[str, PromptSpec] = {
    "product": IMAGE_MARKETING_PRODUCT,
    "scene": IMAGE_MARKETING_SCENE,
    "model": IMAGE_MARKETING_MODEL,
    "poster": IMAGE_MARKETING_POSTER,
}

IMAGE_PROMPTS: tuple[PromptSpec, ...] = (
    IMAGE_REPLACE_BACKGROUND,
    IMAGE_ERASE_SCOPED,
    IMAGE_ERASE_WHOLE,
    IMAGE_REPLACE_REGION_SCOPED,
    IMAGE_REPLACE_REGION_WHOLE,
    IMAGE_REPLACE_REGION_WHOLE_OPAQUE,
    IMAGE_RECONSTRUCT_HOLE,
    IMAGE_UPSCALE,
    IMAGE_MARKETING_PRODUCT,
    IMAGE_MARKETING_SCENE,
    IMAGE_MARKETING_MODEL,
    IMAGE_MARKETING_POSTER,
)
