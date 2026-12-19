from functools import lru_cache

from langchain_core.utils.function_calling import convert_to_openai_function
from langchain_openai import ChatOpenAI

from app.config import get_settings
from app.tools import SPECS, ToolSpec

# 图像模型必须走 DashScope 原生接口，纯文本的规划模型可用 OpenAI 兼容模式
_COMPATIBLE_PATH = "/compatible-mode/v1"


class PlannerUnavailable(Exception):
    """规划模型未配置或不可用。"""


def _schema_of(spec: ToolSpec) -> dict:
    function = convert_to_openai_function(spec.params)
    function["name"] = spec.name
    function["description"] = spec.description

    parameters = function.get("parameters", {})
    for hidden in spec.agent_hidden:
        parameters.get("properties", {}).pop(hidden, None)
    parameters["required"] = [
        name for name in parameters.get("required", []) if name not in spec.agent_hidden
    ]
    return {"type": "function", "function": function}


@lru_cache
def planner():
    """绑定全部已注册工具的规划模型。工具增减无需改动此处。"""
    settings = get_settings()
    use_deepseek = settings.planner_provider == "deepseek"
    use_openai = settings.planner_provider == "openai"
    if use_deepseek:
        api_key = settings.deepseek_api_key
        base_url = "https://api.deepseek.com"
        if not api_key:
            raise PlannerUnavailable("未配置 DEEPSEEK_API_KEY，对话指令不可用")
    elif use_openai:
        api_key = settings.openai_api_key
        base = (settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        base_url = f"{base}/v1" if base.count("/") == 2 else base
        if not api_key:
            raise PlannerUnavailable("未配置 OPENAI_API_KEY，对话指令不可用")
    else:
        api_key = settings.dashscope_api_key
        base_url = f"{settings.dashscope_base_url}{_COMPATIBLE_PATH}"
        if not api_key:
            raise PlannerUnavailable("未配置 DASHSCOPE_API_KEY，对话指令不可用")

    kwargs: dict = {
        "model": settings.planner_model,
        "api_key": api_key,
        "base_url": base_url,
    }
    if use_deepseek:
        # 关闭深度思考以降低交互首字延迟（TTFT），由静态 Few-Shot 示例与 verify 护栏保障多步稳定性
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    if not (use_openai and settings.planner_model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))):
        kwargs["temperature"] = 0
    model = ChatOpenAI(**kwargs)
    return model.bind_tools([_schema_of(spec) for spec in SPECS])
