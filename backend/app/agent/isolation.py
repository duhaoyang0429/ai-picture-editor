"""Role separation and literal boundaries for untrusted context."""

import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage


def _wrap_data(tag: str, content: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", tag):
        raise ValueError("Invalid boundary name")
    safe = re.sub(rf"<(/?\s*{re.escape(tag)}\b[^>]*)>", r"&lt;\1&gt;", content, flags=re.IGNORECASE)
    return f"<{tag}>\n{safe}\n</{tag}>"


def build_messages(system: str, history: Sequence[tuple[str, str]], body: str) -> list[BaseMessage]:
    messages: list[BaseMessage] = [SystemMessage(system)]
    for user, assistant in history:
        messages.extend([HumanMessage(user), AIMessage(assistant or "（无回复）")])
    messages.append(HumanMessage(body))
    return messages
