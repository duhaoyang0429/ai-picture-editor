"""Prompt 模板元数据与不可变注册项。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


class UnknownPrompt(KeyError):
    """按 ID 查找未注册的 Prompt 模板时抛出。"""


@dataclass(frozen=True)
class PromptSpec:
    id: str
    version: str
    template: str
    description: str = ""

    @property
    def fingerprint(self) -> str:
        """内容短哈希，任何字面微调都会自动反映在评测报告与回归对比中。"""
        return hashlib.sha256(self.template.encode("utf-8")).hexdigest()[:8]

    @property
    def tag(self) -> str:
        """语义版本 + 内容指纹（如 1.1.0@a1b2c3d4），用于唯一标识提示词快照。"""
        return f"{self.version}@{self.fingerprint}"

    def render(self, **kwargs: object) -> str:
        return self.template.format(**kwargs) if kwargs else self.template
