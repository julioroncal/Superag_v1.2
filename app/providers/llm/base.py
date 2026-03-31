"""
Base classes para LLM providers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class LLMResponse:
    text: str
    raw: dict = field(default_factory=dict)
    provider: str = ""
    model: str = ""
    endpoint: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    async def chat(
        self,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: int = 60,
        role: str = "chat",
    ) -> LLMResponse:
        ...
