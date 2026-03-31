"""
GPT-OSS-120B Client
"""

from __future__ import annotations

from app.config import get_settings
from .base import LLMClient, LLMResponse
from .oss_http import OSSHTTPClient


class GPTOSS120BClient(LLMClient):
    def __init__(self) -> None:
        s = get_settings()
        self._http = OSSHTTPClient(
            url=s.oss120b_url,
            model=getattr(s, "oss120b_model", None) or "openai/gpt-oss-120b",
            auth_bearer=getattr(s, "oss120b_auth_bearer", None),
        )

    async def chat(
        self,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: int = 120,
        role: str = "chat",
    ) -> LLMResponse:
        return await self._http.chat(messages, max_tokens, temperature, timeout_s, role)
