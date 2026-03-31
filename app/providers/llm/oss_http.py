"""
OSS HTTP Client com Langfuse
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import httpx

from .base import LLMResponse

log = logging.getLogger(__name__)


def _get_langfuse():
    try:
        from app.services.langfuse_integration import log_llm_generation
        return log_llm_generation
    except ImportError:
        return None


def _get_observability():
    try:
        from app.services.observability import emit_event
        return emit_event
    except ImportError:
        return lambda *args, **kwargs: None


class OSSHTTPClient:
    def __init__(self, *, url: str, model: str, auth_bearer: str | None = None) -> None:
        self.url = (url or "").strip()
        self.model = (model or "").strip()
        self.auth_bearer = (auth_bearer or "").strip() if auth_bearer else None
        
        if "120" in self.model or "120" in self.url:
            self.provider_name = "gpt-oss-120b"
        else:
            self.provider_name = "gpt-oss-20b"

    async def chat(
        self, 
        messages: list[dict], 
        max_tokens: int = 1024, 
        temperature: float = 0.1, 
        timeout_s: int = 120,
        role: str = "chat",
    ) -> LLMResponse:
        log_generation = _get_langfuse()
        emit_event = _get_observability()
        
        if not self.url:
            raise RuntimeError("OSS endpoint não configurado")

        payload = {
            "model": self.model,
            "messages": list(messages),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        
        headers = {"Content-Type": "application/json"}
        if self.auth_bearer:
            headers["Authorization"] = f"Bearer {self.auth_bearer}"

        emit_event(
            "llm.oss.request",
            provider=self.provider_name,
            model=self.model,
            role=role,
        )
        
        started = time.perf_counter()
        
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.post(self.url, json=payload, headers=headers)
                duration_ms = (time.perf_counter() - started) * 1000
                resp.raise_for_status()
                data: Any = resp.json()

        except Exception as e:
            duration_ms = (time.perf_counter() - started) * 1000
            emit_event("llm.oss.error", level="error", provider=self.provider_name, error=str(e)[:200], role=role)
            
            if log_generation:
                log_generation(
                    name=f"oss.{role}",
                    model=self.model,
                    provider=self.provider_name,
                    input_messages=messages,
                    output="",
                    duration_ms=duration_ms,
                    role=role,
                    success=False,
                    error=str(e)[:200],
                )
            raise

        try:
            text = str(data.get("choices", [{}])[0].get("message", {}).get("content", ""))
        except:
            text = ""

        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)

        emit_event(
            "llm.oss.response",
            provider=self.provider_name,
            duration_ms=duration_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            role=role,
        )
        
        if log_generation:
            log_generation(
                name=f"oss.{role}",
                model=self.model,
                provider=self.provider_name,
                input_messages=messages,
                output=text,
                duration_ms=duration_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                role=role,
                success=True,
            )

        return LLMResponse(text=text, raw=data, provider="oss_http", model=self.model, endpoint=self.url)
