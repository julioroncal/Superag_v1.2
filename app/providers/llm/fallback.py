"""
Fallback LLM Wrapper com Langfuse
"""

from __future__ import annotations

import time
from .base import LLMClient, LLMResponse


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


class FallbackLLM:
    def __init__(self, primary: LLMClient, fallback: LLMClient, role: str = "unknown") -> None:
        self.primary = primary
        self.fallback = fallback
        self.role = role
        self.primary_name = self._get_provider_name(primary)
        self.fallback_name = self._get_provider_name(fallback)
    
    def _get_provider_name(self, client: LLMClient) -> str:
        name = type(client).__name__
        if "OSS120B" in name or "oss120b" in name.lower():
            return "gpt-oss-120b"
        if "OSS20B" in name or "oss20b" in name.lower():
            return "gpt-oss-20b"
        if "Azure" in name:
            return "gpt-4o"
        return name

    async def chat(self, messages, max_tokens: int = 1024, temperature: float = 0.0, timeout_s: int = 45) -> LLMResponse:
        emit_event = _get_observability()
        log_generation = _get_langfuse()
        started = time.perf_counter()
        
        try:
            return await self.primary.chat(messages, max_tokens=max_tokens, temperature=temperature, timeout_s=timeout_s, role=self.role)
        except Exception as primary_error:
            primary_duration = (time.perf_counter() - started) * 1000
            
            emit_event(
                "llm.fallback.triggered",
                level="warning",
                role=self.role,
                primary=self.primary_name,
                fallback=self.fallback_name,
                primary_error=str(primary_error)[:200],
            )
            
            if log_generation:
                log_generation(
                    name=f"fallback.{self.role}",
                    model=f"{self.primary_name} -> {self.fallback_name}",
                    provider="fallback",
                    input_messages=[{"role": "system", "content": f"Fallback: {self.primary_name} failed"}],
                    output=f"Switching to {self.fallback_name}",
                    duration_ms=primary_duration,
                    role=self.role,
                    success=True,
                    metadata={"event": "fallback_triggered", "primary_error": str(primary_error)[:200]},
                )
            
            try:
                return await self.fallback.chat(messages, max_tokens=max_tokens, temperature=temperature, timeout_s=timeout_s, role=self.role)
            except Exception as fallback_error:
                emit_event("llm.fallback.failed", level="error", role=self.role, error=str(fallback_error)[:200])
                raise
