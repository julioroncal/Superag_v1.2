"""
Azure OpenAI Client com Langfuse
"""

from __future__ import annotations

import time

from app.config import get_settings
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


class AzureGPT4oClient(LLMClient):
    def __init__(self) -> None:
        self.settings = get_settings()
        self.model = self.settings.azure_openai_chat_deployment or "gpt-4o"
        self.provider_name = "gpt-4o"

    async def chat(
        self,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: int = 60,
        role: str = "chat",
    ) -> LLMResponse:
        log_generation = _get_langfuse()
        emit_event = _get_observability()
        started = time.perf_counter()
        
        from langchain_openai import AzureChatOpenAI
        from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
        
        llm = AzureChatOpenAI(
            azure_endpoint=self.settings.azure_openai_endpoint,
            api_key=self.settings.azure_openai_api_key,
            api_version=self.settings.azure_openai_api_version,
            azure_deployment=self.model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout_s,
        )
        
        lc_messages = []
        for m in messages:
            r, c = m.get("role", "user"), m.get("content", "")
            if r == "system":
                lc_messages.append(SystemMessage(content=c))
            elif r == "assistant":
                lc_messages.append(AIMessage(content=c))
            else:
                lc_messages.append(HumanMessage(content=c))
        
        try:
            response = await llm.ainvoke(lc_messages)
            duration_ms = (time.perf_counter() - started) * 1000
            text = response.content if hasattr(response, "content") else str(response)
            
            prompt_tokens = completion_tokens = 0
            if hasattr(response, "response_metadata"):
                usage = response.response_metadata.get("usage", {})
                prompt_tokens = usage.get("prompt_tokens", 0)
                completion_tokens = usage.get("completion_tokens", 0)
            
            emit_event("llm.azure.response", provider=self.provider_name, duration_ms=duration_ms, role=role)
            
            if log_generation:
                log_generation(
                    name=f"azure.{role}",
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
            
            return LLMResponse(text=text, raw={"content": text}, provider="azure", model=self.model)
            
        except Exception as e:
            duration_ms = (time.perf_counter() - started) * 1000
            emit_event("llm.azure.error", level="error", provider=self.provider_name, error=str(e)[:200], role=role)
            
            if log_generation:
                log_generation(
                    name=f"azure.{role}",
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
