"""
OSS LangChain Wrapper - CORRIGIDO
==================================

Correção: A API OSS retorna resposta em 'reasoning_content', não em 'content'.

Formato da resposta OSS:
{
    "choices": [{
        "message": {
            "content": null,
            "reasoning_content": "A resposta real está aqui"
        }
    }]
}
"""

from __future__ import annotations

import logging
import time
from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatResult, ChatGeneration

from app.config import get_settings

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


def _messages_to_dicts(messages: List[BaseMessage]) -> List[dict]:
    """Converte mensagens LangChain para dicts."""
    result = []
    for m in messages:
        if isinstance(m, SystemMessage):
            result.append({"role": "system", "content": m.content})
        elif isinstance(m, AIMessage):
            result.append({"role": "assistant", "content": m.content})
        else:
            result.append({"role": "user", "content": m.content})
    return result


def _extract_response_text(data: dict) -> str:
    """
    Extrai texto da resposta OSS.
    
    A API OSS pode retornar em diferentes campos:
    - content (padrão OpenAI)
    - reasoning_content (OSS customizado)
    - reasoning (OSS customizado)
    """
    try:
        choices = data.get("choices") or []
        if not choices:
            return ""
        
        message = choices[0].get("message") or {}
        
        # Tentar content primeiro (padrão OpenAI)
        text = message.get("content")
        if text:
            return str(text)
        
        # Tentar reasoning_content (OSS)
        text = message.get("reasoning_content")
        if text:
            return str(text)
        
        # Tentar reasoning (OSS)
        text = message.get("reasoning")
        if text:
            return str(text)
        
        return ""
        
    except Exception:
        return ""


class OSSChatModel(BaseChatModel):
    """
    LangChain wrapper para OSS HTTP endpoints.
    """
    
    url: str = ""
    model_name: str = "openai/gpt-oss"
    auth_bearer: Optional[str] = None
    provider_name: str = "gpt-oss"
    role: str = "chat"
    timeout_s: int = 120
    temperature: float = 0.1
    max_tokens: int = 2048  # Aumentado para evitar corte
    
    class Config:
        arbitrary_types_allowed = True
    
    @property
    def _llm_type(self) -> str:
        return "oss_chat_model"
    
    @property
    def _identifying_params(self) -> dict:
        return {"model": self.model_name, "provider": self.provider_name}

    def bind_tools(self, tools, **kwargs):
        """
        Implementação mínima de bind_tools para compatibilidade com LangGraph.
        NOTA: O modelo OSS não suporta tool calling nativamente.
        """
        return self
    
    async def _call_oss(self, messages: List[dict]) -> tuple[str, dict]:
        """Chama o endpoint OSS de forma assíncrona."""
        import httpx
        
        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        
        headers = {"Content-Type": "application/json"}
        if self.auth_bearer:
            headers["Authorization"] = f"Bearer {self.auth_bearer}"
        
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(self.url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        
        # Extrair resposta usando função corrigida
        text = _extract_response_text(data)
        
        return text, data
    
    def _call_oss_sync(self, messages: List[dict]) -> tuple[str, dict]:
        """Chama o endpoint OSS de forma síncrona."""
        import httpx
        
        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        
        headers = {"Content-Type": "application/json"}
        if self.auth_bearer:
            headers["Authorization"] = f"Bearer {self.auth_bearer}"
        
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(self.url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        
        # Extrair resposta usando função corrigida
        text = _extract_response_text(data)
        
        return text, data
    
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Implementação síncrona."""
        emit_event = _get_observability()
        log_generation = _get_langfuse()
        
        msg_dicts = _messages_to_dicts(messages)
        started = time.perf_counter()
        
        emit_event("llm.oss.request", provider=self.provider_name, model=self.model_name, role=self.role)
        
        try:
            text, data = self._call_oss_sync(msg_dicts)
            duration_ms = (time.perf_counter() - started) * 1000
            
            usage = data.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            
            emit_event(
                "llm.oss.response",
                provider=self.provider_name,
                duration_ms=duration_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                role=self.role,
            )
            
            if log_generation:
                log_generation(
                    name=f"oss.{self.role}",
                    model=self.model_name,
                    provider=self.provider_name,
                    input_messages=msg_dicts,
                    output=text,
                    duration_ms=duration_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    role=self.role,
                    success=True,
                )
            
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
            
        except Exception as e:
            duration_ms = (time.perf_counter() - started) * 1000
            emit_event("llm.oss.error", level="error", provider=self.provider_name, error=str(e)[:200], role=self.role)
            
            if log_generation:
                log_generation(
                    name=f"oss.{self.role}",
                    model=self.model_name,
                    provider=self.provider_name,
                    input_messages=msg_dicts,
                    output="",
                    duration_ms=duration_ms,
                    role=self.role,
                    success=False,
                    error=str(e)[:200],
                )
            raise
    
    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Implementação assíncrona."""
        emit_event = _get_observability()
        log_generation = _get_langfuse()
        
        msg_dicts = _messages_to_dicts(messages)
        started = time.perf_counter()
        
        emit_event("llm.oss.request", provider=self.provider_name, model=self.model_name, role=self.role)
        
        try:
            text, data = await self._call_oss(msg_dicts)
            duration_ms = (time.perf_counter() - started) * 1000
            
            usage = data.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            
            emit_event(
                "llm.oss.response",
                provider=self.provider_name,
                duration_ms=duration_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                role=self.role,
            )
            
            if log_generation:
                log_generation(
                    name=f"oss.{self.role}",
                    model=self.model_name,
                    provider=self.provider_name,
                    input_messages=msg_dicts,
                    output=text,
                    duration_ms=duration_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    role=self.role,
                    success=True,
                )
            
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
            
        except Exception as e:
            duration_ms = (time.perf_counter() - started) * 1000
            emit_event("llm.oss.error", level="error", provider=self.provider_name, error=str(e)[:200], role=self.role)
            
            if log_generation:
                log_generation(
                    name=f"oss.{self.role}",
                    model=self.model_name,
                    provider=self.provider_name,
                    input_messages=msg_dicts,
                    output="",
                    duration_ms=duration_ms,
                    role=self.role,
                    success=False,
                    error=str(e)[:200],
                )
            raise


def create_oss_120b(role: str = "chat", temperature: float = 0.1, max_tokens: int = 2048) -> OSSChatModel:
    """Cria cliente OSS-120B compatível com LangChain."""
    s = get_settings()
    return OSSChatModel(
        url=s.oss120b_url,
        model_name=s.oss120b_model or "openai/gpt-oss-120b",
        auth_bearer=s.oss120b_auth_bearer or None,
        provider_name="gpt-oss-120b",
        role=role,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def create_oss_20b(role: str = "chat", temperature: float = 0.1, max_tokens: int = 2048) -> OSSChatModel:
    """Cria cliente OSS-20B compatível com LangChain."""
    s = get_settings()
    return OSSChatModel(
        url=s.oss20b_url,
        model_name=s.oss20b_model or "openai/gpt-oss-20b",
        auth_bearer=s.oss20b_auth_bearer or None,
        provider_name="gpt-oss-20b",
        role=role,
        temperature=temperature,
        max_tokens=max_tokens,
    )
