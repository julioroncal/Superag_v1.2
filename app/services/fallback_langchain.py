"""
FallbackChatModel - LangChain Compatible
=========================================
Wrapper que tenta OSS primeiro e faz fallback para Azure se falhar.
"""

from __future__ import annotations

import time
from typing import Any, Iterator, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from app.services.observability import emit_event


class FallbackChatModel(BaseChatModel):
    """
    LLM com fallback automático.
    Tenta o primary primeiro, se falhar usa o fallback.
    """
    
    primary: BaseChatModel
    fallback: BaseChatModel
    primary_name: str = "primary"
    fallback_name: str = "fallback"
    role: str = "chat"
    
    class Config:
        arbitrary_types_allowed = True
    
    @property
    def _llm_type(self) -> str:
        return f"fallback-{self.primary_name}-{self.fallback_name}"
    
    @property
    def _identifying_params(self) -> dict:
        return {
            "primary": self.primary_name,
            "fallback": self.fallback_name,
            "role": self.role,
        }
    
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Tenta primary, fallback se falhar."""
        
        # Tentar primary (OSS)
        try:
            start = time.perf_counter()
            result = self.primary._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            duration = (time.perf_counter() - start) * 1000
            
            emit_event(
                "llm.fallback.primary_success",
                provider=self.primary_name,
                role=self.role,
                duration_ms=duration,
            )
            
            return result
            
        except Exception as e:
            emit_event(
                "llm.fallback.primary_failed",
                provider=self.primary_name,
                role=self.role,
                error=str(e)[:200],
            )
            
            # Tentar fallback (Azure)
            try:
                start = time.perf_counter()
                result = self.fallback._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                duration = (time.perf_counter() - start) * 1000
                
                emit_event(
                    "llm.fallback.triggered",
                    primary=self.primary_name,
                    fallback=self.fallback_name,
                    role=self.role,
                    duration_ms=duration,
                )
                
                return result
                
            except Exception as fallback_error:
                emit_event(
                    "llm.fallback.all_failed",
                    primary=self.primary_name,
                    fallback=self.fallback_name,
                    role=self.role,
                    primary_error=str(e)[:100],
                    fallback_error=str(fallback_error)[:100],
                )
                raise fallback_error
    
    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Stream com fallback."""
        
        try:
            yield from self.primary._stream(messages, stop=stop, run_manager=run_manager, **kwargs)
        except Exception as e:
            emit_event(
                "llm.fallback.stream_triggered",
                primary=self.primary_name,
                fallback=self.fallback_name,
                role=self.role,
            )
            yield from self.fallback._stream(messages, stop=stop, run_manager=run_manager, **kwargs)


def create_fallback_llm(
    primary: BaseChatModel,
    fallback: BaseChatModel,
    role: str = "chat",
    primary_name: str = None,
    fallback_name: str = None,
) -> FallbackChatModel:
    """
    Factory para criar FallbackChatModel.
    
    Args:
        primary: LLM primário (ex: OSS)
        fallback: LLM de fallback (ex: Azure)
        role: Papel do LLM (chat, judge, etc)
        primary_name: Nome do primary para logs
        fallback_name: Nome do fallback para logs
    """
    # Detectar nomes automaticamente se não fornecidos
    if primary_name is None:
        primary_name = getattr(primary, '_llm_type', None) or \
                       getattr(primary, 'model_name', None) or \
                       getattr(primary, 'model', None) or \
                       "primary"
        # Normalizar nome
        if "120b" in str(primary_name).lower():
            primary_name = "gpt-oss-120b"
        elif "20b" in str(primary_name).lower():
            primary_name = "gpt-oss-20b"
    
    if fallback_name is None:
        fallback_name = getattr(fallback, '_llm_type', None) or \
                        getattr(fallback, 'model_name', None) or \
                        getattr(fallback, 'azure_deployment', None) or \
                        "fallback"
        # Normalizar nome
        if "azure" in str(fallback_name).lower() or "gpt-4" in str(fallback_name).lower():
            fallback_name = "azure/gpt-4o"
    
    # Garantir que são strings
    primary_name = str(primary_name) if primary_name else "primary"
    fallback_name = str(fallback_name) if fallback_name else "fallback"
    
    return FallbackChatModel(
        primary=primary,
        fallback=fallback,
        primary_name=primary_name,
        fallback_name=fallback_name,
        role=role,
    )
