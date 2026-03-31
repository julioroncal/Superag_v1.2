"""
Langfuse Integration - VERSÃO 4.0.x
====================================

Compatível com Langfuse 4.0.1 que usa:
- start_observation()
- create_event()
- auth_check()
- flush()

NÃO usa decorators (não disponível nesta versão).
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime
from typing import Any, Optional

log = logging.getLogger(__name__)

# Singleton
_client = None
_enabled = None


def _is_enabled() -> bool:
    """Verifica se Langfuse está habilitado."""
    global _enabled
    if _enabled is not None:
        return _enabled
    
    enabled = os.getenv("LANGFUSE_ENABLED", "true").lower() in ("true", "1", "yes")
    has_keys = bool(os.getenv("LANGFUSE_PUBLIC_KEY")) and bool(os.getenv("LANGFUSE_SECRET_KEY"))
    
    _enabled = enabled and has_keys
    return _enabled


def _get_client():
    """Retorna cliente Langfuse (singleton)."""
    global _client
    
    if not _is_enabled():
        return None
    
    if _client is not None:
        return _client
    
    try:
        from langfuse import Langfuse
        
        _client = Langfuse(
            public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
            secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
            host=os.getenv("LANGFUSE_BASE_URL", "https://us.cloud.langfuse.com"),
        )
        
        # Verificar autenticação
        if hasattr(_client, 'auth_check'):
            try:
                if _client.auth_check():
                    log.info("Langfuse 4.0.x inicializado e autenticado")
                else:
                    log.warning("Langfuse auth_check retornou False")
            except Exception as e:
                log.warning(f"Langfuse auth_check falhou: {e}")
        
        return _client
        
    except ImportError:
        log.warning("Langfuse não instalado")
        _enabled = False
        return None
    except Exception as e:
        log.warning(f"Erro ao inicializar Langfuse: {e}")
        _enabled = False
        return None


# =============================================================================
# FUNÇÕES PRINCIPAIS
# =============================================================================

def start_request_trace(
    operation: str,
    user_login: str = "anonymous",
    namespace: str = "default",
    query: str = "",
    **metadata
) -> Optional[Any]:
    """
    Inicia um trace/observation para uma requisição.
    
    Retorna objeto observation ou None.
    """
    client = _get_client()
    if not client:
        return None
    
    try:
        if hasattr(client, 'start_observation'):
            obs = client.start_observation(
                name=operation,
                metadata={
                    "user_id": user_login,
                    "session_id": f"{user_login}_{namespace}",
                    "namespace": namespace,
                    "query_preview": query[:200] if query else "",
                    "timestamp": datetime.utcnow().isoformat(),
                    **metadata,
                },
            )
            return obs
        
        return None
        
    except Exception as e:
        log.debug(f"Erro ao criar observation: {e}")
        return None


def end_request_trace(
    trace: Optional[Any],
    output: Optional[dict] = None,
    success: bool = True,
    error: Optional[str] = None,
):
    """Finaliza um trace/observation."""
    if not trace:
        return
    
    try:
        # Atualizar com resultado
        if hasattr(trace, 'update'):
            trace.update(
                output=output,
                level="DEFAULT" if success else "ERROR",
                status_message=error if error else None,
            )
        
        # Finalizar
        if hasattr(trace, 'end'):
            trace.end()
        
        # Flush
        client = _get_client()
        if client:
            client.flush()
            
    except Exception as e:
        log.debug(f"Erro ao finalizar trace: {e}")


def log_llm_generation(
    name: str,
    model: str,
    provider: str,
    input_messages: list,
    output: str,
    duration_ms: float,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    role: str = "chat",
    success: bool = True,
    error: Optional[str] = None,
    trace: Optional[Any] = None,
    **metadata
):
    """
    Registra uma geração LLM no Langfuse.
    """
    client = _get_client()
    if not client:
        return
    
    try:
        # Se não tem trace, criar observation standalone
        if not trace:
            if hasattr(client, 'start_observation'):
                trace = client.start_observation(name=f"llm.{role}")
        
        # Criar evento de geração
        if hasattr(client, 'create_event'):
            client.create_event(
                name=name,
                metadata={
                    "model": model,
                    "provider": provider,
                    "role": role,
                    "duration_ms": duration_ms,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "success": success,
                    "error": error,
                    "input_preview": str(input_messages)[:200] if input_messages else "",
                    "output_preview": output[:200] if output else "",
                    **metadata,
                },
            )
        
        # Finalizar observation se criamos
        if trace and hasattr(trace, 'end'):
            trace.end()
        
        # Flush
        client.flush()
            
    except Exception as e:
        log.debug(f"Erro ao registrar generation: {e}")


def log_metrics(
    name: str,
    value: float,
    trace: Optional[Any] = None,
    **metadata
):
    """Registra uma métrica."""
    client = _get_client()
    if not client:
        return
    
    try:
        if hasattr(client, 'create_event'):
            client.create_event(
                name=f"metric.{name}",
                metadata={
                    "value": value,
                    **metadata,
                },
            )
        
    except Exception as e:
        log.debug(f"Erro ao registrar métrica: {e}")


def flush():
    """Força envio dos dados para Langfuse."""
    client = _get_client()
    if client:
        try:
            client.flush()
        except:
            pass


# =============================================================================
# WRAPPER PARA CHAMADAS OSS
# =============================================================================

def wrap_oss_call(
    func,
    name: str,
    model: str,
    provider: str,
    role: str = "chat",
):
    """
    Wrapper para instrumentar chamadas OSS.
    
    Uso:
        result = wrap_oss_call(
            lambda: oss_client.chat(messages),
            name="oss.chat",
            model="gpt-oss-120b",
            provider="gpt-oss-120b",
            role="chat",
        )
    """
    client = _get_client()
    
    if not client:
        return func()
    
    obs = None
    started = time.perf_counter()
    
    try:
        # Iniciar observation
        if hasattr(client, 'start_observation'):
            obs = client.start_observation(
                name=name,
                metadata={"model": model, "provider": provider, "role": role},
            )
        
        # Executar função
        result = func()
        
        duration_ms = (time.perf_counter() - started) * 1000
        
        # Registrar sucesso
        if obs and hasattr(obs, 'update'):
            obs.update(
                output={"result": str(result)[:200] if result else ""},
                metadata={"duration_ms": duration_ms, "success": True},
            )
        
        if obs and hasattr(obs, 'end'):
            obs.end()
        
        client.flush()
        
        return result
        
    except Exception as e:
        duration_ms = (time.perf_counter() - started) * 1000
        
        # Registrar erro
        if obs and hasattr(obs, 'update'):
            obs.update(
                level="ERROR",
                status_message=str(e)[:200],
                metadata={"duration_ms": duration_ms, "success": False},
            )
        
        if obs and hasattr(obs, 'end'):
            obs.end()
        
        client.flush()
        
        raise


# Verificar na inicialização
if _is_enabled():
    log.info("Langfuse habilitado")
else:
    log.info("Langfuse desabilitado")
