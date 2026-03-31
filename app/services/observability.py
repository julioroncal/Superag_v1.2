"""Local observability helpers for SuperRAG.

This module provides lightweight, provider-agnostic tracing that complements
Langfuse. It is intentionally file-based and stdlib-only so it works even when
external tracing is unavailable.

CORREÇÃO APLICADA:
- Agora emit_event() também envia para Langfuse Cloud (além do JSONL local)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from app.config import get_settings

log = logging.getLogger(__name__)

_current_trace_id: ContextVar[str] = ContextVar("current_trace_id", default="")
_current_trace_meta: ContextVar[dict[str, Any]] = ContextVar("current_trace_meta", default={})

_SENSITIVE_KEY_PARTS = {
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "set-cookie",
}
_SECRET_PATTERNS = [
    re.compile(r"(sk-[A-Za-z0-9_-]{10,})"),
    re.compile(r"(pk-[A-Za-z0-9_-]{10,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9._-]{10,})", re.IGNORECASE),
]


# ═══════════════════════════════════════════════════════════════════════════════
# LANGFUSE CLIENT (SINGLETON)
# ═══════════════════════════════════════════════════════════════════════════════

_langfuse_client = None
_langfuse_checked = False


def _get_langfuse_client():
    """Retorna cliente Langfuse (singleton) ou None se não disponível."""
    global _langfuse_client, _langfuse_checked
    
    if _langfuse_checked:
        return _langfuse_client
    
    _langfuse_checked = True
    
    try:
        # Verificar se habilitado
        if os.getenv("LANGFUSE_ENABLED", "true").lower() not in ("true", "1", "yes"):
            return None
        
        pk = os.getenv("LANGFUSE_PUBLIC_KEY", "")
        sk = os.getenv("LANGFUSE_SECRET_KEY", "")
        
        if not pk or not sk:
            return None
        
        from langfuse import Langfuse
        
        host = os.getenv("LANGFUSE_BASE_URL", os.getenv("LANGFUSE_HOST", "https://us.cloud.langfuse.com"))
        
        _langfuse_client = Langfuse(
            public_key=pk,
            secret_key=sk,
            host=host,
        )
        
        # Verificar autenticação
        if hasattr(_langfuse_client, 'auth_check'):
            try:
                if _langfuse_client.auth_check():
                    log.info(f"Observability: Langfuse conectado ({host})")
                else:
                    log.warning("Observability: Langfuse auth_check falhou")
                    _langfuse_client = None
            except Exception as e:
                log.debug(f"Observability: Langfuse auth_check erro: {e}")
        
        return _langfuse_client
        
    except ImportError:
        log.debug("Observability: langfuse não instalado")
        return None
    except Exception as e:
        log.debug(f"Observability: erro ao conectar Langfuse: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# FUNÇÕES AUXILIARES
# ═══════════════════════════════════════════════════════════════════════════════

def _trace_file() -> Path:
    settings = get_settings()
    base = Path(settings.trace_log_dir)
    base.mkdir(parents=True, exist_ok=True)
    return base / "superag_traces.jsonl"


def get_current_trace_id() -> str:
    return _current_trace_id.get()


def get_current_trace_meta() -> dict[str, Any]:
    return dict(_current_trace_meta.get() or {})


def set_trace_meta(**kwargs: Any) -> None:
    meta = dict(get_current_trace_meta())
    meta.update({k: v for k, v in kwargs.items() if v is not None})
    _current_trace_meta.set(meta)


def _redact_string(value: str) -> str:
    redacted = value
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def _sanitize(value: Any, *, key: str = "") -> Any:
    lowered_key = key.lower()
    if any(part in lowered_key for part in _SENSITIVE_KEY_PARTS):
        return "[REDACTED]"

    if value is None or isinstance(value, (bool, int, float)):
        return value

    if isinstance(value, str):
        return _redact_string(value)

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {str(k): _sanitize(v, key=str(k)) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_sanitize(v, key=key) for v in value]

    return _redact_string(str(value))


def _write_jsonl(record: dict[str, Any]) -> None:
    """Grava evento em JSONL local."""
    settings = get_settings()
    if not settings.trace_jsonl_enabled:
        return
    path = _trace_file()
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _send_to_langfuse(record: dict[str, Any]) -> None:
    """Envia evento para Langfuse Cloud."""
    try:
        client = _get_langfuse_client()
        if not client:
            return
        
        event_name = record.get("event", "trace")
        trace_id = record.get("trace_id")
        trace_meta = record.get("trace", {})
        
        # Se temos trace_id, criar/atualizar trace
        if trace_id:
            trace = client.trace(
                id=trace_id,
                name=trace_meta.get("operation", event_name),
                user_id=trace_meta.get("user_id"),
                session_id=trace_meta.get("session_id"),
                metadata=trace_meta,
            )
            
            # Adicionar evento ao trace
            trace.event(
                name=event_name,
                metadata=record,
            )
        else:
            # Evento standalone
            if hasattr(client, 'event'):
                client.event(
                    name=event_name,
                    metadata=record,
                )
        
    except Exception as e:
        log.debug(f"Erro ao enviar para Langfuse: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# API PÚBLICA
# ═══════════════════════════════════════════════════════════════════════════════

def emit_event(event: str, level: str = "info", **fields: Any) -> dict[str, Any]:
    """
    Emite um evento de telemetria.
    
    Envia para:
    - JSONL local (trace_logs/superag_traces.jsonl)
    - Langfuse Cloud (se configurado)
    
    Args:
        event: Nome do evento (ex: "llm.request", "trace.start")
        level: Nível (debug, info, warning, error)
        **fields: Campos adicionais
    
    Returns:
        Dict com o registro emitido
    """
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "event": event,
        "trace_id": get_current_trace_id() or None,
        "trace": _sanitize(get_current_trace_meta()),
        **_sanitize(fields),
    }
    
    # Gravar localmente
    _write_jsonl(record)
    
    # Enviar para Langfuse
    _send_to_langfuse(record)
    
    # Debug no console
    if get_settings().trace_console_debug:
        getattr(log, level, log.info)("TRACE %s | %s", event, json.dumps(record, ensure_ascii=False))
    
    return record


@contextmanager
def trace_scope(operation: str, **meta: Any):
    """
    Context manager para um trace completo.
    
    Args:
        operation: Nome da operação
        **meta: Metadados (user_id, namespace, etc)
    
    Yields:
        trace_id: ID do trace
    """
    trace_id = meta.pop("trace_id", "") or str(uuid.uuid4())
    parent_meta = get_current_trace_meta()
    merged_meta = {**parent_meta, **{k: v for k, v in meta.items() if v is not None}, "operation": operation}
    token_id = _current_trace_id.set(trace_id)
    token_meta = _current_trace_meta.set(merged_meta)
    started = time.perf_counter()
    emit_event("trace.start", operation=operation)
    try:
        yield trace_id
        emit_event("trace.success", operation=operation, duration_ms=round((time.perf_counter() - started) * 1000, 3))
    except Exception as exc:
        emit_event(
            "trace.error",
            level="error",
            operation=operation,
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise
    finally:
        _current_trace_id.reset(token_id)
        _current_trace_meta.reset(token_meta)
        
        # Flush Langfuse ao final do trace
        client = _get_langfuse_client()
        if client:
            try:
                client.flush()
            except:
                pass


@contextmanager
def span(name: str, **fields: Any):
    """
    Context manager para um span dentro de um trace.
    
    Args:
        name: Nome do span
        **fields: Campos adicionais
    """
    started = time.perf_counter()
    emit_event("span.start", span=name, **fields)
    try:
        yield
        emit_event("span.success", span=name, duration_ms=round((time.perf_counter() - started) * 1000, 3), **fields)
    except Exception as exc:
        emit_event(
            "span.error",
            level="error",
            span=name,
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
            error_type=type(exc).__name__,
            error=str(exc),
            **fields,
        )
        raise


def trace_path() -> str:
    """Retorna caminho do arquivo de traces local."""
    return str(_trace_file())


def flush_langfuse():
    """Força envio de eventos pendentes para Langfuse."""
    client = _get_langfuse_client()
    if client:
        try:
            client.flush()
        except:
            pass
