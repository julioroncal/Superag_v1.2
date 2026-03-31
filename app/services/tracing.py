"""Langfuse tracing — init client + handler factory.

Reads credentials from env vars (LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY,
LANGFUSE_BASE_URL ou LANGFUSE_HOST). If any are missing or invalid, tracing 
is silently disabled — the app runs normally without Langfuse.

CORREÇÕES APLICADAS:
- Aceita LANGFUSE_BASE_URL (além de LANGFUSE_HOST)
- CallbackHandler recebe user_id, session_id e metadata
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)

_initialized = False
_enabled = False


def _ensure_init():
    """Inicialize o cliente Langfuse uma única vez (idempotente)."""
    global _initialized, _enabled
    if _initialized:
        return

    _initialized = True
    pk = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    sk = os.environ.get("LANGFUSE_SECRET_KEY", "")
    
    # CORREÇÃO: Aceita LANGFUSE_BASE_URL ou LANGFUSE_HOST
    host = os.environ.get("LANGFUSE_BASE_URL", os.environ.get("LANGFUSE_HOST", "https://us.cloud.langfuse.com"))

    # Skip if placeholder or missing keys
    if not pk or not sk or pk.startswith("pk-lf-...") or sk.startswith("sk-lf-..."):
        log.info("Langfuse keys not configured — tracing disabled")
        _enabled = False
        return

    # Validate host looks like a URL
    if host and not host.startswith("http"):
        log.warning(f"LANGFUSE_HOST invalid ({host}) — tracing disabled")
        _enabled = False
        return

    try:
        from langfuse import Langfuse
        
        # CORREÇÃO: Passa host explicitamente
        client = Langfuse(
            public_key=pk,
            secret_key=sk,
            host=host,
        )

        # Verify credentials actually work before enabling
        if not client.auth_check():
            log.warning("Langfuse auth_check failed — tracing disabled (check keys/host)")
            _enabled = False
            _mute_langfuse_logs()
            return

        _enabled = True
        log.info(f"Langfuse tracing enabled ({host})")
    except Exception as e:
        log.warning(f"Langfuse init failed ({e}) — tracing disabled")
        _mute_langfuse_logs()
        _enabled = False


def _mute_langfuse_logs():
    """Suprimir erros ruidosos de background-threads do Langfuse."""
    for name in ("langfuse", "langfuse.client", "langfuse.task_manager"):
        logging.getLogger(name).setLevel(logging.CRITICAL)


def is_enabled() -> bool:
    _ensure_init()
    return _enabled


def get_handler(
    namespace: str = "default",
    query: str = "",
    mode: str = "agent",
    use_rerank: bool = False,
    user_id: str = "",
):
    """Criar um Langfuse CallbackHandler para uma única solicitação.

    Args:
        namespace: Namespace do KB.
        query: Consulta do usuário (truncada nos metadados).
        mode: Modo de operação (agent, simple, evaluate, interpret_image).
        use_rerank: Se reranking está ativo.
        user_id: Login do usuário autenticado (propagado ao Langfuse).

    Returns (handler, config_dict) onde config_dict pode ser mesclado em
    LangChain's config. Returns (None, {}) se o rastreamento estiver desativado.
    """
    _ensure_init()
    if not _enabled:
        return None, {}

    try:
        try:
            from langfuse.langchain import CallbackHandler  # v3
        except ImportError:
            from langfuse.callback import CallbackHandler   # v2

        # CORREÇÃO: Handler com contexto completo
        handler_kwargs = {}
        if user_id:
            handler_kwargs["user_id"] = user_id
            handler_kwargs["session_id"] = f"{user_id}_{namespace}"
        
        handler_kwargs["metadata"] = {
            "namespace": namespace,
            "query": query[:200] if query else "",
            "mode": mode,
            "use_rerank": use_rerank,
        }
        
        handler = CallbackHandler(**handler_kwargs)

        # Tags e metadados para config do LangChain
        tags = [f"ns:{namespace}", f"mode:{mode}"]
        if user_id:
            tags.append(f"user:{user_id}")

        metadata = {
            "namespace": namespace,
            "query": query[:200] if query else "",
            "mode": mode,
            "use_rerank": use_rerank,
            "user_id": user_id or "nao.informado"
        }

        config = {
            "callbacks": [handler],
            "metadata": {
                "langfuse_tags": tags,
                "langfuse_metadata": metadata,
            },
        }
        return handler, config
    except Exception as e:
        log.warning(f"Langfuse handler creation failed ({e})")
        return None, {}


def get_langfuse_client():
    """Retorna o singleton do cliente Langfuse ou None."""
    _ensure_init()
    if not _enabled:
        return None
    try:
        from langfuse import Langfuse
        
        host = os.environ.get("LANGFUSE_BASE_URL", os.environ.get("LANGFUSE_HOST", "https://us.cloud.langfuse.com"))
        return Langfuse(
            public_key=os.environ.get("LANGFUSE_PUBLIC_KEY"),
            secret_key=os.environ.get("LANGFUSE_SECRET_KEY"),
            host=host,
        )
    except Exception:
        return None


def flush():
    """Eventos pendentes de descarga do Langfuse (call on shutdown)."""
    client = get_langfuse_client()
    if client:
        try:
            client.flush()
        except Exception:
            pass
