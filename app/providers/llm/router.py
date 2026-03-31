"""
LLM Router - Seleciona OSS como primário, Azure como fallback
"""

from __future__ import annotations

from app.config import get_settings
from .base import LLMClient
from .fallback import FallbackLLM


def _get_observability():
    try:
        from app.services.observability import emit_event
        return emit_event
    except ImportError:
        return lambda *args, **kwargs: None


def _azure_ready() -> bool:
    s = get_settings()
    return bool(s.azure_openai_endpoint and s.azure_openai_api_key)


def _oss_url_configured(provider: str) -> bool:
    s = get_settings()
    if provider == "oss20b_http":
        return bool(getattr(s, "oss20b_url", None))
    if provider == "oss120b_http":
        return bool(getattr(s, "oss120b_url", None))
    return False


def get_subcall_llm() -> LLMClient:
    """LLM para subcalls: OSS-120B primário, Azure fallback."""
    emit_event = _get_observability()
    s = get_settings()
    provider = (getattr(s, "llm_subcall_provider", "") or "").strip().lower()
    
    # Importar lazily
    from .oss120b import GPTOSS120BClient
    from .oci_oss20b import OCIGPTOSS20BClient
    from .azure_openai import AzureGPT4oClient
    
    if provider == "oss120b_http" and _oss_url_configured("oss120b_http"):
        primary = GPTOSS120BClient()
        primary_name = "gpt-oss-120b"
    elif provider == "oss20b_http" and _oss_url_configured("oss20b_http"):
        primary = OCIGPTOSS20BClient()
        primary_name = "gpt-oss-20b"
    elif _azure_ready():
        primary = AzureGPT4oClient()
        primary_name = "gpt-4o"
    else:
        primary = AzureGPT4oClient()
        primary_name = "gpt-4o"
    
    emit_event("llm.router.select", role="subcall", provider=primary_name)
    
    # Fallback
    if _azure_ready() and "oss" in primary_name:
        fallback = AzureGPT4oClient()
    elif _oss_url_configured("oss120b_http"):
        fallback = GPTOSS120BClient()
    else:
        fallback = primary
    
    return FallbackLLM(primary, fallback, role="subcall")


def get_judge_llm() -> LLMClient:
    """LLM para judge: OSS-20B primário, Azure fallback."""
    emit_event = _get_observability()
    s = get_settings()
    provider = (getattr(s, "llm_judge_provider", "") or "").strip().lower()
    
    from .oss120b import GPTOSS120BClient
    from .oci_oss20b import OCIGPTOSS20BClient
    from .azure_openai import AzureGPT4oClient
    
    if provider == "oss20b_http" and _oss_url_configured("oss20b_http"):
        primary = OCIGPTOSS20BClient()
        primary_name = "gpt-oss-20b"
    elif provider == "oss120b_http" and _oss_url_configured("oss120b_http"):
        primary = GPTOSS120BClient()
        primary_name = "gpt-oss-120b"
    elif _azure_ready():
        primary = AzureGPT4oClient()
        primary_name = "gpt-4o"
    else:
        primary = AzureGPT4oClient()
        primary_name = "gpt-4o"
    
    emit_event("llm.router.select", role="judge", provider=primary_name)
    
    if _azure_ready() and "oss" in primary_name:
        fallback = AzureGPT4oClient()
    elif _oss_url_configured("oss20b_http"):
        fallback = OCIGPTOSS20BClient()
    else:
        fallback = primary
    
    return FallbackLLM(primary, fallback, role="judge")
