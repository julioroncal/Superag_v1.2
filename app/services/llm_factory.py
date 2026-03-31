"""
LLM Factory - COM SUPORTE OSS COMO PROVIDER PRINCIPAL
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import get_settings
from app.services.observability import emit_event


def current_provider_label() -> str:
    settings = get_settings()
    # Verificar se LLM_PROVIDER é OSS
    llm_provider = getattr(settings, 'llm_provider', '').lower()
    if llm_provider in ("oss120b_http", "oss20b_http"):
        return _normalize_provider_name(llm_provider)
    return "azure" if settings.use_azure_openai else "openai"


def current_chat_target(model: str | None = None) -> str:
    settings = get_settings()
    if settings.use_azure_openai:
        return model or settings.azure_openai_chat_deployment
    return model or settings.effective_chat_model


def _normalize_provider_name(provider: str) -> str:
    """Normaliza nome do provider para exibição consistente."""
    provider_lower = provider.lower()
    if "120b" in provider_lower:
        return "gpt-oss-120b"
    elif "20b" in provider_lower:
        return "gpt-oss-20b"
    return provider


def _emit_factory_event(role: str, provider: str, target: str, temperature: float, seed: int | None) -> None:
    # Normalizar nome do provider para consistência nos traces
    normalized_provider = _normalize_provider_name(provider)
    normalized_target = _normalize_provider_name(target)
    emit_event("llm.factory", role=role, provider=normalized_provider, model_target=normalized_target, temperature=temperature, seed=seed)


def _oss_url_available(provider: str) -> bool:
    settings = get_settings()
    if provider == "oss120b_http":
        return bool(settings.oss120b_url)
    if provider == "oss20b_http":
        return bool(settings.oss20b_url)
    return False


def _should_use_oss(role: str) -> tuple[bool, str]:
    """
    Verifica se deve usar OSS para esta role.
    MODIFICADO: Agora verifica também LLM_PROVIDER principal!
    """
    settings = get_settings()
    
    # ═══════════════════════════════════════════════════════════════════
    # NOVO: Verificar se LLM_PROVIDER principal é OSS
    # ═══════════════════════════════════════════════════════════════════
    llm_provider = getattr(settings, 'llm_provider', '').lower()
    if llm_provider in ("oss120b_http", "oss20b_http"):
        if _oss_url_available(llm_provider):
            return True, llm_provider
    # ═══════════════════════════════════════════════════════════════════
    
    subcall_roles = {"subcall", "rerank", "chat", "summary"}
    judge_roles = {"judge", "verifier"}
    
    if role in subcall_roles:
        provider = (settings.llm_subcall_provider or "").strip().lower()
        if provider in {"oss120b_http", "oss20b_http"} and _oss_url_available(provider):
            return True, provider
    
    if role in judge_roles:
        provider = (settings.llm_judge_provider or "").strip().lower()
        if provider in {"oss120b_http", "oss20b_http"} and _oss_url_available(provider):
            return True, provider
    
    return False, ""


def _create_azure_llm(temperature: float, max_tokens: int | None, seed: int | None) -> BaseChatModel:
    from langchain_openai import AzureChatOpenAI
    settings = get_settings()
    kwargs = {"temperature": temperature}
    if seed is not None:
        kwargs["seed"] = seed
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return AzureChatOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        azure_deployment=settings.azure_openai_chat_deployment,
        **kwargs,
    )


def _create_oss_with_fallback(oss_provider: str, role: str, temperature: float, max_tokens: int) -> BaseChatModel:
    """
    Cria LLM OSS com fallback para Azure.
    Tenta importar de múltiplos locais para compatibilidade.
    """
    # Tentar importar de diferentes locais
    create_oss_120b = None
    create_oss_20b = None
    
    try:
        from app.services.oss_langchain import create_oss_120b, create_oss_20b
    except ImportError:
        try:
            from app.services.oss_langchain_backup import create_oss_120b, create_oss_20b
        except ImportError:
            # Criar inline se não existir
            pass
    
    # Se não conseguiu importar, criar inline
    if create_oss_120b is None:
        from app.services.oss_main_provider import get_oss_main_llm
        primary = get_oss_main_llm(provider=oss_provider, temperature=temperature, max_tokens=max_tokens)
        primary_name = "gpt-oss-120b" if "120b" in oss_provider else "gpt-oss-20b"
    else:
        if oss_provider == "oss120b_http":
            primary = create_oss_120b(role=role, temperature=temperature, max_tokens=max_tokens)
            primary_name = "gpt-oss-120b"
        else:
            primary = create_oss_20b(role=role, temperature=temperature, max_tokens=max_tokens)
            primary_name = "gpt-oss-20b"
    
    # Criar fallback
    try:
        from app.services.fallback_langchain_backup import create_fallback_llm
        fallback = _create_azure_llm(temperature=temperature, max_tokens=max_tokens, seed=None)
        fallback_name = "azure/gpt-4o"
        emit_event("llm.factory.oss_with_fallback", role=role, primary=primary_name, fallback=fallback_name)
        return create_fallback_llm(
            primary=primary,
            fallback=fallback,
            role=role,
            primary_name=primary_name,
            fallback_name=fallback_name,
        )
    except ImportError:
        # Sem fallback wrapper, retornar só o primary
        emit_event("llm.factory.oss_primary", role=role, primary=primary_name)
        return primary


def make_chat_llm(
    temperature: float = 0.7,
    seed: int | None = None,
    model: str | None = None,
    *,
    role: str = "chat",
    max_tokens: int | None = None,
) -> BaseChatModel:
    settings = get_settings().validate_llm_config()
    use_oss, oss_provider = _should_use_oss(role)
    
    if use_oss:
        _emit_factory_event(role, oss_provider, oss_provider, temperature, seed)
        return _create_oss_with_fallback(oss_provider, role, temperature, max_tokens or 2048)
    
    provider = current_provider_label()
    target = current_chat_target(model)
    _emit_factory_event(role, provider, target, temperature, seed)
    
    kwargs: dict[str, Any] = {"temperature": temperature}
    if seed is not None:
        kwargs["seed"] = seed
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    if settings.use_azure_openai:
        from langchain_openai import AzureChatOpenAI
        return AzureChatOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_deployment=target,
            **kwargs,
        )

    from langchain_openai import ChatOpenAI
    chat_kwargs: dict[str, Any] = {"model": target, "api_key": settings.openai_api_key, **kwargs}
    if settings.openai_base_url:
        chat_kwargs["base_url"] = settings.openai_base_url
    return ChatOpenAI(**chat_kwargs)


def make_judge_llm(temperature: float = 0.0, seed: int | None = 42):
    return make_chat_llm(temperature=temperature, seed=seed, role="judge")


def make_verifier_llm(temperature: float = 0.0, seed: int | None = 42):
    return make_chat_llm(temperature=temperature, seed=seed, role="verifier")


def make_summary_llm(temperature: float = 0.2):
    return make_chat_llm(temperature=temperature, role="summary")


def make_rerank_llm(temperature: float = 0.0, seed: int | None = 42):
    return make_chat_llm(temperature=temperature, seed=seed, role="reranker")
