from types import SimpleNamespace

import app.providers.llm.router as router


class CaptureFallback:
    def __init__(self, primary, fallback):
        self.primary = primary
        self.fallback = fallback


def _settings(**overrides):
    base = {
        "azure_openai_endpoint": "",
        "azure_openai_api_key": "",
        "llm_subcall_provider": "",
        "llm_judge_provider": "",
        "oss20b_url": "",
        "openai_model": "gpt-4o-mini",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_azure_ready_depends_on_endpoint_and_api_key(monkeypatch):
    monkeypatch.setattr(router, "get_settings", lambda: _settings())
    assert router._azure_ready() is False

    monkeypatch.setattr(
        router,
        "get_settings",
        lambda: _settings(azure_openai_endpoint="https://aoai.local", azure_openai_api_key="key"),
    )
    assert router._azure_ready() is True


def test_get_subcall_llm_defaults_to_openai_with_azure_fallback(monkeypatch):
    monkeypatch.setattr(
        router,
        "get_settings",
        lambda: _settings(
            llm_subcall_provider="",
            azure_openai_endpoint="https://aoai.local",
            azure_openai_api_key="key",
            openai_model="gpt-4o-mini",
        ),
    )
    monkeypatch.setattr(router, "FallbackLLM", CaptureFallback)
    monkeypatch.setattr(router, "OpenAIChatClient", lambda model: ("openai", model))
    monkeypatch.setattr(router, "AzureGPT4oClient", lambda: ("azure",))
    monkeypatch.setattr(router, "OCIGPTOSS20BClient", lambda: ("oss20b",))
    monkeypatch.setattr(router, "GPTOSS120BClient", lambda: ("oss120b",))

    result = router.get_subcall_llm()

    assert result.primary == ("openai", "gpt-4o-mini")
    assert result.fallback == ("azure",)


def test_get_subcall_llm_uses_oss20b_primary_and_openai_fallback_when_no_azure(monkeypatch):
    monkeypatch.setattr(
        router,
        "get_settings",
        lambda: _settings(llm_subcall_provider="oss20b_http", openai_model="gpt-4o-mini"),
    )
    monkeypatch.setattr(router, "FallbackLLM", CaptureFallback)
    monkeypatch.setattr(router, "OpenAIChatClient", lambda model: ("openai", model))
    monkeypatch.setattr(router, "AzureGPT4oClient", lambda: ("azure",))
    monkeypatch.setattr(router, "OCIGPTOSS20BClient", lambda: ("oss20b",))
    monkeypatch.setattr(router, "GPTOSS120BClient", lambda: ("oss120b",))

    result = router.get_subcall_llm()

    assert result.primary == ("oss20b",)
    assert result.fallback == ("openai", "gpt-4o-mini")


def test_get_judge_llm_uses_oss120b_primary(monkeypatch):
    monkeypatch.setattr(
        router,
        "get_settings",
        lambda: _settings(llm_judge_provider="oss120b_http", openai_model="gpt-4o-mini"),
    )
    monkeypatch.setattr(router, "FallbackLLM", CaptureFallback)
    monkeypatch.setattr(router, "OpenAIChatClient", lambda model: ("openai", model))
    monkeypatch.setattr(router, "AzureGPT4oClient", lambda: ("azure",))
    monkeypatch.setattr(router, "OCIGPTOSS20BClient", lambda: ("oss20b",))
    monkeypatch.setattr(router, "GPTOSS120BClient", lambda: ("oss120b",))

    result = router.get_judge_llm()

    assert result.primary == ("oss120b",)
    assert result.fallback == ("openai", "gpt-4o-mini")


def test_get_judge_llm_prefers_azure_fallback_when_available(monkeypatch):
    monkeypatch.setattr(
        router,
        "get_settings",
        lambda: _settings(
            llm_judge_provider="oss20b_http",
            azure_openai_endpoint="https://aoai.local",
            azure_openai_api_key="key",
            openai_model="gpt-4o-mini",
        ),
    )
    monkeypatch.setattr(router, "FallbackLLM", CaptureFallback)
    monkeypatch.setattr(router, "OpenAIChatClient", lambda model: ("openai", model))
    monkeypatch.setattr(router, "AzureGPT4oClient", lambda: ("azure",))
    monkeypatch.setattr(router, "OCIGPTOSS20BClient", lambda: ("oss20b",))
    monkeypatch.setattr(router, "GPTOSS120BClient", lambda: ("oss120b",))

    result = router.get_judge_llm()

    assert result.primary == ("oss20b",)
    assert result.fallback == ("azure",)
