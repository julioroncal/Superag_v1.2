import sys
from types import ModuleType, SimpleNamespace

import app.services.llm_factory_backup as factory


class FakeAzureChatOpenAI:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeChatOpenAI:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _settings(**overrides):
    base = {
        "use_azure_openai": False,
        "azure_openai_chat_deployment": "gpt4o-azure",
        "effective_chat_model": "gpt-4o-mini",
        "azure_openai_endpoint": "https://aoai.local",
        "azure_openai_api_key": "az-key",
        "azure_openai_api_version": "2024-02-15-preview",
        "openai_api_key": "oa-key",
        "openai_base_url": "",
    }
    base.update(overrides)
    cfg = SimpleNamespace(**base)
    cfg.validate_llm_config = lambda: cfg
    return cfg


def _install_langchain_openai():
    mod = ModuleType("langchain_openai")
    mod.AzureChatOpenAI = FakeAzureChatOpenAI
    mod.ChatOpenAI = FakeChatOpenAI
    sys.modules["langchain_openai"] = mod


def test_current_provider_label_and_chat_target(monkeypatch):
    monkeypatch.setattr(factory, "get_settings", lambda: _settings(use_azure_openai=False))
    assert factory.current_provider_label() == "openai"
    assert factory.current_chat_target() == "gpt-4o-mini"
    assert factory.current_chat_target("custom-model") == "custom-model"

    monkeypatch.setattr(factory, "get_settings", lambda: _settings(use_azure_openai=True))
    assert factory.current_provider_label() == "azure"
    assert factory.current_chat_target() == "gpt4o-azure"
    assert factory.current_chat_target("override-deploy") == "override-deploy"


def test_make_chat_llm_builds_azure_client_and_emits_event(monkeypatch):
    _install_langchain_openai()
    events = []

    monkeypatch.setattr(factory, "get_settings", lambda: _settings(use_azure_openai=True))
    monkeypatch.setattr(factory, "emit_event", lambda event, **fields: events.append((event, fields)))

    client = factory.make_chat_llm(
        temperature=0.2,
        seed=7,
        max_tokens=256,
        role="judge",
    )

    assert isinstance(client, FakeAzureChatOpenAI)
    assert client.kwargs["azure_endpoint"] == "https://aoai.local"
    assert client.kwargs["api_key"] == "az-key"
    assert client.kwargs["api_version"] == "2024-02-15-preview"
    assert client.kwargs["azure_deployment"] == "gpt4o-azure"
    assert client.kwargs["temperature"] == 0.2
    assert client.kwargs["seed"] == 7
    assert client.kwargs["max_tokens"] == 256

    assert events == [
        (
            "llm.factory",
            {
                "role": "judge",
                "provider": "azure",
                "model_target": "gpt4o-azure",
                "temperature": 0.2,
                "seed": 7,
            },
        )
    ]


def test_make_chat_llm_builds_openai_client_and_respects_base_url(monkeypatch):
    _install_langchain_openai()
    events = []

    monkeypatch.setattr(
        factory,
        "get_settings",
        lambda: _settings(use_azure_openai=False, openai_base_url="https://proxy.local/v1"),
    )
    monkeypatch.setattr(factory, "emit_event", lambda event, **fields: events.append((event, fields)))

    client = factory.make_chat_llm(
        temperature=0.6,
        seed=None,
        model="gpt-custom",
        role="summary",
    )

    assert isinstance(client, FakeChatOpenAI)
    assert client.kwargs["model"] == "gpt-custom"
    assert client.kwargs["api_key"] == "oa-key"
    assert client.kwargs["temperature"] == 0.6
    assert client.kwargs["base_url"] == "https://proxy.local/v1"
    assert "seed" not in client.kwargs

    assert events == [
        (
            "llm.factory",
            {
                "role": "summary",
                "provider": "openai",
                "model_target": "gpt-custom",
                "temperature": 0.6,
                "seed": None,
            },
        )
    ]


def test_role_specific_wrappers_delegate_expected_defaults(monkeypatch):
    calls = []

    monkeypatch.setattr(
        factory,
        "make_chat_llm",
        lambda **kwargs: calls.append(kwargs) or ("ok", kwargs),
    )

    factory.make_judge_llm()
    factory.make_verifier_llm()
    factory.make_summary_llm()
    factory.make_rerank_llm()

    assert calls == [
        {"temperature": 0.0, "seed": 42, "role": "judge"},
        {"temperature": 0.0, "seed": 42, "role": "verifier"},
        {"temperature": 0.2, "role": "summary"},
        {"temperature": 0.0, "seed": 42, "role": "reranker"},
    ]
