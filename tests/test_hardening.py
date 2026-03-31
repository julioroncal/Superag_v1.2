
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def reload_module(name: str):
    if name in sys.modules:
        del sys.modules[name]
    return importlib.import_module(name)


def test_settings_are_lazy_for_auth_only(monkeypatch):
    monkeypatch.chdir(PROJECT_ROOT)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)

    config = reload_module("app.config")
    settings = config.Settings(
        pinecone_api_key="",
        azure_openai_api_key="",
        azure_openai_endpoint="",
    )
    assert settings.app_port == 8000
    with pytest.raises(ValueError):
        settings.validate_retrieval_stack()


def test_api_key_verification_accepts_authenticated_session(monkeypatch):
    from starlette.requests import Request
    import asyncio

    auth = reload_module("app.auth")
    auth._get_auth_settings.cache_clear()
    monkeypatch.setattr(auth, "_get_auth_settings", lambda: {"api_key_hash": "deadbeef", "api_key_salt": "salt", "allow_unauthenticated_api": False, "app_env": "prod"})

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/health",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "state": {"user": {"login": "julio"}},
    }
    request = Request(scope)
    asyncio.run(auth.verify_api_key(request))


def test_api_key_verification_rejects_missing_header(monkeypatch):
    from starlette.requests import Request
    import asyncio
    from fastapi import HTTPException

    auth = reload_module("app.auth")
    monkeypatch.setattr(auth, "_get_auth_settings", lambda: {"api_key_hash": "deadbeef", "api_key_salt": "salt", "allow_unauthenticated_api": False, "app_env": "prod"})

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/health",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "state": {},
    }
    request = Request(scope)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(auth.verify_api_key(request))
    assert exc.value.status_code == 401


def test_private_host_resolution_is_blocked(monkeypatch):
    loaders = reload_module("app.services.loaders")

    def fake_getaddrinfo(host, *args, **kwargs):
        return [(None, None, None, None, ("10.0.0.5", 0))]

    monkeypatch.setattr(loaders.socket, "getaddrinfo", fake_getaddrinfo)

    with pytest.raises(ValueError):
        loaders._validate_public_url("https://example.com/resource")


def test_safe_redirect_chain(monkeypatch):
    loaders = reload_module("app.services.loaders")

    class FakeResponse:
        def __init__(self, status_code=200, headers=None, url="https://example.com/final", content=b"<html><title>Ok</title><body>Hello</body></html>"):
            self.status_code = status_code
            self.headers = headers or {}
            self.url = url
            self.content = content
            self.encoding = "utf-8"

        @property
        def is_redirect(self):
            return self.status_code in {301, 302, 303, 307, 308}

        @property
        def is_permanent_redirect(self):
            return self.status_code in {301, 308}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError("bad status")

    calls = []

    def fake_getaddrinfo(host, *args, **kwargs):
        return [(None, None, None, None, ("93.184.216.34", 0))]

    def fake_get(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            return FakeResponse(status_code=302, headers={"location": "/final"}, url=url)
        return FakeResponse(status_code=200, url=url)

    monkeypatch.setattr(loaders.socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(loaders.requests, "get", fake_get)

    response = loaders._http_get_public("https://example.com/start", timeout=5)
    assert response.status_code == 200
    assert calls == ["https://example.com/start", "https://example.com/final"]


def test_workspace_project_pinning_and_chat_namespace_inheritance(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WORKSPACE_STATE_PATH", str(tmp_path / "workspace_state.json"))
    monkeypatch.setenv("SESSION_STATE_PATH", str(tmp_path / "conversation_state.json"))

    config = reload_module("app.config")
    config.get_settings.cache_clear()
    ws = reload_module("app.services.workspace_store")

    project = ws.create_project("Julio", "Projeto A", namespace="telecom")
    chat = ws.create_chat("Julio", "Novo chat", namespace="default", project_id=project["id"])
    assert chat["namespace"] == "telecom"

    project_b = ws.create_project("Julio", "Projeto B", namespace="financeiro")
    ws.update_project("Julio", project_b["id"], pinned=True)

    overview = ws.list_workspace_overview("Julio")
    assert overview["projects"][0]["id"] == project_b["id"]
