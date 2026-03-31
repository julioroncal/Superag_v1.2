from types import SimpleNamespace
import sys

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

import app.main as main


def _build_app():
    app = FastAPI()
    app.add_middleware(main.SessionAuthMiddleware)

    @app.get("/auth/check")
    async def auth_check():
        return {"ok": True}

    @app.get("/api/ping")
    async def api_ping(request: Request):
        user = getattr(getattr(request.state, "user", None), "login", None)
        return {"ok": True, "user": user}

    @app.get("/")
    async def root(request: Request):
        user = getattr(getattr(request.state, "user", None), "login", None)
        return {"ok": True, "user": user}

    return app


def test_public_path_bypasses_auth(monkeypatch):
    monkeypatch.setattr(main, "validate_session", lambda token: None)
    client = TestClient(_build_app())
    response = client.get("/auth/check")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_api_request_with_x_api_key_bypasses_session(monkeypatch):
    monkeypatch.setattr(main, "validate_session", lambda token: None)
    client = TestClient(_build_app())
    response = client.get("/api/ping", headers={"x-api-key": "dummy"})
    assert response.status_code == 200
    assert response.json()["ok"] is True


def test_api_request_without_session_returns_401(monkeypatch):
    monkeypatch.setattr(main, "validate_session", lambda token: None)
    client = TestClient(_build_app())
    response = client.get("/api/ping")
    assert response.status_code == 401
    assert "Sessão expirada" in response.json()["detail"]


def test_browser_navigation_without_session_redirects_to_login(monkeypatch):
    monkeypatch.setattr(main, "validate_session", lambda token: None)
    client = TestClient(_build_app())
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["location"] == "/login"


def test_valid_session_attaches_user_to_request_state(monkeypatch):
    monkeypatch.setattr(main, "validate_session", lambda token: SimpleNamespace(login="julio"))
    client = TestClient(_build_app())
    response = client.get("/", cookies={main.SESSION_COOKIE: "token-ok"})
    assert response.status_code == 200
    assert response.json()["user"] == "julio"


@pytest.mark.asyncio
async def test_lifespan_initializes_feedback_store_and_flushes(monkeypatch):
    calls = []

    tracing_mod = SimpleNamespace(
        is_enabled=lambda: True,
        flush=lambda: calls.append("flush"),
    )
    feedback_mod = SimpleNamespace(
        init_store=lambda: calls.append("init"),
    )

    monkeypatch.setitem(sys.modules, "app.services.tracing", tracing_mod)
    monkeypatch.setitem(sys.modules, "app.services.response_feedback_store", feedback_mod)

    async with main.lifespan(main.app):
        assert calls == ["init"]

    assert calls == ["init", "flush"]


@pytest.mark.asyncio
async def test_static_entrypoints_point_to_expected_files(tmp_path, monkeypatch):
    (tmp_path / "login.html").write_text("<html>login</html>", encoding="utf-8")
    (tmp_path / "default.html").write_text("<html>home</html>", encoding="utf-8")
    monkeypatch.setattr(main, "STATIC_DIR", tmp_path)

    login_response = await main.serve_login()
    frontend_response = await main.serve_frontend()

    assert str(login_response.path).endswith("login.html")
    assert str(frontend_response.path).endswith("default.html")
