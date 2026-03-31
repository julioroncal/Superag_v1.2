from types import SimpleNamespace

import pytest
from fastapi import HTTPException, Response, status

import app.api.auth_routes as auth_routes


class DummyUser:
    def __init__(self, login="julio", user_type="user", profile_description=""):
        self.login = login
        self.user_type = user_type
        self.profile_description = profile_description

    def model_dump(self):
        return {
            "login": self.login,
            "user_type": self.user_type,
            "profile_description": self.profile_description,
        }


def _request(cookies=None, host="127.0.0.1"):
    return SimpleNamespace(
        cookies=cookies or {},
        client=SimpleNamespace(host=host),
    )


def _settings(**overrides):
    base = {
        "session_cookie_secure": False,
        "app_env": "dev",
        "bootstrap_admin_token": "",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_get_session_cookie_name_switches_with_secure_flag(monkeypatch):
    monkeypatch.setattr(auth_routes, "get_settings", lambda: _settings(session_cookie_secure=False))
    assert auth_routes.get_session_cookie_name() == "superag_session"

    monkeypatch.setattr(auth_routes, "get_settings", lambda: _settings(session_cookie_secure=True))
    assert auth_routes.get_session_cookie_name() == "__Host-superag_session"


@pytest.mark.asyncio
async def test_check_auth_reports_bootstrap_required_when_no_users(monkeypatch):
    monkeypatch.setattr(auth_routes, "count_users", lambda: 0)
    monkeypatch.setattr(auth_routes, "validate_session", lambda token: None)
    monkeypatch.setattr(auth_routes, "get_settings", lambda: _settings())

    result = await auth_routes.check_auth(_request())

    assert result["authenticated"] is False
    assert result["has_users"] is False
    assert result["bootstrap_required"] is True
    assert result["user"] is None


@pytest.mark.asyncio
async def test_bootstrap_rejects_when_users_already_exist(monkeypatch):
    monkeypatch.setattr(auth_routes, "get_settings", lambda: _settings())
    monkeypatch.setattr(auth_routes, "count_users", lambda: 2)

    with pytest.raises(HTTPException) as exc:
        await auth_routes.bootstrap(
            auth_routes.BootstrapRequest(login="admin", password="12345678", bootstrap_token="")
        )

    assert exc.value.status_code == status.HTTP_409_CONFLICT
    assert "Bootstrap já concluído" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_bootstrap_requires_token_in_prod(monkeypatch):
    monkeypatch.setattr(
        auth_routes,
        "get_settings",
        lambda: _settings(app_env="prod", bootstrap_admin_token=""),
    )
    monkeypatch.setattr(auth_routes, "count_users", lambda: 0)

    with pytest.raises(HTTPException) as exc:
        await auth_routes.bootstrap(
            auth_routes.BootstrapRequest(login="admin", password="12345678", bootstrap_token="")
        )

    assert exc.value.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert "bootstrap_admin_token" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_login_rate_limited_returns_429(monkeypatch):
    monkeypatch.setattr(auth_routes, "is_login_rate_limited", lambda client_id: True)
    monkeypatch.setattr(auth_routes, "count_users", lambda: 1)

    with pytest.raises(HTTPException) as exc:
        await auth_routes.login(
            auth_routes.LoginRequest(login="julio", password="secret"),
            _request(host="10.0.0.2"),
            Response(),
        )

    assert exc.value.status_code == status.HTTP_429_TOO_MANY_REQUESTS


@pytest.mark.asyncio
async def test_login_without_users_records_failure_and_hides_bootstrap_state(monkeypatch):
    failures = []

    monkeypatch.setattr(auth_routes, "is_login_rate_limited", lambda client_id: False)
    monkeypatch.setattr(auth_routes, "count_users", lambda: 0)
    monkeypatch.setattr(auth_routes, "record_login_failure", lambda client_id: failures.append(client_id))

    with pytest.raises(HTTPException) as exc:
        await auth_routes.login(
            auth_routes.LoginRequest(login="julio", password="secret"),
            _request(host="10.1.1.1"),
            Response(),
        )

    assert exc.value.status_code == status.HTTP_401_UNAUTHORIZED
    assert "Login ou senha inválidos" in str(exc.value.detail)
    assert failures == ["10.1.1.1::julio"]


@pytest.mark.asyncio
async def test_login_success_sets_cookie_invalidates_old_token_and_clears_failures(monkeypatch):
    cleared = []
    invalidated = []

    monkeypatch.setattr(auth_routes, "get_settings", lambda: _settings(session_cookie_secure=False))
    monkeypatch.setattr(auth_routes, "is_login_rate_limited", lambda client_id: False)
    monkeypatch.setattr(auth_routes, "count_users", lambda: 2)
    monkeypatch.setattr(auth_routes, "authenticate", lambda login, password: "new-token")
    monkeypatch.setattr(auth_routes, "clear_login_failures", lambda client_id: cleared.append(client_id))
    monkeypatch.setattr(auth_routes, "invalidate_session", lambda token: invalidated.append(token))
    monkeypatch.setattr(auth_routes, "validate_session", lambda token: DummyUser(login="julio", user_type="admin"))

    response = Response()
    result = await auth_routes.login(
        auth_routes.LoginRequest(login="julio", password="secret"),
        _request(cookies={"superag_session": "old-token"}, host="10.9.0.1"),
        response,
    )

    assert result["status"] == "ok"
    assert result["user"]["login"] == "julio"
    assert cleared == ["10.9.0.1::julio"]
    assert invalidated == ["old-token"]
    assert "superag_session=new-token" in response.headers["set-cookie"]


@pytest.mark.asyncio
async def test_logout_invalidates_session_and_clears_cookie(monkeypatch):
    invalidated = []

    monkeypatch.setattr(auth_routes, "get_settings", lambda: _settings())
    monkeypatch.setattr(auth_routes, "invalidate_session", lambda token: invalidated.append(token))

    response = Response()
    result = await auth_routes.logout(_request(cookies={"superag_session": "tok-1"}), response)

    assert result == {"status": "ok"}
    assert invalidated == ["tok-1"]
    assert "superag_session=" in response.headers["set-cookie"]


@pytest.mark.asyncio
async def test_me_requires_authentication(monkeypatch):
    monkeypatch.setattr(auth_routes, "validate_session", lambda token: None)

    with pytest.raises(HTTPException) as exc:
        await auth_routes.me(_request())

    assert exc.value.status_code == status.HTTP_401_UNAUTHORIZED


@pytest.mark.asyncio
async def test_create_user_conflict_returns_409(monkeypatch):
    monkeypatch.setattr(auth_routes, "_require_admin", lambda request: DummyUser(login="admin", user_type="admin"))
    monkeypatch.setattr(auth_routes, "get_user", lambda login: DummyUser(login=login, user_type="user"))

    with pytest.raises(HTTPException) as exc:
        await auth_routes.create_user_endpoint(
            auth_routes.CreateUserRequest(login="alice", password="12345678", user_type="user"),
            _request(),
        )

    assert exc.value.status_code == status.HTTP_409_CONFLICT
    assert "já existe" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_update_user_prevents_demoting_last_admin(monkeypatch):
    monkeypatch.setattr(auth_routes, "_require_admin", lambda request: DummyUser(login="root", user_type="admin"))
    monkeypatch.setattr(auth_routes, "get_user", lambda login: DummyUser(login=login, user_type="admin"))
    monkeypatch.setattr(auth_routes, "list_users", lambda: [DummyUser(login="root", user_type="admin")])

    with pytest.raises(HTTPException) as exc:
        await auth_routes.update_user_endpoint(
            "root",
            auth_routes.UpdateUserRequest(user_type="user"),
            _request(),
        )

    assert exc.value.status_code == status.HTTP_400_BAD_REQUEST
    assert "último administrador" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_delete_user_prevents_deleting_self(monkeypatch):
    monkeypatch.setattr(auth_routes, "_require_admin", lambda request: DummyUser(login="julio", user_type="admin"))

    with pytest.raises(HTTPException) as exc:
        await auth_routes.delete_user_endpoint("julio", _request())

    assert exc.value.status_code == status.HTTP_400_BAD_REQUEST
    assert "excluir a si mesmo" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_password_change_success_invalidates_current_session(monkeypatch):
    invalidated = []

    monkeypatch.setattr(auth_routes, "get_settings", lambda: _settings())
    monkeypatch.setattr(auth_routes, "_require_auth", lambda request: DummyUser(login="julio", user_type="user"))
    monkeypatch.setattr(auth_routes, "change_password", lambda login, old, new: True)
    monkeypatch.setattr(auth_routes, "invalidate_session", lambda token: invalidated.append(token))

    response = Response()
    result = await auth_routes.password_change(
        auth_routes.ChangePasswordRequest(old_password="oldpass", new_password="newpassword"),
        _request(cookies={"superag_session": "tok-22"}),
        response,
    )

    assert result["status"] == "updated"
    assert "Faça login novamente" in result["message"]
    assert invalidated == ["tok-22"]
    assert "superag_session=" in response.headers["set-cookie"]
