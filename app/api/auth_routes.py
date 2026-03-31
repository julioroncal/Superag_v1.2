"""Authentication & user management routes with Biometric support.

Production-oriented version compatible with the current user_store contract.
Includes facial biometric authentication endpoints.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from app.config import get_settings
from app.services.user_store import (
    User,
    authenticate,
    bootstrap_admin,
    change_password,
    clear_login_failures,
    count_users,
    create_user,
    delete_user,
    get_user,
    invalidate_session,
    is_login_rate_limited,
    list_users,
    record_login_failure,
    update_user,
    validate_session,
)

# Import biometric store
try:
    from app.services.biometric_store import (
        create_preauth_token,
        validate_preauth_token,
        consume_preauth_token,
        generate_challenge,
        get_challenge,
        delete_challenge,
        enroll_biometric,
        verify_biometric,
        get_biometric_settings,
        is_enrolled,
        delete_biometric,
    )
    BIOMETRIC_AVAILABLE = True
except ImportError:
    BIOMETRIC_AVAILABLE = False

router = APIRouter(prefix="/auth", tags=["auth"])


# -----------------------------------------------------------------------------
# Cookie / session helpers
# -----------------------------------------------------------------------------

def get_session_cookie_name() -> str:
    settings = get_settings()
    return "__Host-superag_session" if bool(settings.session_cookie_secure) else "superag_session"


SESSION_COOKIE = get_session_cookie_name()


def _client_id(request: Request | None, login: str) -> str:
    host = request.client.host if request and request.client else "unknown"
    return f"{host}::{(login or '').strip().lower()}"


def _session_token_from_request(request: Request) -> str:
    return request.cookies.get(get_session_cookie_name(), "")


def _get_session_user(request: Request) -> Optional[User]:
    token = _session_token_from_request(request)
    if not token:
        return None
    return validate_session(token)


def _require_auth(request: Request) -> User:
    user = _get_session_user(request)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Não autenticado",
        )
    return user


def _require_admin(request: Request) -> User:
    user = _require_auth(request)
    if user.user_type != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Acesso restrito a administradores",
        )
    return user


def _set_session_cookie(response: Response, token: str) -> None:
    settings = get_settings()
    response.set_cookie(
        key=get_session_cookie_name(),
        value=token,
        httponly=True,
        secure=bool(settings.session_cookie_secure),
        samesite="lax",
        max_age=60 * 60 * 8,
        path="/",
    )


def _clear_session_cookie(response: Response) -> None:
    settings = get_settings()
    response.delete_cookie(
        key=get_session_cookie_name(),
        path="/",
        secure=bool(settings.session_cookie_secure),
        httponly=True,
        samesite="lax",
    )


def _generic_invalid_credentials() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Login ou senha inválidos",
    )


def _create_session_for_user(login: str) -> str:
    """Cria uma sessão para um usuário já autenticado."""
    import secrets
    from datetime import datetime, timedelta, timezone
    import sqlite3
    from pathlib import Path
    
    DB_PATH = Path("users.db")
    SESSION_TTL_HOURS = 24
    
    token = secrets.token_urlsafe(48)
    now = datetime.now(timezone.utc)
    expires = now + timedelta(hours=SESSION_TTL_HOURS)
    
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now.isoformat(),))
        conn.execute(
            "INSERT INTO sessions (token, user_login, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (token, login, now.isoformat(), expires.isoformat()),
        )
        conn.commit()
    finally:
        conn.close()
    
    return token


# -----------------------------------------------------------------------------
# Request models
# -----------------------------------------------------------------------------

class LoginRequest(BaseModel):
    login: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=512)


class BootstrapRequest(BaseModel):
    login: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=8, max_length=512)
    profile_description: str = Field(default="Super Usuário", max_length=500)
    bootstrap_token: str = ""


class CreateUserRequest(BaseModel):
    login: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=8, max_length=512)
    user_type: str = Field("user", pattern="^(admin|user)$")
    profile_description: str = Field(default="", max_length=500)


class UpdateUserRequest(BaseModel):
    password: Optional[str] = Field(default=None, min_length=8, max_length=512)
    user_type: Optional[str] = Field(default=None, pattern="^(admin|user)$")
    profile_description: Optional[str] = Field(default=None, max_length=500)


class ChangePasswordRequest(BaseModel):
    old_password: str = Field(min_length=1, max_length=512)
    new_password: str = Field(min_length=8, max_length=512)


# Biometric models
class LoginInitRequest(BaseModel):
    login: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=512)


class LoginFinalizeRequest(BaseModel):
    preauth_token: str = Field(min_length=1)


class BiometricChallengeRequest(BaseModel):
    preauth_token: str = Field(min_length=1)
    mode: str = Field(pattern="^(enroll|verify)$")


class BiometricSample(BaseModel):
    pose: str
    timestamp: int
    landmarks: list
    metrics: dict


class BiometricSubmitRequest(BaseModel):
    preauth_token: str = Field(min_length=1)
    challenge_id: str = Field(min_length=1)
    samples: list[BiometricSample]


# -----------------------------------------------------------------------------
# Auth endpoints
# -----------------------------------------------------------------------------

@router.get("/check")
async def check_auth(request: Request):
    user = _get_session_user(request)
    has_users = count_users() > 0

    return {
        "authenticated": user is not None,
        "has_users": has_users,
        "bootstrap_required": not has_users,
        "user": user.model_dump() if user else None,
        "biometric_supported": BIOMETRIC_AVAILABLE,
    }


@router.post("/bootstrap")
async def bootstrap(body: BootstrapRequest, response: Response):
    settings = get_settings()
    has_users = count_users() > 0
    if has_users:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Bootstrap já concluído; a base já possui usuários.",
        )

    app_env = (settings.app_env or "dev").strip().lower()
    configured_token = (getattr(settings, "bootstrap_admin_token", "") or "").strip()

    if app_env == "prod" and not configured_token:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Bootstrap desabilitado em produção. Configure bootstrap_admin_token.",
        )

    if configured_token and body.bootstrap_token.strip() != configured_token:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bootstrap token inválido",
        )

    try:
        user = bootstrap_admin(
            body.login,
            body.password,
            profile_description=body.profile_description,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return {"status": "bootstrapped", "user": user.model_dump()}


@router.post("/login")
async def login(body: LoginRequest, request: Request, response: Response):
    client_id = _client_id(request, body.login)

    if is_login_rate_limited(client_id):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Muitas tentativas. Tente novamente em alguns minutos.",
        )

    if count_users() == 0:
        record_login_failure(client_id)
        raise _generic_invalid_credentials()

    token = authenticate(body.login, body.password)
    if token is None:
        record_login_failure(client_id)
        raise _generic_invalid_credentials()

    clear_login_failures(client_id)

    old_token = _session_token_from_request(request)
    if old_token:
        invalidate_session(old_token)

    _set_session_cookie(response, token)
    user = validate_session(token)

    return {"status": "ok", "user": user.model_dump() if user else None}


@router.post("/logout")
async def logout(request: Request, response: Response):
    token = _session_token_from_request(request)
    if token:
        invalidate_session(token)

    _clear_session_cookie(response)
    return {"status": "ok"}


@router.get("/me")
async def me(request: Request):
    user = _require_auth(request)
    return {"user": user.model_dump()}


# -----------------------------------------------------------------------------
# User administration
# -----------------------------------------------------------------------------

@router.get("/users")
async def get_users(request: Request):
    _require_admin(request)
    users = list_users()
    return {"users": [u.model_dump() for u in users]}


@router.post("/users")
async def create_user_endpoint(body: CreateUserRequest, request: Request):
    _require_admin(request)

    existing = get_user(body.login)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Usuário '{body.login}' já existe",
        )

    try:
        user = create_user(
            login=body.login,
            password=body.password,
            user_type=body.user_type,
            profile_description=body.profile_description,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return {"status": "created", "user": user.model_dump()}


@router.put("/users/{login}")
async def update_user_endpoint(login: str, body: UpdateUserRequest, request: Request):
    _require_admin(request)

    existing = get_user(login)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Usuário '{login}' não encontrado",
        )

    if body.user_type == "user" and existing.user_type == "admin":
        admins = [u for u in list_users() if u.user_type == "admin"]
        if len(admins) <= 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Não é possível remover o último administrador",
            )

    try:
        updated = update_user(
            login=login,
            password=body.password,
            user_type=body.user_type,
            profile_description=body.profile_description,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return {"status": "updated", "user": updated.model_dump() if updated else None}


@router.delete("/users/{login}")
async def delete_user_endpoint(login: str, request: Request):
    caller = _require_admin(request)

    if caller.login == login:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Não é possível excluir a si mesmo",
        )

    existing = get_user(login)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Usuário '{login}' não encontrado",
        )

    if existing.user_type == "admin":
        admins = [u for u in list_users() if u.user_type == "admin"]
        if len(admins) <= 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Não é possível remover o último administrador",
            )

    ok = delete_user(login)
    return {"status": "deleted" if ok else "not_found", "deleted": ok}


@router.put("/password")
async def password_change(body: ChangePasswordRequest, request: Request, response: Response):
    user = _require_auth(request)

    ok = change_password(user.login, body.old_password, body.new_password)
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Senha atual inválida",
        )

    current_token = _session_token_from_request(request)
    if current_token:
        invalidate_session(current_token)

    _clear_session_cookie(response)

    return {
        "status": "updated",
        "message": "Senha alterada com sucesso. Faça login novamente.",
    }


# -----------------------------------------------------------------------------
# Biometric Authentication endpoints
# -----------------------------------------------------------------------------

@router.get("/biometric/check")
async def biometric_check():
    """Verifica se o sistema suporta biometria."""
    return {
        "supported": BIOMETRIC_AVAILABLE,
        "version": "1.0",
    }


if BIOMETRIC_AVAILABLE:
    
    @router.post("/login-init")
    async def login_init(body: LoginInitRequest, request: Request):
        """
        Primeira etapa do login com suporte a biometria.
        Valida credenciais e retorna token temporário + info de biometria.
        """
        client_id = _client_id(request, body.login)
        
        if is_login_rate_limited(client_id):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Muitas tentativas. Tente novamente em alguns minutos.",
            )
        
        if count_users() == 0:
            record_login_failure(client_id)
            raise _generic_invalid_credentials()
        
        # Validar credenciais
        token = authenticate(body.login, body.password)
        if token is None:
            record_login_failure(client_id)
            raise _generic_invalid_credentials()
        
        # Invalidar a sessão criada por authenticate (vamos criar depois)
        invalidate_session(token)
        clear_login_failures(client_id)
        
        # Obter configurações de biometria
        biometric_settings = get_biometric_settings(body.login)
        
        # Criar token temporário de pré-autenticação
        biometric_required = biometric_settings["enabled"] and biometric_settings["enrolled"]
        preauth_token = create_preauth_token(body.login, biometric_required=biometric_required)
        
        return {
            "preauth_token": preauth_token,
            "biometric": biometric_settings,
        }


    @router.post("/login-finalize")
    async def login_finalize(body: LoginFinalizeRequest, request: Request, response: Response):
        """Finaliza login sem biometria (quando permitido)."""
        preauth = validate_preauth_token(body.preauth_token)
        if not preauth:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token de pré-autenticação inválido ou expirado",
            )
        
        # Verificar se pode pular biometria
        settings = get_biometric_settings(preauth.user_login)
        if preauth.biometric_required and not settings.get("allow_password_fallback", True):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Autenticação biométrica é obrigatória para esta conta",
            )
        
        # Consumir token e criar sessão
        user_login = consume_preauth_token(body.preauth_token)
        if not user_login:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token já utilizado ou expirado",
            )
        
        # Criar sessão real
        user = get_user(user_login)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Usuário não encontrado",
            )
        
        session_token = _create_session_for_user(user_login)
        _set_session_cookie(response, session_token)
        
        return {"status": "ok", "user": user.model_dump()}


    @router.post("/biometric/challenge")
    async def biometric_challenge(body: BiometricChallengeRequest):
        """Gera um desafio de poses para validação facial."""
        preauth = validate_preauth_token(body.preauth_token)
        if not preauth:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token de pré-autenticação inválido",
            )
        
        settings = get_biometric_settings(preauth.user_login)
        
        if body.mode == "enroll" and not settings["can_enroll"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Usuário já possui biometria cadastrada",
            )
        
        if body.mode == "verify" and not settings["enrolled"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Usuário não possui biometria cadastrada",
            )
        
        challenge = generate_challenge(preauth.user_login, body.mode)
        
        return {
            "challenge_id": challenge.challenge_id,
            "sequence": challenge.sequence,
            "mode": challenge.mode,
            "expires_in": int(challenge.expires_at - challenge.created_at),
        }


    @router.post("/biometric/enroll")
    async def biometric_enroll(body: BiometricSubmitRequest, response: Response):
        """Cadastra template facial do usuário."""
        preauth = validate_preauth_token(body.preauth_token)
        if not preauth:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token de pré-autenticação inválido",
            )
        
        challenge = get_challenge(body.challenge_id)
        if not challenge:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Desafio inválido ou expirado",
            )
        
        if challenge.user_login != preauth.user_login:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Desafio não pertence a este usuário",
            )
        
        if challenge.mode != "enroll":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Este desafio não é para cadastro",
            )
        
        samples = [s.model_dump() for s in body.samples]
        if len(samples) < 3:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Mínimo de 3 poses capturadas necessário",
            )
        
        try:
            enroll_biometric(preauth.user_login, samples)
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e),
            )
        
        delete_challenge(body.challenge_id)
        consume_preauth_token(body.preauth_token)
        
        user = get_user(preauth.user_login)
        if user:
            session_token = _create_session_for_user(preauth.user_login)
            _set_session_cookie(response, session_token)
        
        return {
            "status": "enrolled",
            "message": "Biometria cadastrada com sucesso",
            "user": user.model_dump() if user else None,
        }


    @router.post("/biometric/verify")
    async def biometric_verify(body: BiometricSubmitRequest, response: Response):
        """Verifica identidade através de biometria facial."""
        preauth = validate_preauth_token(body.preauth_token)
        if not preauth:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token de pré-autenticação inválido",
            )
        
        challenge = get_challenge(body.challenge_id)
        if not challenge:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Desafio inválido ou expirado",
            )
        
        if challenge.user_login != preauth.user_login:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Desafio não pertence a este usuário",
            )
        
        if challenge.mode != "verify":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Este desafio não é para verificação",
            )
        
        samples = [s.model_dump() for s in body.samples]
        match, similarity = verify_biometric(preauth.user_login, samples)
        
        delete_challenge(body.challenge_id)
        
        if not match:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Verificação facial falhou (similaridade: {similarity:.0%})",
            )
        
        consume_preauth_token(body.preauth_token)
        
        user = get_user(preauth.user_login)
        if user:
            session_token = _create_session_for_user(preauth.user_login)
            _set_session_cookie(response, session_token)
        
        return {
            "status": "verified",
            "similarity": round(similarity, 2),
            "user": user.model_dump() if user else None,
        }


    @router.delete("/biometric")
    async def biometric_delete_endpoint(request: Request):
        """Remove biometria do usuário atual."""
        user = _require_auth(request)
        deleted = delete_biometric(user.login)
        
        return {
            "status": "deleted" if deleted else "not_found",
            "deleted": deleted,
        }
