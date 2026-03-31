"""User Store — SQLite-based user/session management with explicit bootstrap.

Security notes:
- The first admin is NOT auto-created implicitly during login.
- Bootstrap is explicit via bootstrap_admin() and optional bootstrap token.
- Login rate limiting is persisted in SQLite, making it process-safe for multiple workers.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

DB_PATH = Path("users.db")
SESSION_TTL_HOURS = 24
_LOGIN_WINDOW_SECONDS = 300
_LOGIN_MAX_ATTEMPTS = 8


class User(BaseModel):
    login: str
    user_type: str = Field(description="admin | user")
    profile_description: str = ""
    created_at: str = ""


class UserFull(User):
    password_hash: str = ""
    password_salt: str = ""


@contextmanager
def _get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _init_db():
    with _get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                login               TEXT PRIMARY KEY,
                password_hash       TEXT NOT NULL,
                password_salt       TEXT NOT NULL,
                user_type           TEXT NOT NULL DEFAULT 'user',
                profile_description TEXT NOT NULL DEFAULT '',
                created_at          TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token       TEXT PRIMARY KEY,
                user_login  TEXT NOT NULL,
                created_at  TEXT NOT NULL,
                expires_at  TEXT NOT NULL,
                FOREIGN KEY (user_login) REFERENCES users(login) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS login_attempts (
                client_id    TEXT NOT NULL,
                attempted_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_login_attempts_client_id ON login_attempts(client_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_login_attempts_attempted_at ON login_attempts(attempted_at)")


_init_db()

_PBKDF2_ITERATIONS = 210_000
_HASH_PREFIX = "pbkdf2_sha256$"


def _hash_password(plain: str, salt: str) -> str:
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        plain.encode("utf-8"),
        salt.encode("utf-8"),
        _PBKDF2_ITERATIONS,
    ).hex()
    return f"{_HASH_PREFIX}{_PBKDF2_ITERATIONS}${digest}"


def _verify_password(plain: str, salt: str, stored_hash: str) -> bool:
    if stored_hash.startswith(_HASH_PREFIX):
        try:
            _, iter_part, expected = stored_hash.split("$", 2)
            iterations = int(iter_part)
        except ValueError:
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256",
            plain.encode("utf-8"),
            salt.encode("utf-8"),
            iterations,
        ).hex()
        return hmac.compare_digest(candidate, expected)

    legacy = hashlib.sha256((salt + plain).encode("utf-8")).hexdigest()
    return hmac.compare_digest(legacy, stored_hash)


def _generate_salt() -> str:
    return secrets.token_hex(16)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def count_users() -> int:
    with _get_db() as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
        return int(row["cnt"] if row else 0)


def get_user(login: str) -> Optional[User]:
    with _get_db() as conn:
        row = conn.execute(
            "SELECT login, user_type, profile_description, created_at FROM users WHERE login = ?",
            (login,),
        ).fetchone()
        if row is None:
            return None
        return User(**dict(row))


def _get_user_full(login: str) -> Optional[UserFull]:
    with _get_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE login = ?", (login,)).fetchone()
        if row is None:
            return None
        return UserFull(**dict(row))


def create_user(login: str, password: str, user_type: str = "user", profile_description: str = "") -> User:
    salt = _generate_salt()
    hashed = _hash_password(password, salt)
    now = _utc_now().isoformat()
    with _get_db() as conn:
        conn.execute(
            """INSERT INTO users (login, password_hash, password_salt, user_type, profile_description, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (login, hashed, salt, user_type, profile_description, now),
        )
    return User(login=login, user_type=user_type, profile_description=profile_description, created_at=now)


def bootstrap_admin(login: str, password: str, profile_description: str = "Super Usuário") -> User:
    if count_users() > 0:
        raise ValueError("Bootstrap só é permitido quando a base não possui usuários.")
    return create_user(login=login, password=password, user_type="admin", profile_description=profile_description)


def update_user(login: str, password: Optional[str] = None, user_type: Optional[str] = None, profile_description: Optional[str] = None) -> Optional[User]:
    existing = _get_user_full(login)
    if existing is None:
        return None

    with _get_db() as conn:
        if password is not None:
            salt = _generate_salt()
            hashed = _hash_password(password, salt)
            conn.execute(
                "UPDATE users SET password_hash = ?, password_salt = ? WHERE login = ?",
                (hashed, salt, login),
            )
        if user_type is not None:
            conn.execute("UPDATE users SET user_type = ? WHERE login = ?", (user_type, login))
        if profile_description is not None:
            conn.execute(
                "UPDATE users SET profile_description = ? WHERE login = ?",
                (profile_description, login),
            )
    return get_user(login)


def delete_user(login: str) -> bool:
    with _get_db() as conn:
        cur = conn.execute("DELETE FROM users WHERE login = ?", (login,))
        if cur.rowcount > 0:
            conn.execute("DELETE FROM sessions WHERE user_login = ?", (login,))
            return True
        return False


def list_users() -> list[User]:
    with _get_db() as conn:
        rows = conn.execute(
            "SELECT login, user_type, profile_description, created_at FROM users ORDER BY created_at"
        ).fetchall()
        return [User(**dict(r)) for r in rows]


def _purge_old_login_attempts(conn: sqlite3.Connection) -> None:
    cutoff = (_utc_now() - timedelta(seconds=_LOGIN_WINDOW_SECONDS)).isoformat()
    conn.execute("DELETE FROM login_attempts WHERE attempted_at < ?", (cutoff,))


def is_login_rate_limited(client_id: str) -> bool:
    with _get_db() as conn:
        _purge_old_login_attempts(conn)
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM login_attempts WHERE client_id = ?",
            (client_id,),
        ).fetchone()
        return int(row["cnt"] if row else 0) >= _LOGIN_MAX_ATTEMPTS


def record_login_failure(client_id: str) -> None:
    with _get_db() as conn:
        _purge_old_login_attempts(conn)
        conn.execute(
            "INSERT INTO login_attempts (client_id, attempted_at) VALUES (?, ?)",
            (client_id, _utc_now().isoformat()),
        )


def clear_login_failures(client_id: str) -> None:
    with _get_db() as conn:
        conn.execute("DELETE FROM login_attempts WHERE client_id = ?", (client_id,))


def authenticate(login: str, password: str) -> Optional[str]:
    user = _get_user_full(login)
    if user is None:
        return None
    if not _verify_password(password, user.password_salt, user.password_hash):
        return None
    if not user.password_hash.startswith(_HASH_PREFIX):
        update_user(login, password=password)

    token = secrets.token_urlsafe(48)
    now = _utc_now()
    expires = now + timedelta(hours=SESSION_TTL_HOURS)
    with _get_db() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now.isoformat(),))
        conn.execute(
            "INSERT INTO sessions (token, user_login, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (token, login, now.isoformat(), expires.isoformat()),
        )
    return token


def validate_session(token: str) -> Optional[User]:
    if not token:
        return None
    now = _utc_now().isoformat()
    with _get_db() as conn:
        row = conn.execute(
            """SELECT u.login, u.user_type, u.profile_description, u.created_at
               FROM sessions s JOIN users u ON s.user_login = u.login
               WHERE s.token = ? AND s.expires_at > ?""",
            (token, now),
        ).fetchone()
        if row is None:
            return None
        return User(**dict(row))


def invalidate_session(token: str) -> bool:
    with _get_db() as conn:
        cur = conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
        return cur.rowcount > 0


def change_password(login: str, old_password: str, new_password: str) -> bool:
    user = _get_user_full(login)
    if user is None:
        return False
    if not _verify_password(old_password, user.password_salt, user.password_hash):
        return False
    update_user(login, password=new_password)
    return True
