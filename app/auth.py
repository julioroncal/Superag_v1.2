"""API authentication helpers.

Production rules:
- Authenticated browser sessions are valid for web UI requests.
- Programmatic clients must send X-API-Key.
- Missing API key configuration does NOT imply open access by default.
- Unauthenticated API access is only allowed when explicitly enabled for local dev.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from functools import lru_cache

from fastapi import HTTPException, Request


@lru_cache()
def _get_auth_settings():
    from app.config import get_settings

    s = get_settings()
    return {
        "api_key_hash": (s.superag_api_key_hash or "").strip(),
        "api_key_salt": (s.superag_api_key_salt or "").strip(),
        "allow_unauthenticated_api": bool(getattr(s, "allow_unauthenticated_api", False)),
        "app_env": (s.app_env or "dev").strip().lower(),
    }


def _hash_key(plain_key: str, salt: str) -> str:
    return hashlib.sha256((salt + plain_key).encode("utf-8")).hexdigest()


def _has_authenticated_session(request: Request) -> bool:
    return getattr(request.state, "user", None) is not None


async def verify_api_key(request: Request):
    settings = _get_auth_settings()
    if _has_authenticated_session(request):
        return

    api_key = request.headers.get("x-api-key", "").strip()
    configured = bool(settings["api_key_hash"] and settings["api_key_salt"])

    if configured:
        if not api_key:
            raise HTTPException(status_code=401, detail="Missing X-API-Key header")
        candidate_hash = _hash_key(api_key, settings["api_key_salt"])
        if not hmac.compare_digest(candidate_hash, settings["api_key_hash"]):
            raise HTTPException(status_code=403, detail="Invalid API key")
        return

    if settings["allow_unauthenticated_api"] and settings["app_env"] in {"dev", "test", "local"}:
        return

    raise HTTPException(
        status_code=503,
        detail=(
            "API authentication is not configured. Configure SUPERAG_API_KEY_HASH and "
            "SUPERAG_API_KEY_SALT, use an authenticated web session, or explicitly enable "
            "allow_unauthenticated_api in local development."
        ),
    )


def generate():
    import sys

    if len(sys.argv) > 1:
        plain_key = sys.argv[1]
    else:
        plain_key = secrets.token_urlsafe(32)
        print(f"\n  Generated key: {plain_key}")

    salt = secrets.token_hex(16)
    hashed = _hash_key(plain_key, salt)

    print("\n  Add to .env:\n")
    print(f"  SUPERAG_API_KEY_HASH={hashed}")
    print(f"  SUPERAG_API_KEY_SALT={salt}")
    print(f"\n  Clients send header:  X-API-Key: {plain_key}\n")


if __name__ == "__main__":
    generate()
