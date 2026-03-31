from __future__ import annotations

"""Lightweight persistent conversation state with optional scoped memory.

Scopes:
- project::<project_id>  -> shared across chats in a project
- chat::<chat_id>        -> local to one chat
- namespace fallback     -> user + namespace legacy fallback
"""

import json
import logging
from pathlib import Path
from threading import RLock
from typing import Any

from app.config import get_settings
from app.services.fs_utils import atomic_write_text

log = logging.getLogger(__name__)
_lock = RLock()


def _path() -> Path:
    return Path(get_settings().session_state_path)


def _load() -> dict[str, Any]:
    path = _path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        log.warning("conversation_state read error: %s", exc)
        return {}


def _save(data: dict[str, Any]) -> None:
    atomic_write_text(_path(), json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize(user_login: str, namespace: str, memory_scope_id: str | None = None) -> str:
    user = (user_login or "anonymous").strip().lower() or "anonymous"
    ns = (namespace or "default").strip().lower() or "default"
    scope = (memory_scope_id or "").strip().lower()
    return f"{user}::{ns}::{scope}" if scope else f"{user}::{ns}"


def get_last_resolved_source(user_login: str, namespace: str, memory_scope_id: str | None = None) -> dict[str, Any] | None:
    state = _load()
    if memory_scope_id:
        scoped = state.get(_normalize(user_login, namespace, memory_scope_id), {}).get("last_resolved_source")
        if scoped:
            return scoped
    return state.get(_normalize(user_login, namespace), {}).get("last_resolved_source")


def set_last_resolved_source(
    user_login: str,
    namespace: str,
    *,
    source_name: str,
    title: str = "",
    reason: str = "",
    metadata: dict[str, Any] | None = None,
    memory_scope_id: str | None = None,
) -> None:
    with _lock:
        state = _load()
        key = _normalize(user_login, namespace, memory_scope_id)
        entry = state.get(key, {})
        entry["last_resolved_source"] = {
            "source_name": source_name,
            "title": title,
            "reason": reason,
            "metadata": metadata or {},
        }
        state[key] = entry
        if memory_scope_id:
            # keep namespace-level fallback in sync with latest meaningful document
            fallback_key = _normalize(user_login, namespace)
            fallback_entry = state.get(fallback_key, {})
            fallback_entry["last_resolved_source"] = entry["last_resolved_source"]
            state[fallback_key] = fallback_entry
        _save(state)


def clear_last_resolved_source(user_login: str, namespace: str, memory_scope_id: str | None = None) -> None:
    with _lock:
        state = _load()
        keys = [_normalize(user_login, namespace)]
        if memory_scope_id:
            keys.insert(0, _normalize(user_login, namespace, memory_scope_id))
        changed = False
        for key in keys:
            if key in state and "last_resolved_source" in state[key]:
                del state[key]["last_resolved_source"]
                changed = True
        if changed:
            _save(state)
