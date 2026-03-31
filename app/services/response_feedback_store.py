from __future__ import annotations

"""SQLite-backed response feedback store.

Purpose:
- persist user preference signals per assistant response
- keep an audit trail for future reward-model / offline learning work
- stay lightweight and dependency-free (sqlite3 only)
"""

import sqlite3
import time
import uuid
from pathlib import Path
from threading import RLock
from typing import Any

from app.config import get_settings

_lock = RLock()


ALLOWED_STATES = {"good", "bad", "deleted", "none"}
DEFAULT_SCORES = {
    "good": 1.0,
    "bad": -0.5,
    "deleted": -1.0,
    "none": 0.0,
}


def _db_path() -> Path:
    return Path(get_settings().response_feedback_db_path)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS response_feedback (
            id TEXT PRIMARY KEY,
            user_login TEXT NOT NULL,
            project_id TEXT,
            chat_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            trace_id TEXT,
            namespace TEXT,
            feedback_state TEXT NOT NULL,
            feedback_score REAL NOT NULL,
            reason TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(user_login, chat_id, message_id)
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_response_feedback_scope
        ON response_feedback(user_login, project_id, chat_id, feedback_state, updated_at)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_response_feedback_message
        ON response_feedback(user_login, chat_id, message_id)
        """
    )
    conn.commit()


def init_store() -> None:
    with _lock:
        conn = _connect()
        try:
            _ensure_schema(conn)
        finally:
            conn.close()


def normalize_state(state: str) -> str:
    normalized = (state or "none").strip().lower()
    if normalized not in ALLOWED_STATES:
        raise ValueError(f"feedback_state inválido: {state}")
    return normalized


def score_for_state(state: str) -> float:
    return float(DEFAULT_SCORES[normalize_state(state)])


def upsert_feedback(
    *,
    user_login: str,
    project_id: str = "",
    chat_id: str,
    message_id: str,
    trace_id: str = "",
    namespace: str = "",
    feedback_state: str,
    reason: str = "",
) -> dict[str, Any]:
    state = normalize_state(feedback_state)
    score = score_for_state(state)
    now = _now()
    payload = {
        "id": f"fb_{uuid.uuid4().hex[:12]}",
        "user_login": (user_login or "anonymous").strip().lower() or "anonymous",
        "project_id": project_id or "",
        "chat_id": chat_id,
        "message_id": message_id,
        "trace_id": trace_id or "",
        "namespace": namespace or "",
        "feedback_state": state,
        "feedback_score": score,
        "reason": (reason or "").strip(),
        "created_at": now,
        "updated_at": now,
    }

    with _lock:
        conn = _connect()
        try:
            _ensure_schema(conn)
            existing = conn.execute(
                "SELECT id, created_at FROM response_feedback WHERE user_login=? AND chat_id=? AND message_id=?",
                (payload["user_login"], chat_id, message_id),
            ).fetchone()
            if existing:
                payload["id"] = str(existing["id"])
                payload["created_at"] = str(existing["created_at"])
                conn.execute(
                    """
                    UPDATE response_feedback
                    SET project_id=?, trace_id=?, namespace=?, feedback_state=?, feedback_score=?, reason=?, updated_at=?
                    WHERE user_login=? AND chat_id=? AND message_id=?
                    """,
                    (
                        payload["project_id"],
                        payload["trace_id"],
                        payload["namespace"],
                        payload["feedback_state"],
                        payload["feedback_score"],
                        payload["reason"],
                        payload["updated_at"],
                        payload["user_login"],
                        chat_id,
                        message_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO response_feedback(
                        id, user_login, project_id, chat_id, message_id, trace_id, namespace,
                        feedback_state, feedback_score, reason, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload["id"],
                        payload["user_login"],
                        payload["project_id"],
                        payload["chat_id"],
                        payload["message_id"],
                        payload["trace_id"],
                        payload["namespace"],
                        payload["feedback_state"],
                        payload["feedback_score"],
                        payload["reason"],
                        payload["created_at"],
                        payload["updated_at"],
                    ),
                )
            conn.commit()
        finally:
            conn.close()
    return payload


def list_feedback(
    *,
    user_login: str,
    project_id: str = "",
    chat_id: str = "",
    states: list[str] | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    user = (user_login or "anonymous").strip().lower() or "anonymous"
    states = [normalize_state(s) for s in (states or []) if s]
    clauses = ["user_login=?"]
    params: list[Any] = [user]
    if project_id:
        clauses.append("project_id=?")
        params.append(project_id)
    if chat_id:
        clauses.append("chat_id=?")
        params.append(chat_id)
    if states:
        placeholders = ",".join("?" for _ in states)
        clauses.append(f"feedback_state IN ({placeholders})")
        params.extend(states)
    params.append(max(int(limit or 200), 1))
    sql = (
        "SELECT * FROM response_feedback WHERE "
        + " AND ".join(clauses)
        + " ORDER BY updated_at DESC LIMIT ?"
    )
    with _lock:
        conn = _connect()
        try:
            _ensure_schema(conn)
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()


def feedback_summary(*, user_login: str, project_id: str = "", chat_id: str = "") -> dict[str, Any]:
    rows = list_feedback(user_login=user_login, project_id=project_id, chat_id=chat_id, limit=1000)
    counts = {"good": 0, "bad": 0, "deleted": 0, "none": 0}
    for row in rows:
        counts[row.get("feedback_state", "none")] = counts.get(row.get("feedback_state", "none"), 0) + 1
    return {"counts": counts, "total": len(rows)}
