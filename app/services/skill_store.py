"""Skill Store — per-namespace skill management with SQLite persistence.

Each namespace can have multiple skills, identified by type:
  - "evaluate"  → injected into evaluate_document prompts
  - "interpret"  → injected into interpret_image prompts
  - custom types → extensible for future operations

Skills contain SKILL.md-style markdown instructions that augment
the LLM's behavior for the specific operation within that namespace.

Storage: ``skills.db`` in the project root.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field
from app.services.memory_hierarchy import record_skill

log = logging.getLogger(__name__)

DB_PATH = Path("skills.db")

# Built-in skill types — the system knows where to inject these
BUILTIN_TYPES = {"evaluate", "interpret"}


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class Skill(BaseModel):
    id: int = 0
    namespace: str
    skill_type: str
    skill_name: str
    skill_content: str
    created_at: str = ""
    updated_at: str = ""


class SkillUpdate(BaseModel):
    skill_name: Optional[str] = None
    skill_content: Optional[str] = None


# ---------------------------------------------------------------------------
# DB
# ---------------------------------------------------------------------------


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
        conn.execute("""
            CREATE TABLE IF NOT EXISTS skills (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                namespace       TEXT NOT NULL,
                skill_type      TEXT NOT NULL,
                skill_name      TEXT NOT NULL DEFAULT '',
                skill_content   TEXT NOT NULL DEFAULT '',
                created_at      TEXT NOT NULL,
                updated_at      TEXT NOT NULL,
                UNIQUE(namespace, skill_type)
            )
        """)


_init_db()


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------


def get_skill(namespace: str, skill_type: str) -> Optional[Skill]:
    with _get_db() as conn:
        row = conn.execute(
            "SELECT * FROM skills WHERE namespace = ? AND skill_type = ?",
            (namespace, skill_type),
        ).fetchone()
        if row is None:
            return None
        return Skill(**dict(row))


def list_skills(namespace: str) -> list[Skill]:
    with _get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM skills WHERE namespace = ? ORDER BY skill_type",
            (namespace,),
        ).fetchall()
        return [Skill(**dict(r)) for r in rows]


def list_all_skills() -> list[Skill]:
    with _get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM skills ORDER BY namespace, skill_type"
        ).fetchall()
        return [Skill(**dict(r)) for r in rows]


def upsert_skill(
    namespace: str,
    skill_type: str,
    skill_name: str,
    skill_content: str,
) -> Skill:
    now = datetime.now(timezone.utc).isoformat()

    with _get_db() as conn:
        existing = conn.execute(
            "SELECT id FROM skills WHERE namespace = ? AND skill_type = ?",
            (namespace, skill_type),
        ).fetchone()

        if existing:
            conn.execute(
                """UPDATE skills
                   SET skill_name = ?, skill_content = ?, updated_at = ?
                   WHERE namespace = ? AND skill_type = ?""",
                (skill_name, skill_content, now, namespace, skill_type),
            )
            skill_id = existing["id"]
        else:
            cur = conn.execute(
                """INSERT INTO skills (namespace, skill_type, skill_name, skill_content, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (namespace, skill_type, skill_name, skill_content, now, now),
            )
            skill_id = cur.lastrowid

    log.info(f"Skill upserted: {namespace}/{skill_type} ({skill_name})")
    try:
        record_skill(namespace, namespace, skill_type, skill_content, title=skill_name or skill_type)
    except Exception:
        pass
    return get_skill(namespace, skill_type)


def delete_skill(namespace: str, skill_type: str) -> bool:
    with _get_db() as conn:
        cur = conn.execute(
            "DELETE FROM skills WHERE namespace = ? AND skill_type = ?",
            (namespace, skill_type),
        )
        return cur.rowcount > 0


def delete_all_skills(namespace: str) -> int:
    with _get_db() as conn:
        cur = conn.execute("DELETE FROM skills WHERE namespace = ?", (namespace,))
        return cur.rowcount


# ---------------------------------------------------------------------------
# Helpers for agent injection
# ---------------------------------------------------------------------------


def get_skill_content(namespace: str, skill_type: str) -> str:
    """Return skill content for injection, or empty string if none configured."""
    skill = get_skill(namespace, skill_type)
    if skill and skill.skill_content.strip():
        return skill.skill_content.strip()
    return ""


def get_skill_types_for_namespace(namespace: str) -> list[str]:
    """Return list of configured skill types for a namespace."""
    skills = list_skills(namespace)
    return [s.skill_type for s in skills if s.skill_content.strip()]
