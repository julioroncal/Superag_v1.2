from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

DB_PATH = Path("source_registry.db")

@contextmanager
def _get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def _migrate_schema(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS sources (namespace TEXT NOT NULL, source_name TEXT NOT NULL, source_type TEXT NOT NULL DEFAULT 'unknown', chunk_count INTEGER NOT NULL DEFAULT 0, sample_preview TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL, PRIMARY KEY(namespace, source_name))")
    conn.execute("CREATE TABLE IF NOT EXISTS source_vectors (namespace TEXT NOT NULL, source_name TEXT NOT NULL, vector_id TEXT NOT NULL, doc_id TEXT NOT NULL DEFAULT '', page INTEGER NOT NULL DEFAULT 0, chunk_index INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(namespace, vector_id))")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_source_vectors_lookup ON source_vectors(namespace, source_name, page, chunk_index)")

    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(sources)").fetchall()}
    if 'content_hash' not in existing_cols:
        conn.execute("ALTER TABLE sources ADD COLUMN content_hash TEXT NOT NULL DEFAULT ''")
    if 'source_version' not in existing_cols:
        conn.execute("ALTER TABLE sources ADD COLUMN source_version INTEGER NOT NULL DEFAULT 1")

with _get_db() as conn:
    _migrate_schema(conn)

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()

def register_documents(namespace: str, docs: list[Any], vector_ids: Iterable[str], *, content_hashes: dict[str, str] | None = None, upsert_policy: str = "append") -> None:
    vector_ids = [str(x) for x in vector_ids]
    if not docs or not vector_ids:
        return
    limit = min(len(vector_ids), len(docs))
    vector_ids = vector_ids[:limit]
    docs = docs[:limit]
    grouped: dict[str, dict[str, Any]] = {}
    content_hashes = content_hashes or {}
    rows = []
    for vector_id, doc in zip(vector_ids, docs):
        meta = dict(getattr(doc, 'metadata', {}) or {})
        source_name = str(meta.get('source_name', '')).strip()
        if not source_name:
            continue
        source_type = str(meta.get('source_type', 'unknown') or 'unknown')
        preview = str(getattr(doc, 'page_content', '') or '').strip()[:400]
        try:
            page = int(meta.get('page', 0) or 0)
        except Exception:
            page = 0
        try:
            chunk_index = int(meta.get('chunk_index', meta.get('chunk_id', 0)) or 0)
        except Exception:
            chunk_index = 0
        grouped.setdefault(source_name, {'source_type': source_type, 'chunk_count': 0, 'preview': preview, 'content_hash': content_hashes.get(source_name, '')})
        grouped[source_name]['chunk_count'] += 1
        rows.append((namespace, source_name, vector_id, str(meta.get('doc_id', '')), page, chunk_index))
    if not grouped:
        return
    now = _now()
    with _get_db() as conn:
        for source_name, info in grouped.items():
            existing = conn.execute('SELECT chunk_count, source_version FROM sources WHERE namespace = ? AND source_name = ?', (namespace, source_name)).fetchone()
            if upsert_policy == 'replace':
                conn.execute('DELETE FROM source_vectors WHERE namespace = ? AND source_name = ?', (namespace, source_name))
            if existing is None:
                conn.execute('INSERT INTO sources(namespace, source_name, source_type, chunk_count, sample_preview, updated_at, content_hash, source_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?)', (namespace, source_name, info['source_type'], info['chunk_count'], info.get('preview', ''), now, info.get('content_hash', ''), 1))
            else:
                if upsert_policy == 'replace':
                    next_version = int(existing['source_version'] or 1) + 1
                    conn.execute('UPDATE sources SET chunk_count = ?, source_type = ?, sample_preview = ?, updated_at = ?, content_hash = ?, source_version = ? WHERE namespace = ? AND source_name = ?', (info['chunk_count'], info['source_type'], info.get('preview', ''), now, info.get('content_hash', ''), next_version, namespace, source_name))
                else:
                    conn.execute('UPDATE sources SET chunk_count = chunk_count + ?, source_type = ?, updated_at = ?, content_hash = ? WHERE namespace = ? AND source_name = ?', (info['chunk_count'], info['source_type'], now, info.get('content_hash', ''), namespace, source_name))
        conn.executemany('INSERT OR REPLACE INTO source_vectors(namespace, source_name, vector_id, doc_id, page, chunk_index) VALUES (?, ?, ?, ?, ?, ?)', rows)

def list_sources(namespace: str) -> list[dict[str, Any]]:
    with _get_db() as conn:
        rows = conn.execute('SELECT namespace, source_name, source_type, chunk_count AS chunks, sample_preview, updated_at FROM sources WHERE namespace = ? ORDER BY source_name', (namespace,)).fetchall()
    return [dict(r) for r in rows]

def get_source_vector_ids(namespace: str, source_name: str, limit: int | None = None) -> list[str]:
    sql = 'SELECT vector_id FROM source_vectors WHERE namespace = ? AND source_name = ? ORDER BY page, chunk_index'
    params: list[Any] = [namespace, source_name]
    if limit is not None:
        sql += ' LIMIT ?'
        params.append(int(limit))
    with _get_db() as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
    return [str(r[0]) for r in rows]

def delete_source(namespace: str, source_name: str) -> int:
    with _get_db() as conn:
        row = conn.execute('SELECT COUNT(*) FROM source_vectors WHERE namespace = ? AND source_name = ?', (namespace, source_name)).fetchone()
        count = int(row[0] if row else 0)
        conn.execute('DELETE FROM source_vectors WHERE namespace = ? AND source_name = ?', (namespace, source_name))
        conn.execute('DELETE FROM sources WHERE namespace = ? AND source_name = ?', (namespace, source_name))
    return count

def delete_namespace(namespace: str) -> None:
    with _get_db() as conn:
        conn.execute('DELETE FROM source_vectors WHERE namespace = ?', (namespace,))
        conn.execute('DELETE FROM sources WHERE namespace = ?', (namespace,))
