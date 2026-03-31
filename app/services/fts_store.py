from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import get_settings


@dataclass
class LexicalHit:
    chunk_id: str
    score: float
    meta: dict[str, Any]


class FTSStore:
    def __init__(self) -> None:
        settings = get_settings()
        self.db_path = Path(settings.hybrid_fts_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self._init()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self) -> None:
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                USING fts5(
                    chunk_id UNINDEXED,
                    namespace,
                    kind,
                    source_name,
                    title,
                    content,
                    page UNINDEXED,
                    chunk_index UNINDEXED,
                    source_type UNINDEXED
                );
                """
            )
            conn.commit()

    def upsert_chunks(self, rows: list[dict]) -> None:
        if not rows:
            return
        with self.lock, self._conn() as conn:
            for r in rows:
                conn.execute(
                    "DELETE FROM chunks_fts WHERE chunk_id = ?",
                    (r.get("chunk_id", ""),),
                )
                conn.execute(
                    "INSERT INTO chunks_fts(chunk_id, namespace, kind, source_name, title, content, page, chunk_index, source_type) VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        r.get("chunk_id", ""),
                        r.get("namespace", ""),
                        r.get("kind", "text"),
                        r.get("source_name", ""),
                        r.get("title", ""),
                        r.get("content", ""),
                        r.get("page"),
                        r.get("chunk_index"),
                        r.get("source_type", ""),
                    ),
                )
            conn.commit()

    def search(self, namespaces: list[str], query: str, k: int) -> list[LexicalHit]:
        tokens = [t for t in ''.join(ch if ch.isalnum() or ch == '_' else ' ' for ch in query).split() if t][:12]
        if not tokens or not namespaces:
            return []
        q = " OR ".join(tokens)
        ns_ph = ",".join(["?"] * len(namespaces))
        sql = f"""
        SELECT chunk_id, bm25(chunks_fts) as score, namespace, kind, source_name, title, content, page, chunk_index, source_type
        FROM chunks_fts
        WHERE chunks_fts MATCH ? AND namespace IN ({ns_ph})
        ORDER BY score
        LIMIT ?;
        """
        try:
            with self._conn() as conn:
                rows = conn.execute(sql, [q, *namespaces, int(k)]).fetchall()
        except sqlite3.OperationalError:
            return []
        out: list[LexicalHit] = []
        for r in rows:
            meta = dict(r)
            snippet = str(meta.get("content", "")).replace("\n", " ")[:400]
            meta["snippet"] = snippet
            out.append(LexicalHit(chunk_id=str(r["chunk_id"]), score=float(-r["score"]), meta=meta))
        return out

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        if not chunk_id:
            return None
        with self.lock, self._conn() as conn:
            row = conn.execute(
                "SELECT chunk_id, namespace, kind, source_name, title, content, page, chunk_index, source_type FROM chunks_fts WHERE chunk_id = ? LIMIT 1",
                (chunk_id,),
            ).fetchone()
        if not row:
            return None
        meta = dict(row)
        content = str(meta.pop("content", "") or "")
        meta["snippet"] = content.replace("\n", " ")[:400]
        return meta

    def delete_namespace(self, namespace: str) -> None:
        with self.lock, self._conn() as conn:
            conn.execute("DELETE FROM chunks_fts WHERE namespace = ?", (namespace,))
            conn.commit()


fts_store = FTSStore()
