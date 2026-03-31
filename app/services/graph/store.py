from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import get_settings


@dataclass
class GraphNode:
    node_id: str
    type: str
    name: str
    props: dict[str, Any]


@dataclass
class GraphEdge:
    src_id: str
    rel: str
    dst_id: str
    props: dict[str, Any]


class GraphStore:
    def __init__(self) -> None:
        settings = get_settings()
        self.db_path = Path(settings.hybrid_graph_path)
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
            conn.execute("CREATE TABLE IF NOT EXISTS nodes(node_id TEXT PRIMARY KEY, type TEXT, name TEXT, props_json TEXT)")
            conn.execute("CREATE TABLE IF NOT EXISTS edges(src_id TEXT, rel TEXT, dst_id TEXT, props_json TEXT)")
            conn.commit()

    def upsert(self, nodes: list[GraphNode], edges: list[GraphEdge]) -> None:
        if not nodes and not edges:
            return
        with self.lock, self._conn() as conn:
            for n in nodes:
                conn.execute(
                    "INSERT OR REPLACE INTO nodes(node_id, type, name, props_json) VALUES (?,?,?,?)",
                    (n.node_id, n.type, n.name, json.dumps(n.props, ensure_ascii=False)),
                )
            for e in edges:
                conn.execute(
                    "INSERT INTO edges(src_id, rel, dst_id, props_json) VALUES (?,?,?,?)",
                    (e.src_id, e.rel, e.dst_id, json.dumps(e.props, ensure_ascii=False)),
                )
            conn.commit()

    def expand_chunks(self, seed_chunk_ids: list[str], limit_edges: int = 120, limit_chunks: int = 60) -> tuple[list[str], int]:
        if not seed_chunk_ids:
            return [], 0
        seeds = list(dict.fromkeys(seed_chunk_ids))
        with self._conn() as conn:
            q1 = (
                "SELECT dst_id FROM edges WHERE src_id IN (%s) AND rel LIKE 'CHUNK_MENTIONS_%%' LIMIT ?" % ",".join(["?"] * len(seeds))
            )
            rows1 = conn.execute(q1, (*seeds, int(limit_edges))).fetchall()
            mids = [r[0] for r in rows1]
            edge_count = len(rows1)
            if not mids:
                return [], edge_count
            mids = list(dict.fromkeys(mids))
            q2 = (
                "SELECT DISTINCT src_id FROM edges WHERE dst_id IN (%s) AND rel LIKE 'CHUNK_MENTIONS_%%' LIMIT ?" % ",".join(["?"] * len(mids))
            )
            rows2 = conn.execute(q2, (*mids, int(limit_chunks))).fetchall()
            edge_count += len(rows2)
        chunks = [r[0] for r in rows2 if r[0] not in seeds]
        return chunks[:limit_chunks], edge_count


graph_store = GraphStore()
