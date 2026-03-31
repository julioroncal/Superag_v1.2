from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from app.config import get_settings


_SENT_SPLIT = re.compile(r"(?<=[\.!\?])\s+")


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def mine_claims(text: str, max_claims: int = 8) -> list[str]:
    sents = [s.strip() for s in _SENT_SPLIT.split(text or "") if s.strip()]
    claims: list[str] = []
    for s in sents:
        if 30 <= len(s) <= 240 and re.search(r"\b(é|são|foi|será|tem|têm|usa|utiliza|define|significa|requires|is|are|has|have)\b", s, re.I):
            claims.append(s)
        if len(claims) >= max_claims:
            break
    return claims


class ClaimStore:
    def __init__(self) -> None:
        settings = get_settings()
        self.db_path = Path(settings.hybrid_claims_path)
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
                CREATE TABLE IF NOT EXISTS claims(
                    claim_id TEXT PRIMARY KEY,
                    namespace TEXT,
                    text TEXT,
                    source_name TEXT,
                    chunk_id TEXT,
                    created_at INTEGER
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS claim_evidence(
                    claim_id TEXT,
                    chunk_id TEXT
                );
                """
            )
            conn.commit()

    def upsert_claims(self, namespace: str, claims: list[dict]) -> None:
        if not claims:
            return
        now = int(time.time())
        with self.lock, self._conn() as conn:
            for c in claims:
                conn.execute(
                    "INSERT OR REPLACE INTO claims(claim_id, namespace, text, source_name, chunk_id, created_at) VALUES (?,?,?,?,?,?)",
                    (c["claim_id"], namespace, c["text"], c.get("source_name", ""), c.get("chunk_id", ""), now),
                )
                if c.get("chunk_id"):
                    conn.execute("DELETE FROM claim_evidence WHERE claim_id = ?", (c["claim_id"],))
                    conn.execute("INSERT INTO claim_evidence(claim_id, chunk_id) VALUES (?,?)", (c["claim_id"], c["chunk_id"]))
            conn.commit()

        # NOVO: indexa claims no Pinecone para busca semântica (CAG vetorial)
        self._index_claims_vectors(namespace, claims)

    def _index_claims_vectors(self, namespace: str, claims: list[dict]) -> None:
        """Embeda e indexa os claims no Pinecone sob {namespace}__claims."""
        import logging
        log = logging.getLogger(__name__)
        claim_ns = f"{namespace}__claims"
        try:
            from app.services.vectorstore import upsert_texts
            texts = [c["text"] for c in claims if c.get("text")]
            metadatas = [
                {
                    "chunk_id":          c.get("chunk_id", ""),
                    "evidence_chunk_id": c.get("chunk_id", ""),
                    "claim_id":          c.get("claim_id", ""),
                    "source_name":       c.get("source_name", ""),
                    "kind":              "claim",
                    "snippet":           c.get("text", "")[:400],
                }
                for c in claims if c.get("text")
            ]
            if texts:
                upsert_texts(texts=texts, namespace=claim_ns, metadatas=metadatas)
                log.debug("claims indexados no Pinecone: ns=%s count=%d", claim_ns, len(texts))
        except Exception as exc:
            # nunca quebra o fluxo principal — indexação vetorial é best-effort
            log.warning("claim vector index falhou (ns=%s): %s", claim_ns, exc)

    def evidence_for_claim(self, claim_id: str) -> list[str]:
        with self._conn() as conn:
            rows = conn.execute("SELECT chunk_id FROM claim_evidence WHERE claim_id = ?", (claim_id,)).fetchall()
        return [str(r[0]) for r in rows if r[0]]


claim_store = ClaimStore()
