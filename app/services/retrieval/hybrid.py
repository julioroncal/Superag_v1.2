from __future__ import annotations

import time
from dataclasses import dataclass

from app.services.fts_store import fts_store
from app.services.retrieval.fusion import Scored, rrf_fuse
from app.services.vectorstore import similarity_search_overretrieve


@dataclass
class HybridResult:
    candidates: list[Scored]
    retrieval_ms: int


def hybrid_search(namespaces: list[str], query: str, kind: str, k_lex: int, k_vec: int, fuse_k: int) -> HybridResult:
    t0 = time.time()
    lex_hits = fts_store.search(namespaces, query, k_lex)

    vec_hits: list[Scored] = []
    if kind == "text":
        for ns in namespaces:
            try:
                docs = similarity_search_overretrieve(query, namespace=ns, top_k=max(1, k_vec), multiplier=1)
            except Exception:
                docs = []
            for doc in docs[:k_vec]:
                meta = dict(getattr(doc, "metadata", {}) or {})
                meta.setdefault("snippet", str(getattr(doc, "page_content", "") or "")[:400])
                vec_hits.append(
                    Scored(
                        chunk_id=str(meta.get("chunk_id") or meta.get("doc_id") or f"{ns}:{len(vec_hits)}"),
                        score=float(meta.get("similarity_score", 0.0) or 0.0),
                        meta=meta,
                    )
                )
    elif kind == "claim":
        # claims: FTS já foi feito acima (lex_hits)
        # agora adiciona leg vetorial nos namespaces __claims
        for ns in namespaces:
            claim_ns = f"{ns}__claims"
            try:
                docs = similarity_search_overretrieve(
                    query,
                    namespace=claim_ns,
                    top_k=max(1, k_vec),
                    multiplier=1,
                )
            except Exception:
                docs = []
            for doc in docs[:k_vec]:
                meta = dict(getattr(doc, "metadata", {}) or {})
                meta.setdefault("snippet", str(getattr(doc, "page_content", "") or "")[:400])
                meta.setdefault("kind", "claim")
                vec_hits.append(
                    Scored(
                        chunk_id=str(
                            meta.get("chunk_id")
                            or meta.get("claim_id")
                            or f"{claim_ns}:{len(vec_hits)}"
                        ),
                        score=float(meta.get("similarity_score", 0.0) or 0.0),
                        meta=meta,
                    )
                )

    fused = rrf_fuse([Scored(h.chunk_id, h.score, h.meta) for h in lex_hits], vec_hits, k=fuse_k)
    return HybridResult(candidates=fused, retrieval_ms=int((time.time() - t0) * 1000))
