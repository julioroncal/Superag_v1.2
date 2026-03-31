from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Scored:
    chunk_id: str
    score: float
    meta: dict[str, Any]


def rrf_fuse(l1: list[Scored], l2: list[Scored], k: int = 60, r: int = 60) -> list[Scored]:
    scores: dict[str, float] = {}
    meta: dict[str, dict] = {}
    for rank, item in enumerate(l1, start=1):
        scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (r + rank)
        meta[item.chunk_id] = item.meta
    for rank, item in enumerate(l2, start=1):
        scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (r + rank)
        meta.setdefault(item.chunk_id, item.meta)
    fused = [Scored(chunk_id=cid, score=sc, meta=meta[cid]) for cid, sc in scores.items()]
    fused.sort(key=lambda x: x.score, reverse=True)
    return fused[:k]
