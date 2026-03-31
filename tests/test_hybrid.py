from dataclasses import dataclass

import app.services.retrieval.hybrid as hybrid


@dataclass
class FakeScored:
    chunk_id: str
    score: float
    meta: dict


class FakeDoc:
    def __init__(self, page_content="", metadata=None):
        self.page_content = page_content
        self.metadata = metadata or {}


def test_hybrid_search_text_combines_lex_and_vector_hits_and_sets_snippet(monkeypatch):
    captured = {}

    monkeypatch.setattr(hybrid, "Scored", FakeScored)
    monkeypatch.setattr(
        hybrid.fts_store,
        "search",
        lambda namespaces, query, k: [FakeScored("lex-1", 1.0, {"source_name": "lex"})],
    )

    def fake_similarity(query, namespace, top_k, multiplier):
        captured.setdefault("vec_calls", []).append((query, namespace, top_k, multiplier))
        if namespace == "ns-a":
            return [
                FakeDoc("A" * 450, {"chunk_id": "vec-1", "similarity_score": 0.91}),
                FakeDoc("B", {"doc_id": "doc-2", "similarity_score": 0.75}),
            ]
        return [FakeDoc("C", {"similarity_score": 0.5})]

    monkeypatch.setattr(hybrid, "similarity_search_overretrieve", fake_similarity)

    def fake_rrf(lex, vec, k):
        captured["lex"] = lex
        captured["vec"] = vec
        captured["k"] = k
        return lex + vec

    monkeypatch.setattr(hybrid, "rrf_fuse", fake_rrf)

    ticks = iter([100.0, 100.2])
    monkeypatch.setattr(hybrid.time, "time", lambda: next(ticks))

    result = hybrid.hybrid_search(
        namespaces=["ns-a", "ns-b"],
        query="explique a arquitetura",
        kind="text",
        k_lex=4,
        k_vec=2,
        fuse_k=42,
    )

    assert result.retrieval_ms == 200
    assert captured["k"] == 42
    assert captured["vec_calls"] == [
        ("explique a arquitetura", "ns-a", 2, 1),
        ("explique a arquitetura", "ns-b", 2, 1),
    ]
    assert len(captured["lex"]) == 1
    assert len(captured["vec"]) == 3
    assert captured["vec"][0].chunk_id == "vec-1"
    assert captured["vec"][0].score == 0.91
    assert len(captured["vec"][0].meta["snippet"]) == 400
    assert captured["vec"][1].chunk_id == "doc-2"
    assert captured["vec"][2].chunk_id == "ns-b:2"
    assert len(result.candidates) == 4


def test_hybrid_search_claim_uses_fts_only(monkeypatch):
    captured = {}

    monkeypatch.setattr(hybrid, "Scored", FakeScored)
    monkeypatch.setattr(
        hybrid.fts_store,
        "search",
        lambda namespaces, query, k: [FakeScored("claim-1", 0.7, {"kind": "claim"})],
    )
    monkeypatch.setattr(
        hybrid,
        "similarity_search_overretrieve",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("vector leg should not be called")),
    )

    def fake_rrf(lex, vec, k):
        captured["lex"] = lex
        captured["vec"] = vec
        return lex

    monkeypatch.setattr(hybrid, "rrf_fuse", fake_rrf)
    ticks = iter([10.0, 10.05])
    monkeypatch.setattr(hybrid.time, "time", lambda: next(ticks))

    result = hybrid.hybrid_search(
        namespaces=["ns-a"],
        query="extraia claims",
        kind="claim",
        k_lex=5,
        k_vec=3,
        fuse_k=20,
    )

    assert result.retrieval_ms == 50
    assert len(captured["lex"]) == 1
    assert captured["vec"] == []
    assert result.candidates[0].chunk_id == "claim-1"


def test_hybrid_search_ignores_vector_errors_and_continues(monkeypatch):
    monkeypatch.setattr(hybrid, "Scored", FakeScored)
    monkeypatch.setattr(hybrid.fts_store, "search", lambda namespaces, query, k: [])

    def fake_similarity(query, namespace, top_k, multiplier):
        if namespace == "ns-a":
            raise RuntimeError("vector down")
        return [FakeDoc("ok", {"chunk_id": "vec-ok", "similarity_score": 0.33})]

    monkeypatch.setattr(hybrid, "similarity_search_overretrieve", fake_similarity)
    monkeypatch.setattr(hybrid, "rrf_fuse", lambda lex, vec, k: vec)
    ticks = iter([30.0, 30.1])
    monkeypatch.setattr(hybrid.time, "time", lambda: next(ticks))

    result = hybrid.hybrid_search(
        namespaces=["ns-a", "ns-b"],
        query="consulta",
        kind="text",
        k_lex=2,
        k_vec=1,
        fuse_k=60,
    )

    assert result.retrieval_ms == 100
    assert len(result.candidates) == 1
    assert result.candidates[0].chunk_id == "vec-ok"
    assert result.candidates[0].meta["snippet"] == "ok"
