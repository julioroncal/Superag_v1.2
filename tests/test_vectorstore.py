from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import app.services.vectorstore as vectorstore


class FakeDocument:
    def __init__(self, page_content="", metadata=None):
        self.page_content = page_content
        self.metadata = metadata or {}


class DummyObj:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


@contextmanager
def _span(*args, **kwargs):
    yield


def _settings(**overrides):
    base = {
        "pinecone_api_key": "pc-key",
        "pinecone_index_name": "idx-superag",
        "pinecone_environment": "us-east-1",
        "embedding_dimension": 1536,
        "use_azure_openai": False,
        "azure_openai_api_key": "az-key",
        "azure_openai_endpoint": "https://aoai.local",
        "azure_openai_api_version": "2024-02-15-preview",
        "azure_openai_embedding_deployment": "embed-small",
        "effective_embedding_model": "text-embedding-3-small",
        "embedding_model": "text-embedding-3-small",
        "openai_api_key": "oa-key",
    }
    base.update(overrides)
    cfg = SimpleNamespace(**base)
    cfg.validate_vectorstore_config = lambda: cfg
    cfg.validate_llm_config = lambda: cfg
    cfg.validate_retrieval_stack = lambda: cfg
    return cfg


def _safe_cache_clear(fn):
    cache_clear = getattr(fn, "cache_clear", None)
    if callable(cache_clear):
        cache_clear()


@pytest.fixture(autouse=True)
def _patch_document(monkeypatch):
    monkeypatch.setattr(vectorstore, "Document", FakeDocument)


@pytest.fixture(autouse=True)
def _reset_vectorstore_state():
    vectorstore._VECTORSTORE_CACHE.clear()
    vectorstore._READY_INDEXES.clear()
    _safe_cache_clear(vectorstore.get_pinecone_client)
    _safe_cache_clear(vectorstore.get_embeddings)
    yield
    vectorstore._VECTORSTORE_CACHE.clear()
    vectorstore._READY_INDEXES.clear()
    _safe_cache_clear(vectorstore.get_pinecone_client)
    _safe_cache_clear(vectorstore.get_embeddings)


def test_extract_index_names_supports_multiple_shapes():
    raw = DummyObj(indexes=[{"name": "idx-a"}, DummyObj(name="idx-b")])
    assert vectorstore._extract_index_names(raw) == {"idx-a", "idx-b"}

    assert vectorstore._extract_index_names(["idx-c", {"name": "idx-d"}]) == {"idx-c", "idx-d"}


def test_get_pinecone_client_requires_api_key(monkeypatch):
    monkeypatch.setattr(vectorstore, "get_settings", lambda: _settings(pinecone_api_key=""))

    with pytest.raises(RuntimeError) as exc:
        vectorstore.get_pinecone_client()

    assert "PINECONE_API_KEY" in str(exc.value)


def test_get_embeddings_uses_azure_and_dimensions_when_configured(monkeypatch):
    captured = {}

    monkeypatch.setattr(vectorstore, "get_settings", lambda: _settings(use_azure_openai=True))
    monkeypatch.setattr(
        vectorstore,
        "AzureOpenAIEmbeddings",
        lambda **kwargs: captured.setdefault("kwargs", kwargs) or ("azure", kwargs),
    )
    monkeypatch.setattr(vectorstore, "OpenAIEmbeddings", lambda **kwargs: ("openai", kwargs))

    result = vectorstore.get_embeddings()

    assert captured["kwargs"]["azure_deployment"] == "embed-small"
    assert captured["kwargs"]["dimensions"] == 1536
    assert result == captured["kwargs"]


def test_ensure_index_creates_and_marks_ready(monkeypatch):
    created = []

    class FakePinecone:
        def create_index(self, **kwargs):
            created.append(kwargs)

        def describe_index(self, name):
            return DummyObj(status={"ready": True}, dimension=1536)

    pc = FakePinecone()
    monkeypatch.setattr(vectorstore, "get_settings", lambda: _settings())
    monkeypatch.setattr(vectorstore, "get_pinecone_client", lambda: pc)
    monkeypatch.setattr(vectorstore, "_index_exists", lambda pc_obj, index_name: False)
    monkeypatch.setattr(vectorstore, "_wait_until_index_ready", lambda *args, **kwargs: None)
    monkeypatch.setattr(vectorstore, "ServerlessSpec", lambda cloud, region: {"cloud": cloud, "region": region})

    vectorstore.ensure_index()

    assert created[0]["name"] == "idx-superag"
    assert "idx-superag" in vectorstore._READY_INDEXES


def test_ensure_index_raises_on_dimension_mismatch(monkeypatch):
    class FakePinecone:
        def describe_index(self, name):
            return DummyObj(status={"ready": True}, dimension=42)

    monkeypatch.setattr(vectorstore, "get_settings", lambda: _settings(embedding_dimension=1536))
    monkeypatch.setattr(vectorstore, "get_pinecone_client", lambda: FakePinecone())
    monkeypatch.setattr(vectorstore, "_index_exists", lambda pc_obj, index_name: True)
    monkeypatch.setattr(vectorstore, "_wait_until_index_ready", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError) as exc:
        vectorstore.ensure_index()

    assert "tem dimensão 42" in str(exc.value)


def test_get_vectorstore_caches_per_namespace(monkeypatch):
    created = []

    class FakeStore:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr(vectorstore, "ensure_index", lambda: None)
    monkeypatch.setattr(vectorstore, "get_settings", lambda: _settings())
    monkeypatch.setattr(vectorstore, "get_embeddings", lambda: "emb")
    monkeypatch.setattr(vectorstore, "PineconeVectorStore", lambda **kwargs: FakeStore(**kwargs))

    a1 = vectorstore.get_vectorstore("ns-a")
    a2 = vectorstore.get_vectorstore("ns-a")
    b1 = vectorstore.get_vectorstore("ns-b")

    assert a1 is a2
    assert a1 is not b1
    assert len(created) == 2


def test_index_documents_registers_and_deletes_old_source_vectors(monkeypatch):
    deleted = []
    registered = {}

    class FakeStore:
        def add_documents(self, docs):
            return ["id-1", "id-2"]

    class FakeIndex:
        def delete(self, ids, namespace):
            deleted.append((tuple(ids), namespace))

    class FakePinecone:
        def Index(self, name):
            return FakeIndex()

    monkeypatch.setattr(vectorstore, "get_vectorstore", lambda namespace: FakeStore())
    monkeypatch.setattr(
        vectorstore,
        "register_documents",
        lambda namespace, docs, ids, content_hashes, upsert_policy: registered.update(
            {
                "namespace": namespace,
                "docs": docs,
                "ids": ids,
                "content_hashes": content_hashes,
                "upsert_policy": upsert_policy,
            }
        ),
    )
    monkeypatch.setattr(
        vectorstore,
        "get_source_vector_ids",
        lambda namespace, source_name: ["old-1"] if source_name == "doc-a" else [],
    )
    monkeypatch.setattr(vectorstore, "get_settings", lambda: _settings())
    monkeypatch.setattr(vectorstore, "get_pinecone_client", lambda: FakePinecone())
    monkeypatch.setattr(vectorstore, "_index_exists", lambda pc, index_name: True)

    docs = [
        FakeDocument(page_content="Texto 1", metadata={"source_name": "doc-a"}),
        FakeDocument(page_content="Texto 2", metadata={"source_name": "doc-a"}),
        FakeDocument(page_content="   ", metadata={"source_name": "doc-b"}),
    ]

    count = vectorstore.index_documents(docs, namespace="ns-1")

    assert count == 2
    assert registered["namespace"] == "ns-1"
    assert registered["upsert_policy"] == "replace"
    assert deleted == [(("old-1",), "ns-1")]


def test_similarity_search_adds_similarity_score(monkeypatch):
    monkeypatch.setattr(vectorstore, "span", _span)
    monkeypatch.setattr(vectorstore, "emit_event", lambda *args, **kwargs: None)

    class FakeStore:
        def similarity_search_with_score(self, query, k):
            return [
                (FakeDocument(page_content="Trecho A", metadata={"source_name": "doc-a"}), 0.9876543),
                (FakeDocument(page_content="Trecho B", metadata={}), 0.1),
            ]

    monkeypatch.setattr(vectorstore, "get_vectorstore", lambda namespace: FakeStore())

    docs = vectorstore.similarity_search("consulta", namespace="ns-x", top_k=2)

    assert docs[0].metadata["similarity_score"] == 0.987654
    assert docs[1].metadata["similarity_score"] == 0.1


def test_list_namespaces_returns_sorted_counts(monkeypatch):
    class FakeIndex:
        def describe_index_stats(self):
            return {"namespaces": {"b": {"vector_count": 3}, "a": {"vector_count": 1}}}

    class FakePinecone:
        def Index(self, name):
            return FakeIndex()

    monkeypatch.setattr(vectorstore, "get_settings", lambda: _settings())
    monkeypatch.setattr(vectorstore, "get_pinecone_client", lambda: FakePinecone())
    monkeypatch.setattr(vectorstore, "_index_exists", lambda pc, index_name: True)

    result = vectorstore.list_namespaces()

    assert result == [
        {"namespace": "a", "vector_count": 1},
        {"namespace": "b", "vector_count": 3},
    ]


def test_list_sources_prefers_registry_fast_path(monkeypatch):
    monkeypatch.setattr(
        vectorstore,
        "registry_list_sources",
        lambda namespace: [{"source_name": "doc-a", "chunks": 2}],
    )

    assert vectorstore.list_sources("ns-r") == [{"source_name": "doc-a", "chunks": 2}]


def test_get_source_documents_sorts_by_page_and_chunk(monkeypatch):
    monkeypatch.setattr(vectorstore, "emit_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(vectorstore, "get_settings", lambda: _settings())
    monkeypatch.setattr(vectorstore, "_index_exists", lambda pc, index_name: True)
    monkeypatch.setattr(vectorstore, "get_source_vector_ids", lambda namespace, source_name: ["id-1", "id-2"])

    class FakeIndex:
        def fetch(self, ids, namespace):
            return {
                "vectors": {
                    "id-1": {"metadata": {"source_name": "doc-a", "page": 2, "chunk_index": 3, "text": "segundo"}},
                    "id-2": {"metadata": {"source_name": "doc-a", "page": 1, "chunk_index": 9, "text": "primeiro"}},
                }
            }

    class FakePinecone:
        def Index(self, name):
            return FakeIndex()

    monkeypatch.setattr(vectorstore, "get_pinecone_client", lambda: FakePinecone())

    docs = vectorstore.get_source_documents("ns-a", "doc-a", limit=10)

    assert [d.page_content for d in docs] == ["primeiro", "segundo"]


def test_delete_source_deletes_batches_and_registry(monkeypatch):
    deleted = []
    registry = []

    monkeypatch.setattr(vectorstore, "get_settings", lambda: _settings())
    monkeypatch.setattr(vectorstore, "_index_exists", lambda pc, index_name: True)
    monkeypatch.setattr(vectorstore, "get_source_vector_ids", lambda namespace, source_name: ["id-1", "id-2"])
    monkeypatch.setattr(
        vectorstore,
        "registry_delete_source",
        lambda namespace, source_name: registry.append((namespace, source_name)),
    )

    class FakeIndex:
        def delete(self, ids, namespace):
            deleted.append((tuple(ids), namespace))

    class FakePinecone:
        def Index(self, name):
            return FakeIndex()

    monkeypatch.setattr(vectorstore, "get_pinecone_client", lambda: FakePinecone())

    count = vectorstore.delete_source("ns-z", "doc-z")

    assert count == 2
    assert deleted == [(("id-1", "id-2"), "ns-z")]
    assert registry == [("ns-z", "doc-z")]
