from __future__ import annotations

import hashlib

"""Vector store operations for Pinecone + OpenAI/Azure OpenAI embeddings."""

import logging
import threading
import time
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_openai import AzureOpenAIEmbeddings, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from app.config import get_settings
from app.services.observability import emit_event, span
from app.services.source_registry import delete_namespace as registry_delete_namespace, delete_source as registry_delete_source, get_source_vector_ids, list_sources as registry_list_sources, register_documents

logger = logging.getLogger(__name__)

_VECTORSTORE_CACHE: dict[str, PineconeVectorStore] = {}
_VECTORSTORE_LOCK = threading.RLock()
_INDEX_LOCK = threading.RLock()
_READY_INDEXES: set[str] = set()

_FETCH_BATCH_SIZE = 100
_DELETE_BATCH_SIZE = 1000
_SOURCE_SCAN_MAX_PAGES = 5
_INDEX_READY_TIMEOUT_S = 90
_INDEX_READY_POLL_S = 2

# ============================================================================
# CORREÇÃO: Constantes para batching de indexação
# ============================================================================
_INDEX_BATCH_SIZE = 50  # Processa 50 documentos por vez (evita timeout)
_INDEX_BATCH_DELAY_S = 0.5  # Delay entre batches (evita rate limit)
_INDEX_MAX_RETRIES = 3  # Tentativas por batch
_INDEX_RETRY_DELAY_S = 2.0  # Delay entre retries


def _normalize_namespace(namespace: str | None) -> str:
    value = (namespace or "default").strip()
    return value or "default"


def _safe_getattr(obj: Any, name: str, default: Any = None) -> Any:
    return getattr(obj, name, default)


@lru_cache(maxsize=1)
def get_pinecone_client() -> Pinecone:
    settings = get_settings().validate_vectorstore_config()
    api_key = settings.pinecone_api_key.strip()
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY não configurado no .env.")
    return Pinecone(api_key=api_key)


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings | AzureOpenAIEmbeddings:
    """
    Retorna o provider de embeddings configurado.

    Regras:
    - Se llm_provider == 'azure', usa AzureOpenAIEmbeddings.
    - Caso contrário, usa OpenAIEmbeddings.
    """
    settings = get_settings().validate_llm_config()

    # CORRE��O: Usar Azure para embeddings se credenciais existem (independente de llm_provider)
    has_azure = bool(settings.azure_openai_api_key and settings.azure_openai_endpoint and settings.azure_openai_embedding_deployment)
    if has_azure:
        kwargs: dict[str, Any] = {
            "api_key": settings.azure_openai_api_key,
            "azure_endpoint": settings.azure_openai_endpoint,
            "api_version": settings.azure_openai_api_version,
            "azure_deployment": settings.azure_openai_embedding_deployment,
            "model": settings.effective_embedding_model,
        }

        if settings.embedding_model.startswith("text-embedding-3"):
            kwargs["dimensions"] = settings.embedding_dimension

        logger.info(
            "Using Azure OpenAI embeddings deployment='%s'",
            settings.azure_openai_embedding_deployment,
        )
        return AzureOpenAIEmbeddings(**kwargs)

    kwargs = {
        "api_key": settings.openai_api_key,
        "model": settings.effective_embedding_model,
    }

    if settings.embedding_model.startswith("text-embedding-3"):
        kwargs["dimensions"] = settings.embedding_dimension

    logger.info("Using OpenAI embeddings model='%s'", settings.effective_embedding_model)
    return OpenAIEmbeddings(**kwargs)


def _extract_index_names(raw: Any) -> set[str]:
    names: set[str] = set()

    if hasattr(raw, "indexes"):
        items = raw.indexes or []
        for item in items:
            if isinstance(item, dict) and item.get("name"):
                names.add(str(item["name"]))
            else:
                name = _safe_getattr(item, "name")
                if name:
                    names.add(str(name))
        return names

    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                names.add(item)
            elif isinstance(item, dict) and item.get("name"):
                names.add(str(item["name"]))
            else:
                name = _safe_getattr(item, "name")
                if name:
                    names.add(str(name))
        return names

    if isinstance(raw, dict):
        for item in raw.get("indexes", []) or []:
            if isinstance(item, dict) and item.get("name"):
                names.add(str(item["name"]))

    return names


def _index_exists(pc: Pinecone, index_name: str) -> bool:
    try:
        raw = pc.list_indexes()
        return index_name in _extract_index_names(raw)
    except Exception as exc:
        logger.exception("Failed to list Pinecone indexes")
        raise RuntimeError("Falha ao listar índices do Pinecone.") from exc


def _get_index_dimension(desc: Any) -> int | None:
    if isinstance(desc, dict):
        value = desc.get("dimension")
        return int(value) if value is not None else None

    value = _safe_getattr(desc, "dimension")
    return int(value) if value is not None else None


def _wait_until_index_ready(pc: Pinecone, index_name: str, timeout_s: int = _INDEX_READY_TIMEOUT_S) -> None:
    start = time.time()

    while True:
        try:
            desc = pc.describe_index(index_name)
            status = _safe_getattr(desc, "status")

            if isinstance(status, dict):
                ready = bool(status.get("ready", False))
            else:
                ready = bool(_safe_getattr(status, "ready", False))

            if ready:
                return
        except Exception:
            # Índice pode ainda estar propagando.
            pass

        if time.time() - start > timeout_s:
            raise TimeoutError(
                f"Índice Pinecone '{index_name}' ainda não ficou pronto após {timeout_s}s."
            )

        time.sleep(_INDEX_READY_POLL_S)


def ensure_index() -> None:
    """
    Garante que o índice exista, esteja pronto, e tenha a dimensão esperada.
    """
    settings = get_settings().validate_retrieval_stack()
    pc = get_pinecone_client()

    index_name = settings.pinecone_index_name.strip()
    region = settings.pinecone_environment.strip()
    dimension = settings.embedding_dimension

    if not index_name:
        raise RuntimeError("PINECONE_INDEX_NAME não configurado.")
    if not region:
        raise RuntimeError("PINECONE_ENVIRONMENT não configurado.")
    if dimension <= 0:
        raise RuntimeError("EMBEDDING_DIMENSION inválido.")

    with _INDEX_LOCK:
        if index_name in _READY_INDEXES:
            return

        exists = _index_exists(pc, index_name)

        if not exists:
            logger.info(
                "Creating Pinecone index name='%s' region='%s' dimension=%s",
                index_name,
                region,
                dimension,
            )
            try:
                pc.create_index(
                    name=index_name,
                    dimension=dimension,
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region=region),
                )
            except Exception as exc:
                logger.exception("Failed to create Pinecone index '%s'", index_name)
                raise RuntimeError(
                    f"Falha ao criar o índice Pinecone '{index_name}'."
                ) from exc

        _wait_until_index_ready(pc, index_name)

        try:
            desc = pc.describe_index(index_name)
            existing_dimension = _get_index_dimension(desc)
        except Exception as exc:
            logger.exception("Failed to describe Pinecone index '%s'", index_name)
            raise RuntimeError(
                f"Falha ao validar o índice Pinecone '{index_name}'."
            ) from exc

        if existing_dimension is not None and existing_dimension != dimension:
            raise RuntimeError(
                f"O índice Pinecone '{index_name}' tem dimensão {existing_dimension}, "
                f"mas o projeto está configurado com EMBEDDING_DIMENSION={dimension}. "
                "Apague/recrie o índice ou alinhe a dimensão do embedding."
            )

        _READY_INDEXES.add(index_name)


def get_vectorstore(namespace: str = "default") -> PineconeVectorStore:
    """
    Obtém ou cria um PineconeVectorStore por namespace.
    """
    ensure_index()
    namespace = _normalize_namespace(namespace)

    with _VECTORSTORE_LOCK:
        store = _VECTORSTORE_CACHE.get(namespace)
        if store is not None:
            return store

        settings = get_settings()
        store = PineconeVectorStore(
            index_name=settings.pinecone_index_name,
            embedding=get_embeddings(),
            namespace=namespace,
            pinecone_api_key=settings.pinecone_api_key,
        )
        _VECTORSTORE_CACHE[namespace] = store
        return store




def _group_docs_content_hash(docs: list[Document]) -> dict[str, str]:
    grouped: dict[str, list[str]] = {}
    for doc in docs:
        meta = dict(doc.metadata or {})
        source_name = str(meta.get("source_name", "") or "").strip()
        if not source_name:
            continue
        grouped.setdefault(source_name, []).append(str(doc.page_content or ""))
    out: dict[str, str] = {}
    for source_name, parts in grouped.items():
        hasher = hashlib.sha256()
        for part in parts:
            hasher.update(part.encode("utf-8", errors="ignore"))
            hasher.update(b"\n---\n")
        out[source_name] = hasher.hexdigest()
    return out


# ============================================================================
# CORREÇÃO: Função auxiliar para indexar um batch com retry
# ============================================================================
def _index_batch_with_retry(
    store: PineconeVectorStore,
    batch: list[Document],
    batch_num: int,
    total_batches: int,
    namespace: str,
) -> list[str]:
    """
    Indexa um batch de documentos com retry em caso de falha.
    
    Args:
        store: PineconeVectorStore instance
        batch: Lista de documentos para indexar
        batch_num: Número do batch atual (para logging)
        total_batches: Total de batches (para logging)
        namespace: Namespace atual
        
    Returns:
        Lista de IDs dos vetores indexados
    """
    last_error = None
    
    for attempt in range(_INDEX_MAX_RETRIES):
        try:
            logger.info(
                "Indexing batch %d/%d (%d docs) in namespace='%s' (attempt %d/%d)",
                batch_num, total_batches, len(batch), namespace, attempt + 1, _INDEX_MAX_RETRIES
            )
            ids = store.add_documents(batch)
            logger.info(
                "Successfully indexed batch %d/%d (%d vectors) in namespace='%s'",
                batch_num, total_batches, len(ids), namespace
            )
            return ids
        except Exception as e:
            last_error = e
            error_msg = str(e).lower()
            
            # Se for rate limit, espera mais tempo
            if "rate" in error_msg or "429" in error_msg or "quota" in error_msg:
                wait_time = _INDEX_RETRY_DELAY_S * (attempt + 2)  # Backoff progressivo
                logger.warning(
                    "Rate limit hit on batch %d/%d, waiting %.1fs before retry...",
                    batch_num, total_batches, wait_time
                )
                time.sleep(wait_time)
            else:
                logger.warning(
                    "Error indexing batch %d/%d (attempt %d/%d): %s",
                    batch_num, total_batches, attempt + 1, _INDEX_MAX_RETRIES, str(e)
                )
                time.sleep(_INDEX_RETRY_DELAY_S)
    
    # Se todas as tentativas falharam, lança a última exceção
    raise last_error


def index_documents(docs: list[Document], namespace: str = "default") -> int:
    """
    Adiciona documentos ao índice e registra source/vector ids para lookup rápido.
    
    CORREÇÃO: Agora processa em batches para evitar timeout e rate limiting.
    """
    namespace = _normalize_namespace(namespace)
    filtered_docs = [
        doc for doc in docs
        if doc is not None and isinstance(doc.page_content, str) and doc.page_content.strip()
    ]

    if not filtered_docs:
        return 0

    try:
        store = get_vectorstore(namespace)
        source_names = sorted({
            str((doc.metadata or {}).get("source_name", "") or "").strip() 
            for doc in filtered_docs 
            if str((doc.metadata or {}).get("source_name", "") or "").strip()
        })
        old_ids_by_source = {name: get_source_vector_ids(namespace, name) for name in source_names}
        content_hashes = _group_docs_content_hash(filtered_docs)
        
        # ====================================================================
        # CORREÇÃO: Processar em batches ao invés de tudo de uma vez
        # ====================================================================
        all_ids: list[str] = []
        total_docs = len(filtered_docs)
        total_batches = (total_docs + _INDEX_BATCH_SIZE - 1) // _INDEX_BATCH_SIZE
        
        logger.info(
            "Starting batched indexing: %d documents in %d batches (batch_size=%d) for namespace='%s'",
            total_docs, total_batches, _INDEX_BATCH_SIZE, namespace
        )
        
        emit_event(
            "vectorstore.index_documents.start",
            namespace=namespace,
            total_docs=total_docs,
            total_batches=total_batches,
            batch_size=_INDEX_BATCH_SIZE,
        )
        
        for batch_num, start_idx in enumerate(range(0, total_docs, _INDEX_BATCH_SIZE), start=1):
            batch = filtered_docs[start_idx:start_idx + _INDEX_BATCH_SIZE]
            
            # Indexa o batch com retry
            batch_ids = _index_batch_with_retry(
                store=store,
                batch=batch,
                batch_num=batch_num,
                total_batches=total_batches,
                namespace=namespace,
            )
            all_ids.extend(batch_ids)
            
            # Delay entre batches para evitar rate limiting
            if batch_num < total_batches:
                time.sleep(_INDEX_BATCH_DELAY_S)
        
        logger.info(
            "Completed batched indexing: %d vectors indexed in namespace='%s'",
            len(all_ids), namespace
        )
        
        emit_event(
            "vectorstore.index_documents.complete",
            namespace=namespace,
            total_indexed=len(all_ids),
        )
        # ====================================================================
        
        # Registra os documentos indexados
        register_documents(namespace, filtered_docs, all_ids, content_hashes=content_hashes, upsert_policy="replace")

        # Remove vetores antigos da mesma fonte (se existirem)
        if source_names:
            settings = get_settings().validate_vectorstore_config()
            pc = get_pinecone_client()
            if _index_exists(pc, settings.pinecone_index_name):
                index = pc.Index(settings.pinecone_index_name)
                for source_name, old_ids in old_ids_by_source.items():
                    if not old_ids:
                        continue
                    for del_start in range(0, len(old_ids), _DELETE_BATCH_SIZE):
                        batch = old_ids[del_start:del_start + _DELETE_BATCH_SIZE]
                        index.delete(ids=batch, namespace=namespace)
                        
        return len(all_ids)
    except Exception as exc:
        logger.exception("Failed to index documents in namespace='%s'", namespace)
        raise RuntimeError(
            f"Falha ao indexar documentos no namespace '{namespace}'."
        ) from exc


def similarity_search(query: str, namespace: str = "default", top_k: int = 5) -> list[Document]:
    """
    Busca semântica no vector store.
    """
    namespace = _normalize_namespace(namespace)
    k = max(1, int(top_k))

    try:
        with span("vectorstore.similarity_search", namespace=namespace, top_k=k, query_preview=query[:120]):
            store = get_vectorstore(namespace)
            results = store.similarity_search_with_score(query, k=k)
    except Exception as exc:
        logger.exception("Similarity search failed for namespace='%s'", namespace)
        raise RuntimeError(
            f"Falha na busca semântica do namespace '{namespace}'."
        ) from exc

    docs: list[Document] = []
    for doc, score in results:
        doc.metadata = dict(doc.metadata or {})
        doc.metadata["similarity_score"] = round(float(score), 6)
        docs.append(doc)

    emit_event("vectorstore.similarity_search.result", namespace=namespace, returned=len(docs), source_names=[(d.metadata or {}).get("source_name", "?") for d in docs[:10]])
    return docs


def similarity_search_overretrieve(
    query: str,
    namespace: str = "default",
    top_k: int = 5,
    multiplier: int = 4,
) -> list[Document]:
    """
    Recupera mais candidatos do que o necessário para reranking posterior.
    """
    namespace = _normalize_namespace(namespace)
    k = max(1, int(top_k)) * max(1, int(multiplier))

    try:
        with span("vectorstore.similarity_search_overretrieve", namespace=namespace, top_k=k, query_preview=query[:120]):
            store = get_vectorstore(namespace)
            results = store.similarity_search_with_score(query, k=k)
    except Exception as exc:
        logger.exception("Overretrieve similarity search failed for namespace='%s'", namespace)
        raise RuntimeError(
            f"Falha na busca ampliada do namespace '{namespace}'."
        ) from exc

    docs: list[Document] = []
    for doc, score in results:
        doc.metadata = dict(doc.metadata or {})
        doc.metadata["similarity_score"] = round(float(score), 6)
        docs.append(doc)

    emit_event("vectorstore.similarity_search_overretrieve.result", namespace=namespace, returned=len(docs))
    return docs


def list_namespaces() -> list[dict]:
    """
    Lista todos os namespaces e suas estatísticas.
    """
    settings = get_settings().validate_vectorstore_config()
    pc = get_pinecone_client()

    if not _index_exists(pc, settings.pinecone_index_name):
        return []

    try:
        index = pc.Index(settings.pinecone_index_name)
        stats = index.describe_index_stats()

        ns_stats = _safe_getattr(stats, "namespaces")
        if ns_stats is None and isinstance(stats, dict):
            ns_stats = stats.get("namespaces", {})

        result = []
        for ns_name, ns_data in (ns_stats or {}).items():
            if isinstance(ns_data, dict):
                vector_count = ns_data.get("vector_count", ns_data.get("vectorCount", 0))
            else:
                vector_count = _safe_getattr(ns_data, "vector_count", 0) or _safe_getattr(ns_data, "vectorCount", 0)

            result.append({
                "namespace": ns_name,
                "vector_count": int(vector_count or 0),
            })

        return sorted(result, key=lambda x: x["namespace"])
    except Exception as exc:
        logger.exception("Failed to list namespaces")
        raise RuntimeError("Falha ao listar namespaces.") from exc


def delete_namespace(namespace: str) -> None:
    """
    Exclui todos os vetores de um namespace.
    """
    namespace = _normalize_namespace(namespace)
    settings = get_settings().validate_vectorstore_config()
    pc = get_pinecone_client()

    if not _index_exists(pc, settings.pinecone_index_name):
        return

    try:
        index = pc.Index(settings.pinecone_index_name)
        index.delete(delete_all=True, namespace=namespace)
        registry_delete_namespace(namespace)
    except Exception as exc:
        logger.exception("Failed to delete namespace='%s'", namespace)
        raise RuntimeError(
            f"Falha ao excluir o namespace '{namespace}'."
        ) from exc

    with _VECTORSTORE_LOCK:
        _VECTORSTORE_CACHE.pop(namespace, None)


def _iter_namespace_ids(index, namespace: str, max_pages: int = _SOURCE_SCAN_MAX_PAGES) -> list[str]:
    """Itera pelos IDs de vetores em um namespace (paginado)."""
    ids: list[str] = []
    
    try:
        result = index.list(namespace=namespace, limit=_FETCH_BATCH_SIZE)
        vectors = result if isinstance(result, list) else _safe_getattr(result, "vectors", [])
        
        for item in vectors or []:
            if isinstance(item, str):
                ids.append(item)
            elif isinstance(item, dict):
                vid = item.get("id")
                if vid:
                    ids.append(str(vid))
            else:
                vid = _safe_getattr(item, "id")
                if vid:
                    ids.append(str(vid))
        return ids
    except Exception:
        pass

    try:
        result = index.list_paginated(namespace=namespace, limit=_FETCH_BATCH_SIZE)
        vectors = _safe_getattr(result, "vectors")
        if vectors is None and isinstance(result, dict):
            vectors = result.get("vectors", [])

        parsed_ids: list[str] = []
        for item in vectors or []:
            if isinstance(item, dict):
                vid = item.get("id")
            else:
                vid = _safe_getattr(item, "id")
            if vid:
                parsed_ids.append(str(vid))
        return parsed_ids
    except Exception:
        return []


def _extract_vectors(fetch_result: Any) -> dict[str, Any]:
    vectors = _safe_getattr(fetch_result, "vectors")
    if vectors is None and isinstance(fetch_result, dict):
        vectors = fetch_result.get("vectors", {})
    return vectors or {}


def _extract_metadata(vec: Any) -> dict[str, Any]:
    metadata = _safe_getattr(vec, "metadata")
    if metadata is None and isinstance(vec, dict):
        metadata = vec.get("metadata", {})
    return metadata or {}


def list_sources(namespace: str) -> list[dict]:
    """Lista fontes distintas ingeridas em um namespace.

    Usa o registry local como caminho principal e faz fallback para scan do Pinecone
    apenas para retrocompatibilidade.
    """
    namespace = _normalize_namespace(namespace)

    registry_sources = registry_list_sources(namespace)
    if registry_sources:
        return registry_sources

    settings = get_settings().validate_vectorstore_config()
    pc = get_pinecone_client()
    if not _index_exists(pc, settings.pinecone_index_name):
        return []

    index = pc.Index(settings.pinecone_index_name)
    ids_batch = _iter_namespace_ids(index, namespace=namespace, max_pages=_SOURCE_SCAN_MAX_PAGES)
    if not ids_batch:
        return []

    sources_map: dict[str, dict] = {}
    backfill_docs: list[Document] = []
    backfill_ids: list[str] = []
    for start_idx in range(0, len(ids_batch), _FETCH_BATCH_SIZE):
        batch = ids_batch[start_idx:start_idx + _FETCH_BATCH_SIZE]
        try:
            fetched = index.fetch(ids=batch, namespace=namespace)
            vectors = _extract_vectors(fetched)
            for vid, vec in vectors.items():
                metadata = _extract_metadata(vec)
                source_name = str(metadata.get("source_name", "") or "").strip()
                if not source_name:
                    continue
                entry = sources_map.setdefault(
                    source_name,
                    {
                        "source_name": source_name,
                        "source_type": str(metadata.get("source_type", "unknown")),
                        "chunks": 0,
                    },
                )
                entry["chunks"] += 1
                content = str(metadata.get("text") or metadata.get("page_content") or metadata.get("content") or "").strip()
                if content:
                    backfill_docs.append(Document(page_content=content, metadata=dict(metadata)))
                    backfill_ids.append(str(vid))
        except Exception:
            continue

    if backfill_docs and backfill_ids:
        try:
            register_documents(namespace, backfill_docs, backfill_ids, upsert_policy="append")
        except Exception:
            pass
    return sorted(sources_map.values(), key=lambda item: item["source_name"])


def get_source_documents(namespace: str, source_name: str, limit: int = 50) -> list[Document]:
    """Retorna chunks pertencentes a uma fonte específica em um namespace."""
    emit_event("vectorstore.get_source_documents.start", namespace=namespace, source_name=source_name, limit=limit)
    namespace = _normalize_namespace(namespace)
    source_name = (source_name or "").strip()
    if not source_name:
        return []

    settings = get_settings().validate_vectorstore_config()
    pc = get_pinecone_client()
    if not _index_exists(pc, settings.pinecone_index_name):
        return []

    index = pc.Index(settings.pinecone_index_name)
    vector_ids = get_source_vector_ids(namespace, source_name) or []
    if not vector_ids:
        list_sources(namespace)
        vector_ids = get_source_vector_ids(namespace, source_name) or []
    if not vector_ids:
        return []

    docs: list[Document] = []
    for start_idx in range(0, len(vector_ids), _FETCH_BATCH_SIZE):
        batch = vector_ids[start_idx:start_idx + _FETCH_BATCH_SIZE]
        try:
            fetched = index.fetch(ids=batch, namespace=namespace)
            vectors = _extract_vectors(fetched)
            for _, vec in vectors.items():
                metadata = _extract_metadata(vec)
                if str(metadata.get("source_name", "")).strip() != source_name:
                    continue
                content = str(metadata.get("text") or metadata.get("page_content") or metadata.get("content") or "").strip()
                if not content:
                    continue
                docs.append(Document(page_content=content, metadata=dict(metadata)))
                if len(docs) >= limit:
                    break
        except Exception:
            continue
        if len(docs) >= limit:
            break

    def _sort_key(doc: Document):
        meta = doc.metadata or {}
        page = meta.get("page", 0)
        chunk_index = meta.get("chunk_index", meta.get("chunk_id", 0))
        try:
            page = int(page)
        except Exception:
            page = 0
        try:
            chunk_index = int(chunk_index)
        except Exception:
            chunk_index = 0
        return (page, chunk_index)

    docs.sort(key=_sort_key)
    result = docs[:limit]
    emit_event("vectorstore.get_source_documents.result", namespace=namespace, source_name=source_name, returned=len(result))
    return result

def delete_source(namespace: str, source_name: str) -> int:
    """Exclui todos os vetores de uma fonte específica dentro de um namespace."""
    namespace = _normalize_namespace(namespace)
    source_name = source_name.strip()
    if not source_name:
        return 0

    settings = get_settings().validate_vectorstore_config()
    pc = get_pinecone_client()
    if not _index_exists(pc, settings.pinecone_index_name):
        return 0

    index = pc.Index(settings.pinecone_index_name)
    ids_to_delete = get_source_vector_ids(namespace, source_name) or []
    if not ids_to_delete:
        list_sources(namespace)
        ids_to_delete = get_source_vector_ids(namespace, source_name) or []
    if not ids_to_delete:
        return 0

    try:
        for start_idx in range(0, len(ids_to_delete), _DELETE_BATCH_SIZE):
            batch = ids_to_delete[start_idx:start_idx + _DELETE_BATCH_SIZE]
            index.delete(ids=batch, namespace=namespace)
        registry_delete_source(namespace, source_name)
    except Exception as exc:
        logger.exception("Failed to delete source='%s' in namespace='%s'", source_name, namespace)
        raise RuntimeError(
            f"Falha ao excluir a fonte '{source_name}' do namespace '{namespace}'."
        ) from exc

    return len(ids_to_delete)


def upsert_texts(texts: list[str], namespace: str = "default", metadatas: list[dict] | None = None) -> int:
    """Embeda e indexa textos avulsos num namespace — usado pelo ClaimStore."""
    from langchain_core.documents import Document

    namespace = _normalize_namespace(namespace)
    if not texts:
        return 0

    metas = metadatas or [{} for _ in texts]
    docs = [
        Document(page_content=text, metadata=dict(meta))
        for text, meta in zip(texts, metas)
        if text and text.strip()
    ]
    return index_documents(docs, namespace=namespace)


def clear_caches() -> None:
    """
    Limpa caches locais úteis em desenvolvimento/testes.
    """
    with _VECTORSTORE_LOCK:
        _VECTORSTORE_CACHE.clear()

    _READY_INDEXES.clear()
    get_pinecone_client.cache_clear()
    get_embeddings.cache_clear()
    get_settings.cache_clear()


def check_connection() -> bool:
    """
    Verifica conectividade básica com Pinecone.
    """
    try:
        pc = get_pinecone_client()
        pc.list_indexes()
        return True
    except Exception:
        logger.exception("Pinecone connectivity check failed")
        return False


