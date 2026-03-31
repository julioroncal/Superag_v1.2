"""Document ingestion pipeline: load, chunk, embed, store."""

from __future__ import annotations

import hashlib
from typing import BinaryIO

from app.models.schemas import SourceType
from app.services.loaders import Doc, load_from_file, load_from_url
from app.services.observability import emit_event, span
from app.services.memory_hierarchy import record_resource
from app.services.fts_store import fts_store
from app.services.cag.claims import claim_store, mine_claims
from app.services.graph.extract import extract_graph
from app.services.graph.store import graph_store

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    return _recursive_split(text, _SEPARATORS, chunk_size, chunk_overlap)


def _recursive_split(text: str, separators: list[str], chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    sep = separators[0] if separators else ""
    remaining_seps = separators[1:] if len(separators) > 1 else []

    if sep:
        parts = text.split(sep)
    else:
        chunks = []
        step = max(chunk_size - overlap, 1)
        for i in range(0, len(text), step):
            chunk = text[i : i + chunk_size]
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    merged: list[str] = []
    current = ""
    for part in parts:
        candidate = (current + sep + part) if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current.strip():
                merged.append(current)
            if len(part) > chunk_size and remaining_seps:
                merged.extend(_recursive_split(part, remaining_seps, chunk_size, overlap))
                current = ""
            else:
                current = part

    if current.strip():
        merged.append(current)

    if overlap > 0 and len(merged) > 1:
        overlapped = [merged[0]]
        for i in range(1, len(merged)):
            prev = merged[i - 1]
            tail = prev[-overlap:] if len(prev) > overlap else prev
            overlapped.append(tail + merged[i])
        return overlapped

    return merged


def _doc_id(filename: str, doc_index: int, text: str) -> str:
    raw = f"{filename}|{doc_index}|{len(text)}|{text[:1000]}"
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _split_docs(docs: list[Doc], filename: str, chunk_size: int, chunk_overlap: int) -> list[Doc]:
    result: list[Doc] = []
    for doc_index, doc in enumerate(docs):
        source_meta = dict(doc.metadata or {})
        chunks = _split_text(doc.page_content, chunk_size, chunk_overlap)
        total_chunks = len(chunks)
        doc_id = str(source_meta.get("doc_id") or _doc_id(filename, doc_index, doc.page_content))

        for chunk_index, chunk in enumerate(chunks):
            meta = source_meta.copy()
            meta["doc_id"] = doc_id
            meta["doc_index"] = doc_index
            meta["chunk_index"] = chunk_index
            meta["total_chunks_in_doc"] = total_chunks
            meta.setdefault("chunk_id", f"{doc_id}-c{chunk_index}")
            meta.setdefault("source_name", filename)
            result.append(Doc(page_content=chunk, metadata=meta))
    return result


def ingest_file(
    file: BinaryIO,
    filename: str,
    source_type: SourceType,
    namespace: str = "default",
    extra_metadata: dict | None = None,
    chunk_size: int = 512,
    chunk_overlap: int = 128,
) -> int:
    with span("ingestion.file", namespace=namespace, filename=filename, source_type=str(source_type), chunk_size=chunk_size, chunk_overlap=chunk_overlap):
        docs = load_from_file(file, filename, source_type)
        return _chunk_and_store(docs, filename, namespace, extra_metadata, chunk_size, chunk_overlap)


def ingest_url(
    url: str,
    namespace: str = "default",
    extra_metadata: dict | None = None,
    chunk_size: int = 512,
    chunk_overlap: int = 128,
) -> int:
    with span("ingestion.url", namespace=namespace, url=url, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
        docs = load_from_url(url)
        return _chunk_and_store(docs, url, namespace, extra_metadata, chunk_size, chunk_overlap)


def _chunk_and_store(
    docs: list[Doc],
    source_name: str,
    namespace: str,
    extra_metadata: dict | None,
    chunk_size: int = 512,
    chunk_overlap: int = 128,
) -> int:
    chunks = _split_docs(docs, source_name, chunk_size, chunk_overlap)

    if extra_metadata:
        for chunk in chunks:
            chunk.metadata.update(extra_metadata)

    emit_event("ingestion.chunked", namespace=namespace, source_name=source_name, doc_count=len(docs), chunk_count=len(chunks))

    from langchain_core.documents import Document
    lc_docs = [Document(page_content=d.page_content, metadata=d.metadata) for d in chunks]

    from app.services.vectorstore import index_documents
    count = index_documents(lc_docs, namespace)

    # Local hybrid stores (FTS + Claims + Graph) for advanced orchestration
    fts_rows = []
    claim_rows = []
    for chunk in chunks:
        meta = dict(chunk.metadata or {})
        fts_rows.append({
            "chunk_id": meta.get("chunk_id", ""),
            "namespace": namespace,
            "kind": "text",
            "source_name": meta.get("source_name", source_name),
            "title": meta.get("title", meta.get("source_name", source_name)),
            "content": chunk.page_content,
            "page": meta.get("page"),
            "chunk_index": meta.get("chunk_index"),
            "source_type": meta.get("source_type", ""),
        })
        for claim in mine_claims(chunk.page_content, max_claims=6):
            claim_rows.append({
                "claim_id": hashlib.sha1(f"{namespace}|{source_name}|{claim}".encode("utf-8", errors="ignore")).hexdigest()[:24],
                "text": claim,
                "source_name": meta.get("source_name", source_name),
                "chunk_id": meta.get("chunk_id", ""),
            })
        nodes, edges = extract_graph(
            doc_id=str(meta.get("doc_id", source_name)),
            source_name=str(meta.get("source_name", source_name)),
            chunk_id=str(meta.get("chunk_id", "")),
            text=chunk.page_content,
        )
        graph_store.upsert(nodes, edges)

    if fts_rows:
        fts_store.upsert_chunks(fts_rows)
    if claim_rows:
        claim_store.upsert_claims(namespace, claim_rows)
        claim_fts = []
        for c in claim_rows:
            claim_fts.append({
                "chunk_id": c["claim_id"],
                "namespace": namespace,
                "kind": "claim",
                "source_name": c.get("source_name", source_name),
                "title": "claim",
                "content": c["text"],
                "page": None,
                "chunk_index": None,
                "source_type": "claim",
            })
        fts_store.upsert_chunks(claim_fts)
    try:
        record_resource(namespace, namespace, source_name, {
            "source_name": source_name,
            "chunk_count": len(lc_docs),
            "doc_count": len(docs),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "metadata": extra_metadata or {},
        })
    except Exception:
        pass
    emit_event("ingestion.indexed", namespace=namespace, source_name=source_name, chunks_indexed=count)
    return count
