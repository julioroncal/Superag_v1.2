"""LLM-based reranker — scores chunk relevance via configured provider."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from app.services.llm_factory_backup import make_rerank_llm
from app.services.observability import emit_event, span

if TYPE_CHECKING:
    from langchain_core.documents import Document

log = logging.getLogger(__name__)

_RERANK_SYSTEM = (
    "Você é um mecanismo de pontuação de relevância. "
    "Dada uma CONSULTA e uma lista de TRECHOS DE TEXTO numerados, pontue a "
    "relevância de cada trecho em relação à consulta numa escala de 0 a 10.\n\n"
    "Responda APENAS com um array JSON de objetos: "
    '[{"index": <int>, "score": <float>, "reason": "<breve>"}]\n'
    "Nenhum outro texto."
)

_RERANK_USER = (
    "CONSULTA: {query}\n\n"
    "TRECHOS:\n{chunks}"
)


def _format_chunks(docs: list[Document], max_chars: int = 700) -> str:
    parts = []
    for i, doc in enumerate(docs):
        text = doc.page_content[:max_chars].replace("\n", " ")
        parts.append(f"[{i}] {text}")
    return "\n\n".join(parts)


def _parse_scores(text: str, n_docs: int) -> list[dict]:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    log.warning("Reranker output not valid JSON, falling back to original order")
    emit_event("reranker.parse_error", raw_preview=cleaned[:400])
    return [{"index": i, "score": 5.0, "reason": "parse_error"} for i in range(n_docs)]


def rerank(
    query: str,
    docs: list[Document],
    top_k: int = 5,
    model: str | None = None,
    lf_config: dict | None = None,
) -> list[Document]:
    if len(docs) <= top_k:
        emit_event("reranker.skip", reason="docs_le_top_k", doc_count=len(docs), top_k=top_k)
        return docs

    with span("reranker.run", doc_count=len(docs), top_k=top_k):
        llm = make_rerank_llm(temperature=0, seed=42)
        chunks_text = _format_chunks(docs)
        user_msg = _RERANK_USER.format(query=query, chunks=chunks_text)

        try:
            response = llm.invoke(
                [
                    {"role": "system", "content": _RERANK_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                config=lf_config or {},
            )
            content = getattr(response, "content", "")
            scores = _parse_scores(content if isinstance(content, str) else str(content), len(docs))
        except Exception as e:
            log.warning("Reranker LLM call failed (%s), returning original order", e)
            emit_event("reranker.failed", level="warning", error=str(e))
            return docs[:top_k]

        scored = []
        for item in scores:
            idx = item["index"]
            if 0 <= idx < len(docs):
                doc = docs[idx]
                doc.metadata["rerank_score"] = item["score"]
                doc.metadata["rerank_reason"] = item.get("reason", "")
                scored.append((item["score"], doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        result = [doc for _, doc in scored[:top_k]]
        emit_event(
            "reranker.result",
            selected_count=len(result),
            selected_sources=[(doc.metadata or {}).get("source_name", "?") for doc in result],
        )
        return result
