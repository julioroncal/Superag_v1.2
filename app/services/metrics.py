"""RAG evaluation metrics — Retrieval + Generation quality."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter

from app.services.llm_factory import make_judge_llm
from app.services.observability import emit_event, span

log = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower())


def _overlap_ratio(source: str, target: str) -> float:
    src = Counter(_tokenize(source))
    tgt = set(_tokenize(target))
    if not src:
        return 0.0
    matched = sum(v for k, v in src.items() if k in tgt)
    return matched / sum(src.values())


_RELEVANCE_THRESHOLD = 0.15


def _chunk_relevances(sources: list[dict], answer: str) -> list[float]:
    return [_overlap_ratio(s.get("content", ""), answer) for s in sources]


def recall_at_k(sources: list[dict], answer: str) -> float:
    if not sources:
        return 0.0
    scores = _chunk_relevances(sources, answer)
    relevant = sum(1 for s in scores if s >= _RELEVANCE_THRESHOLD)
    return round(relevant / len(sources), 4)


def mrr(sources: list[dict], answer: str) -> float:
    if not sources:
        return 0.0
    scores = _chunk_relevances(sources, answer)
    for i, s in enumerate(scores):
        if s >= _RELEVANCE_THRESHOLD:
            return round(1.0 / (i + 1), 4)
    return 0.0


def citation_coverage(sources: list[dict], answer: str) -> float:
    if not sources:
        return 0.0
    threshold = 0.25
    scores = _chunk_relevances(sources, answer)
    covered = sum(1 for s in scores if s >= threshold)
    return round(covered / len(sources), 4)


_JUDGE_SYSTEM = """Você é um juiz rigoroso de avaliação RAG.

Dados uma CONSULTA, CONTEXTO (trechos recuperados) e RESPOSTA (saída do LLM), avalie:

1. **faithfulness** (0.0–1.0): Qual fração das afirmações na RESPOSTA são suportadas pelo CONTEXTO?
2. **answer_relevance** (0.0–1.0): Quão bem a RESPOSTA aborda a CONSULTA?

Responda APENAS com um objeto JSON:
{"faithfulness": <float>, "answer_relevance": <float>}
Nada mais."""

_JUDGE_USER = """CONSULTA:
{query}

CONTEXTO:
{context}

RESPOSTA:
{answer}"""


def _parse_judge(text: str) -> dict:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
        return {
            "faithfulness": round(min(max(float(data.get("faithfulness", 0)), 0), 1), 4),
            "answer_relevance": round(min(max(float(data.get("answer_relevance", 0)), 0), 1), 4),
        }
    except (json.JSONDecodeError, ValueError, TypeError):
        log.warning("Judge output not valid JSON, defaulting to 0")
        emit_event("metrics.judge.parse_error", raw_preview=cleaned[:400])
        return {"faithfulness": 0.0, "answer_relevance": 0.0}


def _llm_judge(query: str, context: str, answer: str, lf_config: dict | None) -> dict:
    try:
        with span("metrics.llm_judge", query_preview=query[:120], context_chars=len(context), answer_chars=len(answer)):
            llm = make_judge_llm(temperature=0, seed=42)
            user_msg = _JUDGE_USER.format(
                query=query[:2000],
                context=context[:18000],
                answer=answer[:9000],
            )
            response = llm.invoke(
                [
                    {"role": "system", "content": _JUDGE_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                config=lf_config or {},
            )
            content = getattr(response, "content", "")
            parsed = _parse_judge(content if isinstance(content, str) else str(content))
            emit_event("metrics.judge.result", **parsed)
            return parsed
    except Exception as e:
        log.warning("LLM judge failed (%s)", e)
        emit_event("metrics.judge.failed", level="warning", error=str(e))
        return {"faithfulness": 0.0, "answer_relevance": 0.0}


def compute_metrics(
    query: str,
    answer: str,
    sources: list[dict],
    lf_config: dict | None = None,
) -> dict:
    with span("metrics.compute", source_count=len(sources), answer_chars=len(answer or "")):
        if not answer or not sources:
            emit_event("metrics.empty")
            return {
                "recall_at_k": 0.0,
                "mrr": 0.0,
                "faithfulness": 0.0,
                "answer_relevance": 0.0,
                "citation_coverage": 0.0,
            }

        r_at_k = recall_at_k(sources, answer)
        m = mrr(sources, answer)
        cc = citation_coverage(sources, answer)
        context_text = "\n\n".join(s.get("content", "") for s in sources)
        judge = _llm_judge(query, context_text, answer, lf_config)
        result = {
            "recall_at_k": r_at_k,
            "mrr": m,
            "faithfulness": judge["faithfulness"],
            "answer_relevance": judge["answer_relevance"],
            "citation_coverage": cc,
        }
        emit_event("metrics.result", **result)
        return result
