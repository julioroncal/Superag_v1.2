from __future__ import annotations

import asyncio
import uuid
from typing import Any

from app.config import get_settings
from app.services.orchestrator.engine import RunResult, run_rlm
from app.services.prompt_store import get_config
from app.services.retrieval.hybrid import hybrid_search


APPROACHS = {
    'rerank',
    'rag_rlm_rerank',
    'full_rlm_cag_graph_rerank',
    'hybrid_only',
    'full_adversarial',
}


def _baseline_answer(query: str, sources: list[dict], kb_only: bool) -> str:
    if kb_only and len(sources) < 2:
        return (
            'Não encontrei evidências suficientes no KB para responder com citações.\n\n'
            'Tente conferir o namespace, aumentar Top-K ou tornar a pergunta mais específica.'
        )
    header = 'Evidências encontradas:' if sources else 'Não encontrei fontes relevantes.'
    body = '\n\n'.join([f"[{i+1}] {s['metadata'].get('source_name','')} — {s['content']}" for i, s in enumerate(sources)])
    return f'{header}\n\n{body}'.strip()


async def run_baseline(namespaces: list[str], query: str, approach: str, top_k: int, kb_only: bool) -> RunResult:
    settings = get_settings()
    hres = hybrid_search(namespaces, query, 'text', settings.candidates_lex, settings.candidates_vec, max(top_k * 6, 60))
    candidates = [{'chunk_id': c.chunk_id, 'score': c.score, 'meta': c.meta} for c in hres.candidates[:top_k]]
    sources = []
    for c in candidates:
        meta = c.get('meta', {}) or {}
        sources.append({
            'content': meta.get('snippet', ''),
            'preview': meta.get('snippet', '')[:350],
            'metadata': {
                'source_name': meta.get('source_name', ''),
                'kind': meta.get('kind', 'text'),
                'page': meta.get('page'),
                'chunk_id': c.get('chunk_id', ''),
            },
            'similarity_score': c.get('score', 0.0),
        })
    answer = _baseline_answer(query, sources, kb_only)
    metrics = {
        'approach': approach,
        'latency_ms': hres.retrieval_ms,
        'retrieval_ms': hres.retrieval_ms,
        'rerank_ms': 0,
        'llm_ms': 0,
        'gates_failed': int(kb_only and len(sources) < 2),
        'sources_used': len(sources),
        'subcalls': 0,
        'judge_calls': 0,
        'judge_status': '',
        'faithfulness': 0.0,
        'citation_coverage': 0.0,
        'namespace': ','.join(namespaces),
    }
    return RunResult(answer=answer, sources=sources, metrics=metrics, trace_id=str(uuid.uuid4()))


async def run_approach(namespaces: list[str], query: str, approach: str, top_k: int, kb_only: bool) -> RunResult:
    if approach not in APPROACHS:
        approach = 'rerank'
    if approach in {'hybrid_only'}:
        return await run_baseline(namespaces, query, approach, top_k, kb_only)
    if approach in {'rerank', 'rag_rlm_rerank', 'full_rlm_cag_graph_rerank', 'full_adversarial'}:
        return await run_rlm(namespaces, query, approach, top_k, kb_only)
    return await run_baseline(namespaces, query, 'hybrid_only', top_k, kb_only)


def _score_result(r: RunResult) -> float:
    m = r.metrics
    faithfulness  = float(m.get('faithfulness', 0.0) or 0.0)
    citations     = float(m.get('citation_coverage', 0.0) or 0.0)
    gate_penalty  = -0.5 if m.get('gates_failed') else 0.0
    judge_bonus   = 0.2 if 'PASS' in str(m.get('judge_status', '')) else -0.1
    sources_bonus = min(int(m.get('sources_used', 0)) * 0.02, 0.2)
    return faithfulness + citations + gate_penalty + judge_bonus + sources_bonus


async def run_compare(namespaces: list[str], query: str, approaches: list[str], top_k: int, kb_only: bool) -> dict[str, Any]:
    normalized = [a for a in approaches if a in APPROACHS] or ['rerank', 'rag_rlm_rerank', 'full_rlm_cag_graph_rerank']
    results_list = await asyncio.gather(*[run_approach(namespaces, query, a, top_k, kb_only) for a in normalized])
    res = {a: r for a, r in zip(normalized, results_list)}
    best_key = max(res, key=lambda k: _score_result(res[k]))
    return {'results': res, 'best': best_key, 'trace_id': str(uuid.uuid4())}
