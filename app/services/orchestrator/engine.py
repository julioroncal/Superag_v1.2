from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from app.config import get_settings
from app.providers.llm.router import get_judge_llm, get_subcall_llm
from app.services.agents.rlm_agents import answer_subtask, plan_subtasks, synthesize_answer
from app.services.cag.claims import claim_store
from app.services.fts_store import fts_store
from app.services.graph.store import graph_store
from app.services.observability import emit_event
from app.services.prompt_store import get_config
from app.services.retrieval.hybrid import hybrid_search
from app.services.security.prompt_injection import filter_promptish
from app.services.orchestrator.gates import citation_gate, evidence_gate

ApproachMode = Literal["rerank", "rag_rlm_rerank", "full_rlm_cag_graph_rerank", "hybrid_only", "full_adversarial"]

_LLM_SEM = asyncio.Semaphore(4)


@dataclass
class RunResult:
    answer: str
    sources: list[dict]
    metrics: dict[str, Any]
    trace_id: str
    debug: dict[str, Any] | None = None


def _cfg_system_prompt(namespace: str, operation: str = "chat") -> tuple[str, bool]:
    cfg = get_config(namespace)
    base_prompt = (
        cfg.system_prompt
        if cfg and cfg.system_prompt and cfg.system_prompt.strip()
        else (
        "Você é o SupeRAG. Responda de forma técnica, precisa e cite evidências [id]. "
        "REGRA OBRIGATÓRIA: se as evidências fornecidas não contiverem informações "
        "suficientes para responder a algum aspecto da pergunta, declare explicitamente "
        "'Com base nas evidências disponíveis, não é possível afirmar...' antes de "
        "qualquer especulação. Nunca invente dados, preços, datas ou valores não presentes "
        "nas evidências."
        )
    )
    kb_only = bool(cfg.kb_only) if cfg else False

    # Injeta skill da operação atual — transversal para todos os modos
    try:
        from app.services.skill_store import get_skill
        skill = get_skill(namespace, operation)
        if skill and skill.skill_content and skill.skill_content.strip():
            base_prompt = (
                f"{base_prompt}\n\n"
                f"── SKILL:{operation.upper()} (namespace: {namespace}) ──\n"
                f"{skill.skill_content.strip()}\n"
                f"── FIM DA SKILL ──"
            )
    except Exception:
        pass  # skill é best-effort, nunca quebra o fluxo

    return base_prompt, kb_only


def _query_mentions_prompts(q: str) -> bool:
    q = (q or '').lower()
    return any(k in q for k in ['prompt', 'system', 'instru', 'policy', 'role:'])


def _mk_sources(candidates: list[dict], top_k: int) -> list[dict]:
    out: list[dict] = []
    for i, c in enumerate(candidates[:top_k], start=1):
        m = c.get('meta', {}) or {}
        snippet = m.get('snippet') or c.get('snippet') or ''
        out.append({
            'id': i,
            'chunk_id': c.get('chunk_id', ''),
            'source_name': m.get('source_name', ''),
            'kind': m.get('kind', 'text'),
            'score': float(c.get('score', 0.0)),
            'page': m.get('page'),
            'line_start': m.get('line_start'),
            'line_end': m.get('line_end'),
            'snippet': snippet,
        })
    return out


def _to_legacy_sources(sources: list[dict]) -> list[dict]:
    out = []
    for s in sources:
        out.append({
            'content': s.get('snippet', ''),
            'preview': s.get('snippet', '')[:350],
            'metadata': {
                'source_name': s.get('source_name', ''),
                'kind': s.get('kind', 'text'),
                'page': s.get('page'),
                'line_start': s.get('line_start'),
                'line_end': s.get('line_end'),
                'chunk_id': s.get('chunk_id', ''),
            },
            'similarity_score': s.get('score', 0.0),
        })
    return out


async def _rerank_order(query: str, snippets: list[str], timeout_s: int) -> tuple[list[int], int, bool]:
    settings = get_settings()
    if len(snippets) <= 1 or not settings.subcalls_enabled:
        return list(range(len(snippets))), 0, False
    llm = get_subcall_llm()
    prompt = (
        'Você é um reranker. Dada a pergunta e uma lista de trechos, retorne APENAS JSON com a ordem dos índices do melhor para o pior. '
        'Exemplo: [2,0,1].\n\n'
        f'Pergunta: {query}\n\nTrechos:\n' + '\n'.join([f'[{i}] {s}' for i, s in enumerate(snippets)])
    )
    t0 = time.time()
    try:
        async with _LLM_SEM:
            resp = await llm.chat([{'role': 'user', 'content': prompt}], max_tokens=1024, temperature=0.0, timeout_s=timeout_s)
        txt = (getattr(resp, 'text', '') or '').strip()
    except Exception:
        txt = ''
    order = None
    if txt:
        m = re.search(r'\[[\s\S]*?\]', txt)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, list):
                    order = [int(x) for x in parsed if isinstance(x, int) or str(x).isdigit()]
            except Exception:
                order = None
    if not order:
        order = list(range(len(snippets)))
    order = [i for i in order if 0 <= i < len(snippets)]
    if len(order) != len(snippets):
        order.extend([i for i in range(len(snippets)) if i not in order])
    return order, int((time.time() - t0) * 1000), True


async def _draft_answer(system_prompt: str, query: str, sources: list[dict], kb_only: bool, approach: str = "rerank") -> tuple[str, int, int]:
    settings = get_settings()
    if not settings.subcalls_enabled:
        return 'Evidências encontradas:\n\n' + '\n\n'.join([f"[{s['id']}] {s['snippet']}" for s in sources]), 0, 0

    t0 = time.time()
    llm = get_subcall_llm()
    q = (query or '').strip()

    # RLM real com REPL para abordagens que exigem decomposição profunda
    if approach in ("rag_rlm_rerank", "full_rlm_cag_graph_rerank", "full_adversarial"):
        try:
            from app.services.agents.rlm_repl import run_rlm_repl
            context_chunks = [
                {
                    "id": s["id"],
                    "snippet": s.get("snippet", ""),
                    "source_name": s.get("source_name", ""),
                    "chunk_id": s.get("chunk_id", ""),
                }
                for s in sources
            ]
            answer, subcalls = await run_rlm_repl(
                query=q,
                context_chunks=context_chunks,
                system_prompt=system_prompt,
                llm=llm,
                kb_only=kb_only,
                timeout_s=settings.request_timeout_s,
            )
            # Só retorna se REPL produziu resposta válida
            if answer and answer.strip() and "[sem resposta]" not in answer and "REPL falhou" not in answer:
                return answer, int((time.time() - t0) * 1000), subcalls
            # Resposta vazia — cai no pipeline clássico abaixo
            emit_event("engine.rlm_repl.empty", approach=approach, answer_len=len(answer or ""))
        except Exception as exc:
            emit_event("engine.rlm_repl.fallback", approach=approach, error=str(exc))

    # rerank: resposta direta sem decomposição
    # fallback de rag_rlm_rerank/full_* se REPL falhou
    subcalls = 0
    if approach == "rerank":
        subtasks = [q]
    elif approach == "rag_rlm_rerank":
        async with _LLM_SEM:
            subtasks = await plan_subtasks(llm, q, max_tasks=3, timeout_s=settings.request_timeout_s)
        subcalls += 1
    else:
        async with _LLM_SEM:
            subtasks = await plan_subtasks(llm, q, max_tasks=5, timeout_s=settings.request_timeout_s)
        subcalls += 1

    subtasks = subtasks[: max(1, min(len(subtasks), settings.max_subcalls - 2))]

    async def _run_one(stq: str) -> str:
        async with _LLM_SEM:
            return await answer_subtask(llm, system_prompt=system_prompt, question=stq, sources=sources, kb_only=kb_only, timeout_s=settings.request_timeout_s)

    answers = await asyncio.gather(*[_run_one(s) for s in subtasks])
    subcalls += len(subtasks)
    if len(answers) == 1:
        return answers[0], int((time.time() - t0) * 1000), subcalls
    async with _LLM_SEM:
        final = await synthesize_answer(llm, query=q, subanswers=answers, kb_only=kb_only, timeout_s=settings.request_timeout_s)
    subcalls += 1
    return final, int((time.time() - t0) * 1000), subcalls


async def _judge(query: str, answer: str, sources: list[dict], kb_only: bool) -> tuple[bool, str, int, int]:
    settings = get_settings()
    if not settings.judge_llm_enabled:
        return bool(sources), ('ok' if sources else 'sem fontes'), 0, 0
    llm = get_judge_llm()
    evidence = '\n'.join([f"[{s['id']}] {s['snippet']}" for s in sources])

    prompt = (
    'Responda APENAS com uma palavra: PASS, PASS_PARTIAL ou FAIL. Nada mais.\n\n'
    'Critério: a resposta está fundamentada nas evidências?\n'
    'PASS = sim. PASS_PARTIAL = parcialmente, mas explicita lacunas. FAIL = não.\n\n'
    f'KB-only={kb_only}\nPergunta: {query}\n\nResposta: {answer}\n\nEvidências:\n{evidence}'
    )

    t0 = time.time()
    try:
        async with _LLM_SEM:
            resp = await llm.chat([{'role': 'user', 'content': prompt}], max_tokens=1500, temperature=0.0, timeout_s=settings.request_timeout_s)
        txt = (getattr(resp, 'text', '') or '').strip()
    except Exception as exc:
        txt = f'FAIL: {exc}'
    up = txt.upper()
    if up.startswith('PASS_PARTIAL'):
        return True, txt, int((time.time() - t0) * 1000), 1
    if up.startswith('PASS'):
        return True, txt, int((time.time() - t0) * 1000), 1
    return False, txt or 'FAIL', int((time.time() - t0) * 1000), 1


async def run_rlm(namespaces: list[str], query: str, approach: ApproachMode, top_k: int, kb_only: bool) -> RunResult:
    settings = get_settings()
    trace_id = str(uuid.uuid4())
    system_prompt, cfg_kb_only = _cfg_system_prompt(
        namespaces[0] if namespaces else 'default',
        operation=approach,   # passa "rerank", "rag_rlm_rerank", etc.
    )
    if kb_only is None:
        kb_only = cfg_kb_only
    t0 = time.time()
    retrieval_ms = rerank_ms = llm_ms = subcalls = judge_calls = graph_edges = 0
    final_answer = ''
    judge_status = ''
    judge_ok = True
    sources: list[dict] = []
    gate_reasons: list[str] = []
    iter_i = 0
    last_candidates: list[dict] = []

    working_query = query
    for iter_i in range(settings.max_root_iters):
        h_main = hybrid_search(namespaces, working_query, 'text', settings.candidates_lex, settings.candidates_vec, max(top_k * 6, 60))
        retrieval_ms += h_main.retrieval_ms
        candidates = [{'chunk_id': c.chunk_id, 'score': c.score, 'meta': c.meta} for c in h_main.candidates]

        if approach in ('full_rlm_cag_graph_rerank', 'full_adversarial'):
            h_claim = hybrid_search(namespaces, working_query, 'claim', min(20, settings.candidates_lex), 0, 30)
            retrieval_ms += h_claim.retrieval_ms
            for cc in h_claim.candidates[:12]:
                ev = (cc.meta or {}).get('chunk_id') or (cc.meta or {}).get('evidence_chunk_id')
                if ev:
                    meta = fts_store.get_chunk(ev) or {'snippet': (cc.meta or {}).get('snippet', ''), 'kind': 'claim_evidence', 'source_name': (cc.meta or {}).get('source_name', '')}
                    candidates.insert(0, {'chunk_id': ev, 'score': cc.score, 'meta': meta})
            try:
                seed = [c.get('chunk_id', '') for c in candidates if c.get('chunk_id')][:3]
                extra_ids, graph_edges = graph_store.expand_chunks(seed, limit_edges=140, limit_chunks=60)
                existing = {c.get('chunk_id') for c in candidates if c.get('chunk_id')}
                for cid in extra_ids:
                    if cid in existing:
                        continue
                    meta = fts_store.get_chunk(cid) or {'snippet': '', 'kind': 'graph', 'source_name': ''}
                    candidates.append({'chunk_id': cid, 'score': 0.0001, 'meta': {**meta, 'kind': 'graph'}})
                    existing.add(cid)
            except Exception:
                pass

        last_candidates = candidates
        if approach in ('rerank', 'rag_rlm_rerank', 'full_rlm_cag_graph_rerank', 'full_adversarial') and candidates:
            top = candidates[: settings.rerank_top]
            order, ms, used = await _rerank_order(working_query, [(c.get('meta', {}) or {}).get('snippet', '') for c in top], settings.request_timeout_s)
            rerank_ms += ms
            subcalls += 1 if used else 0
            candidates = [top[i] for i in order if i < len(top)] + candidates[settings.rerank_top :]

        sources = _mk_sources(candidates, top_k)
        keep_mask = filter_promptish([s.get('snippet', '') for s in sources], allow_if_query_mentions_prompts=_query_mentions_prompts(working_query))
        sources = [s for s, keep in zip(sources, keep_mask) if keep]

        if kb_only and not sources:
            final_answer = (
                'Não encontrei evidências no seu Knowledge Base para responder com citações.\n\n'
                'O que fazer agora:\n'
                '1) Confirme se os arquivos foram ingeridos no mesmo namespace selecionado.\n'
                '2) Aumente Top-K (ex.: 12–20).\n'
                '3) Desmarque KB-only para permitir resposta geral.\n'
                '4) Faça a pergunta mais específica (ex.: cite seção/página/termo).'
            )
            judge_ok = False
            gate_reasons = ['KB-only: 0 fontes']
            break

        final_answer, ms, used = await _draft_answer(system_prompt, working_query, sources, kb_only, approach=approach)
        llm_ms += ms
        subcalls += used

        judge_ok, judge_status, ms, jc = await _judge(working_query, final_answer, sources, kb_only)
        llm_ms += ms
        judge_calls += jc

        g1 = evidence_gate(len(sources), kb_only)
        g2 = citation_gate(final_answer)
        gate_reasons = []
        if not g1.ok:
            gate_reasons.extend(g1.reasons)
        if not g2.ok:
            gate_reasons.extend(g2.reasons)
        if not judge_ok:
            gate_reasons.append('Judge FAIL')
        if g1.ok and g2.ok and judge_ok:
            break
        if iter_i + 1 >= settings.max_root_iters:
            break
        working_query = query + (' (contraexemplo, conflito, limitações, evidência contrária)' if approach == 'full_adversarial' else ' (definição técnica, método, baseline, algoritmo, ablação)')

    latency_ms = int((time.time() - t0) * 1000)
    metrics = {
        'trace_id': trace_id,
        'approach': approach,
        'namespace': ','.join(namespaces),
        'latency_ms': latency_ms,
        'retrieval_ms': retrieval_ms,
        'rerank_ms': rerank_ms,
        'llm_ms': llm_ms,
        'gates_failed': int(bool(gate_reasons)),
        'sources_used': len(sources),
        'subcalls': subcalls,
        'judge_calls': judge_calls,
        'judge_status': judge_status,
        'iters': iter_i,
        'graph_edges': graph_edges,
    }
    # Calcula faithfulness/citation para o compare ranquear corretamente
    try:
        from app.services.metrics import compute_metrics
        legacy_sources = _to_legacy_sources(sources)
        above = [s for s in legacy_sources if not s.get("below_threshold")]
        if final_answer and above:
            quality = compute_metrics(query, final_answer, above, {})
            metrics["faithfulness"] = quality.get("faithfulness", 0.0)
            metrics["citation_coverage"] = quality.get("citation_coverage", 0.0)
            metrics["answer_relevance"] = quality.get("answer_relevance", 0.0)
    except Exception:
        pass

    emit_event('advanced.chat', trace_id=trace_id, approach=approach, namespaces=namespaces, gate_reasons=gate_reasons[:6], sources_used=len(sources))
    return RunResult(answer=final_answer, sources=_to_legacy_sources(sources), metrics=metrics, trace_id=trace_id, debug={'judge_ok': judge_ok, 'judge_status': judge_status, 'gate_reasons': gate_reasons, 'candidate_count': len(last_candidates)})