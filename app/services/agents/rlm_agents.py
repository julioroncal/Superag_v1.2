from __future__ import annotations

import json
import re
from typing import Any

from app.providers.llm.base import LLMClient


def _extract_json(text: str) -> Any | None:
    if not text:
        return None
    m = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


async def plan_subtasks(llm: LLMClient, query: str, *, max_tasks: int = 4, timeout_s: int = 45) -> list[str]:
    prompt = (
        "Você é um planejador de tarefas para um sistema RLM. "
        f"Decomponha a pergunta em até {max_tasks} sub-perguntas curtas e independentes. "
        "Retorne APENAS JSON com uma lista de strings."
        f"\n\nPergunta: {query}"
    )
    resp = await llm.chat([{"role": "user", "content": prompt}], max_tokens=1500, temperature=0.0, timeout_s=timeout_s)
    obj = _extract_json((getattr(resp, 'text', '') or '').strip())
    if isinstance(obj, list):
        out = [str(x).strip() for x in obj if str(x).strip()]
        return out[:max_tasks] or [query]
    return [query]


async def answer_subtask(llm: LLMClient, *, system_prompt: str, question: str, sources: list[dict], kb_only: bool, timeout_s: int) -> str:
    evidence = "\n".join([f"[{s['id']}] {s.get('snippet','')}" for s in sources])
    rules = (
        "Use SOMENTE as evidências. Cada afirmação factual deve ter citação [id]. "
        "Se faltar evidência, diga explicitamente o que não dá para afirmar."
        if kb_only else
        "Use preferencialmente as evidências e cite [id] quando possível."
    )
    prompt = f"{system_prompt}\n\n{rules}\nPergunta: {question}\n\nEvidências:\n{evidence}"
    
    import logging
    log = logging.getLogger(__name__)
    
    try:
        resp = await llm.chat(
            [{"role": "user", "content": prompt}],
            max_tokens=5000,
            temperature=0.2,
            timeout_s=timeout_s,
        )
        text = (getattr(resp, 'text', '') or '').strip()
        if not text:
            log.warning("answer_subtask: LLM retornou texto vazio. resp=%r", resp)
        return text or '(sem resposta do LLM)'
    except Exception as exc:
        log.error("answer_subtask falhou: %s", exc, exc_info=True)
        return f'(erro no LLM: {exc})'


async def synthesize_answer(llm: LLMClient, *, query: str, subanswers: list[str], kb_only: bool, timeout_s: int) -> str:
    joined = "\n\n".join([f"Sub-resposta {i+1}:\n{a}" for i, a in enumerate(subanswers)])
    prompt = (
        "Combine as sub-respostas em uma resposta final. Preserve as citações [id]. "
        "Se houver lacunas, inclua uma seção 'O que não dá para afirmar com as evidências'."
        f"\n\nKB-only={kb_only}\nPergunta original: {query}\n\n{joined}"
    )
    resp = await llm.chat([{"role": "user", "content": prompt}], max_tokens=5000, temperature=0.1, timeout_s=timeout_s)
    return (getattr(resp, 'text', '') or '').strip() or 'Não foi possível sintetizar a resposta.'
