"""Deep Agent RAG service — reasoning over retrieved knowledge.

Wave 4 focuses on scientific robustness:
1. request-local state + deep observability spans/traces,
2. calibrated retrieval visibility (instead of brittle fixed score filters),
3. corpus-centric namespace summaries,
4. evidence retrieval over resolved sources for follow-up questions,
5. stricter KB-grounding when the corpus does not support an answer.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from app.config import get_settings
from app.services.conversation_state import get_last_resolved_source, set_last_resolved_source
from app.services.llm_factory import make_chat_llm, make_summary_llm, make_verifier_llm
from app.services.observability import emit_event, set_trace_meta, span
from app.services.memory_manager import retrieve_memory_pack, write_memory_event
from app.services.prompt_store import compile_config
from app.services.verification_service import verify_response

log = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = """Você é o SupeRAG, um assistente avançado de conhecimento.

Seu papel:
1. Use a ferramenta search_knowledge_base para recuperar informações relevantes.
2. Se os resultados iniciais forem insuficientes, use refine_search com uma reformulação da consulta.
3. Apresente as informações recuperadas de forma completa e na íntegra ao usuário.
4. Sempre cite os documentos-fonte.
5. Se a base de conhecimento não contiver informações relevantes, informe claramente.
6. Sempre cite os documentos-fonte.

Regras:
- Fundamente cada afirmação no conteúdo recuperado. Nunca invente.
- Responda no mesmo idioma da pergunta do usuário.
- Organize a resposta de forma legível (use títulos, tópicos, tabelas quando apropriado).
- Quando o usuário pedir evidência, priorize trechos, fonte, página e chunk.
"""

MIN_COSINE_SCORE = 0.60

KB_ONLY_DIRECTIVE = (
    "\n\n[MODO ESTRITO KB-ONLY — ATIVO]\n"
    "REGRAS OBRIGATÓRIAS — violação é PROIBIDA:\n"
    "1. Você pode SOMENTE usar informações presentes no CONTEXTO fornecido abaixo.\n"
    "2. Você NÃO DEVE usar seus dados de treinamento, conhecimento geral ou qualquer informação externa.\n"
    "3. Você PODE sintetizar, resumir, reorganizar e combinar informações de diferentes trechos do CONTEXTO.\n"
    "4. Você NÃO PODE inventar fatos, dados, números ou nomes que não estejam no CONTEXTO.\n"
    "5. NÃO pesquise na internet, NÃO adivinhe, NÃO complete lacunas com conhecimento prévio.\n"
    "6. Cite fontes por número [1], [2] e assim por diante, sempre amarrando cada afirmação a uma fonte.\n"
    "[FIM DO MODO ESTRITO KB-ONLY]\n"
)

SUMMARY_QUERY_PATTERNS = [
    "resuma o namespace",
    "resumo do namespace",
    "resuma o documento",
    "resumo do documento",
    "resuma o paper",
    "resumo do paper",
    "visão geral do documento",
    "visao geral do documento",
    "visão geral do paper",
    "visao geral do paper",
    "resumo técnico do documento",
    "resumo tecnico do documento",
    "resumo técnico do paper",
    "resumo tecnico do paper",
    "pontos fortes e fracos do documento",
    "pontos fortes e fracos do paper",
    "analise o documento ingerido",
    "analise o paper",
    "faça um resumo técnico detalhado do documento ingerido",
    "faca um resumo tecnico detalhado do documento ingerido",
]

EVIDENCE_QUERY_TERMS = [
    "trechos exatos",
    "cite por fonte e página",
    "cite por fonte e pagina",
    "cite por página",
    "cite por pagina",
    "evidências",
    "evidencias",
    "que trechos",
    "quais trechos",
    "onde o paper diz",
    "onde o documento diz",
    "mostre as fontes",
    "mostre as evidências",
    "mostre as evidencias",
    "qual trecho",
    "quais partes",
]

FOLLOWUP_REFERENCE_TERMS = [
    "o paper",
    "esse paper",
    "este paper",
    "esse documento",
    "este documento",
    "a fonte anterior",
    "o documento",
    "o artigo",
    "esse artigo",
    "este artigo",
]

FOLLOWUP_ANALYSIS_TERMS = [
    "limitação",
    "limitacao",
    "limitações",
    "limitacoes",
    "pontos fracos",
    "pontos fortes",
    "metodológico",
    "metodologico",
    "computacional",
    "teórico",
    "teorico",
    "conclusão",
    "conclusao",
    "método",
    "metodo",
]

OUT_OF_SCOPE_PATTERNS = [
    "capital da frança",
    "capital da franca",
    "presidente",
    "cotação do dólar",
    "cotacao do dolar",
    "previsão do tempo",
    "previsao do tempo",
]


@dataclass
class RetrievalContext:
    namespace: str = "default"
    top_k: int = 5
    use_rerank: bool = False
    include_below_threshold: bool = False
    similarity_threshold: float = MIN_COSINE_SCORE
    retrieval_mode: str = "auto"
    lf_config: dict = field(default_factory=dict)
    user_login: str = ""
    memory_scope_id: str = ""

    all_docs_by_key: dict[str, Any] = field(default_factory=dict)
    visible_docs_by_key: dict[str, Any] = field(default_factory=dict)
    retrieval_queries: list[str] = field(default_factory=list)
    tool_used: bool = False
    resolved_source_name: str | None = None

    def register_docs(self, docs: list[Any]) -> None:
        for doc in docs:
            key = _doc_key(doc)
            self.all_docs_by_key[key] = doc
            meta = _safe_metadata(doc)
            if self.include_below_threshold or not meta.get("below_threshold", False):
                self.visible_docs_by_key[key] = doc

    @property
    def all_docs(self) -> list[Any]:
        return list(self.all_docs_by_key.values())

    @property
    def visible_docs(self) -> list[Any]:
        return list(self.visible_docs_by_key.values())


class GuardrailBlocked(Exception):
    pass


def _get_prompt_config(namespace: str):
    from app.services.prompt_store import get_config

    return get_config(namespace)


def _get_memory_context(namespace: str, memory_scope_id: str = "", *, user_login: str = "", query: str = "") -> dict[str, Any]:
    scope = (memory_scope_id or "").strip()
    if not scope:
        return {}
    try:
        return retrieve_memory_pack(
            namespace=namespace,
            user_login=user_login or "anonymous",
            project_id=scope,
            chat_id=scope,
            query=query,
        )
    except Exception as exc:
        emit_event("agent.memory_context.failed", level="warning", namespace=namespace, scope_id=scope, error=str(exc))
        return {}


def _fix_mojibake(text: str) -> str:
    if not text:
        return text
    try:
        repaired = text.encode("latin-1").decode("utf-8")
        if repaired != text:
            return repaired
    except (UnicodeDecodeError, UnicodeEncodeError):
        pass
    return text


def _coerce_text(content: Any) -> str:
    if isinstance(content, str):
        return _fix_mojibake(content)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return _fix_mojibake("\n".join(p for p in parts if p).strip())
    return _fix_mojibake(str(content) if content is not None else "")


def _safe_metadata(doc: Any) -> dict[str, Any]:
    meta = getattr(doc, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}
        doc.metadata = meta
    return meta


def _doc_key(doc: Any) -> str:
    meta = _safe_metadata(doc)
    raw = (
        f"{meta.get('source_name','')}|{meta.get('source_type','')}|{meta.get('page', '')}|"
        f"{meta.get('chunk_id', '')}|{getattr(doc, 'page_content', '')}"
    )
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower())


def _token_overlap(source: str, target: str) -> float:
    src = Counter(_tokenize(source))
    tgt = set(_tokenize(target))
    if not src:
        return 0.0
    matched = sum(v for k, v in src.items() if k in tgt)
    return matched / max(1, sum(src.values()))


def _source_ref(meta: dict[str, Any], ordinal: int | None = None) -> str:
    page = meta.get("page")
    source_name = str(meta.get("source_name", "desconhecido"))
    chunk = meta.get("chunk_index", meta.get("chunk_id", "?"))
    if page not in (None, "", "?"):
        return f"{source_name} · p.{page} · chunk {chunk}"
    return f"{source_name} · chunk {chunk}"


def _build_source_list(docs: list[Any]) -> list[dict]:
    sources: list[dict] = []
    for i, doc in enumerate(docs, 1):
        meta = dict(_safe_metadata(doc))
        content = _fix_mojibake(getattr(doc, "page_content", "") or "")
        item = {
            "id": i,
            "content": content,
            "preview": content[:350],
            "metadata": meta,
            "below_threshold": meta.get("below_threshold", False),
            "source_ref": _source_ref(meta, i),
        }
        for key in ("similarity_score", "rerank_score", "evidence_score", "adaptive_visibility"):
            if key in meta:
                item[key] = meta[key]
        sources.append(item)
    return sources


def _resolved_source_payload(docs: list[Any] | None) -> dict[str, Any] | None:
    if not docs:
        return None
    counts: Counter[str] = Counter()
    doc_by_source: dict[str, Any] = {}
    for doc in docs:
        meta = _safe_metadata(doc)
        source_name = str(meta.get("source_name", "")).strip()
        if not source_name:
            continue
        counts[source_name] += 1
        doc_by_source.setdefault(source_name, doc)
    if not counts:
        return None
    source_name, count = counts.most_common(1)[0]
    doc = doc_by_source[source_name]
    return {
        "source_name": source_name,
        "title": str(_safe_metadata(doc).get("title", "")),
        "metadata": {"chunk_count": count},
    }


def _remember_resolved_source(ctx: RetrievalContext, docs: list[Any], reason: str) -> None:
    if not ctx.user_login or not docs:
        return
    payload = _resolved_source_payload(docs)
    if not payload:
        return
    set_last_resolved_source(
        ctx.user_login,
        ctx.namespace,
        memory_scope_id=ctx.memory_scope_id,
        source_name=payload["source_name"],
        title=payload.get("title", ""),
        reason=reason,
        metadata=payload.get("metadata", {}),
    )
    ctx.resolved_source_name = payload["source_name"]
    emit_event(
        "conversation.resolved_source",
        namespace=ctx.namespace,
        user_login=ctx.user_login,
        source_name=payload["source_name"],
        reason=reason,
    )


def _is_namespace_summary_request(query: str) -> bool:
    q = (query or "").strip().lower()
    return bool(q) and any(pattern in q for pattern in SUMMARY_QUERY_PATTERNS)


def _has_followup_reference(query: str) -> bool:
    q = (query or "").strip().lower()
    return any(term in q for term in FOLLOWUP_REFERENCE_TERMS)


def _is_evidence_request(query: str) -> bool:
    q = (query or "").strip().lower()
    if not q:
        return False
    if any(term in q for term in EVIDENCE_QUERY_TERMS):
        return True
    return _has_followup_reference(q) and ("fonte" in q or "pagina" in q or "trecho" in q or "evid" in q)


def _looks_like_document_followup(query: str, ctx: RetrievalContext) -> bool:
    q = (query or "").strip().lower()
    if not q or not ctx.user_login:
        return False
    remembered = get_last_resolved_source(ctx.user_login, ctx.namespace, ctx.memory_scope_id)
    if not remembered:
        return False
    if _has_followup_reference(q):
        return True
    if q.startswith("e quanto") or q.startswith("e sobre"):
        return True
    return any(term in q for term in FOLLOWUP_ANALYSIS_TERMS) and len(_tokenize(q)) <= 18


def _query_is_explicitly_out_of_scope(query: str) -> bool:
    q = (query or "").strip().lower()
    return any(pattern in q for pattern in OUT_OF_SCOPE_PATTERNS)


def _doc_sort_key(doc: Any) -> tuple[int, int]:
    meta = _safe_metadata(doc)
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


def _select_representative_docs(docs: list[Any], max_docs: int = 4) -> list[Any]:
    if not docs:
        return []
    docs = sorted(docs, key=_doc_sort_key)
    if len(docs) <= max_docs:
        return docs
    points = sorted(set([0, len(docs) // 3, (2 * len(docs)) // 3, len(docs) - 1]))
    selected: list[Any] = []
    seen: set[str] = set()
    for idx in points:
        if 0 <= idx < len(docs):
            doc = docs[idx]
            key = _doc_key(doc)
            if key not in seen:
                selected.append(doc)
                seen.add(key)
    for doc in docs:
        if len(selected) >= max_docs:
            break
        key = _doc_key(doc)
        if key not in seen:
            selected.append(doc)
            seen.add(key)
    return selected[:max_docs]


def _get_namespace_summary_docs(namespace: str, max_sources: int = 3, max_docs_per_source: int = 4) -> list[Any]:
    from app.services.vectorstore import get_source_documents, list_sources

    with span("agent.get_namespace_summary_docs", namespace=namespace, max_sources=max_sources, max_docs_per_source=max_docs_per_source):
        sources = list_sources(namespace)
        if not sources:
            emit_event("agent.namespace_summary.no_sources", namespace=namespace)
            return []
        sources = sorted(sources, key=lambda s: s.get("chunks", 0), reverse=True)
        selected_docs: list[Any] = []
        for src in sources[:max_sources]:
            source_name = src.get("source_name", "")
            docs = get_source_documents(namespace, source_name, limit=40)
            if not docs:
                continue
            reps = _select_representative_docs(docs, max_docs=max_docs_per_source)
            selected_docs.extend(reps)
        deduped: dict[str, Any] = {}
        for doc in selected_docs:
            deduped[_doc_key(doc)] = doc
        result = list(deduped.values())
        emit_event(
            "agent.namespace_summary.docs",
            namespace=namespace,
            doc_count=len(result),
            source_names=[_safe_metadata(d).get("source_name", "?") for d in result],
        )
        return result


def _rank_source_docs_for_evidence(query: str, docs: list[Any], top_k: int) -> list[Any]:
    scored: list[tuple[float, Any]] = []
    for doc in docs:
        score = _token_overlap(getattr(doc, "page_content", ""), query)
        meta = _safe_metadata(doc)
        meta["evidence_score"] = round(float(score), 6)
        scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:max(1, top_k)]]


def _resolve_active_source(ctx: RetrievalContext, query: str, candidate_docs: list[Any] | None = None) -> str | None:
    q = (query or "").lower()
    remembered = get_last_resolved_source(ctx.user_login, ctx.namespace, ctx.memory_scope_id) if ctx.user_login else None

    if candidate_docs:
        for doc in candidate_docs:
            source_name = str(_safe_metadata(doc).get("source_name", "")).strip()
            if source_name and source_name.lower() in q:
                return source_name

    if remembered:
        source_name = str(remembered.get("source_name", "")).strip()
        title = str(remembered.get("title", "")).strip().lower()
        if source_name and (source_name.lower() in q or (title and title in q) or _has_followup_reference(q)):
            return source_name

    if candidate_docs:
        counts: Counter[str] = Counter()
        for doc in candidate_docs:
            source_name = str(_safe_metadata(doc).get("source_name", "")).strip()
            if source_name:
                counts[source_name] += 1
        if counts:
            return counts.most_common(1)[0][0]

    return str(remembered.get("source_name", "")).strip() if remembered else None


def _answer_namespace_summary(
    effective_query: str,
    namespace: str,
    ctx: RetrievalContext,
    temperature: float,
    attached_context: str = "",
    attached_name: str = "",
) -> tuple[str, list[dict]]:
    docs = _get_namespace_summary_docs(namespace=namespace, max_sources=max(1, min(ctx.top_k, 4)), max_docs_per_source=4)
    if not docs:
        return ("Não encontrei conteúdo suficiente no namespace para gerar um resumo global.", [])

    for doc in docs:
        _safe_metadata(doc)["below_threshold"] = False
        _safe_metadata(doc)["adaptive_visibility"] = True
    ctx.register_docs(docs)

    kb_context = "\n\n---\n\n".join(
        f"[{i+1}] ({_source_ref(_safe_metadata(d), i+1)})\n{d.page_content[:12000]}"
        for i, d in enumerate(docs)
    )
    if attached_context:
        kb_context = f"[DOCUMENTO ANEXADO: {attached_name}]\n{attached_context[:40000]}\n\n[RESUMO DO NAMESPACE]\n{kb_context}"

    kb_only = _is_kb_only(namespace)
    system_prompt = _build_system_prompt(namespace)
    summary_system = (
        system_prompt
        + "\n\n"
        + "Você está em MODO DE VISÃO GLOBAL DO NAMESPACE.\n"
          "Sua tarefa é produzir uma síntese técnica do conteúdo representativo recuperado do namespace inteiro, e não apenas responder a uma consulta pontual.\n"
          "Organize a resposta com: 1. objetivo principal 2. método / abordagem 3. pontos fortes 4. limitações 5. conclusões 6. citações de fontes.\n"
          "Para cada seção, amarre as afirmações a referências [1], [2], etc.\n"
          "Use apenas o conteúdo fornecido no CONTEXTO.\n"
          "Se o conteúdo for insuficiente, diga isso explicitamente.\n"
          "Responda no mesmo idioma da pergunta do usuário."
    )

    with span("agent.answer_namespace_summary", namespace=namespace, source_count=len(docs)):
        llm = make_summary_llm(temperature=0.0 if kb_only else min(temperature, 0.35))
        response = llm.invoke(
            [
                {"role": "system", "content": summary_system},
                {"role": "user", "content": f"PERGUNTA/INTENÇÃO DO USUÁRIO:\n{effective_query}\n\nCONTEXTO GLOBAL DO NAMESPACE:\n{kb_context[:90000]}"},
            ],
            config=ctx.lf_config,
        )
    sources = _build_source_list(docs)
    _remember_resolved_source(ctx, docs, reason="namespace_summary")
    return _coerce_text(getattr(response, "content", "")), sources


def _answer_evidence_request(
    effective_query: str,
    namespace: str,
    ctx: RetrievalContext,
    temperature: float,
) -> tuple[str, list[dict]]:
    from app.services.reranker import rerank
    from app.services.vectorstore import get_source_documents, list_sources

    with span("agent.answer_evidence_request", namespace=namespace):
        source_name = _resolve_active_source(ctx, effective_query, ctx.all_docs)
        if not source_name:
            sources = list_sources(namespace)
            if len(sources) == 1:
                source_name = sources[0].get("source_name", "")

        if not source_name:
            return (
                "Não consegui resolver automaticamente qual documento está em foco. Informe o título ou a fonte exata do paper para que eu localize os trechos e páginas com precisão.",
                [],
            )

        docs = get_source_documents(namespace, source_name, limit=80)
        if not docs:
            return (f"Não encontrei chunks suficientes da fonte '{source_name}' para recuperar evidências localizadas.", [])

        ranked = _rank_source_docs_for_evidence(effective_query, docs, max(ctx.top_k * 2, 8))
        if ctx.use_rerank and len(ranked) > ctx.top_k:
            try:
                ranked = rerank(effective_query, ranked, top_k=min(ctx.top_k, len(ranked)), lf_config=ctx.lf_config)
            except Exception as exc:
                emit_event("agent.evidence.rerank_failed", level="warning", error=str(exc))
                ranked = ranked[: ctx.top_k]
        else:
            ranked = ranked[: ctx.top_k]

        for doc in ranked:
            meta = _safe_metadata(doc)
            meta["below_threshold"] = False
            meta["adaptive_visibility"] = True
        ctx.register_docs(ranked)

        evidence_context = "\n\n---\n\n".join(
            f"[{i+1}] ({_source_ref(_safe_metadata(doc), i+1)})\n{doc.page_content[:12000]}"
            for i, doc in enumerate(ranked)
        )
        system_prompt = _build_system_prompt(namespace, ctx.memory_scope_id, user_login=ctx.user_login, query=effective_query)
        evidence_system = (
            system_prompt
            + "\n\n"
            + "Você está em MODO DE EVIDÊNCIA LOCALIZADA.\n"
              "O documento-alvo já foi resolvido. Sua tarefa é identificar quais trechos sustentam a resposta pedida.\n"
              "Regras obrigatórias:\n"
              "1. Use apenas os trechos fornecidos.\n"
              "2. Cite cada afirmação usando referências [1], [2], etc.\n"
              "3. Sempre inclua fonte e página/chunk quando disponíveis.\n"
              "4. Se não houver evidência suficiente para um ponto, diga isso explicitamente.\n"
              "5. Quando o usuário pedir 'trechos exatos', inclua excertos curtos e objetivos, evitando transcrições longas."
        )
        llm = make_summary_llm(temperature=min(temperature, 0.2))
        response = llm.invoke(
            [
                {"role": "system", "content": evidence_system},
                {
                    "role": "user",
                    "content": (
                        f"PERGUNTA DO USUÁRIO:\n{effective_query}\n\n"
                        f"FONTE RESOLVIDA:\n{source_name}\n\n"
                        f"TRECHOS CANDIDATOS:\n{evidence_context[:90000]}"
                    ),
                },
            ],
            config=ctx.lf_config,
        )
        sources = _build_source_list(ranked)
        _remember_resolved_source(ctx, ranked, reason="evidence_request")
        return _coerce_text(getattr(response, "content", "")), sources


def _apply_input_guardrail(query: str, guardrail: str, lf_config: dict) -> str:
    if not guardrail.strip():
        return query
    llm = make_verifier_llm(temperature=0)
    messages = [
        {
            "role": "system",
            "content": (
                "Você é um guardrail de entrada. Avalie a consulta do usuário de acordo com as regras abaixo.\n\n"
                "REGRAS:\n" + guardrail + "\n\n"
                "Se PERMITIDA: responda com EXATAMENTE a consulta original (você pode reformular apenas para clareza).\n"
                "Se BLOQUEADA: responda com BLOQUEADO: seguido de uma breve justificativa.\n"
                "Nada mais."
            ),
        },
        {"role": "user", "content": query},
    ]
    response = llm.invoke(messages, config=lf_config)
    result = _coerce_text(getattr(response, "content", "")).strip()
    if result.upper().startswith("BLOCKED:") or result.upper().startswith("BLOQUEADO:"):
        raise GuardrailBlocked(result)
    return result or query


def _apply_output_guardrail(answer: str, guardrail: str, lf_config: dict) -> str:
    if not guardrail.strip():
        return answer
    llm = make_verifier_llm(temperature=0, seed=42)
    messages = [
        {
            "role": "system",
            "content": (
                "Você é um sistema de segurança (Output Guardrail) rigoroso.\n"
                "Sua tarefa é validar se a resposta abaixo respeita estas diretrizes:\n"
                f"--- DIRETRIZES ---\n{guardrail}\n------------------\n\n"
                "INSTRUÇÕES DE SAÍDA:\n"
                "1. Se a resposta estiver correta: retorne EXATAMENTE o texto original, sem aspas ou comentários.\n"
                "2. Se a resposta violar as regras mas puder ser corrigida: retorne apenas o texto corrigido.\n"
                "3. Se o conteúdo for ofensivo ou perigoso: retorne 'BLOQUEADO: [motivo]'.\n\n"
                "PROIBIDO: não adicione explicações como 'Aqui está sua resposta'."
            ),
        },
        {"role": "user", "content": answer},
    ]
    response = llm.invoke(messages, config=lf_config)
    result = _coerce_text(getattr(response, "content", "")).strip()
    if result.upper().startswith("BLOCKED:") or result.upper().startswith("BLOQUEADO:"):
        raise GuardrailBlocked(result)
    return result or answer


def _apply_kb_only_guardrail(answer: str, context: str, lf_config: dict) -> str:
    llm = make_verifier_llm(temperature=0)
    messages = [
        {
            "role": "system",
            "content": (
                "Você é um verificador de conformidade para um sistema RAG.\n\n"
                "TAREFA: Verifique se a RESPOSTA é fundamentada no CONTEXTO.\n\n"
                "PERMITIDO:\n"
                "- Sintetizar, resumir, reorganizar e parafrasear informações presentes no CONTEXTO.\n"
                "- Combinar informações de diferentes trechos do CONTEXTO para formar uma resposta coerente.\n"
                "- Usar linguagem própria para explicar o que está no CONTEXTO.\n\n"
                "PROIBIDO:\n"
                "- Afirmações factuais sem base no CONTEXTO.\n"
                "- Dados, números, nomes ou fatos que não aparecem em nenhum trecho do CONTEXTO.\n\n"
                "AÇÃO:\n"
                "- Se a RESPOSTA contém mistura de conteúdo fundamentado e não fundamentado, remova apenas as partes não fundamentadas.\n"
                "- Se a RESPOSTA é inteiramente baseada no CONTEXTO, retorne-a inalterada.\n"
                "Preserve o idioma, a formatação e as citações.\n"
                "Retorne APENAS a resposta final."
            ),
        },
        {"role": "user", "content": f"CONTEXTO:\n{context[:60000]}\n\n---\n\nRESPOSTA AJUSTADA:\n{answer}"},
    ]
    response = llm.invoke(messages, config=lf_config)
    return _coerce_text(getattr(response, "content", "")).strip() or answer


def _is_kb_only(namespace: str) -> bool:
    config = _get_prompt_config(namespace)
    return bool(config and config.kb_only)


def _build_system_prompt(namespace: str, memory_scope_id: str = "", *, user_login: str = "", query: str = "") -> str:
    config = _get_prompt_config(namespace)
    base = config.system_prompt if config and config.system_prompt.strip() else DEFAULT_SYSTEM_PROMPT
    compiled = compile_config(namespace, base, memory_context=_get_memory_context(namespace, memory_scope_id, user_login=user_login, query=query))
    prompt = compiled.system_prompt
    if config and config.kb_only and KB_ONLY_DIRECTIVE not in prompt:
        prompt += KB_ONLY_DIRECTIVE
    return prompt


def _score_is_relevant(raw_score: float, threshold: float, score_mode: str) -> bool:
    if score_mode == "distance":
        return raw_score <= threshold
    return raw_score >= threshold


def _score_sort_key(score: float, score_mode: str) -> float:
    return -score if score_mode == "distance" else score


def _apply_visibility_policy(docs: list[Any], ctx: RetrievalContext) -> list[Any]:
    settings = get_settings()
    score_mode = settings.retrieval_score_mode
    threshold = max(0.0, min(1.0, ctx.similarity_threshold or settings.retrieval_threshold_default))
    min_visible = max(1, settings.retrieval_min_visible_docs)
    adaptive_floor = settings.retrieval_adaptive_floor

    scored: list[tuple[float, Any]] = []
    for doc in docs:
        meta = _safe_metadata(doc)
        raw_score = float(meta.get("similarity_score", 0.0))
        meta["score_mode"] = score_mode
        meta["retrieval_threshold"] = threshold
        meta["below_threshold"] = not _score_is_relevant(raw_score, threshold, score_mode)
        meta["adaptive_visibility"] = False
        scored.append((raw_score, doc))

    if not docs:
        return []

    visible = [doc for _, doc in scored if not _safe_metadata(doc).get("below_threshold", False)]
    if visible or ctx.include_below_threshold:
        return docs if ctx.include_below_threshold else visible

    # Adaptive rescue: if the query landed on the right source family but absolute
    # scores are lower than the UI slider expects, keep the strongest few docs.
    ordered = sorted(scored, key=lambda item: _score_sort_key(item[0], score_mode), reverse=True)
    best_score = ordered[0][0]
    rescued: list[Any] = []
    for raw_score, doc in ordered[:min_visible * 3]:
        meta = _safe_metadata(doc)
        if score_mode == "distance":
            rescue_ok = raw_score <= max(threshold, best_score + 0.12)
        else:
            rescue_ok = raw_score >= max(adaptive_floor, best_score * 0.55)
        if rescue_ok:
            meta["below_threshold"] = False
            meta["adaptive_visibility"] = True
            rescued.append(doc)
        if len(rescued) >= min_visible:
            break

    emit_event(
        "agent.retrieve.adaptive_visibility",
        namespace=ctx.namespace,
        score_mode=score_mode,
        threshold=threshold,
        best_score=best_score,
        rescued=len(rescued),
    )
    return rescued


def _retrieve(query: str, ctx: RetrievalContext, lf_config: dict | None = None) -> list[Any]:
    ns = ctx.namespace
    top_k = ctx.top_k
    with span(
        "agent.retrieve",
        namespace=ns,
        top_k=top_k,
        use_rerank=ctx.use_rerank,
        threshold=ctx.similarity_threshold,
        query_preview=query[:120],
    ):
        if ctx.use_rerank:
            from app.services.reranker import rerank
            from app.services.vectorstore import similarity_search_overretrieve

            candidates = similarity_search_overretrieve(query, namespace=ns, top_k=top_k, multiplier=4)
            reranked = rerank(query, candidates, top_k=top_k, lf_config=lf_config or ctx.lf_config)
            reranked_ids = {_doc_key(d) for d in reranked}
            remaining = [d for d in candidates if _doc_key(d) not in reranked_ids]
            docs = reranked + remaining
        else:
            from app.services.vectorstore import similarity_search

            retrieve_k = max(top_k * 2, top_k + 5)
            docs = similarity_search(query, namespace=ns, top_k=retrieve_k)

        for doc in docs:
            doc.page_content = _fix_mojibake(getattr(doc, "page_content", "") or "")

        ctx.retrieval_queries.append(query)
        visible = _apply_visibility_policy(docs, ctx)
        ctx.register_docs(docs)
        emit_event(
            "agent.retrieve.result",
            namespace=ns,
            total_docs=len(docs),
            visible_docs=len(visible),
            source_names=[_safe_metadata(d).get("source_name", "?") for d in docs[:10]],
            doc_scores=[_safe_metadata(d).get("similarity_score", None) for d in docs[:10]],
            adaptive_visible=sum(1 for d in docs if _safe_metadata(d).get("adaptive_visibility")),
        )
        return docs


def _filter_above_threshold(docs: list[Any], ctx: RetrievalContext) -> list[Any]:
    if ctx.include_below_threshold:
        return list(docs)
    return [d for d in docs if not _safe_metadata(d).get("below_threshold", False)]


def _namespace_has_sources(namespace: str) -> bool:
    from app.services.vectorstore import list_sources

    try:
        return len(list_sources(namespace)) > 0
    except Exception:
        return False


def _unavailable_answer(namespace: str) -> str:
    if _is_kb_only(namespace):
        return "Esta informação não está disponível na base de conhecimento deste namespace."
    return "Não encontrei evidência suficiente na base de conhecimento deste namespace para responder com segurança."


def _maybe_enforce_grounding(answer: str, sources: list[dict], namespace: str) -> str:
    settings = get_settings()
    if not settings.strict_kb_grounding:
        return answer
    if any(not s.get("below_threshold") for s in sources):
        return answer
    return _unavailable_answer(namespace)


def _should_summary_fallback(query: str, namespace: str) -> bool:
    settings = get_settings()
    if not settings.retrieval_auto_fallback_to_summary:
        return False
    if _query_is_explicitly_out_of_scope(query):
        return False
    return _is_namespace_summary_request(query)


def _get_tools(ctx: RetrievalContext):
    from langchain_core.tools import tool

    compiled = compile_config(ctx.namespace, _build_system_prompt(ctx.namespace, ctx.memory_scope_id, user_login=ctx.user_login), memory_context=_get_memory_context(ctx.namespace, ctx.memory_scope_id, user_login=ctx.user_login))
    contract_map = {tool.name: tool for tool in compiled.tool_contracts}

    search_contract = contract_map.get("search_knowledge_base")
    refine_contract = contract_map.get("refine_search")

    @tool(description=(search_contract.description if search_contract else "Busca na base de conhecimento informações relevantes para a consulta."))
    def search_knowledge_base(query: str) -> str:
        ctx.tool_used = True
        docs = _filter_above_threshold(_retrieve(query, ctx), ctx)
        if not docs:
            return "Nenhum documento relevante encontrado na base de conhecimento."
        parts = []
        for i, doc in enumerate(docs, 1):
            meta = _safe_metadata(doc)
            source = _source_ref(meta, i)
            score_info = ""
            if "rerank_score" in meta:
                score_info = f" | relevância: {meta['rerank_score']}/10"
            elif "similarity_score" in meta:
                score_info = f" | score: {meta['similarity_score']}"
            parts.append(f"[{i}] (fonte: {source}{score_info})\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)

    @tool(description=(refine_contract.description if refine_contract else "Realiza uma busca refinada quando os resultados iniciais são insuficientes."))
    def refine_search(query: str) -> str:
        ctx.tool_used = True
        return search_knowledge_base.invoke({"query": query})

    @tool(description="Lê a memória estruturada do projeto/chat atual para ajudar no planejamento e na continuidade do trabalho.")
    def read_project_memory(query: str = "") -> str:
        ctx.tool_used = True
        pack = retrieve_memory_pack(
            namespace=ctx.namespace,
            user_login=ctx.user_login or "anonymous",
            project_id=ctx.memory_scope_id,
            chat_id=ctx.memory_scope_id,
            query=query,
        )
        return json.dumps(pack, ensure_ascii=False, indent=2)[:24000]

    @tool(description="Registra uma nota importante na memória do projeto atual quando houver um fato, decisão ou conclusão que mereça persistência.")
    def write_project_note(note: str) -> str:
        ctx.tool_used = True
        scope = (ctx.memory_scope_id or "").strip()
        if not scope:
            return "Nenhum projeto ou chat com memória persistente está ativo."
        payload = write_memory_event(
            namespace=ctx.namespace,
            user_login=ctx.user_login or "anonymous",
            project_id=scope,
            chat_id=scope,
            event_type="project_note",
            content=note,
            title="agent_project_note",
            importance=0.7,
            confidence=0.8,
            metadata={"writer": "agent_tool"},
        )
        return f"Nota persistida: {payload['title']}"

    @tool(description="Lista um resumo dos artefatos relevantes do projeto/chat atual, como runs, imagens e fontes resolvidas.")
    def list_project_artifacts(query: str = "") -> str:
        ctx.tool_used = True
        pack = retrieve_memory_pack(
            namespace=ctx.namespace,
            user_login=ctx.user_login or "anonymous",
            project_id=ctx.memory_scope_id,
            chat_id=ctx.memory_scope_id,
            query=query,
        )
        return json.dumps({
            "resolved_source": pack.get("resolved_source"),
            "artifact_overview": pack.get("artifact_overview", []),
            "semantic_memory": pack.get("semantic_memory", [])[:6],
        }, ensure_ascii=False, indent=2)[:16000]

    return [search_knowledge_base, refine_search, read_project_memory, write_project_note, list_project_artifacts]

def _build_deep_agent(system_prompt: str, ctx: RetrievalContext, temperature: float = 0.7):
    from deepagents import create_deep_agent

    llm = make_chat_llm(temperature=temperature)
    tools = _get_tools(ctx)
    try:
        return create_deep_agent(model=llm, tools=tools, system_prompt=system_prompt)
    except TypeError:
        return create_deep_agent(tools=tools, instructions=system_prompt, model=llm)


def _build_langgraph_agent(system_prompt: str, ctx: RetrievalContext, temperature: float = 0.7):
    from langgraph.prebuilt import create_react_agent

    llm = make_chat_llm(temperature=temperature)
    tools = _get_tools(ctx)
    return create_react_agent(llm, tools, prompt=system_prompt)


def _build_agent(system_prompt: str, ctx: RetrievalContext, temperature: float = 0.7):
    try:
        agent = _build_deep_agent(system_prompt, ctx, temperature)
        log.info("Usando deepagents SDK")
        return agent
    except Exception as e:
        log.warning("deepagents indisponíveis (%s), usando LangGraph ReAct", e)
        return _build_langgraph_agent(system_prompt, ctx, temperature)


def _get_lf_config(namespace: str, query: str, mode: str, use_rerank: bool, user_login: str = "") -> dict:
    from app.services.tracing import get_handler

    _, config = get_handler(namespace=namespace, query=query, mode=mode, use_rerank=use_rerank, user_id=user_login)
    return config


def _extract_answer_from_agent_result(result: dict) -> str:
    messages = result.get("messages", []) if isinstance(result, dict) else []
    for msg in reversed(messages):
        if getattr(msg, "type", None) == "tool":
            continue
        text = _coerce_text(getattr(msg, "content", None)).strip()
        if text:
            return text
    return ""


def _ensure_ctx_sources(ctx: RetrievalContext, fallback_query: str) -> list[dict]:
    if not ctx.all_docs:
        _retrieve(fallback_query, ctx, ctx.lf_config)
    return _build_source_list(ctx.all_docs)


def query_with_agent(
    query: str,
    namespace: str = "default",
    top_k: int = 5,
    use_rerank: bool = False,
    attached_context: str = "",
    attached_name: str = "",
    temperature: float = 0.7,
    include_below_threshold: bool = False,
    similarity_threshold: float = 0.60,
    retrieval_mode: str = "auto",
    user_login: str = "",
    memory_scope_id: str = "",
) -> dict:
    lf_config = _get_lf_config(namespace, query, "agent", use_rerank, user_login)
    config = _get_prompt_config(namespace)
    set_trace_meta(namespace=namespace, retrieval_mode=retrieval_mode, top_k=top_k, use_rerank=use_rerank)

    ctx = RetrievalContext(
        namespace=namespace,
        top_k=top_k,
        use_rerank=use_rerank,
        include_below_threshold=include_below_threshold,
        similarity_threshold=similarity_threshold,
        retrieval_mode=retrieval_mode,
        lf_config=lf_config,
        user_login=user_login,
        memory_scope_id=memory_scope_id,
    )

    effective_query = query
    if config and config.input_guardrail.strip():
        try:
            effective_query = _apply_input_guardrail(query, config.input_guardrail, lf_config)
        except GuardrailBlocked as e:
            verification = verify_response(query=query, answer=str(e), sources=[], namespace=namespace, blocked=True, metrics=None, retrieval_mode=retrieval_mode)
            return {"answer": str(e), "sources": [], "namespace": namespace, "metrics": None, "verification": verification, "blocked": True}

    summary_mode = retrieval_mode == "namespace_summary" or (retrieval_mode == "auto" and _is_namespace_summary_request(effective_query))
    evidence_mode = retrieval_mode == "evidence" or (retrieval_mode == "auto" and (_is_evidence_request(effective_query) or _looks_like_document_followup(effective_query, ctx)))
    if summary_mode or evidence_mode:
        return query_simple(
            query=effective_query,
            namespace=namespace,
            top_k=top_k,
            use_rerank=use_rerank,
            attached_context=attached_context,
            attached_name=attached_name,
            temperature=temperature,
            include_below_threshold=include_below_threshold,
            similarity_threshold=similarity_threshold,
            retrieval_mode="evidence" if evidence_mode else "namespace_summary",
            user_login=user_login,
            memory_scope_id=memory_scope_id,
        )

    effective_temp = 0.0 if _is_kb_only(namespace) else temperature
    system_prompt = _build_system_prompt(namespace, memory_scope_id, user_login=user_login, query=effective_query)
    agent = _build_agent(system_prompt, ctx, effective_temp)

    user_content = effective_query
    if attached_context:
        user_content = (
            f"[DOCUMENTO ANEXADO: {attached_name}]\n"
            f"{attached_context[:80000]}\n\n"
            f"[CONSULTA DO USUÁRIO]\n{effective_query}"
        )

    result = agent.invoke({"messages": [{"role": "user", "content": user_content}]}, config=lf_config)
    answer = _extract_answer_from_agent_result(result)

    blocked = False
    if config and config.output_guardrail.strip():
        try:
            answer = _apply_output_guardrail(answer, config.output_guardrail, lf_config)
        except GuardrailBlocked as e:
            answer = str(e)
            blocked = True

    sources = _ensure_ctx_sources(ctx, effective_query)

    if not any(not s.get("below_threshold") for s in sources) and _should_summary_fallback(effective_query, namespace):
        emit_event("agent.query_with_agent.fallback", reason="no_grounded_sources_summary_fallback", namespace=namespace)
        return query_simple(
            query=effective_query,
            namespace=namespace,
            top_k=top_k,
            use_rerank=use_rerank,
            attached_context=attached_context,
            attached_name=attached_name,
            temperature=temperature,
            include_below_threshold=include_below_threshold,
            similarity_threshold=similarity_threshold,
            retrieval_mode="namespace_summary",
            user_login=user_login,
            memory_scope_id=memory_scope_id,
        )

    if _is_kb_only(namespace) and not blocked:
        kb_context = "\n\n".join(s["content"] for s in sources if not s.get("below_threshold"))
        answer = _apply_kb_only_guardrail(answer, kb_context, lf_config)

    answer = _maybe_enforce_grounding(answer, sources, namespace)

    from app.services.metrics import compute_metrics

    above_sources = [s for s in sources if not s.get("below_threshold")]
    metrics = None if blocked else compute_metrics(effective_query, answer, above_sources, lf_config)

    if above_sources:
        _remember_resolved_source(ctx, ctx.visible_docs, reason="agent_response")

    verification = verify_response(query=effective_query, answer=answer, sources=sources, namespace=namespace, blocked=blocked, metrics=metrics, retrieval_mode=retrieval_mode)
    return {"answer": answer, "sources": sources, "namespace": namespace, "metrics": metrics, "verification": verification, "blocked": blocked}


def query_simple(
    query: str,
    namespace: str = "default",
    top_k: int = 5,
    use_rerank: bool = False,
    attached_context: str = "",
    attached_name: str = "",
    temperature: float = 0.7,
    include_below_threshold: bool = False,
    similarity_threshold: float = 0.60,
    retrieval_mode: str = "auto",
    user_login: str = "",
    memory_scope_id: str = "",
) -> dict:
    from langchain_core.prompts import ChatPromptTemplate

    lf_config = _get_lf_config(namespace, query, "simple", use_rerank, user_login)
    config = _get_prompt_config(namespace)
    set_trace_meta(namespace=namespace, retrieval_mode=retrieval_mode, top_k=top_k, use_rerank=use_rerank)

    effective_query = query
    if config and config.input_guardrail.strip():
        try:
            effective_query = _apply_input_guardrail(query, config.input_guardrail, lf_config)
        except GuardrailBlocked as e:
            verification = verify_response(query=query, answer=str(e), sources=[], namespace=namespace, blocked=True, metrics=None, retrieval_mode=retrieval_mode)
            return {"answer": str(e), "sources": [], "namespace": namespace, "metrics": None, "verification": verification, "blocked": True}

    ctx = RetrievalContext(
        namespace=namespace,
        top_k=top_k,
        use_rerank=use_rerank,
        include_below_threshold=include_below_threshold,
        similarity_threshold=similarity_threshold,
        retrieval_mode=retrieval_mode,
        lf_config=lf_config,
        user_login=user_login,
        memory_scope_id=memory_scope_id,
    )

    summary_mode = retrieval_mode == "namespace_summary" or (retrieval_mode == "auto" and _is_namespace_summary_request(effective_query))
    evidence_mode = retrieval_mode == "evidence" or (retrieval_mode == "auto" and (_is_evidence_request(effective_query) or _looks_like_document_followup(effective_query, ctx)))

    if summary_mode:
        answer, sources = _answer_namespace_summary(effective_query, namespace, ctx, temperature, attached_context, attached_name)
        blocked = False
        if config and config.output_guardrail.strip():
            try:
                answer = _apply_output_guardrail(answer, config.output_guardrail, lf_config)
            except GuardrailBlocked as e:
                answer = str(e)
                blocked = True
        if _is_kb_only(namespace) and not blocked:
            kb_context = "\n\n".join(s["content"] for s in sources if not s.get("below_threshold"))
            answer = _apply_kb_only_guardrail(answer, kb_context, lf_config)
        answer = _maybe_enforce_grounding(answer, sources, namespace)
        from app.services.metrics import compute_metrics
        above_sources = [s for s in sources if not s.get("below_threshold")]
        metrics = None if blocked else compute_metrics(effective_query, answer, above_sources, lf_config)
        verification = verify_response(query=effective_query, answer=answer, sources=sources, namespace=namespace, blocked=blocked, metrics=metrics, retrieval_mode=retrieval_mode)
        return {"answer": answer, "sources": sources, "namespace": namespace, "metrics": metrics, "verification": verification, "blocked": blocked}

    if evidence_mode:
        answer, sources = _answer_evidence_request(effective_query, namespace, ctx, temperature)
        blocked = False
        if config and config.output_guardrail.strip():
            try:
                answer = _apply_output_guardrail(answer, config.output_guardrail, lf_config)
            except GuardrailBlocked as e:
                answer = str(e)
                blocked = True
        if _is_kb_only(namespace) and not blocked:
            kb_context = "\n\n".join(s["content"] for s in sources if not s.get("below_threshold"))
            answer = _apply_kb_only_guardrail(answer, kb_context, lf_config)
        answer = _maybe_enforce_grounding(answer, sources, namespace)
        from app.services.metrics import compute_metrics
        above_sources = [s for s in sources if not s.get("below_threshold")]
        metrics = None if blocked else compute_metrics(effective_query, answer, above_sources, lf_config)
        verification = verify_response(query=effective_query, answer=answer, sources=sources, namespace=namespace, blocked=blocked, metrics=metrics, retrieval_mode=retrieval_mode)
        return {"answer": answer, "sources": sources, "namespace": namespace, "metrics": metrics, "verification": verification, "blocked": blocked}

    all_docs = _retrieve(effective_query, ctx, lf_config)
    docs = _filter_above_threshold(all_docs, ctx)

    if not docs and _should_summary_fallback(effective_query, namespace) and _namespace_has_sources(namespace):
        emit_event("agent.query_simple.fallback", reason="empty_retrieval_fallback_to_namespace_summary", namespace=namespace)
        return query_simple(
            query=effective_query,
            namespace=namespace,
            top_k=top_k,
            use_rerank=use_rerank,
            attached_context=attached_context,
            attached_name=attached_name,
            temperature=temperature,
            include_below_threshold=include_below_threshold,
            similarity_threshold=similarity_threshold,
            retrieval_mode="namespace_summary",
            user_login=user_login,
            memory_scope_id=memory_scope_id,
        )

    if not docs and get_settings().strict_kb_grounding:
        sources = _build_source_list(all_docs)
        answer = _unavailable_answer(namespace)
        verification = verify_response(query=effective_query, answer=answer, sources=sources, namespace=namespace, blocked=False, metrics=None, retrieval_mode=retrieval_mode)
        return {"answer": answer, "sources": sources, "namespace": namespace, "metrics": None, "verification": verification, "blocked": False}

    context = "\n\n".join(doc.page_content for doc in docs)
    if attached_context:
        context = f"[DOCUMENTO ANEXADO: {attached_name}]\n{attached_context[:80000]}\n\n[BASE DE CONHECIMENTO]\n{context}"

    sys_prompt = _build_system_prompt(namespace, memory_scope_id, user_login=user_login, query=effective_query)
    kb_only = _is_kb_only(namespace)
    if kb_only:
        simple_sys = (
            sys_prompt
            + "\n\n"
            + "Responda à pergunta baseando-se SOMENTE no CONTEXTO abaixo. "
              "Você pode sintetizar, resumir e combinar informações de diferentes trechos do CONTEXTO. "
              "NÃO invente fatos nem use conhecimento de treinamento. "
              "Se o CONTEXTO não contiver informação relevante, responda APENAS com: 'Esta informação não está disponível na base de conhecimento.'. "
              "Cite cada afirmação com números de fonte [1], [2] e assim por diante. "
              "Responda no mesmo idioma da pergunta.\n\nContexto:\n{context}"
        )
    else:
        simple_sys = (
            sys_prompt
            + "\n\n"
            + "Responda à pergunta baseando-se apenas no contexto a seguir. "
              "Se o contexto não contiver a resposta, informe isso. "
              "Responda no mesmo idioma da pergunta.\n\nContexto:\n{context}"
        )

    prompt = ChatPromptTemplate.from_messages([
        ("system", simple_sys),
        ("human", "{question}"),
    ])

    llm = make_chat_llm(temperature=0.0 if kb_only else temperature)
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": effective_query}, config=lf_config)
    answer = _coerce_text(getattr(response, "content", ""))

    blocked = False
    if config and config.output_guardrail.strip():
        try:
            answer = _apply_output_guardrail(answer, config.output_guardrail, lf_config)
        except GuardrailBlocked as e:
            answer = str(e)
            blocked = True

    if kb_only and not blocked:
        answer = _apply_kb_only_guardrail(answer, context, lf_config)

    sources = _build_source_list(all_docs)
    answer = _maybe_enforce_grounding(answer, sources, namespace)

    from app.services.metrics import compute_metrics

    above_sources = [s for s in sources if not s.get("below_threshold")]
    metrics = None if blocked else compute_metrics(effective_query, answer, above_sources, lf_config)
    if docs:
        _remember_resolved_source(ctx, docs, reason="simple_response")
    verification = verify_response(query=effective_query, answer=answer, sources=sources, namespace=namespace, blocked=blocked, metrics=metrics, retrieval_mode=retrieval_mode)
    return {"answer": answer, "sources": sources, "namespace": namespace, "metrics": metrics, "verification": verification, "blocked": blocked}


def evaluate_document(
    doc_text: str,
    doc_name: str,
    namespace: str = "default",
    top_k: int = 10,
    use_rerank: bool = False,
    temperature: float = 0.0,
    user_login: str = "",
    memory_scope_id: str = "",
) -> dict:
    lf_config = _get_lf_config(namespace, f"[EVALUATE] {doc_name}", "evaluate", use_rerank, user_login)
    ctx = RetrievalContext(
        namespace=namespace,
        top_k=top_k,
        use_rerank=use_rerank,
        include_below_threshold=False,
        similarity_threshold=get_settings().retrieval_threshold_default,
        lf_config=lf_config,
        user_login=user_login,
        memory_scope_id=memory_scope_id,
    )

    summary_query = doc_text[:2000]
    all_docs = _retrieve(summary_query, ctx, lf_config)
    docs = _filter_above_threshold(all_docs, ctx)
    kb_context = "\n\n---\n\n".join(f"[{i+1}] (fonte: {_source_ref(d.metadata, i+1)})\n{d.page_content}" for i, d in enumerate(docs))

    system_prompt = _build_system_prompt(namespace, memory_scope_id, user_login=user_login, query=summary_query)
    skill_directive = _get_skill_directive(namespace, "evaluate")
    eval_system = (
        "Você é um avaliador rigoroso de documentos. Você SEMPRE produz avaliações DETALHADAS e ESTRUTURADAS "
        "com no mínimo 300 palavras. Respostas curtas como 'Conforme', 'OK' ou 'Aprovado' são PROIBIDAS. "
        "Cada seção da avaliação deve conter justificativas específicas com citações de fontes."
    )
    if skill_directive:
        eval_system += skill_directive

    eval_user = (
        "Avalie o DOCUMENTO abaixo comparando-o rigorosamente com a BASE DE CONHECIMENTO e com os CRITÉRIOS DE CONFORMIDADE.\n\n"
        "── CRITÉRIOS DE CONFORMIDADE (system prompt do namespace) ──\n"
        f"{system_prompt}\n\n"
        "── FORMATO OBRIGATÓRIO DA AVALIAÇÃO ──\n\n"
        "Produza a avaliação no MESMO IDIOMA do documento, com TODAS as seções abaixo.\n\n"
        "1. **Score de Conformidade**\n2. **Alinhado**\n3. **Divergente**\n4. **Não Coberto**\n5. **Ausente**\n6. **Recomendação**\n\n"
        f"BASE DE CONHECIMENTO:\n{kb_context[:60000]}\n\n---\n\nDOCUMENTO ({doc_name}):\n{doc_text[:80000]}"
    )

    llm = make_summary_llm(temperature=temperature)
    response = llm.invoke([{"role": "system", "content": eval_system}, {"role": "user", "content": eval_user}], config=lf_config)
    answer = _coerce_text(getattr(response, "content", ""))
    sources = _build_source_list(all_docs)
    verification = verify_response(query=summary_query, answer=answer, sources=sources, namespace=namespace, blocked=False, metrics=None, retrieval_mode="evaluate")
    return {"answer": answer, "sources": sources, "namespace": namespace, "metrics": None, "verification": verification, "blocked": False}


def _get_skill_directive(namespace: str, skill_type: str) -> str:
    from app.services.skill_store import get_skill_content

    content = get_skill_content(namespace, skill_type)
    if not content:
        return ""
    type_labels = {"evaluate": "SKILL DE AVALIAÇÃO", "interpret": "SKILL DE INTERPRETAÇÃO"}
    label = type_labels.get(skill_type, f"SKILL: {skill_type.upper()}")
    return f"\n\n── {label} (namespace: {namespace}) ──\n{content}\n── FIM DO {label} ──\n"


def interpret_image(
    image_b64: str,
    image_mime: str,
    query: str,
    namespace: str = "default",
    top_k: int = 5,
    use_rerank: bool = False,
    temperature: float = 0.3,
    user_login: str = "",
    memory_scope_id: str = "",
) -> dict:
    lf_config = _get_lf_config(namespace, f"[IMAGE] {query[:800]}", "interpret_image", use_rerank, user_login)
    config = _get_prompt_config(namespace)
    effective_query = query
    if config and config.input_guardrail.strip():
        try:
            effective_query = _apply_input_guardrail(query, config.input_guardrail, lf_config)
        except GuardrailBlocked as e:
            verification = verify_response(query=query, answer=str(e), sources=[], namespace=namespace, blocked=True, metrics=None, retrieval_mode="interpret")
            return {"answer": str(e), "sources": [], "namespace": namespace, "metrics": None, "verification": verification, "blocked": True}

    ctx = RetrievalContext(
        namespace=namespace,
        top_k=top_k,
        use_rerank=use_rerank,
        include_below_threshold=False,
        similarity_threshold=get_settings().retrieval_threshold_default,
        lf_config=lf_config,
        user_login=user_login,
        memory_scope_id=memory_scope_id,
    )

    all_docs = _retrieve(effective_query, ctx, lf_config)
    docs = _filter_above_threshold(all_docs, ctx)
    kb_context = "\n\n---\n\n".join(f"[{i+1}] ({_source_ref(d.metadata, i+1)})\n{d.page_content}" for i, d in enumerate(docs))
    system_prompt = _build_system_prompt(namespace, memory_scope_id, user_login=user_login, query=effective_query)
    skill_directive = _get_skill_directive(namespace, "interpret")

    sys_msg = (
        "Você é um especialista em interpretação visual de documentos. Você SEMPRE produz interpretações DETALHADAS e COMPLETAS. "
        "Respostas curtas ou genéricas são PROIBIDAS.\n\n"
        "── CRITÉRIOS DE CONFORMIDADE (system prompt do namespace) ──\n"
        f"{system_prompt}\n\n"
    )
    if skill_directive:
        sys_msg += skill_directive + "\n\n"
    sys_msg += (
        "── MODO INTERPRETAÇÃO DE IMAGEM (OBRIGATÓRIO) ──\n\n"
        "Sua tarefa: interpretar a IMAGEM fornecida pelo usuário, considerando o contexto da BASE DE CONHECIMENTO como fonte de verdade.\n"
        "- Descreva detalhadamente o que você vê na imagem.\n"
        "- Faça referência cruzada do conteúdo da imagem com a BASE DE CONHECIMENTO.\n"
        "- Identifique elementos que se alinham, contradizem ou estendem o conteúdo do KB.\n"
        "- Se a imagem contiver texto, tabelas, gráficos, diagramas ou mapas geoespaciais, extraia e interprete-os integralmente.\n"
        "- Cite fontes do KB por número [1], [2] etc.\n"
        "- Responda no mesmo idioma da consulta do usuário.\n"
        f"BASE DE CONHECIMENTO:\n{kb_context[:60000]}"
    )

    user_content = [
        {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{image_b64}"}},
        {"type": "text", "text": effective_query},
    ]

    llm = make_summary_llm(temperature=temperature)
    response = llm.invoke([{"role": "system", "content": sys_msg}, {"role": "user", "content": user_content}], config=lf_config)
    answer = _coerce_text(getattr(response, "content", ""))

    blocked = False
    if config and config.output_guardrail.strip():
        try:
            answer = _apply_output_guardrail(answer, config.output_guardrail, lf_config)
        except GuardrailBlocked as e:
            answer = str(e)
            blocked = True

    sources = _build_source_list(all_docs)
    answer = _maybe_enforce_grounding(answer, sources, namespace)
    verification = verify_response(query=effective_query, answer=answer, sources=sources, namespace=namespace, blocked=blocked, metrics=None, retrieval_mode="interpret")
    return {"answer": answer, "sources": sources, "namespace": namespace, "metrics": None, "verification": verification, "blocked": blocked}


def _extract_sources(namespace: str, query: str, top_k: int, use_rerank: bool):
    ctx = RetrievalContext(namespace=namespace, top_k=top_k, use_rerank=use_rerank)
    docs = _retrieve(query, ctx)
    return _build_source_list(docs)
