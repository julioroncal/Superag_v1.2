"""API routes for SuperRAG.

All service imports are lazy (inside route functions) to prevent
the langchain → sentence_transformers → transformers → tf-keras
crash at module load time.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from typing import Optional
import asyncio
import functools

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends, Request

from app.models.schemas import (
    SourceType,
    IngestResponse,
    ChatResponse,
    HealthResponse,
)
from app.config import get_settings
from app.auth import verify_api_key
from app.services.observability import emit_event, span, trace_scope, trace_path

router = APIRouter(dependencies=[Depends(verify_api_key)])
log = logging.getLogger(__name__)


def _internal_error(context: str, exc: Exception) -> HTTPException:
    log.exception("Unhandled error in %s", context, exc_info=exc)
    return HTTPException(status_code=500, detail="Erro interno ao processar a solicitação")


def _user_login_from_request(request: Request) -> str:
    return getattr(getattr(request.state, "user", None), "login", "")


def _file_size(file: UploadFile) -> int:
    try:
        current = file.file.tell()
        file.file.seek(0, os.SEEK_END)
        size = int(file.file.tell())
        file.file.seek(current)
        return size
    except Exception:
        return 0


def _normalize_csv_values(raw, *, strip_dot: bool = False) -> set[str]:
    if raw is None:
        return set()

    if isinstance(raw, str):
        items = raw.split(",")
    else:
        items = raw

    result = set()
    for item in items:
        value = str(item).strip().lower()
        if strip_dot:
            value = value.lstrip(".")
        if value:
            result.add(value)
    return result




def _parse_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except Exception:
        value = [item.strip() for item in str(raw).split(',') if item.strip()]
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _coalesce_namespaces(primary: str, raw_json: str | None) -> list[str]:
    items = _parse_json_list(raw_json)
    if primary and primary not in items:
        items.insert(0, primary)
    dedup: list[str] = []
    for item in items or [primary or 'default']:
        if item and item not in dedup:
            dedup.append(item)
    return dedup or ['default']

def _validate_upload(file: UploadFile, *, expect_image: bool = False) -> None:
    settings = get_settings()
    filename = (file.filename or "").strip()
    if not filename:
        raise HTTPException(status_code=400, detail="Arquivo sem nome")

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    allowed_exts = _normalize_csv_values(
        getattr(settings, "allowed_upload_extensions", ""),
        strip_dot=True,
    )
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Extensão não permitida: .{ext}"
        )

    size = _file_size(file)
    max_bytes = int(getattr(settings, "max_upload_bytes", 1 *1024* 1024 * 1024) or 0)
    if max_bytes > 0 and size > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Arquivo excede o limite de {max_bytes} bytes"
        )

    if expect_image:
        mime = (file.content_type or "").lower()
        allowed_mimes = _normalize_csv_values(
            getattr(settings, "allowed_image_mime_types", "")
        )
        if mime and mime not in allowed_mimes:
            raise HTTPException(
                status_code=400,
                detail=f"Tipo de imagem não permitido: {mime}"
            )


@router.get("/health", response_model=HealthResponse)
async def health():
    from app.services.vectorstore import check_connection

    settings = get_settings()
    connected = check_connection()
    return HealthResponse(
        status="ok" if connected else "degraded",
        pinecone_connected=connected,
        index_name=settings.pinecone_index_name,
    )


@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_file_endpoint(
    file: UploadFile = File(...),
    source_type: SourceType = Form(...),
    namespace: str = Form("default"),
    chunk_size: int = Form(512),
    chunk_overlap: int = Form(128),
    metadata: Optional[str] = Form(None),
):
    from app.services.vectorstore import ensure_index
    from app.services.ingestion import ingest_file

    try:
        extra_meta = json.loads(metadata) if metadata else {}
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="metadata deve ser um JSON válido")

    with trace_scope(
        "api.ingest_file",
        namespace=namespace,
        filename=file.filename or "unknown",
        source_type=str(source_type),
    ):
        try:
            _validate_upload(file)
            ensure_index()
            count = ingest_file(
                file=file.file,
                filename=file.filename or "unknown",
                source_type=source_type,
                namespace=namespace,
                extra_metadata=extra_meta,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            emit_event(
                "api.ingest_file.result",
                namespace=namespace,
                chunks_indexed=count,
                source_name=file.filename or "unknown",
            )
            return IngestResponse(
                status="indexed",
                chunks_indexed=count,
                namespace=namespace,
                source_name=file.filename or "unknown",
            )
        except HTTPException as exc:
            emit_event(
                "api.ingest_file.validation_failed",
                level="warning",
                namespace=namespace,
                filename=file.filename or "unknown",
                detail=str(exc.detail),
                status_code=exc.status_code,
            )
            raise
        except Exception as e:
            raise _internal_error("ingest_file", e)


@router.post("/discover/url")
async def discover_url_endpoint(body: dict):
    from app.services.loaders import discover_links

    url = body.get("url", "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL é obrigatória")

    max_depth = min(int(body.get("max_depth", 2)), 3)

    try:
        links = discover_links(url, max_depth=max_depth)
        return {"url": url, "links": links, "total": len(links)}
    except Exception as e:
        raise _internal_error("discover_url", e)


@router.post("/ingest/url", response_model=IngestResponse)
async def ingest_url_endpoint(
    url: str = Form(...),
    namespace: str = Form("default"),
    chunk_size: int = Form(512),
    chunk_overlap: int = Form(128),
):
    from app.services.vectorstore import ensure_index
    from app.services.ingestion import ingest_url

    try:
        with trace_scope("api.ingest_url", namespace=namespace, url=url):
            ensure_index()
            count = ingest_url(
                url=url,
                namespace=namespace,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            emit_event(
                "api.ingest_url.result",
                namespace=namespace,
                chunks_indexed=count,
                source_name=url,
            )
            return IngestResponse(
                status="indexed",
                chunks_indexed=count,
                namespace=namespace,
                source_name=url,
            )
    except HTTPException:
        raise
    except Exception as e:
        raise _internal_error("ingest_url", e)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: Request,
    query: str = Form(...),
    namespace: str = Form("default"),
    top_k: int = Form(5),
    use_agent: str = Form("true"),
    use_rerank: str = Form("false"),
    temperature: float = Form(0.7),
    retrieval_mode: str = Form("auto"),
    similarity_threshold: float = Form(0.60),
    include_below_threshold: str = Form("false"),
    approach: str = Form(""),
    compare: str = Form("false"),
    approaches_json: str = Form(""),
    namespaces_json: str = Form(""),
    kb_only: str = Form(""),
    chat_id: str = Form(""),
    project_id: str = Form(""),
    files: list[UploadFile] = File([]),
):
    from app.services.agent import query_with_agent, query_simple

    _use_agent = use_agent.lower() in ("true", "1", "yes")
    _use_rerank = use_rerank.lower() in ("true", "1", "yes")
    for f in files:
        _validate_upload(f)
    _temperature = max(0.0, min(1.0, temperature))
    _similarity_threshold = max(0.0, min(1.0, similarity_threshold))
    _include_below_threshold = include_below_threshold.lower() in ("true", "1", "yes", "on")
    user_login = _user_login_from_request(request)
    memory_scope_id = (project_id or chat_id or "").strip()
    selected_namespaces = _coalesce_namespaces(namespace, namespaces_json)
    _compare = compare.lower() in ("true", "1", "yes", "on")
    _approach = (approach or "").strip()
    _approaches = _parse_json_list(approaches_json)
    _kb_only = None if kb_only == "" else kb_only.lower() in ("true", "1", "yes", "on")

    attached_context = ""
    attached_name = ""
    valid_files = [f for f in files if f and f.filename]
    if valid_files:
        for f in valid_files:
            _validate_upload(f)
        parts = []
        names = []
        for f in valid_files:
            names.append(f.filename)
            text = await _extract_file_text(f)
            parts.append(f"[{f.filename}]\n{text}")
        attached_context = "\n\n---\n\n".join(parts)
        attached_name = ", ".join(names)

    try:
        with trace_scope(
            "api.chat",
            namespace=namespace,
            user_login=user_login,
            mode="agent" if _use_agent else "simple",
            retrieval_mode=retrieval_mode,
            top_k=top_k,
            use_rerank=_use_rerank,
            threshold=_similarity_threshold,
            attached_files=len(valid_files),
            query_preview=query[:200],
        ) as trace_id:
            if _approach:
                from app.services.orchestrator.approaches import run_approach, run_compare
                if _compare:
                    compare_out = await run_compare(selected_namespaces, query, _approaches or ["rerank", "rag_rlm_rerank", "full_rlm_cag_graph_rerank"], top_k=top_k, kb_only=bool(_kb_only) if _kb_only is not None else False)
                    best_key = compare_out.get('best')
                    best_result = compare_out['results'][best_key] if best_key else next(iter(compare_out['results'].values()))
                    result = {
                        'answer': best_result.answer,
                        'sources': best_result.sources,
                        'namespace': ','.join(selected_namespaces),
                        'metrics': best_result.metrics,
                        'verification': {'status': 'compare', 'best': best_key},
                        'blocked': False,
                        'compare_results': {k: {'answer': v.answer, 'sources': v.sources, 'metrics': v.metrics, 'trace_id': v.trace_id, 'debug': v.debug} for k, v in compare_out['results'].items()},
                        'best_approach': best_key,
                        'trace_id': compare_out.get('trace_id'),
                        'debug': {'selected_namespaces': selected_namespaces},
                    }
                else:
                    adv = await run_approach(selected_namespaces, query, _approach, top_k=top_k, kb_only=bool(_kb_only) if _kb_only is not None else False)
                    result = {
                        'answer': adv.answer,
                        'sources': adv.sources,
                        'namespace': ','.join(selected_namespaces),
                        'metrics': adv.metrics,
                        'verification': {'status': 'advanced', 'approach': _approach},
                        'blocked': False,
                        'trace_id': adv.trace_id,
                        'debug': adv.debug,
                    }
            elif _use_agent:
                result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    functools.partial(
                        query_with_agent,
                        query=query,
                        namespace=namespace,
                        top_k=top_k,
                        use_rerank=_use_rerank,
                        attached_context=attached_context,
                        attached_name=attached_name,
                        temperature=_temperature,
                        include_below_threshold=_include_below_threshold,
                        similarity_threshold=_similarity_threshold,
                        retrieval_mode=retrieval_mode,
                        user_login=user_login,
                        memory_scope_id=memory_scope_id,
                    ),
                )
            else:
                result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    functools.partial(
                        query_simple,
                        query=query,
                        namespace=namespace,
                        top_k=top_k,
                        use_rerank=_use_rerank,
                        attached_context=attached_context,
                        attached_name=attached_name,
                        temperature=_temperature,
                        include_below_threshold=_include_below_threshold,
                        similarity_threshold=_similarity_threshold,
                        retrieval_mode=retrieval_mode,
                        user_login=user_login,
                        memory_scope_id=memory_scope_id,
                    ),
                )
            emit_event(
                "api.chat.result",
                trace_id=trace_id,
                blocked=result.get("blocked", False),
                source_count=len(result.get("sources", [])),
                answer_preview=str(result.get("answer", ""))[:200],
            )
            try:
                from app.services.workspace_store import record_session
                record_session(
                    user_login=user_login,
                    trace_id=trace_id,
                    operation="chat",
                    namespace=namespace,
                    retrieval_mode=retrieval_mode,
                    source_count=len(result.get("sources", [])),
                    visible_source_count=len([s for s in (result.get("sources", []) or []) if not s.get("below_threshold")]),
                    blocked=bool(result.get("blocked", False)),
                    verification_status=str((result.get("verification") or {}).get("status", "")),
                    faithfulness=(result.get("metrics") or {}).get("faithfulness"),
                    answer_relevance=(result.get("metrics") or {}).get("answer_relevance"),
                    citation_coverage=(result.get("metrics") or {}).get("citation_coverage"),
                    answer_preview=str(result.get("answer", ""))[:200],
                    project_id=(project_id or None),
                    chat_id=(chat_id or None),
                )
            except Exception as _trace_exc:
                emit_event("workspace.record_session.failed", level="warning", error=str(_trace_exc))
            return ChatResponse(**result)
    except Exception as e:
        raise _internal_error("chat", e)


async def _extract_file_text(file: UploadFile) -> str:
    from app.services.loaders import load_from_file

    ext = (file.filename or "").rsplit(".", 1)[-1].lower()
    type_map = {
        "pdf": SourceType.PDF,
        "docx": SourceType.DOCX,
        "doc": SourceType.DOCX,
        "pptx": SourceType.PPTX,
        "txt": SourceType.TXT,
        "md": SourceType.MD,
        "html": SourceType.HTML,
        "csv": SourceType.CSV,
    }
    source_type = type_map.get(ext)
    if not source_type:
        return f"[Formato não suportado: .{ext}]"

    try:
        docs = load_from_file(file.file, file.filename, source_type)
        return "\n\n".join(doc.page_content for doc in docs)
    except Exception:
        return f"[Erro ao processar {file.filename}]"


@router.post("/evaluate", response_model=ChatResponse)
async def evaluate(
    request: Request,
    namespace: str = Form("default"),
    top_k: int = Form(10),
    use_rerank: str = Form("false"),
    temperature: float = Form(0.0),
    chat_id: str = Form(""),
    project_id: str = Form(""),
    files: list[UploadFile] = File(...),
):
    from app.services.agent import evaluate_document

    _use_rerank = use_rerank.lower() in ("true", "1", "yes")
    _temperature = max(0.0, min(1.0, temperature))
    user_login = _user_login_from_request(request)
    memory_scope_id = (project_id or chat_id or "").strip()

    valid_files = [f for f in files if f and f.filename]
    if not valid_files:
        raise HTTPException(status_code=400, detail="Nenhum arquivo anexado para avaliação")

    parts = []
    names = []
    for f in valid_files:
        names.append(f.filename)
        text = await _extract_file_text(f)
        parts.append(f"[{f.filename}]\n{text}")

    doc_text = "\n\n---\n\n".join(parts)
    doc_name = ", ".join(names)

    try:
        with trace_scope("api.evaluate", namespace=namespace, user_login=user_login, doc_name=doc_name, top_k=top_k) as trace_id:
            result = await asyncio.get_event_loop().run_in_executor(
                None,
                functools.partial(
                    evaluate_document,
                    doc_text=doc_text,
                    doc_name=doc_name,
                    namespace=namespace,
                    top_k=top_k,
                    use_rerank=_use_rerank,
                    temperature=_temperature,
                    user_login=user_login,
                    memory_scope_id=memory_scope_id,
                ),
            )
            emit_event("api.evaluate.result", namespace=namespace, source_count=len(result.get("sources", [])))
            try:
                from app.services.workspace_store import record_session
                record_session(
                    user_login=user_login,
                    trace_id=trace_id,
                    operation="evaluate",
                    namespace=namespace,
                    retrieval_mode="evaluate",
                    source_count=len(result.get("sources", [])),
                    visible_source_count=len([s for s in (result.get("sources", []) or []) if not s.get("below_threshold")]),
                    verification_status=str((result.get("verification") or {}).get("status", "")),
                    answer_preview=str(result.get("answer", ""))[:200],
                    project_id=(project_id or None),
                    chat_id=(chat_id or None),
                )
            except Exception as _trace_exc:
                emit_event("workspace.record_session.failed", level="warning", error=str(_trace_exc))
            return ChatResponse(**result)
    except Exception as e:
        raise _internal_error("evaluate", e)


@router.post("/interpret", response_model=ChatResponse)
async def interpret_image_endpoint(
    request: Request,
    image: UploadFile = File(...),
    query: str = Form("Interprete esta imagem com base na base de conhecimento"),
    namespace: str = Form("default"),
    top_k: int = Form(5),
    use_rerank: str = Form("false"),
    temperature: float = Form(0.3),
    chat_id: str = Form(""),
    project_id: str = Form(""),
):
    from app.services.agent import interpret_image

    _use_rerank = use_rerank.lower() in ("true", "1", "yes")
    _temperature = max(0.0, min(1.0, temperature))
    user_login = _user_login_from_request(request)
    memory_scope_id = (project_id or chat_id or "").strip()

    content_type = image.content_type or "image/png"
    if not content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Arquivo deve ser uma imagem")

    raw = await image.read()
    image_b64 = base64.b64encode(raw).decode("utf-8")

    try:
        with trace_scope("api.interpret_image", namespace=namespace, user_login=user_login, top_k=top_k, query_preview=query[:160]) as trace_id:
            # não bloqueia o event loop:
            result = await asyncio.get_event_loop().run_in_executor(
                None,
                functools.partial(
                    interpret_image,
                    image_b64=image_b64,
                    image_mime=content_type,
                    query=query,
                    namespace=namespace,
                    top_k=top_k,
                    use_rerank=_use_rerank,
                    temperature=_temperature,
                    user_login=user_login,
                    memory_scope_id=memory_scope_id,
                ),
            )
            emit_event("api.interpret.result", namespace=namespace, source_count=len(result.get("sources", [])))
            try:
                from app.services.workspace_store import record_session
                record_session(
                    user_login=user_login,
                    trace_id=trace_id,
                    operation="interpret",
                    namespace=namespace,
                    retrieval_mode="interpret",
                    source_count=len(result.get("sources", [])),
                    visible_source_count=len([s for s in (result.get("sources", []) or []) if not s.get("below_threshold")]),
                    verification_status=str((result.get("verification") or {}).get("status", "")),
                    answer_preview=str(result.get("answer", ""))[:200],
                    project_id=(project_id or None),
                    chat_id=(chat_id or None),
                )
            except Exception as _trace_exc:
                emit_event("workspace.record_session.failed", level="warning", error=str(_trace_exc))
            return ChatResponse(**result)
    except Exception as e:
        raise _internal_error("interpret_image", e)


@router.get("/traces/path")
async def get_trace_path():
    return {"trace_path": trace_path()}


@router.get("/prompts")
async def list_prompt_configs():
    from app.services.prompt_store import list_configs
    return {"configs": [c.model_dump() for c in list_configs()]}


@router.get("/prompts/{namespace}")
async def get_prompt_config(namespace: str):
    from app.services.prompt_store import get_config
    config = get_config(namespace)
    if config is None:
        return {"config": None}
    return {"config": config.model_dump()}


@router.put("/prompts/{namespace}")
async def save_prompt_config(namespace: str, body: dict):
    from app.services.prompt_store import PromptConfigUpdate, upsert_config

    update = PromptConfigUpdate(
        input_guardrail=body.get("input_guardrail"),
        system_prompt=body.get("system_prompt"),
        output_guardrail=body.get("output_guardrail"),
        kb_only=body.get("kb_only"),
        role=body.get("role"),
        agency_level=body.get("agency_level"),
        domain_policy=body.get("domain_policy"),
        policy_atoms=body.get("policy_atoms"),
        tool_policy=body.get("tool_policy"),
        planning_policy=body.get("planning_policy"),
        verification_contract=body.get("verification_contract"),
        output_contract=body.get("output_contract"),
        safety_policy=body.get("safety_policy"),
        memory_policy=body.get("memory_policy"),
        tool_contracts=body.get("tool_contracts"),
        policy_version=body.get("policy_version"),
    )
    config = upsert_config(namespace, update)
    return {"config": config.model_dump()}


@router.get("/prompts/{namespace}/compiled")
async def get_compiled_prompt_config(namespace: str, project_id: str = ""):
    from app.services.prompt_store import compile_config, get_config
    config = get_config(namespace)
    if config is None:
        return {"config": None, "compiled": None}
    memory_context = {}
    if project_id:
        try:
            from app.services.memory_hierarchy import retrieve_context_layers
            memory_context = retrieve_context_layers(namespace, project_id)
        except Exception:
            memory_context = {}
    compiled = compile_config(namespace, config.system_prompt, memory_context=memory_context)
    return {"config": config.model_dump(), "compiled": compiled.model_dump()}


@router.get("/prompts/{namespace}/lint")
async def lint_prompt_config(namespace: str):
    from app.services.prompt_store import get_config
    from app.services.policy_engine import lint_policy_bundle
    config = get_config(namespace)
    if config is None:
        return {"findings": []}
    findings = lint_policy_bundle(config.to_policy_bundle())
    return {"findings": [f.model_dump() for f in findings]}


@router.post("/verification/dry-run")
async def verification_dry_run(body: dict):
    from app.services.verification_service import verify_response
    result = verify_response(
        query=body.get("query", ""),
        answer=body.get("answer", ""),
        sources=body.get("sources", []) or [],
        namespace=body.get("namespace", "default"),
        blocked=bool(body.get("blocked", False)),
        metrics=body.get("metrics"),
        retrieval_mode=body.get("retrieval_mode", "api"),
    )
    return {"verification": result}


@router.delete("/prompts/{namespace}")
async def delete_prompt_config(namespace: str):
    from app.services.prompt_store import delete_config
    deleted = delete_config(namespace)
    return {"deleted": deleted, "namespace": namespace}


@router.get("/namespaces")
async def get_namespaces():
    from app.services.vectorstore import list_namespaces

    try:
        return {"namespaces": list_namespaces()}
    except Exception as e:
        raise _internal_error("get_namespaces", e)


@router.delete("/namespaces/{namespace}")
async def remove_namespace(namespace: str):
    from app.services.vectorstore import delete_namespace
    from app.services.fts_store import fts_store

    try:
        delete_namespace(namespace)
        try:
            fts_store.delete_namespace(namespace)
        except Exception:
            pass
        return {"status": "deleted", "namespace": namespace}
    except Exception as e:
        raise _internal_error("remove_namespace", e)


@router.get("/namespaces/{namespace}/sources")
async def get_namespace_sources(namespace: str):
    from app.services.vectorstore import list_sources

    try:
        return {"namespace": namespace, "sources": list_sources(namespace)}
    except Exception as e:
        raise _internal_error("get_namespace_sources", e)


@router.delete("/namespaces/{namespace}/sources")
async def delete_namespace_source(namespace: str, body: dict):
    from app.services.vectorstore import delete_source

    source_name = body.get("source_name", "")
    if not source_name:
        raise HTTPException(status_code=400, detail="source_name é obrigatório")

    try:
        deleted = delete_source(namespace, source_name)
        return {"namespace": namespace, "source_name": source_name, "deleted_vectors": deleted}
    except Exception as e:
        raise _internal_error("delete_namespace_source", e)


@router.get("/workspace/overview")
async def workspace_overview(request: Request):
    from app.services.workspace_store import list_workspace_overview

    user_login = _user_login_from_request(request)
    return list_workspace_overview(user_login)


@router.get("/workspace/search")
async def workspace_search(request: Request, q: str = ""):
    from app.services.workspace_store import search_workspace

    user_login = _user_login_from_request(request)
    return search_workspace(user_login, q)


@router.post("/workspace/projects")
async def workspace_create_project(request: Request, body: dict):
    from app.services.workspace_store import create_project

    user_login = _user_login_from_request(request)
    return {
        "project": create_project(
            user_login,
            body.get("name", "Novo projeto"),
            body.get("description", ""),
            body.get("namespace", "default"),
        )
    }


@router.put("/workspace/projects/{project_id}")
async def workspace_update_project(request: Request, project_id: str, body: dict):
    from app.services.workspace_store import update_project

    user_login = _user_login_from_request(request)
    project = update_project(user_login, project_id, **body)
    if not project:
        raise HTTPException(status_code=404, detail="Projeto não encontrado")
    return {"project": project}


@router.get("/workspace/projects/{project_id}")
async def workspace_get_project(request: Request, project_id: str):
    from app.services.workspace_store import get_project

    user_login = _user_login_from_request(request)
    project = get_project(user_login, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Projeto não encontrado")
    return {"project": project}


@router.get("/workspace/projects/{project_id}/context")
async def workspace_get_project_context(request: Request, project_id: str):
    from app.services.workspace_store import get_project
    from app.services.memory_hierarchy import retrieve_context_layers

    user_login = _user_login_from_request(request)
    project = get_project(user_login, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Projeto não encontrado")
    namespace = project.get("namespace") or "default"
    return {"context": retrieve_context_layers(namespace, project_id), "project": project}


@router.get("/workspace/projects/{project_id}/memory")
async def workspace_get_project_memory(request: Request, project_id: str):
    from app.services.workspace_store import get_project

    user_login = _user_login_from_request(request)
    project = get_project(user_login, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Projeto não encontrado")
    return {"memory": project.get("memory", {})}


@router.put("/workspace/projects/{project_id}/memory")
async def workspace_put_project_memory(request: Request, project_id: str, body: dict):
    from app.services.workspace_store import update_project_memory

    user_login = _user_login_from_request(request)
    memory = update_project_memory(
        user_login,
        project_id,
        resolved_source=body.get("resolved_source"),
        note=body.get("note"),
        summary=body.get("summary"),
        namespace=body.get("namespace"),
    )
    if memory is None:
        raise HTTPException(status_code=404, detail="Projeto não encontrado")
    return {"memory": memory}


@router.delete("/workspace/projects/{project_id}")
async def workspace_delete_project(request: Request, project_id: str):
    from app.services.workspace_store import delete_project

    user_login = _user_login_from_request(request)
    return {"deleted": delete_project(user_login, project_id)}


@router.post("/workspace/chats")
async def workspace_create_chat(request: Request, body: dict):
    from app.services.workspace_store import create_chat

    user_login = _user_login_from_request(request)
    return {
        "chat": create_chat(
            user_login,
            body.get("title", "Novo chat"),
            body.get("namespace", "default"),
            body.get("project_id"),
        )
    }


@router.get("/workspace/chats/{chat_id}")
async def workspace_get_chat(request: Request, chat_id: str):
    from app.services.workspace_store import get_chat

    user_login = _user_login_from_request(request)
    chat = get_chat(user_login, chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat não encontrado")
    return {"chat": chat}


@router.put("/workspace/chats/{chat_id}")
async def workspace_update_chat(request: Request, chat_id: str, body: dict):
    from app.services.workspace_store import update_chat

    user_login = _user_login_from_request(request)
    chat = update_chat(user_login, chat_id, **body)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat não encontrado")
    return {"chat": chat}


@router.post("/workspace/chats/{chat_id}/messages")
async def workspace_append_messages(request: Request, chat_id: str, body: dict):
    from app.services.workspace_store import append_chat_messages

    user_login = _user_login_from_request(request)
    messages = body.get("messages", []) or []
    chat = append_chat_messages(
        user_login,
        chat_id,
        messages,
        resolved_source=body.get("resolved_source"),
        project_summary=body.get("project_summary"),
    )
    if not chat:
        raise HTTPException(status_code=404, detail="Chat não encontrado")
    return {"chat": chat, "appended_messages": chat.get("appended_messages", [])}


@router.post("/workspace/chats/{chat_id}/messages/{message_id}/feedback")
async def workspace_message_feedback(request: Request, chat_id: str, message_id: str, body: dict):
    from app.services.workspace_store import update_message_feedback

    user_login = _user_login_from_request(request)
    state = str(body.get("state") or "").strip().lower()
    if state not in {"good", "bad", "deleted", "none"}:
        raise HTTPException(status_code=400, detail="Estado de feedback inválido")

    message = update_message_feedback(
        user_login,
        chat_id,
        message_id,
        feedback_state=state,
        reason=str(body.get("reason") or ""),
    )
    if not message:
        raise HTTPException(status_code=404, detail="Mensagem não encontrada")
    return {"message": message}


@router.post("/workspace/chats/{chat_id}/messages/{message_id}/retry")
async def workspace_message_retry(request: Request, chat_id: str, message_id: str):
    from app.services.workspace_store import build_retry_payload

    user_login = _user_login_from_request(request)
    payload = build_retry_payload(user_login, chat_id, message_id)
    if not payload:
        raise HTTPException(status_code=404, detail="Não foi possível preparar retry para esta mensagem")
    return payload


@router.delete("/workspace/chats/{chat_id}")
async def workspace_delete_chat(request: Request, chat_id: str):
    from app.services.workspace_store import delete_chat

    user_login = _user_login_from_request(request)
    return {"deleted": delete_chat(user_login, chat_id)}