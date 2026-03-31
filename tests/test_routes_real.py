from contextlib import contextmanager
from io import BytesIO
from types import ModuleType, SimpleNamespace
import sys

import pytest
from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers

import app.api.routes as routes


def _install_module(monkeypatch, module_name: str, **attrs):
    module = ModuleType(module_name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, module_name, module)
    return module


def _upload(filename: str, payload: bytes = b"abc", content_type: str = "text/plain") -> UploadFile:
    return UploadFile(
        filename=filename,
        file=BytesIO(payload),
        headers=Headers({"content-type": content_type}),
    )


def _settings(**overrides):
    base = {
        "allowed_upload_extensions": "txt,pdf,png,jpg,jpeg,md,csv,docx,pptx,html",
        "max_upload_bytes": 10_000,
        "allowed_image_mime_types": "image/png,image/jpeg",
        "pinecone_index_name": "idx-superag",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


@contextmanager
def _trace_scope(*args, **kwargs):
    yield "trace-test-001"


@pytest.mark.asyncio
async def test_health_returns_ok_when_vectorstore_is_connected(monkeypatch):
    monkeypatch.setattr(routes, "get_settings", lambda: _settings())
    monkeypatch.setattr(routes, "HealthResponse", lambda **kwargs: SimpleNamespace(**kwargs))
    _install_module(monkeypatch, "app.services.vectorstore", check_connection=lambda: True)

    response = await routes.health()

    assert response.status == "ok"
    assert response.pinecone_connected is True
    assert response.index_name == "idx-superag"


def test_validate_upload_rejects_disallowed_extension(monkeypatch):
    monkeypatch.setattr(routes, "get_settings", lambda: _settings(allowed_upload_extensions="txt,pdf"))
    file = _upload("payload.exe")

    with pytest.raises(HTTPException) as exc:
        routes._validate_upload(file)

    assert exc.value.status_code == 400
    assert "Extensão não permitida" in str(exc.value.detail)


def test_validate_upload_rejects_oversized_file(monkeypatch):
    monkeypatch.setattr(routes, "get_settings", lambda: _settings(max_upload_bytes=3))
    file = _upload("big.txt", payload=b"12345")

    with pytest.raises(HTTPException) as exc:
        routes._validate_upload(file)

    assert exc.value.status_code == 413
    assert "excede o limite" in str(exc.value.detail)


def test_validate_upload_rejects_invalid_image_mime(monkeypatch):
    monkeypatch.setattr(routes, "get_settings", lambda: _settings(allowed_image_mime_types="image/png"))
    file = _upload("photo.png", payload=b"img", content_type="image/gif")

    with pytest.raises(HTTPException) as exc:
        routes._validate_upload(file, expect_image=True)

    assert exc.value.status_code == 400
    assert "Tipo de imagem não permitido" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_discover_url_requires_url():
    with pytest.raises(HTTPException) as exc:
        await routes.discover_url_endpoint({"url": "   "})

    assert exc.value.status_code == 400
    assert "URL é obrigatória" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_discover_url_clamps_max_depth_to_three(monkeypatch):
    seen = {}

    def discover_links(url, max_depth=0):
        seen["url"] = url
        seen["max_depth"] = max_depth
        return ["https://a", "https://b"]

    _install_module(monkeypatch, "app.services.loaders", discover_links=discover_links)

    result = await routes.discover_url_endpoint({"url": "https://example.org", "max_depth": 99})

    assert result["total"] == 2
    assert seen["url"] == "https://example.org"
    assert seen["max_depth"] == 3


@pytest.mark.asyncio
async def test_extract_file_text_returns_placeholder_for_unknown_extension():
    file = _upload("archive.bin")
    text = await routes._extract_file_text(file)
    assert text == "[Formato não suportado: .bin]"


@pytest.mark.asyncio
async def test_extract_file_text_joins_document_contents(monkeypatch):
    docs = [
        SimpleNamespace(page_content="primeiro bloco"),
        SimpleNamespace(page_content="segundo bloco"),
    ]
    _install_module(monkeypatch, "app.services.loaders", load_from_file=lambda *args, **kwargs: docs)

    file = _upload("notes.txt")
    text = await routes._extract_file_text(file)

    assert text == "primeiro bloco\n\nsegundo bloco"


@pytest.mark.asyncio
async def test_chat_simple_path_uses_query_simple_and_records_session(monkeypatch):
    monkeypatch.setattr(routes, "trace_scope", _trace_scope)
    monkeypatch.setattr(routes, "emit_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(routes, "ChatResponse", lambda **kwargs: SimpleNamespace(**kwargs))

    captured = {}
    records = []

    def query_simple(**kwargs):
        captured.update(kwargs)
        return {
            "answer": "resposta simples",
            "sources": [{"metadata": {"source_name": "doc-a"}, "preview": "trecho"}],
            "namespace": kwargs["namespace"],
            "metrics": {"faithfulness": 0.91, "answer_relevance": 0.88, "citation_coverage": 1.0},
            "verification": {"status": "ok"},
            "blocked": False,
            "trace_id": "trace-test-001",
            "debug": {"mode": "simple"},
        }

    _install_module(
        monkeypatch,
        "app.services.agent",
        query_with_agent=lambda **kwargs: None,
        query_simple=query_simple,
    )
    _install_module(
        monkeypatch,
        "app.services.workspace_store",
        record_session=lambda **kwargs: records.append(kwargs),
    )

    request = SimpleNamespace(state=SimpleNamespace(user=SimpleNamespace(login="julio")))

    response = await routes.chat(
        request=request,
        query="Explique o documento",
        namespace="ns-alpha",
        top_k=7,
        use_agent="false",
        use_rerank="true",
        temperature=0.7,
        retrieval_mode="hybrid",
        similarity_threshold=0.6,
        include_below_threshold="false",
        approach="",
        compare="false",
        approaches_json="",
        namespaces_json="",
        kb_only="",
        chat_id="chat-1",
        project_id="proj-1",
        files=[],
    )

    assert response.answer == "resposta simples"
    assert captured["user_login"] == "julio"
    assert captured["memory_scope_id"] == "proj-1"
    assert captured["namespace"] == "ns-alpha"
    assert records and records[0]["operation"] == "chat"
    assert records[0]["trace_id"] == "trace-test-001"


@pytest.mark.asyncio
async def test_evaluate_requires_at_least_one_file(monkeypatch):
    _install_module(monkeypatch, "app.services.agent", evaluate_document=lambda **kwargs: None)
    request = SimpleNamespace(state=SimpleNamespace(user=SimpleNamespace(login="julio")))

    with pytest.raises(HTTPException) as exc:
        await routes.evaluate(
            request=request,
            namespace="default",
            top_k=10,
            use_rerank="false",
            temperature=0.0,
            chat_id="",
            project_id="",
            files=[],
        )

    assert exc.value.status_code == 400
    assert "Nenhum arquivo anexado" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_interpret_rejects_non_image_before_calling_agent(monkeypatch):
    _install_module(monkeypatch, "app.services.agent", interpret_image=lambda **kwargs: None)
    request = SimpleNamespace(state=SimpleNamespace(user=SimpleNamespace(login="julio")))
    file = _upload("evidence.txt", payload=b"nao-e-imagem", content_type="text/plain")

    with pytest.raises(HTTPException) as exc:
        await routes.interpret_image_endpoint(
            request=request,
            image=file,
            query="Interprete esta imagem com base na base de conhecimento",
            namespace="default",
            top_k=5,
            use_rerank="false",
            temperature=0.3,
            chat_id="",
            project_id="",
        )

    assert exc.value.status_code == 400
    assert "Arquivo deve ser uma imagem" in str(exc.value.detail)
