from io import BytesIO
from types import SimpleNamespace

import pytest

import app.services.loaders as loaders
from app.models.schemas import SourceType


class FakeResponse:
    def __init__(self, *, content=b"", headers=None, status_code=200, is_redirect=False, location="", encoding="utf-8", apparent_encoding="utf-8"):
        self.content = content
        self.headers = headers or {}
        self.status_code = status_code
        self.is_redirect = is_redirect
        self.is_permanent_redirect = False
        self.encoding = encoding
        self.apparent_encoding = apparent_encoding
        if location:
            self.headers["location"] = location

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"http {self.status_code}")


def test_sanitize_text_repairs_mojibake():
    assert loaders._sanitize_text("OlÃ¡ mundo") == "Olá mundo"
    assert loaders._sanitize_text("texto normal") == "texto normal"


def test_validate_public_url_rejects_non_http_and_localhost(monkeypatch):
    with pytest.raises(ValueError):
        loaders._validate_public_url("ftp://example.com")

    with pytest.raises(ValueError):
        loaders._validate_public_url("http://localhost/test")

    monkeypatch.setattr(loaders, "_resolve_public_host", lambda hostname: None)
    loaders._validate_public_url("https://example.com/path")


def test_http_get_public_follows_redirect_chain(monkeypatch):
    calls = []

    monkeypatch.setattr(loaders, "_validate_public_url", lambda url: calls.append(("validate", url)))

    def fake_get(url, timeout, headers, allow_redirects):
        calls.append(("get", url, timeout, allow_redirects))
        if url == "https://example.com/start":
            return FakeResponse(is_redirect=True, location="/next")
        return FakeResponse(content=b"ok", headers={"content-type": "text/html"})

    monkeypatch.setattr(loaders.requests, "get", fake_get)

    response = loaders._http_get_public("https://example.com/start", timeout=7)

    assert response.content == b"ok"
    assert ("validate", "https://example.com/start") in calls
    assert ("validate", "https://example.com/next") in calls


def test_load_from_file_uses_loader_and_sets_metadata(monkeypatch):
    monkeypatch.setitem(
        loaders._LOADER_MAP,
        SourceType.TXT,
        lambda path: [loaders.Doc(page_content="OlÃ¡ mundo", metadata={"page": 1})],
    )

    docs = loaders.load_from_file(BytesIO(b"ignored"), "notes.txt", SourceType.TXT)

    assert len(docs) == 1
    assert docs[0].page_content == "Olá mundo"
    assert docs[0].metadata["source_name"] == "notes.txt"
    assert docs[0].metadata["source_type"] == SourceType.TXT.value


def test_load_from_file_raises_for_unsupported_source_type(monkeypatch):
    class UnknownType:
        value = "unknown"

    with pytest.raises(ValueError):
        loaders.load_from_file(BytesIO(b"abc"), "x.bin", UnknownType())


def test_load_from_url_removes_noise_and_preserves_title(monkeypatch):
    html = b"""
    <html>
      <head><title>Pagina de Teste</title></head>
      <body>
        <nav>menu</nav>
        <header>cabecalho</header>
        <script>var x = 1;</script>
        <p>Conteudo principal</p>
        <footer>rodape</footer>
      </body>
    </html>
    """
    monkeypatch.setattr(
        loaders,
        "_http_get_public",
        lambda url, timeout: FakeResponse(
            content=html,
            headers={"content-type": "text/html"},
            encoding="iso-8859-1",
            apparent_encoding="utf-8",
        ),
    )

    docs = loaders.load_from_url("https://example.com/page")

    assert len(docs) == 1
    assert "Conteudo principal" in docs[0].page_content
    assert "menu" not in docs[0].page_content
    assert docs[0].metadata["title"] == "Pagina de Teste"
    assert docs[0].metadata["source_name"] == "https://example.com/page"


def test_discover_links_stays_within_domain_and_skips_binary_links(monkeypatch):
    monkeypatch.setattr(loaders, "_validate_public_url", lambda url: None)

    pages = {
        "https://example.com": b"""
            <html><head><title>Home</title></head><body>
                <a href="/docs">Docs</a>
                <a href="/manual.pdf">PDF</a>
                <a href="https://other.com/out">Outside</a>
                <a href="javascript:void(0)">JS</a>
            </body></html>
        """,
        "https://example.com/docs": b"""
            <html><head><title>Docs</title></head><body>
                <a href="/guide">Guide</a>
            </body></html>
        """,
        "https://example.com/guide": b"""
            <html><head><title>Guide</title></head><body>
                <p>done</p>
            </body></html>
        """,
    }

    def fake_http(url, timeout):
        return FakeResponse(content=pages[url], headers={"content-type": "text/html"}, encoding="utf-8")

    monkeypatch.setattr(loaders, "_http_get_public", fake_http)

    results = loaders.discover_links("https://example.com", max_depth=2)

    urls = [r["url"] for r in results]
    assert urls == [
        "https://example.com",
        "https://example.com/docs",
        "https://example.com/guide",
    ]
    assert all("other.com" not in r["url"] for r in results)
    assert all(not r["url"].endswith(".pdf") for r in results)
