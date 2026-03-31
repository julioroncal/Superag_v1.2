"""Document loaders — zero langchain_community imports.

Uses raw libraries (pypdf, docx2txt, bs4, csv) to avoid the transitive
dependency chain: langchain_community → langchain_core.document_loaders
→ langchain_text_splitters → sentence_transformers → transformers → tf-keras.
"""

import csv
import ipaddress
import io
import os
import socket
import tempfile
from typing import BinaryIO
from dataclasses import dataclass, field

import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

from app.models.schemas import SourceType


# ---------------------------------------------------------------------------
# Minimal Document dataclass (avoids importing langchain_core.documents
# at module level — we convert to LangChain Document lazily in vectorstore).
# ---------------------------------------------------------------------------

@dataclass
class Doc:
    page_content: str
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _read_text_with_fallbacks(path: str) -> str:
    """Read text files with encoding fallbacks.

    Important for Windows-created files (often UTF-16 / UTF-8-SIG / cp1252).
    """
    with open(path, "rb") as f:
        raw = f.read()

    if not raw:
        return ""

    encodings = [
        "utf-8-sig",
        "utf-8",
        "utf-16",
        "utf-16-le",
        "utf-16-be",
        "cp1252",
        "latin-1",
    ]

    last_exc = None
    for enc in encodings:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue

    if last_exc:
        raise last_exc

    return raw.decode("utf-8", errors="replace")


def _sanitize_text(text: str) -> str:
    """Tentativa de reparar mojibake no conteúdo do texto."""
    if not text:
        return text
    try:
        repaired = text.encode("latin-1").decode("utf-8")
        if repaired != text:
            return repaired
    except (UnicodeDecodeError, UnicodeEncodeError):
        pass
    return text


# ---------------------------------------------------------------------------
# Individual loaders
# ---------------------------------------------------------------------------

def _load_pdf(path: str) -> list[Doc]:
    from pypdf import PdfReader

    reader = PdfReader(path)
    docs = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = _sanitize_text(text)
        if text.strip():
            docs.append(Doc(page_content=text, metadata={"page": i + 1}))
    return docs


def _load_docx(path: str) -> list[Doc]:
    import docx2txt

    text = docx2txt.process(path)
    text = _sanitize_text(text or "")
    return [Doc(page_content=text)] if text and text.strip() else []


def _load_txt(path: str) -> list[Doc]:
    text = _read_text_with_fallbacks(path)
    text = _sanitize_text(text)
    return [Doc(page_content=text)] if text.strip() else []


def _load_markdown(path: str) -> list[Doc]:
    return _load_txt(path)


def _load_html(path: str) -> list[Doc]:
    raw = _read_text_with_fallbacks(path)
    raw = _sanitize_text(raw)
    soup = BeautifulSoup(raw, "lxml")
    text = soup.get_text(separator="\n", strip=True)
    text = _sanitize_text(text)
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    title = _sanitize_text(title) if title else ""
    return [Doc(page_content=text, metadata={"title": title})] if text.strip() else []


def _load_csv(path: str) -> list[Doc]:
    raw = _read_text_with_fallbacks(path)
    raw = _sanitize_text(raw)

    docs = []
    reader = csv.DictReader(io.StringIO(raw))
    for i, row in enumerate(reader):
        content = "\n".join(f"{k}: {v}" for k, v in row.items() if v)
        content = _sanitize_text(content)
        if content.strip():
            docs.append(Doc(page_content=content, metadata={"row": i + 1}))
    return docs


def _load_pptx(path: str) -> list[Doc]:
    from pptx import Presentation

    prs = Presentation(path)
    docs = []
    for i, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    line = (para.text or "").strip()
                    if line:
                        texts.append(_sanitize_text(line))
            if shape.has_table:
                for row in shape.table.rows:
                    row_text = " | ".join((cell.text or "").strip() for cell in row.cells)
                    row_text = _sanitize_text(row_text)
                    if row_text.strip(" |"):
                        texts.append(row_text)
        if texts:
            docs.append(Doc(page_content="\n".join(texts), metadata={"slide": i + 1}))
    return docs


_LOADER_MAP = {
    SourceType.PDF: _load_pdf,
    SourceType.DOCX: _load_docx,
    SourceType.PPTX: _load_pptx,
    SourceType.TXT: _load_txt,
    SourceType.MD: _load_markdown,
    SourceType.HTML: _load_html,
    SourceType.CSV: _load_csv,
}


_MAX_REDIRECTS = 3
_HTTP_HEADERS = {"User-Agent": "SupeRAG/1.0"}


def _is_public_ip(value: str) -> bool:
    ip = ipaddress.ip_address(value)
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _is_allowed_host(hostname: str) -> bool:
    if not hostname:
        return False
    lowered = hostname.lower()
    if lowered in {"localhost", "127.0.0.1", "::1"}:
        return False
    try:
        return _is_public_ip(lowered)
    except ValueError:
        return True


def _resolve_public_host(hostname: str) -> None:
    if not hostname:
        raise ValueError("Host não permitido")

    lowered = hostname.lower()
    if lowered in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Host não permitido")

    try:
        infos = socket.getaddrinfo(lowered, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Não foi possível resolver o host '{hostname}'") from exc

    addresses = {info[4][0] for info in infos if info and len(info) >= 5 and info[4]}
    if not addresses:
        raise ValueError(f"Não foi possível resolver o host '{hostname}'")

    for addr in addresses:
        if not _is_allowed_host(addr):
            raise ValueError("Host não permitido")


def _validate_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("A URL deve usar http/https")
    if not _is_allowed_host(parsed.hostname or ""):
        raise ValueError("Host não permitido")
    _resolve_public_host(parsed.hostname or "")


def _http_get_public(url: str, *, timeout: int, max_redirects: int = _MAX_REDIRECTS) -> requests.Response:
    current_url = url
    for _ in range(max_redirects + 1):
        _validate_public_url(current_url)
        response = requests.get(
            current_url,
            timeout=timeout,
            headers=_HTTP_HEADERS,
            allow_redirects=False,
        )
        if response.is_redirect or response.is_permanent_redirect:
            location = response.headers.get("location", "").strip()
            if not location:
                return response
            current_url = urljoin(current_url, location)
            continue
        return response
    raise ValueError("Número máximo de redirecionamentos excedido")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_from_file(file: BinaryIO, filename: str, source_type: SourceType) -> list[Doc]:
    """Carregar documentos de um arquivo carregado."""
    suffix_map = {
        SourceType.PDF: ".pdf",
        SourceType.DOCX: ".docx",
        SourceType.PPTX: ".pptx",
        SourceType.TXT: ".txt",
        SourceType.MD: ".md",
        SourceType.HTML: ".html",
        SourceType.CSV: ".csv",
    }
    suffix = suffix_map.get(source_type, ".txt")

    try:
        file.seek(0)
    except Exception:
        pass

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file.read())
        tmp_path = tmp.name

    try:
        loader_fn = _LOADER_MAP.get(source_type)
        if not loader_fn:
            raise ValueError(f"Unsupported source type: {source_type}")
        docs = loader_fn(tmp_path)
        for doc in docs:
            doc.page_content = _sanitize_text(doc.page_content)
            doc.metadata["source_name"] = filename
            doc.metadata["source_type"] = source_type.value
        return docs
    finally:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass


def load_from_url(url: str) -> list[Doc]:
    """Carregar documentos a partir de um URL da Web."""
    resp = _http_get_public(url, timeout=30)
    resp.raise_for_status()

    # Force correct encoding — requests defaults to ISO-8859-1 when
    # Content-Type has no charset, which mangles UTF-8 Portuguese text.
    if resp.encoding and resp.encoding.lower() == "iso-8859-1":
        resp.encoding = resp.apparent_encoding

    soup = BeautifulSoup(resp.content, "lxml", from_encoding=resp.encoding)

    # remove script/style noise
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    text = _sanitize_text(text)
    title = soup.title.string if soup.title else url
    if title:
        title = _sanitize_text(title)

    return [
        Doc(
            page_content=text,
            metadata={
                "source_name": url,
                "source_type": "url",
                "title": title,
            },
        )
    ]


def discover_links(url: str, max_depth: int = 3) -> list[dict]:
    """Descubra todos os links do mesmo domínio acessíveis a partir de uma URL.

    Rastreia breadth-first até o nível max_depth.
    Retorna uma lista de {url, path, depth, title} ordenada por caminho.
    """
    from urllib.parse import urldefrag

    _validate_public_url(url)

    parsed_base = urlparse(url)
    base_domain = parsed_base.netloc

    visited: set[str] = set()
    results: list[dict] = []
    queue: list[tuple[str, int]] = [(url, 0)]

    # Suffixes to skip (binary files, images, etc.)
    _SKIP_EXT = {
        ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico",
        ".pdf", ".zip", ".gz", ".tar", ".rar", ".7z",
        ".mp3", ".mp4", ".avi", ".mov", ".wav",
        ".css", ".js", ".woff", ".woff2", ".ttf", ".eot",
        ".exe", ".dmg", ".apk", ".deb", ".rpm",
    }

    while queue:
        current_url, depth = queue.pop(0)

        current_url = urldefrag(current_url)[0].rstrip("/")
        if current_url in visited:
            continue
        visited.add(current_url)

        try:
            resp = _http_get_public(current_url, timeout=15)
            if "text/html" not in resp.headers.get("content-type", ""):
                continue
            resp.raise_for_status()

            if resp.encoding and resp.encoding.lower() == "iso-8859-1":
                resp.encoding = resp.apparent_encoding

            soup = BeautifulSoup(resp.content, "lxml", from_encoding=resp.encoding)
            title = soup.title.string.strip() if soup.title and soup.title.string else ""

            parsed_current = urlparse(current_url)
            results.append({
                "url": current_url,
                "path": parsed_current.path or "/",
                "depth": depth,
                "title": _sanitize_text(title) if title else "",
            })

            if depth < max_depth:
                for a_tag in soup.find_all("a", href=True):
                    href = a_tag["href"].strip()
                    if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
                        continue

                    full_url = urljoin(current_url, href)
                    full_url = urldefrag(full_url)[0].rstrip("/")

                    parsed_link = urlparse(full_url)
                    if not _is_allowed_host(parsed_link.hostname or ""):
                        continue
                    if parsed_link.netloc != base_domain:
                        continue

                    ext = os.path.splitext(parsed_link.path)[1].lower()
                    if ext in _SKIP_EXT:
                        continue

                    if full_url not in visited:
                        queue.append((full_url, depth + 1))

        except Exception:
            continue

        if len(results) >= 200:
            break

    return sorted(results, key=lambda r: r["path"])