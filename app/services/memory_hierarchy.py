from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.services.fs_utils import atomic_write_text

DEFAULT_SCOPE = "global"


def _slug(value: str) -> str:
    value = (value or DEFAULT_SCOPE).strip().lower()
    value = re.sub(r"[^a-z0-9._-]+", "-", value)
    return value.strip("-") or DEFAULT_SCOPE


def _root() -> Path:
    base = getattr(get_settings(), "context_store_root", ".superag_context")
    return Path(base)


def _scope_root(namespace: str, scope_id: str = "") -> Path:
    return _root() / _slug(namespace or "default") / _slug(scope_id or DEFAULT_SCOPE)


def ensure_scope_layout(namespace: str, scope_id: str = "") -> dict[str, str]:
    root = _scope_root(namespace, scope_id)
    layout = {name: str(root / name) for name in ["resources", "memories", "skills", "runs", "summaries"]}
    layout["root"] = str(root)
    for path in layout.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    return layout


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

from datetime import datetime, timezone

def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

def _versioned_json_path(folder: Path, title: str) -> Path:
    return folder / f"{_utc_stamp()}-{_slug(title)}.json"

def record_resource(namespace: str, scope_id: str, source_name: str, preview: Any, metadata: dict[str, Any] | None = None) -> None:
    layout = ensure_scope_layout(namespace, scope_id)
    preview_text = preview if isinstance(preview, str) else json.dumps(preview or {}, ensure_ascii=False)
    _write_json(
        Path(layout["resources"]) / f"{_slug(source_name)}.json",
        {"source_name": source_name, "preview": (preview_text or "")[:1200], "metadata": metadata or {}},
    )


def record_memory_note(namespace: str, scope_id: str, content: str, title: str = "note", metadata: dict[str, Any] | None = None) -> None:
    layout = ensure_scope_layout(namespace, scope_id)
    _write_json(
    _versioned_json_path(Path(layout["memories"]), title),
    {
        "title": title,
        "content": content,
        "metadata": metadata or {},
        "created_at": _utc_stamp(),
    },
)


def record_skill(namespace: str, scope_id: str, skill_type: str, content: str, title: str = "skill") -> None:
    layout = ensure_scope_layout(namespace, scope_id)
    _write_json(
        Path(layout["skills"]) / f"{_slug(skill_type)}.json",
        {"skill_type": skill_type, "skill_name": title, "content_preview": (content or "")[:1200]},
    )


def record_run(namespace: str, scope_id: str, run: dict[str, Any] | str, operation: str | None = None, answer_preview: str = "", metadata: dict[str, Any] | None = None) -> None:
    layout = ensure_scope_layout(namespace, scope_id)
    if isinstance(run, dict):
        run_id = str(run.get("id") or run.get("trace_id") or operation or "run")
        payload = {
            "run_id": run_id,
            "operation": run.get("operation") or operation or "run",
            "answer_preview": str(run.get("answer_preview") or answer_preview or "")[:1200],
            "metadata": {k: v for k, v in run.items() if k not in {"id", "operation", "answer_preview"}},
        }
    else:
        run_id = str(run or operation or "run")
        payload = {
            "run_id": run_id,
            "operation": operation or "run",
            "answer_preview": (answer_preview or "")[:1200],
            "metadata": metadata or {},
        }
    payload["created_at"] = _utc_stamp()
    _write_json(_versioned_json_path(Path(layout["runs"]), run_id), payload)


def write_summary(namespace: str, scope_id: str, summary: str | list[str], title: str = "summary") -> None:
    layout = ensure_scope_layout(namespace, scope_id)
    bullets = summary if isinstance(summary, list) else [summary]
    _write_json(
    _versioned_json_path(Path(layout["summaries"]), title),
    {
        "summary_name": title,
        "bullets": bullets,
        "created_at": _utc_stamp(),
    },
)

def _read_json_files(path: Path, limit: int = 20) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    files = sorted(path.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for file in files[:limit]:
        try:
            out.append(json.loads(file.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out

def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zA-Z0-9_]+", (text or "").lower()) if len(t) >= 2}

def _relevance_score(item: dict[str, Any], query: str) -> float:
    if not query.strip():
        return 0.0
    q = _tokenize(query)
    if not q:
        return 0.0

    text = " ".join([
        str(item.get("title", "")),
        str(item.get("summary_name", "")),
        str(item.get("content", "")),
        str(item.get("preview", "")),
        str(item.get("answer_preview", "")),
        json.dumps(item.get("metadata", {}), ensure_ascii=False),
    ])
    d = _tokenize(text)
    if not d:
        return 0.0

    overlap = len(q & d)
    return overlap / max(len(q), 1)

def _top_relevant(items: list[dict[str, Any]], query: str, limit: int) -> list[dict[str, Any]]:
    scored = []
    for item in items:
        score = _relevance_score(item, query)
        created_at = str(item.get("created_at", ""))
        scored.append((score, created_at, item))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [item for _, _, item in scored[:limit]]

def retrieve_context_layers(namespace: str, scope_id: str = "", query: str = "") -> dict[str, Any]:
    root = _scope_root(namespace, scope_id)
    if not root.exists():
        return {"L0_summary": [], "L1_overview": [], "L2_detail": [], "layout": ensure_scope_layout(namespace, scope_id)}

    summaries = _top_relevant(_read_json_files(root / "summaries", limit=20), query, 6)
    resources = _top_relevant(_read_json_files(root / "resources", limit=20), query, 8)
    memories = _top_relevant(_read_json_files(root / "memories", limit=30), query, 8)
    skills = _top_relevant(_read_json_files(root / "skills", limit=20), query, 8)
    runs = _top_relevant(_read_json_files(root / "runs", limit=20), query, 6)

    l0, l1, l2 = [], [], []
    for item in summaries:
        l0.extend(str(b) for b in (item.get("bullets", []) or [])[:3])
    for item in resources[:4]:
        l1.append(f"resource:{item.get('source_name', 'resource')} => {str(item.get('preview', ''))[:160]}")
    for item in skills[:3]:
        l1.append(f"skill:{item.get('skill_type', 'skill')} => {str(item.get('content_preview', ''))[:140]}")
    for item in memories[:4]:
        l2.append(f"memory:{item.get('title', 'note')} => {str(item.get('content', ''))[:180]}")
    for item in runs[:3]:
        l2.append(f"run:{item.get('operation', 'run')} => {str(item.get('answer_preview', ''))[:180]}")
    return {"L0_summary": l0[:8], "L1_overview": l1[:8], "L2_detail": l2[:8], "layout": ensure_scope_layout(namespace, scope_id)}
