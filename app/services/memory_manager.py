from __future__ import annotations

"""Central memory manager for SupeRAG.

This module consolidates memory-related operations that were previously split
across workspace_store.py, memory_hierarchy.py and parts of agent.py.

Goals:
- provide a single read/write entry point for project/chat memory
- expose a structured memory pack to agent runtimes
- support lightweight, deterministic memory compaction
- refresh project summaries without requiring an LLM
"""

import json
import re
from typing import Any

from app.services.memory_hierarchy import record_memory_note, retrieve_context_layers, write_summary
from app.services.workspace_store import (
    get_chat,
    get_project,
    list_workspace_overview,
    update_project_memory,
    _belongs,          # internal, used only for controlled state mutation
    _load,             # internal, used by compact_chat_history
    _lock,             # internal, used by compact_chat_history
    _normalize_user,   # internal, used by compact_chat_history
    _now,              # internal, used by compact_chat_history
    _save,             # internal, used by compact_chat_history
    feedback_summary_for_scope,
)

DEFAULT_WORKING_TURNS = 8
DEFAULT_MAX_ITEMS = 8


def _safe_text(value: Any, *, limit: int = 1000) -> str:
    text = str(value or "").strip()
    return text[:limit]


def _slug(value: str) -> str:
    value = (value or "memory").strip().lower()
    value = re.sub(r"[^a-z0-9._-]+", "-", value)
    return value.strip("-") or "memory"


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zA-Z0-9_]+", (text or "").lower()) if len(t) >= 2}


def _relevance_score(text: str, query: str) -> float:
    q = _tokenize(query)
    if not q:
        return 0.0
    d = _tokenize(text)
    if not d:
        return 0.0
    return len(q & d) / max(len(q), 1)


def _dedupe_keep_order(items: list[str], *, limit: int = DEFAULT_MAX_ITEMS) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        norm = item.strip()
        if not norm:
            continue
        key = norm.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(norm)
        if len(out) >= limit:
            break
    return out


def _clip_list(items: list[Any], limit: int) -> list[Any]:
    return list(items[: max(limit, 0)])


def _messages_to_working_memory(
    messages: list[dict[str, Any]],
    query: str = "",
    *,
    limit_turns: int = DEFAULT_WORKING_TURNS,
) -> list[dict[str, Any]]:
    if not messages:
        return []

    recent = messages[-max(limit_turns, 1):]
    packed: list[dict[str, Any]] = []
    for msg in recent:
        role = str(msg.get("role", "assistant") or "assistant")
        feedback = dict(msg.get("feedback") or {})
        feedback_state = str(feedback.get("state") or "none").lower()
        if role == "assistant" and feedback_state in {"bad", "deleted"}:
            continue
        if str(msg.get("context_visibility") or "normal") == "suppressed":
            continue
        content = _safe_text(msg.get("content", ""), limit=800)
        if not content:
            continue
        meta = dict(msg.get("meta") or {})
        score = _relevance_score(content, query)
        packed.append(
            {
                "id": str(msg.get("id") or ""),
                "role": role,
                "content": content,
                "created_at": msg.get("created_at", ""),
                "meta": meta,
                "feedback": feedback,
                "relevance": round(score, 4),
            }
        )
    return packed


def _feedback_candidates(
    user_login: str,
    *,
    project_id: str = "",
    chat_id: str = "",
    query: str = "",
    states: set[str] | None = None,
    limit: int = DEFAULT_MAX_ITEMS,
) -> list[dict[str, Any]]:
    user = _normalize_user(user_login)
    wanted_states = {s.lower() for s in (states or set())}
    state = _load()
    out: list[dict[str, Any]] = []
    for chat in state.get("chats", []):
        if not _belongs(chat, user):
            continue
        if project_id and str(chat.get("project_id") or "") != str(project_id):
            continue
        if chat_id and str(chat.get("id") or "") != str(chat_id) and not project_id:
            continue
        for msg in chat.get("messages", []) or []:
            role = str(msg.get("role", "") or "")
            if role != "assistant":
                continue
            feedback = dict(msg.get("feedback") or {})
            state_value = str(feedback.get("state") or "none").lower()
            if wanted_states and state_value not in wanted_states:
                continue
            if str(msg.get("context_visibility") or "normal") == "suppressed" and state_value != "deleted":
                continue
            content = _safe_text(msg.get("content", ""), limit=900)
            if not content:
                continue
            rel = _relevance_score(content, query)
            parent_user_id = str(msg.get("parent_user_message_id") or "")
            parent_user = None
            if parent_user_id:
                parent_user = next((m for m in chat.get("messages", []) or [] if str(m.get("id") or "") == parent_user_id), None)
            out.append({
                "message_id": str(msg.get("id") or ""),
                "chat_id": str(chat.get("id") or ""),
                "project_id": str(chat.get("project_id") or ""),
                "namespace": str((msg.get("meta") or {}).get("namespace") or chat.get("namespace") or "default"),
                "content": content,
                "state": state_value,
                "score": float(feedback.get("score", 0.0) or 0.0),
                "reason": _safe_text(feedback.get("reason", ""), limit=180),
                "created_at": str(msg.get("created_at") or ""),
                "relevance": rel,
                "parent_user": _safe_text((parent_user or {}).get("content", ""), limit=220),
            })
    out.sort(key=lambda item: (item["relevance"], abs(item["score"]), item["created_at"]), reverse=True)
    return out[: max(limit, 0)]


def _format_feedback_examples(items: list[dict[str, Any]], *, prefix: str, limit: int = DEFAULT_MAX_ITEMS) -> list[str]:
    lines: list[str] = []
    for item in items[:limit]:
        base = f"{prefix}: {item['content']}"
        if item.get("parent_user"):
            base += f" | query: {item['parent_user']}"
        if item.get("reason"):
            base += f" | reason: {item['reason']}"
        lines.append(base[:520])
    return _dedupe_keep_order(lines, limit=limit)


def _project_semantic_memory(project: dict[str, Any] | None) -> list[str]:
    if not project:
        return []

    memory = dict(project.get("memory") or {})
    items: list[str] = []

    name = _safe_text(project.get("name", ""), limit=160)
    desc = _safe_text(project.get("description", ""), limit=300)
    namespace = _safe_text(project.get("namespace", "default"), limit=80)

    if name:
        items.append(f"project_name: {name}")
    if namespace:
        items.append(f"project_namespace: {namespace}")
    if desc:
        items.append(f"project_description: {desc}")

    resolved = memory.get("last_resolved_source") or {}
    source_name = _safe_text(resolved.get("source_name", ""), limit=200)
    if source_name:
        items.append(f"canonical_source: {source_name}")

    for source in memory.get("source_history", [])[:5]:
        source_text = _safe_text(source, limit=200)
        if source_text:
            items.append(f"source_history: {source_text}")

    for summary in memory.get("summary_cache", [])[:5]:
        summary_text = _safe_text(summary, limit=300)
        if summary_text:
            items.append(f"summary_cache: {summary_text}")

    for ns in memory.get("namespaces", [])[:5]:
        ns_text = _safe_text(ns, limit=80)
        if ns_text:
            items.append(f"known_namespace: {ns_text}")

    return _dedupe_keep_order(items, limit=12)


def _project_episodic_memory(project: dict[str, Any] | None, *, limit: int = DEFAULT_MAX_ITEMS) -> list[str]:
    if not project:
        return []

    memory = dict(project.get("memory") or {})
    items: list[str] = []

    for note in memory.get("notes", [])[:limit]:
        note_text = _safe_text(note, limit=320)
        if note_text:
            items.append(f"project_note: {note_text}")

    return _dedupe_keep_order(items, limit=limit)


def _artifact_overview(
    user_login: str,
    *,
    project_id: str = "",
    chat_id: str = "",
    limit: int = DEFAULT_MAX_ITEMS,
) -> list[str]:
    overview = list_workspace_overview(user_login)
    items: list[str] = []

    for run in overview.get("runs", []):
        if project_id and run.get("project_id") != project_id:
            continue
        if chat_id and run.get("chat_id") != chat_id:
            continue
        items.append(
            "run:"
            + f" operation={_safe_text(run.get('operation', ''), limit=40)}"
            + f" namespace={_safe_text(run.get('namespace', ''), limit=60)}"
            + f" trace={_safe_text(run.get('trace_id', ''), limit=120)}"
            + f" sources={run.get('source_count', 0)}"
            + f" preview={_safe_text(run.get('answer_preview', ''), limit=180)}"
        )

    for image in overview.get("images", []):
        if project_id and image.get("project_id") != project_id:
            continue
        if chat_id and image.get("chat_id") != chat_id:
            continue
        items.append(
            "image:"
            + f" title={_safe_text(image.get('title', ''), limit=60)}"
            + f" file={_safe_text(image.get('filename', ''), limit=120)}"
            + f" preview={_safe_text(image.get('preview', ''), limit=180)}"
        )

    return _dedupe_keep_order(items, limit=limit)


def _resolve_scope_entities(user: str, project_id: str = "", chat_id: str = "") -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    project = get_project(user, project_id) if project_id else None
    chat = get_chat(user, chat_id) if chat_id else None

    if chat and not project and chat.get("project_id"):
        project = get_project(user, str(chat.get("project_id")))

    if project_id and not project:
        maybe_chat = get_chat(user, project_id)
        if maybe_chat:
            chat = maybe_chat
            if maybe_chat.get("project_id"):
                project = get_project(user, str(maybe_chat.get("project_id")))

    if chat_id and not chat:
        maybe_project = get_project(user, chat_id)
        if maybe_project:
            project = maybe_project

    return project, chat


def write_memory_event(
    *,
    namespace: str,
    user_login: str = "anonymous",
    project_id: str = "",
    chat_id: str = "",
    event_type: str = "note",
    content: str,
    title: str = "",
    importance: float = 0.5,
    confidence: float = 0.8,
    source_ref: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist a structured memory event.

    Behavior:
    - if project_id exists, event is also reflected into project shared memory
    - if only chat_id exists, event is stored in chat-scoped hierarchy
    - if neither exists, event is stored in global namespace scope
    """
    user = _normalize_user(user_login)
    event_type = _slug(event_type or "note")
    title = title.strip() or event_type
    content = content.strip()

    payload = {
        "type": event_type,
        "title": title,
        "content": content,
        "project_id": project_id or "",
        "chat_id": chat_id or "",
        "importance": float(max(0.0, min(1.0, importance))),
        "confidence": float(max(0.0, min(1.0, confidence))),
        "source_ref": source_ref or {},
        "metadata": metadata or {},
        "user_login": user,
    }

    scope_id = project_id or chat_id or "global"

    # Always persist a structured artifact in the hierarchy.
    record_memory_note(
        namespace,
        scope_id,
        json.dumps(payload, ensure_ascii=False, indent=2),
        title=title,
        metadata={
            "memory_type": event_type,
            "importance": payload["importance"],
            "confidence": payload["confidence"],
        },
    )

    # Mirror into project shared memory when applicable.
    if project_id:
        note_line = f"[{event_type}] {content}"
        update_project_memory(
            user_login=user,
            project_id=project_id,
            note=note_line,
            namespace=namespace,
        )

    return payload


def retrieve_memory_pack(
    namespace: str,
    *,
    user_login: str = "anonymous",
    project_id: str = "",
    chat_id: str = "",
    query: str = "",
    limit_turns: int = DEFAULT_WORKING_TURNS,
) -> dict[str, Any]:
    """Build a structured memory pack for agents and orchestrators."""
    user = _normalize_user(user_login)

    project, chat = _resolve_scope_entities(user, project_id=project_id, chat_id=chat_id)

    effective_scope_id = project_id or chat_id or "global"
    effective_namespace = (
        namespace
        or (chat.get("namespace") if chat else "")
        or (project.get("namespace") if project else "")
        or "default"
    )

    layers = retrieve_context_layers(effective_namespace, effective_scope_id, query=query)

    working_memory = _messages_to_working_memory(
        chat.get("messages", []) if chat else [],
        query,
        limit_turns=limit_turns,
    )
    semantic_memory = _dedupe_keep_order(
        _project_semantic_memory(project) + list(layers.get("L0_summary", []) or []),
        limit=12,
    )
    episodic_memory = _dedupe_keep_order(
        _project_episodic_memory(project) + list(layers.get("L2_detail", []) or []),
        limit=12,
    )
    artifact_overview = _dedupe_keep_order(
        list(layers.get("L1_overview", []) or [])
        + _artifact_overview(user, project_id=project_id, chat_id=chat_id, limit=8),
        limit=12,
    )

    scope_project_id = project.get("id") if project else project_id
    scope_chat_id = chat.get("id") if chat else chat_id
    preferred_answers = _format_feedback_examples(
        _feedback_candidates(user, project_id=scope_project_id or "", chat_id=scope_chat_id or "", query=query, states={"good"}, limit=6),
        prefix="preferred_answer",
        limit=6,
    )
    negative_examples = _format_feedback_examples(
        _feedback_candidates(user, project_id=scope_project_id or "", chat_id=scope_chat_id or "", query=query, states={"bad"}, limit=6),
        prefix="avoid_answer_pattern",
        limit=6,
    )
    suppressed_answers = _format_feedback_examples(
        _feedback_candidates(user, project_id=scope_project_id or "", chat_id=scope_chat_id or "", query=query, states={"deleted"}, limit=4),
        prefix="suppressed_answer",
        limit=4,
    )
    feedback_summary = feedback_summary_for_scope(user, project_id=scope_project_id or "", chat_id=scope_chat_id or "")

    if preferred_answers:
        artifact_overview = _dedupe_keep_order(preferred_answers + artifact_overview, limit=12)

    resolved_source = None
    if chat and chat.get("resolved_source"):
        resolved_source = chat.get("resolved_source")
    elif project:
        resolved_source = (project.get("memory") or {}).get("last_resolved_source")

    return {
        "namespace": effective_namespace,
        "scope_id": effective_scope_id,
        "project_id": project.get("id") if project else "",
        "chat_id": chat.get("id") if chat else "",
        "query": query,
        "resolved_source": resolved_source,
        "working_memory": working_memory,
        "semantic_memory": semantic_memory,
        "episodic_memory": episodic_memory,
        "artifact_overview": artifact_overview,
        "preferred_answers": preferred_answers,
        "negative_examples": negative_examples,
        "suppressed_answers": suppressed_answers,
        "feedback_summary": feedback_summary,
        "layers": layers,
        # Compatibility layer for policy/prompt rendering
        "L0_summary": semantic_memory[:8] or list(layers.get("L0_summary", []) or []),
        "L1_overview": artifact_overview[:8] or list(layers.get("L1_overview", []) or []),
        "L2_detail": episodic_memory[:8] or list(layers.get("L2_detail", []) or []),
    }


def compact_chat_history(
    *,
    user_login: str,
    chat_id: str,
    preserve_last: int = DEFAULT_WORKING_TURNS,
    max_compaction_items: int = 12,
    write_project_memory_note: bool = True,
) -> dict[str, Any]:
    """Compact older chat turns into a synthetic assistant memory message.

    This function really mutates the chat history in workspace_state.json.
    It preserves the last N turns and replaces older turns with a compacted
    assistant message. If the chat belongs to a project, the compacted summary
    is also written into project shared memory.
    """
    user = _normalize_user(user_login)

    with _lock:
        state = _load()
        target_chat: dict[str, Any] | None = None
        for chat in state.get("chats", []):
            if chat.get("id") == chat_id and _belongs(chat, user):
                target_chat = chat
                break

        if target_chat is None:
            return {
                "status": "not_found",
                "chat_id": chat_id,
                "compacted": False,
            }

        messages = list(target_chat.get("messages", []) or [])
        if len(messages) <= preserve_last:
            return {
                "status": "noop",
                "chat_id": chat_id,
                "compacted": False,
                "message_count": len(messages),
                "reason": "not_enough_messages",
            }

        older = messages[:-preserve_last]
        recent = messages[-preserve_last:]

        summary_lines: list[str] = []
        for msg in older:
            role = str(msg.get("role", "assistant")).lower()
            prefix = "Usuário" if role == "user" else "Assistente"
            content = _safe_text(msg.get("content", ""), limit=240)
            if content:
                summary_lines.append(f"{prefix}: {content}")
            if len(summary_lines) >= max_compaction_items:
                break

        compaction_text = "Resumo de contexto anterior:\n" + "\n".join(f"- {line}" for line in summary_lines)

        compacted_message = {
            "role": "assistant",
            "content": compaction_text,
            "created_at": _now(),
            "meta": {
                "compacted": True,
                "kind": "memory_compaction",
                "compacted_count": len(older),
            },
        }

        target_chat["messages"] = [compacted_message] + recent
        target_chat["message_count"] = len(target_chat["messages"])
        target_chat["updated_at"] = _now()
        target_chat["last_message_at"] = target_chat["updated_at"]

        _save(state)

    if write_project_memory_note and target_chat.get("project_id"):
        try:
            update_project_memory(
                user_login=user,
                project_id=str(target_chat["project_id"]),
                note=compaction_text,
                namespace=str(target_chat.get("namespace") or "default"),
            )
        except Exception:
            pass
    else:
        try:
            record_memory_note(
                str(target_chat.get("namespace") or "default"),
                str(target_chat.get("id") or chat_id),
                compaction_text,
                title="chat_compaction",
                metadata={"kind": "chat_compaction", "compacted_count": len(older)},
            )
        except Exception:
            pass

    return {
        "status": "ok",
        "chat_id": chat_id,
        "compacted": True,
        "compacted_count": len(older),
        "preserved_count": len(recent),
        "summary": compaction_text,
    }


def refresh_project_summary(
    *,
    user_login: str,
    project_id: str,
    namespace: str = "",
    max_chat_previews: int = 6,
) -> dict[str, Any]:
    """Refresh a deterministic project summary without calling an LLM."""
    user = _normalize_user(user_login)
    project = get_project(user, project_id)
    if not project:
        return {
            "status": "not_found",
            "project_id": project_id,
        }

    effective_namespace = namespace or str(project.get("namespace") or "default")
    overview = list_workspace_overview(user)

    project_entry = next((p for p in overview.get("projects", []) if p.get("id") == project_id), None)
    project_chats = list(project_entry.get("chats", []) if project_entry else [])

    memory = dict(project.get("memory") or {})
    bullets: list[str] = []

    name = _safe_text(project.get("name", ""), limit=160)
    desc = _safe_text(project.get("description", ""), limit=280)
    if name:
        bullets.append(f"Projeto: {name}")
    if desc:
        bullets.append(f"Descrição: {desc}")

    if effective_namespace:
        bullets.append(f"Namespace principal: {effective_namespace}")

    last_source = (memory.get("last_resolved_source") or {}).get("source_name")
    if last_source:
        bullets.append(f"Fonte resolvida mais recente: {_safe_text(last_source, limit=180)}")

    source_history = _dedupe_keep_order(
        [_safe_text(x, limit=160) for x in memory.get("source_history", [])],
        limit=4,
    )
    if source_history:
        bullets.append("Histórico de fontes: " + "; ".join(source_history))

    notes = _dedupe_keep_order(
        [_safe_text(x, limit=180) for x in memory.get("notes", [])],
        limit=4,
    )
    if notes:
        bullets.append("Notas relevantes: " + " | ".join(notes))

    for chat in _clip_list(project_chats, max_chat_previews):
        title = _safe_text(chat.get("title", "Novo chat"), limit=80)
        preview = _safe_text(chat.get("preview", ""), limit=180)
        if preview:
            bullets.append(f"Chat '{title}': {preview}")

    layers = retrieve_context_layers(effective_namespace, project_id, query="")
    for item in _clip_list(list(layers.get("L1_overview", []) or []), 3):
        bullets.append(_safe_text(item, limit=220))

    bullets = _dedupe_keep_order(bullets, limit=12)
    summary_text = "\n".join(f"- {line}" for line in bullets)

    update_project_memory(
        user_login=user,
        project_id=project_id,
        summary=summary_text,
        namespace=effective_namespace,
    )

    # Persist an explicit append-only summary artifact as well.
    write_summary(
        effective_namespace,
        project_id,
        bullets,
        title="project_summary_refresh",
    )

    return {
        "status": "ok",
        "project_id": project_id,
        "namespace": effective_namespace,
        "bullet_count": len(bullets),
        "summary": summary_text,
        "bullets": bullets,
    }


__all__ = [
    "write_memory_event",
    "retrieve_memory_pack",
    "compact_chat_history",
    "refresh_project_summary",
]