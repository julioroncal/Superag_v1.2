from __future__ import annotations

"""Persistent workspace store for projects, chats, runs, images, and shared project memory.

Design goals:
- lightweight JSON persistence for local/product UX
- project-scoped shared memory across chats
- sidebar-friendly overview with nested chats per project
- trace/run history and image library views
"""

import json
import time
import uuid
from pathlib import Path
from threading import RLock
from typing import Any

from app.config import get_settings
from app.services.fs_utils import atomic_write_text
from app.services.memory_hierarchy import ensure_scope_layout, record_memory_note, record_run, write_summary
from app.services.response_feedback_store import feedback_summary as feedback_store_summary, score_for_state, upsert_feedback

_lock = RLock()


def _path() -> Path:
    return Path(get_settings().workspace_state_path)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _normalize_user(user_login: str) -> str:
    return (user_login or "anonymous").strip().lower() or "anonymous"


def _belongs(item: dict[str, Any], user_login: str) -> bool:
    return item.get("user_login", "anonymous") == _normalize_user(user_login)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _artifact_title(base: str) -> str:
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"{base}_{ts}_{uuid.uuid4().hex[:6]}"


def _default_project_memory() -> dict[str, Any]:
    return {
        "last_resolved_source": None,
        "memory_scope": "project",
        "notes": [],
        "source_history": [],
        "source_history_meta": [],
        "summary_cache": [],
        "namespaces": [],
    }


def _default_feedback() -> dict[str, Any]:
    return {
        "state": "none",
        "score": 0.0,
        "updated_at": "",
        "reason": "",
    }


def _message_context_visibility(feedback_state: str) -> str:
    return "suppressed" if str(feedback_state or "").lower() == "deleted" else "normal"


def _ensure_message_shape(message: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(message, dict):
        message = {"role": "assistant", "content": str(message or "")}
    message.setdefault("id", _new_id("msg"))
    message.setdefault("meta", {})
    message.setdefault("created_at", _now())
    message.setdefault("trace_id", str((message.get("meta") or {}).get("trace_id", "") or message.get("trace_id", "") or ""))
    message.setdefault("parent_user_message_id", str(message.get("parent_user_message_id") or ""))
    message.setdefault("retry_group_id", str(message.get("retry_group_id") or ""))
    feedback = message.get("feedback")
    if not isinstance(feedback, dict):
        feedback = _default_feedback()
    merged_feedback = _default_feedback()
    merged_feedback.update({k: feedback.get(k, v) for k, v in merged_feedback.items()})
    merged_feedback["state"] = str(merged_feedback.get("state") or "none").lower()
    try:
        merged_feedback["score"] = float(merged_feedback.get("score", score_for_state(merged_feedback["state"])))
    except Exception:
        merged_feedback["score"] = score_for_state(merged_feedback["state"])
    message["feedback"] = merged_feedback
    message.setdefault("context_visibility", _message_context_visibility(merged_feedback["state"]))
    return message


def _ensure_project_memory_shape(project: dict[str, Any]) -> dict[str, Any]:
    memory = project.get("memory")
    if not isinstance(memory, dict):
        memory = _default_project_memory()
        project["memory"] = memory

    defaults = _default_project_memory()
    for key, value in defaults.items():
        memory.setdefault(key, value.copy() if isinstance(value, list) else value)

    if not isinstance(memory.get("notes"), list):
        memory["notes"] = []
    if not isinstance(memory.get("source_history"), list):
        memory["source_history"] = []
    if not isinstance(memory.get("source_history_meta"), list):
        memory["source_history_meta"] = []
    if not isinstance(memory.get("summary_cache"), list):
        memory["summary_cache"] = []
    if not isinstance(memory.get("namespaces"), list):
        memory["namespaces"] = []

    return memory


def _default_state() -> dict[str, Any]:
    return {
        "projects": [],
        "chats": [],
        "runs": [],
        "images": [],
    }


def _migrate_state(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        return _default_state()

    data.setdefault("projects", [])
    data.setdefault("chats", [])
    if "sessions" in data and "runs" not in data:
        data["runs"] = data.pop("sessions")
    data.setdefault("runs", [])
    data.setdefault("images", [])

    for project in data["projects"]:
        project.setdefault("chat_ids", [])
        project.setdefault("pinned", False)
        project.setdefault("icon", "folder")
        project.setdefault("status", "active")
        _ensure_project_memory_shape(project)

    for chat in data["chats"]:
        chat.setdefault("messages", [])
        chat["messages"] = [_ensure_message_shape(m) for m in list(chat.get("messages", []) or [])]
        chat.setdefault("project_id", None)
        chat.setdefault("resolved_source", None)
        chat.setdefault("image_count", 0)
        chat.setdefault("message_count", len(chat.get("messages", [])))
        chat.setdefault("preview", "")
        chat.setdefault("created_at", _now())
        chat.setdefault("updated_at", chat.get("created_at", _now()))
        chat.setdefault("last_message_at", chat.get("updated_at", _now()))

    for run in data["runs"]:
        run.setdefault("kind", "run")
        run.setdefault("project_id", None)
        run.setdefault("chat_id", None)

    for image in data["images"]:
        image.setdefault("kind", "image")
        image.setdefault("project_id", None)
        image.setdefault("chat_id", None)
        image.setdefault("preview", "")
        image.setdefault("mime", "")

    return data


def _load() -> dict[str, Any]:
    path = _path()
    if not path.exists():
        return _default_state()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return _migrate_state(data)
    except Exception:
        return _default_state()


def _save(data: dict[str, Any]) -> None:
    atomic_write_text(_path(), json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _index_by_id(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(item.get("id")): item for item in items}


def _project_for_chat(projects: dict[str, dict[str, Any]], chat: dict[str, Any]) -> dict[str, Any] | None:
    project_id = chat.get("project_id")
    if not project_id:
        return None
    return projects.get(str(project_id))


def _compact_chat(chat: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in chat.items() if k != "messages"}


def _sync_project_chat_ids(state: dict[str, Any]) -> None:
    for project in state["projects"]:
        project["chat_ids"] = []
        _ensure_project_memory_shape(project)

    projects = _index_by_id(state["projects"])
    for chat in state["chats"]:
        project = _project_for_chat(projects, chat)
        if project is not None:
            project.setdefault("chat_ids", []).append(chat["id"])
            memory = _ensure_project_memory_shape(project)
            namespaces = set(memory.get("namespaces", []))
            namespaces.add(chat.get("namespace") or project.get("namespace") or "default")
            memory["namespaces"] = sorted(x for x in namespaces if x)


def _append_unique_front(items: list[Any], value: Any, *, max_items: int = 20) -> list[Any]:
    if value is None:
        return items[:max_items]

    if isinstance(value, str):
        value = value.strip()
        if not value:
            return items[:max_items]

    out = [value] + [x for x in items if x != value]
    return out[:max_items]


def _append_source_history(memory: dict[str, Any], resolved_source: dict[str, Any]) -> None:
    source_name = str(resolved_source.get("source_name", "") or "").strip()
    if not source_name:
        return

    memory["source_history"] = _append_unique_front(
        memory.get("source_history", []),
        source_name,
        max_items=12,
    )

    meta_list = [x for x in memory.get("source_history_meta", []) if isinstance(x, dict)]
    meta_entry = {
        "source_name": source_name,
        "title": str(resolved_source.get("title", "") or ""),
        "updated_at": _now(),
    }
    meta_list = [meta_entry] + [x for x in meta_list if x.get("source_name") != source_name]
    memory["source_history_meta"] = meta_list[:12]


def _build_project_note(messages: list[dict[str, Any]]) -> str | None:
    if not messages:
        return None

    last_user_message = next(
        (m for m in reversed(messages) if str(m.get("role", "")).lower() == "user"),
        None,
    )
    if not last_user_message:
        return None

    content_preview = str(last_user_message.get("content", "") or "").strip()
    if not content_preview:
        return None

    return f"[chat_note] {content_preview[:180]}"


def _update_project_memory_in_state(
    state: dict[str, Any],
    user_login: str,
    project_id: str,
    *,
    resolved_source: dict[str, Any] | None = None,
    note: str | None = None,
    summary: str | None = None,
    namespace: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    user = _normalize_user(user_login)

    for project in state["projects"]:
        if project.get("id") == project_id and _belongs(project, user):
            memory = _ensure_project_memory_shape(project)

            if resolved_source is not None:
                memory["last_resolved_source"] = resolved_source
                _append_source_history(memory, resolved_source)

            effective_ns = namespace or project.get("namespace") or "default"

            if note:
                note_clean = note.strip()
                if note_clean:
                    memory["notes"] = _append_unique_front(
                        memory.get("notes", []),
                        note_clean,
                        max_items=20,
                    )

            if summary:
                summary_clean = summary.strip()
                if summary_clean:
                    memory["summary_cache"] = _append_unique_front(
                        memory.get("summary_cache", []),
                        summary_clean,
                        max_items=12,
                    )

            if namespace:
                memory["namespaces"] = sorted(set(memory.get("namespaces", []) + [namespace]))

            project["updated_at"] = _now()

            artifact_job = {
                "namespace": effective_ns,
                "project_id": project_id,
                "resolved_source": resolved_source,
                "note": note.strip() if note else None,
                "summary": summary.strip() if summary else None,
            }
            return memory, artifact_job

    return None, None


def _persist_project_memory_artifacts(job: dict[str, Any] | None) -> None:
    if not job:
        return

    namespace = job.get("namespace") or "default"
    project_id = job.get("project_id") or ""
    if not project_id:
        return

    try:
        note = job.get("note")
        if note:
            record_memory_note(
                namespace,
                project_id,
                note,
                title=_artifact_title("project_note"),
                metadata={"kind": "project_note"},
            )
    except Exception:
        pass

    try:
        summary = job.get("summary")
        if summary:
            write_summary(
                namespace,
                project_id,
                summary,
                title=_artifact_title("project_summary"),
            )
    except Exception:
        pass


def list_workspace_overview(user_login: str) -> dict[str, Any]:
    user = _normalize_user(user_login)
    state = _load()
    _sync_project_chat_ids(state)

    projects = [p for p in state["projects"] if _belongs(p, user)]
    chats = [c for c in state["chats"] if _belongs(c, user)]
    runs = [r for r in state["runs"] if _belongs(r, user)]
    images = [i for i in state["images"] if _belongs(i, user)]

    chats.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    runs.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    images.sort(key=lambda x: x.get("updated_at", ""), reverse=True)

    project_map = _index_by_id(projects)
    chats_by_project: dict[str, list[dict[str, Any]]] = {}
    standalone_chats: list[dict[str, Any]] = []
    for chat in chats:
        compact = _compact_chat(chat)
        project_id = str(chat.get("project_id") or "")
        if project_id and project_id in project_map:
            chats_by_project.setdefault(project_id, []).append(compact)
        else:
            standalone_chats.append(compact)

    enriched_projects: list[dict[str, Any]] = []
    for project in projects:
        pid = str(project.get("id"))
        project_chats = sorted(chats_by_project.get(pid, []), key=lambda x: x.get("updated_at", ""), reverse=True)
        project_copy = dict(project)
        project_copy["chats"] = project_chats
        project_copy["chat_count"] = len(project_chats)
        project_copy["image_count"] = sum(int(c.get("image_count", 0) or 0) for c in project_chats)
        project_copy["last_activity_at"] = (
            project_chats[0].get("updated_at") if project_chats else project.get("updated_at")
        )
        enriched_projects.append(project_copy)

    return {
        "projects": sorted(
            enriched_projects,
            key=lambda x: (bool(x.get("pinned")), x.get("last_activity_at", "")),
            reverse=True,
        ),
        "chats": standalone_chats,
        "runs": runs,
        "images": images,
        "stats": {
            "project_count": len(enriched_projects),
            "chat_count": len(chats),
            "run_count": len(runs),
            "image_count": len(images),
        },
    }


def search_workspace(user_login: str, query: str) -> dict[str, Any]:
    q = (query or "").strip().lower()
    overview = list_workspace_overview(user_login)
    if not q:
        return overview

    def matches(obj: dict[str, Any], fields: list[str]) -> bool:
        text = " ".join(str(obj.get(f, "")) for f in fields).lower()
        return q in text

    return {
        "projects": [p for p in overview["projects"] if matches(p, ["name", "description", "namespace"])],
        "chats": [c for c in overview["chats"] if matches(c, ["title", "preview", "namespace"])],
        "runs": [r for r in overview["runs"] if matches(r, ["trace_id", "operation", "namespace", "answer_preview"])],
        "images": [i for i in overview["images"] if matches(i, ["title", "preview", "namespace", "filename"])],
        "stats": overview.get("stats", {}),
    }


def create_project(user_login: str, name: str, description: str = "", namespace: str = "default") -> dict[str, Any]:
    user = _normalize_user(user_login)
    now = _now()
    with _lock:
        state = _load()
        normalized_namespace = namespace.strip() or "default"
        project = {
            "id": _new_id("proj"),
            "user_login": user,
            "name": name.strip() or "Novo projeto",
            "description": description.strip(),
            "namespace": normalized_namespace,
            "created_at": now,
            "updated_at": now,
            "chat_ids": [],
            "memory": {
                **_default_project_memory(),
                "namespaces": [normalized_namespace],
            },
            "pinned": False,
            "icon": "folder",
            "status": "active",
        }
        state["projects"].append(project)
        _save(state)

        try:
            ensure_scope_layout(project["namespace"], project["id"])
            if project["description"]:
                record_memory_note(
                    project["namespace"],
                    project["id"],
                    project["description"],
                    title=_artifact_title("project_description"),
                    metadata={"kind": "project_description"},
                )
        except Exception:
            pass

        return project


def get_project(user_login: str, project_id: str) -> dict[str, Any] | None:
    user = _normalize_user(user_login)
    state = _load()
    _sync_project_chat_ids(state)
    for project in state["projects"]:
        if project.get("id") == project_id and _belongs(project, user):
            return project
    return None


def update_project(user_login: str, project_id: str, **fields: Any) -> dict[str, Any] | None:
    user = _normalize_user(user_login)
    with _lock:
        state = _load()
        for project in state["projects"]:
            if project.get("id") == project_id and _belongs(project, user):
                for key in ("name", "description", "namespace", "pinned", "status"):
                    if key in fields and fields[key] is not None:
                        project[key] = fields[key]

                memory = _ensure_project_memory_shape(project)
                project_namespace = str(project.get("namespace") or "default").strip() or "default"
                memory["namespaces"] = sorted(set(memory.get("namespaces", []) + [project_namespace]))

                project["updated_at"] = _now()
                _save(state)
                return project
    return None


def delete_project(user_login: str, project_id: str) -> bool:
    user = _normalize_user(user_login)
    with _lock:
        state = _load()
        before = len(state["projects"])
        state["projects"] = [p for p in state["projects"] if not (p.get("id") == project_id and _belongs(p, user))]
        for chat in state["chats"]:
            if chat.get("project_id") == project_id and _belongs(chat, user):
                chat["project_id"] = None
        for image in state["images"]:
            if image.get("project_id") == project_id and _belongs(image, user):
                image["project_id"] = None
        for run in state["runs"]:
            if run.get("project_id") == project_id and _belongs(run, user):
                run["project_id"] = None
        _save(state)
        return len(state["projects"]) != before


def create_chat(
    user_login: str,
    title: str = "Novo chat",
    namespace: str = "default",
    project_id: str | None = None,
) -> dict[str, Any]:
    user = _normalize_user(user_login)
    now = _now()
    with _lock:
        state = _load()
        if project_id:
            project = next((p for p in state["projects"] if p.get("id") == project_id and _belongs(p, user)), None)
            if project and (not namespace or (namespace.strip() or "default") == "default"):
                namespace = project.get("namespace") or "default"
        chat = {
            "id": _new_id("chat"),
            "user_login": user,
            "title": title.strip() or "Novo chat",
            "namespace": namespace.strip() or "default",
            "project_id": project_id,
            "created_at": now,
            "updated_at": now,
            "last_message_at": now,
            "preview": "",
            "message_count": 0,
            "image_count": 0,
            "messages": [],
            "resolved_source": None,
        }
        state["chats"].append(chat)
        _sync_project_chat_ids(state)
        _save(state)
        return chat


def get_chat(user_login: str, chat_id: str) -> dict[str, Any] | None:
    user = _normalize_user(user_login)
    state = _load()
    for chat in state["chats"]:
        if chat.get("id") == chat_id and _belongs(chat, user):
            return chat
    return None


def update_chat(user_login: str, chat_id: str, **fields: Any) -> dict[str, Any] | None:
    user = _normalize_user(user_login)
    with _lock:
        state = _load()
        for chat in state["chats"]:
            if chat.get("id") == chat_id and _belongs(chat, user):
                for key in ("title", "namespace", "project_id", "resolved_source"):
                    if key in fields:
                        chat[key] = fields[key]
                chat["updated_at"] = _now()
                _sync_project_chat_ids(state)
                _save(state)
                return chat
    return None


def delete_chat(user_login: str, chat_id: str) -> bool:
    user = _normalize_user(user_login)
    with _lock:
        state = _load()
        before = len(state["chats"])
        state["chats"] = [c for c in state["chats"] if not (c.get("id") == chat_id and _belongs(c, user))]
        state["images"] = [i for i in state["images"] if not (i.get("chat_id") == chat_id and _belongs(i, user))]
        _sync_project_chat_ids(state)
        _save(state)
        return len(state["chats"]) != before


def get_effective_resolved_source(
    user_login: str,
    *,
    chat_id: str | None = None,
    project_id: str | None = None,
) -> dict[str, Any] | None:
    user = _normalize_user(user_login)
    state = _load()
    if chat_id:
        chat = next((c for c in state["chats"] if c.get("id") == chat_id and _belongs(c, user)), None)
        if chat and chat.get("resolved_source"):
            return chat["resolved_source"]
        if chat and chat.get("project_id"):
            project_id = chat.get("project_id")
    if project_id:
        project = next((p for p in state["projects"] if p.get("id") == project_id and _belongs(p, user)), None)
        if project:
            return (project.get("memory") or {}).get("last_resolved_source")
    return None


def update_project_memory(
    user_login: str,
    project_id: str,
    *,
    resolved_source: dict[str, Any] | None = None,
    note: str | None = None,
    summary: str | None = None,
    namespace: str | None = None,
) -> dict[str, Any] | None:
    with _lock:
        state = _load()
        memory, artifact_job = _update_project_memory_in_state(
            state,
            user_login,
            project_id,
            resolved_source=resolved_source,
            note=note,
            summary=summary,
            namespace=namespace,
        )
        if memory is None:
            return None
        _save(state)

    _persist_project_memory_artifacts(artifact_job)
    return memory


def append_chat_messages(
    user_login: str,
    chat_id: str,
    messages: list[dict[str, Any]],
    *,
    resolved_source: dict[str, Any] | None = None,
    project_summary: str | None = None,
) -> dict[str, Any] | None:
    user = _normalize_user(user_login)
    with _lock:
        state = _load()
        for chat in state["chats"]:
            if chat.get("id") == chat_id and _belongs(chat, user):
                chat.setdefault("messages", [])
                last_user_message_id = ''
                for existing in reversed(chat.get("messages", [])):
                    if str(existing.get("role", '')).lower() == 'user':
                        last_user_message_id = str(existing.get('id') or '')
                        break

                appended_messages: list[dict[str, Any]] = []
                current_user_message_id = last_user_message_id

                for message in messages:
                    meta = dict(message.get("meta") or {})
                    role = str(message.get("role", "assistant") or "assistant").lower()
                    stored = _ensure_message_shape({
                        "id": message.get("id") or _new_id("msg"),
                        "role": role,
                        "content": str(message.get("content", "")),
                        "created_at": _now(),
                        "meta": meta,
                        "trace_id": str(message.get("trace_id") or meta.get("trace_id") or ""),
                        "parent_user_message_id": str(message.get("parent_user_message_id") or meta.get("parent_user_message_id") or ""),
                        "retry_group_id": str(message.get("retry_group_id") or meta.get("retry_group_id") or ""),
                        "feedback": message.get("feedback") or meta.get("feedback") or _default_feedback(),
                        "context_visibility": message.get("context_visibility") or meta.get("context_visibility") or "normal",
                    })

                    if role == 'user':
                        current_user_message_id = stored['id']
                        if not stored.get('retry_group_id'):
                            retry_from = str(meta.get('retry_from_message_id') or '')
                            stored['retry_group_id'] = retry_from or stored['id']
                    else:
                        if not stored.get('parent_user_message_id'):
                            stored['parent_user_message_id'] = current_user_message_id or last_user_message_id
                        if not stored.get('retry_group_id'):
                            stored['retry_group_id'] = stored.get('parent_user_message_id') or stored['id']

                    chat['messages'].append(stored)
                    appended_messages.append(stored)

                    if meta.get("has_image"):
                        chat["image_count"] = int(chat.get("image_count", 0) or 0) + 1
                        image = {
                            "id": _new_id("img"),
                            "user_login": user,
                            "chat_id": chat_id,
                            "project_id": chat.get("project_id"),
                            "title": meta.get("image_label") or chat.get("title") or "Imagem",
                            "filename": meta.get("filename") or "clipboard-image",
                            "namespace": meta.get("namespace") or chat.get("namespace") or "default",
                            "created_at": _now(),
                            "updated_at": _now(),
                            "preview": str(message.get("content", ""))[:160],
                            "mime": meta.get("mime", ""),
                            "kind": "image",
                        }
                        state["images"].append(image)

                chat["message_count"] = len(chat.get("messages", []))
                chat["updated_at"] = _now()
                chat["last_message_at"] = chat["updated_at"]

                if chat.get("messages"):
                    last_user = next((m for m in reversed(chat["messages"]) if m.get("role") == "user"), None)
                    if last_user:
                        chat["preview"] = str(last_user.get("content", ""))[:180]
                        if (chat.get("title") or "").startswith("Novo chat") and last_user.get("content"):
                            chat["title"] = str(last_user["content"])[:60]

                if resolved_source is not None:
                    chat["resolved_source"] = resolved_source

                artifact_job = None
                project_note = _build_project_note(messages)

                if chat.get("project_id"):
                    _, artifact_job = _update_project_memory_in_state(
                        state,
                        user_login,
                        chat["project_id"],
                        resolved_source=resolved_source,
                        note=project_note,
                        summary=project_summary,
                        namespace=chat.get("namespace"),
                    )

                _sync_project_chat_ids(state)
                _save(state)

                if artifact_job:
                    _persist_project_memory_artifacts(artifact_job)

                chat_copy = dict(chat)
                chat_copy["appended_messages"] = appended_messages
                return chat_copy
    return None


def get_chat_message(user_login: str, chat_id: str, message_id: str) -> dict[str, Any] | None:
    user = _normalize_user(user_login)
    state = _load()
    for chat in state["chats"]:
        if chat.get("id") == chat_id and _belongs(chat, user):
            for message in chat.get("messages", []) or []:
                if str(message.get("id") or "") == str(message_id):
                    return _ensure_message_shape(dict(message))
    return None


def update_message_feedback(
    user_login: str,
    chat_id: str,
    message_id: str,
    *,
    feedback_state: str,
    reason: str = "",
) -> dict[str, Any] | None:
    user = _normalize_user(user_login)
    state_value = str(feedback_state or "none").strip().lower()
    if state_value not in {"good", "bad", "deleted", "none"}:
        raise ValueError(f"feedback_state inválido: {feedback_state}")

    with _lock:
        state = _load()
        for chat in state["chats"]:
            if chat.get("id") == chat_id and _belongs(chat, user):
                for idx, message in enumerate(chat.get("messages", []) or []):
                    if str(message.get("id") or "") != str(message_id):
                        continue
                    stored = _ensure_message_shape(message)
                    stored_feedback = _default_feedback()
                    stored_feedback.update(stored.get("feedback") or {})
                    stored_feedback.update({
                        "state": state_value,
                        "score": score_for_state(state_value),
                        "updated_at": _now(),
                        "reason": (reason or "").strip(),
                    })
                    stored["feedback"] = stored_feedback
                    stored["context_visibility"] = _message_context_visibility(state_value)
                    chat["messages"][idx] = stored
                    chat["updated_at"] = _now()
                    _sync_project_chat_ids(state)
                    _save(state)
                    upsert_feedback(
                        user_login=user,
                        project_id=str(chat.get("project_id") or ""),
                        chat_id=chat_id,
                        message_id=message_id,
                        trace_id=str(stored.get("trace_id") or (stored.get("meta") or {}).get("trace_id", "")),
                        namespace=str((stored.get("meta") or {}).get("namespace") or chat.get("namespace") or "default"),
                        feedback_state=state_value,
                        reason=reason,
                    )
                    return stored
    return None


def build_retry_payload(user_login: str, chat_id: str, message_id: str) -> dict[str, Any] | None:
    user = _normalize_user(user_login)
    state = _load()
    for chat in state["chats"]:
        if chat.get("id") != chat_id or not _belongs(chat, user):
            continue
        messages = [_ensure_message_shape(dict(m)) for m in list(chat.get("messages", []) or [])]
        target = next((m for m in messages if str(m.get("id") or "") == str(message_id)), None)
        if not target:
            return None
        parent_user_message_id = str(target.get("parent_user_message_id") or "")
        parent_user = next((m for m in messages if str(m.get("id") or "") == parent_user_message_id), None)
        if not parent_user:
            # fallback: nearest previous user message
            found_index = next((i for i, m in enumerate(messages) if str(m.get("id") or "") == str(message_id)), -1)
            if found_index >= 0:
                for prev in reversed(messages[:found_index]):
                    if str(prev.get("role", "")).lower() == "user":
                        parent_user = prev
                        parent_user_message_id = str(prev.get("id") or "")
                        break
        if not parent_user:
            return None
        retry_group_id = str(target.get("retry_group_id") or parent_user_message_id or target.get("id") or "")
        return {
            "chat_id": chat_id,
            "project_id": chat.get("project_id"),
            "query": str(parent_user.get("content", "")),
            "parent_user_message_id": parent_user_message_id,
            "assistant_message_id": str(target.get("id") or ""),
            "retry_group_id": retry_group_id,
            "assistant_answer": str(target.get("content", "")),
            "trace_id": str(target.get("trace_id") or (target.get("meta") or {}).get("trace_id", "")),
        }


def feedback_summary_for_scope(user_login: str, project_id: str = "", chat_id: str = "") -> dict[str, Any]:
    return feedback_store_summary(user_login=user_login, project_id=project_id, chat_id=chat_id)


def record_session(
    user_login: str,
    *,
    trace_id: str,
    operation: str,
    namespace: str = "default",
    retrieval_mode: str = "auto",
    source_count: int = 0,
    visible_source_count: int | None = None,
    blocked: bool = False,
    verification_status: str = "",
    faithfulness: float | None = None,
    answer_relevance: float | None = None,
    citation_coverage: float | None = None,
    tool_count: int | None = None,
    latency_ms: float | None = None,
    model_target: str = "",
    answer_preview: str = "",
    project_id: str | None = None,
    chat_id: str | None = None,
) -> dict[str, Any]:
    user = _normalize_user(user_login)
    run = {
        "id": _new_id("run"),
        "kind": "run",
        "user_login": user,
        "trace_id": trace_id,
        "operation": operation,
        "namespace": namespace,
        "retrieval_mode": retrieval_mode,
        "source_count": source_count,
        "visible_source_count": visible_source_count if visible_source_count is not None else source_count,
        "blocked": bool(blocked),
        "verification_status": verification_status or ("blocked" if blocked else "ok"),
        "faithfulness": faithfulness,
        "answer_relevance": answer_relevance,
        "citation_coverage": citation_coverage,
        "tool_count": tool_count,
        "latency_ms": latency_ms,
        "model_target": model_target,
        "answer_preview": answer_preview[:180],
        "updated_at": _now(),
        "project_id": project_id,
        "chat_id": chat_id,
    }
    with _lock:
        state = _load()
        state["runs"].append(run)
        state["runs"] = state["runs"][-300:]
        _save(state)
    try:
        scope_id = project_id or chat_id or "global"
        record_run(namespace, scope_id, run)
    except Exception:
        pass
    return run