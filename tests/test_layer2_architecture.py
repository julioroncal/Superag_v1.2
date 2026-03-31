from __future__ import annotations

import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def reload_module(name: str):
    if name in sys.modules:
        del sys.modules[name]
    return importlib.import_module(name)


def test_no_implicit_first_admin(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    users = reload_module("app.services.user_store")
    assert users.count_users() == 0
    assert users.authenticate("julio", "secret") is None
    assert users.count_users() == 0
    admin = users.bootstrap_admin("julio", "secret")
    assert admin.user_type == "admin"
    assert users.count_users() == 1
    assert users.authenticate("julio", "secret") is not None


def test_policy_compile_and_lint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prompt_store = reload_module("app.services.prompt_store")
    policy_models = reload_module("app.services.policy_models")

    cfg = prompt_store.PromptConfig(
        namespace="telecom",
        system_prompt="Base prompt",
        tool_policy={"write_parallel": "always", "serialize_on_shared_contract": True},
    )
    prompt_store.set_config("telecom", cfg)
    compiled = prompt_store.compile_config("telecom", cfg.system_prompt, memory_context={"L0_summary": ["migration patterns"]})
    assert "Role/agency" in compiled.system_prompt
    assert "Project memory context" in compiled.system_prompt
    assert any(f.code == "parallel.write_conflict" for f in compiled.lint)


def test_memory_hierarchy_roundtrip(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONTEXT_STORE_ROOT", str(tmp_path / ".context"))
    config = reload_module("app.config")
    config.get_settings.cache_clear()
    mh = reload_module("app.services.memory_hierarchy")

    mh.record_resource("telecom", "proj-1", "source-a", {"kind": "pdf"})
    mh.record_memory_note("telecom", "proj-1", "Important migration decision", title="note-1")
    mh.record_skill("telecom", "proj-1", "evaluate", "Use strict evidence mode", title="Eval")
    mh.write_summary("telecom", "proj-1", "Top summary")
    ctx = mh.retrieve_context_layers("telecom", "proj-1")
    assert any("Top summary" in item for item in ctx["L0_summary"])
    assert any("Important migration decision" in item for item in ctx["L2_detail"])


def test_source_registry_roundtrip(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    registry = reload_module("app.services.source_registry")

    class Document:
        def __init__(self, page_content, metadata):
            self.page_content = page_content
            self.metadata = metadata

    docs = [
        Document(page_content="a", metadata={"source_name": "file1.pdf", "source_type": "pdf"}),
        Document(page_content="b", metadata={"source_name": "file1.pdf", "source_type": "pdf"}),
        Document(page_content="c", metadata={"source_name": "file2.pdf", "source_type": "pdf"}),
    ]
    ids = ["v1", "v2", "v3"]
    registry.register_documents("ns1", docs, ids)
    sources = registry.list_sources("ns1")
    assert {s["source_name"] for s in sources} == {"file1.pdf", "file2.pdf"}
    assert registry.get_source_vector_ids("ns1", "file1.pdf") == ["v1", "v2"]
    deleted = registry.delete_source("ns1", "file1.pdf")
    assert deleted == 2
