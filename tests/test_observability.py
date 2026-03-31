import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.services.observability as obs


def _settings(tmp_path, **overrides):
    base = {
        "trace_log_dir": str(tmp_path),
        "trace_jsonl_enabled": True,
        "trace_console_debug": False,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture(autouse=True)
def _reset_trace_context():
    obs._current_trace_id.set("")
    obs._current_trace_meta.set({})
    yield
    obs._current_trace_id.set("")
    obs._current_trace_meta.set({})


def _read_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_sanitize_redacts_sensitive_keys_and_secret_patterns():
    value = {
        "password": "super-secret",
        "nested": {
            "api_key": "sk-1234567890abcdef",
            "path": Path("/tmp/example.txt"),
            "note": "Bearer abcdefghijklmnop",
        },
        "items": ["pk-abcdefghijklmno", "texto normal"],
    }

    sanitized = obs._sanitize(value)

    assert sanitized["password"] == "[REDACTED]"
    assert sanitized["nested"]["api_key"] == "[REDACTED]"
    assert sanitized["nested"]["path"] == str(Path("/tmp/example.txt"))
    assert sanitized["nested"]["note"] == "[REDACTED]"
    assert sanitized["items"][0] == "[REDACTED]"
    assert sanitized["items"][1] == "texto normal"


def test_emit_event_writes_jsonl_with_sanitized_trace_and_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(obs, "get_settings", lambda: _settings(tmp_path))
    obs.set_trace_meta(user="julio", token="abc123", path=Path("/tmp/doc.txt"))

    record = obs.emit_event(
        "custom.event",
        api_key="sk-1234567890abcdef",
        output_file=Path("/tmp/out.json"),
    )

    assert record["event"] == "custom.event"
    assert record["trace"]["user"] == "julio"
    assert record["trace"]["token"] == "[REDACTED]"
    assert record["trace"]["path"] == str(Path("/tmp/doc.txt"))
    assert record["api_key"] == "[REDACTED]"
    assert record["output_file"] == str(Path("/tmp/out.json"))

    lines = _read_jsonl(Path(tmp_path) / "superag_traces.jsonl")
    assert len(lines) == 1
    assert lines[0]["event"] == "custom.event"


def test_trace_scope_emits_start_and_success_and_resets_context(tmp_path, monkeypatch):
    monkeypatch.setattr(obs, "get_settings", lambda: _settings(tmp_path))
    ticks = iter([10.0, 10.125])
    monkeypatch.setattr(obs.time, "perf_counter", lambda: next(ticks))

    with obs.trace_scope("chat", user="julio") as trace_id:
        assert trace_id
        assert obs.get_current_trace_id() == trace_id
        meta = obs.get_current_trace_meta()
        assert meta["operation"] == "chat"
        assert meta["user"] == "julio"

    assert obs.get_current_trace_id() == ""
    assert obs.get_current_trace_meta() == {}

    lines = _read_jsonl(Path(tmp_path) / "superag_traces.jsonl")
    assert [line["event"] for line in lines] == ["trace.start", "trace.success"]
    assert lines[0]["trace_id"] == trace_id
    assert lines[1]["trace_id"] == trace_id
    assert lines[1]["duration_ms"] == 125.0


def test_trace_scope_emits_error_and_redacts_exception_text(tmp_path, monkeypatch):
    monkeypatch.setattr(obs, "get_settings", lambda: _settings(tmp_path))
    ticks = iter([20.0, 20.05])
    monkeypatch.setattr(obs.time, "perf_counter", lambda: next(ticks))

    with pytest.raises(ValueError):
        with obs.trace_scope("ingest", source="doc-a"):
            raise ValueError("falha com token sk-1234567890abcdef")

    assert obs.get_current_trace_id() == ""
    assert obs.get_current_trace_meta() == {}

    lines = _read_jsonl(Path(tmp_path) / "superag_traces.jsonl")
    assert [line["event"] for line in lines] == ["trace.start", "trace.error"]
    assert lines[1]["error_type"] == "ValueError"
    assert "[REDACTED]" in lines[1]["error"]


def test_span_emits_start_and_success(tmp_path, monkeypatch):
    monkeypatch.setattr(obs, "get_settings", lambda: _settings(tmp_path))
    ticks = iter([30.0, 30.2])
    monkeypatch.setattr(obs.time, "perf_counter", lambda: next(ticks))

    with obs.span("retrieval", namespace="ns-a"):
        pass

    lines = _read_jsonl(Path(tmp_path) / "superag_traces.jsonl")
    assert [line["event"] for line in lines] == ["span.start", "span.success"]
    assert lines[0]["span"] == "retrieval"
    assert lines[1]["duration_ms"] == 200.0
    assert lines[1]["namespace"] == "ns-a"


def test_trace_path_points_to_jsonl_location(tmp_path, monkeypatch):
    monkeypatch.setattr(obs, "get_settings", lambda: _settings(tmp_path))
    assert obs.trace_path().endswith("superag_traces.jsonl")
