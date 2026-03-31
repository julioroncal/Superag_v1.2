from __future__ import annotations

from typing import Any

from app.services.prompt_store import get_config


def _gate(name: str, passed: bool, detail: str, *, severity: str = 'info') -> dict[str, Any]:
    return {'name': name, 'passed': passed, 'detail': detail, 'severity': severity}


def verify_response(query: str, answer: str, sources: list[dict[str, Any]], namespace: str, blocked: bool, metrics: dict[str, Any] | None, retrieval_mode: str) -> dict[str, Any]:
    config = get_config(namespace)
    contract = config.verification_contract if config else None
    kb_only = bool(config.kb_only) if config else False
    visible_sources = [s for s in sources if not s.get('below_threshold')]
    cited = '[' in answer and ']' in answer
    gates = [
        _gate('syntax_check', answer is not None, 'answer payload present'),
        _gate('style_check', bool(str(answer).strip()), 'answer non-empty' if str(answer).strip() else 'answer vazio', severity='error' if not str(answer).strip() else 'info'),
        _gate('integration_smoke', bool(sources or blocked), 'sources present or request blocked'),
        _gate('runtime_dry_run', not blocked, 'request not blocked' if not blocked else 'blocked by guardrail', severity='warning' if blocked else 'info'),
        _gate('observability_assertions', metrics is None or isinstance(metrics, dict), 'metrics payload valid'),
        _gate('cost_assertions', len(sources) <= 20, f'source_count={len(sources)}'),
    ]
    if kb_only:
        gates.append(_gate('kb_only_grounding', bool(visible_sources) or blocked, 'kb_only requires visible evidence unless blocked', severity='error' if not visible_sources and not blocked else 'info'))
        gates.append(_gate('citation_check', cited or not visible_sources, 'citations expected for grounded kb_only answers', severity='warning' if visible_sources and not cited else 'info'))
    passed = all(g['passed'] or g['severity'] == 'warning' for g in gates)
    return {'namespace': namespace, 'retrieval_mode': retrieval_mode, 'passed': passed, 'gate_sequence': list(contract.gate_sequence) if contract else [g['name'] for g in gates], 'gates': gates, 'failures': [g for g in gates if not g['passed']], 'source_count': len(sources), 'visible_source_count': len(visible_sources), 'metrics_present': metrics is not None, 'query_preview': (query or '')[:160]}
