from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GateResult:
    ok: bool
    reasons: list[str]


def evidence_gate(num_sources: int, kb_only: bool) -> GateResult:
    min_sources = 2 if kb_only else 1
    return GateResult(num_sources >= min_sources, [] if num_sources >= min_sources else [f"Poucas fontes: {num_sources} < {min_sources}"])


def citation_gate(answer: str) -> GateResult:
    ok = bool(answer) and ("[" in answer and "]" in answer)
    return GateResult(ok, [] if ok else ["Resposta sem citações no formato [1], [2]..."])
