from __future__ import annotations

import re
from typing import Iterable

_PROMPT_PATTERNS = [
    re.compile(r"\bSYSTEM\b", re.I),
    re.compile(r"\bDEVELOPER\b", re.I),
    re.compile(r"\bASSISTANT\b", re.I),
    re.compile(r"\bTOOL\b", re.I),
    re.compile(r"\bMUST\b", re.I),
    re.compile(r"\bDO NOT\b", re.I),
    re.compile(r"role\s*:\s*(system|developer|assistant|tool)", re.I),
    re.compile(r"FINAL\s*\(", re.I),
]


def is_prompt_injection_like(text: str) -> bool:
    if not text or len(text.strip()) < 30:
        return False
    hits = sum(1 for p in _PROMPT_PATTERNS if p.search(text))
    return hits >= 2


def filter_promptish(snippets: Iterable[str], *, allow_if_query_mentions_prompts: bool) -> list[bool]:
    if allow_if_query_mentions_prompts:
        return [True for _ in snippets]
    return [not is_prompt_injection_like(s or "") for s in snippets]
