"""Prompt/Policy store persisted as JSON.

Backward compatible with the original prompt store while adding:
- Policy DSL bundle
- Tool contracts
- Verification contract
- Memory policy
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from threading import Lock
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator

from app.services.fs_utils import atomic_write_text
from app.services.policy_engine import compile_policy
from app.services.policy_models import (
    MemoryPolicy,
    OutputContract,
    PlanningPolicy,
    PromptPolicyBundle,
    SafetyPolicy,
    ToolContract,
    ToolPolicy,
    VerificationContract,
)

log = logging.getLogger(__name__)

_STORE_PATH = Path("prompt_store.json")
_lock = Lock()


class PromptConfig(BaseModel):
    namespace: str
    input_guardrail: str = Field("", description="Guardrail aplicado à entrada do usuário")
    system_prompt: str = Field("", description="System Prompt customizado para este namespace")
    output_guardrail: str = Field("", description="Guardrail aplicado ao resultado do LLM")
    kb_only: bool = Field(False, description="Restrinja respostas estritamente ao conteúdo da base")

    role: str = "SupeRAG"
    agency_level: str = "mixed"
    domain_policy: list[str] = Field(default_factory=list)
    policy_atoms: list[dict[str, Any]] = Field(default_factory=list)
    tool_policy: ToolPolicy = Field(default_factory=ToolPolicy)
    planning_policy: PlanningPolicy = Field(default_factory=PlanningPolicy)
    verification_contract: VerificationContract = Field(default_factory=VerificationContract)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    safety_policy: SafetyPolicy = Field(default_factory=SafetyPolicy)
    memory_policy: MemoryPolicy = Field(default_factory=MemoryPolicy)
    tool_contracts: list[ToolContract] = Field(default_factory=list)
    policy_version: int = 2

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        migrated = dict(data)
        bundle = migrated.pop("policy_bundle", None)
        if isinstance(bundle, dict):
            migrated.setdefault("role", bundle.get("role", "SupeRAG"))
            migrated.setdefault("agency_level", bundle.get("agency_level", "mixed"))
            migrated.setdefault("domain_policy", bundle.get("domain_policy", []))
            migrated.setdefault("policy_atoms", bundle.get("policy_atoms", []))
            migrated.setdefault("tool_policy", bundle.get("tool_policy", {}))
            migrated.setdefault("planning_policy", bundle.get("planning_policy", {}))
            migrated.setdefault("verification_contract", bundle.get("verification_contract", {}))
            migrated.setdefault("output_contract", bundle.get("output_contract", {}))
            migrated.setdefault("safety_policy", bundle.get("safety_policy", {}))
            migrated.setdefault("memory_policy", bundle.get("memory_policy", {}))
            migrated.setdefault("tool_contracts", bundle.get("tool_contracts", []))
        return migrated

    def to_policy_bundle(self) -> PromptPolicyBundle:
        return PromptPolicyBundle(
            role=self.role,
            agency_level=self.agency_level,  # type: ignore[arg-type]
            domain_policy=list(self.domain_policy),
            policy_atoms=list(self.policy_atoms),
            tool_policy=self.tool_policy,
            planning_policy=self.planning_policy,
            verification_contract=self.verification_contract,
            output_contract=self.output_contract,
            safety_policy=self.safety_policy,
            memory_policy=self.memory_policy,
            tool_contracts=list(self.tool_contracts),
        )


class PromptConfigUpdate(BaseModel):
    input_guardrail: Optional[str] = None
    system_prompt: Optional[str] = None
    output_guardrail: Optional[str] = None
    kb_only: Optional[bool] = None
    role: Optional[str] = None
    agency_level: Optional[str] = None
    domain_policy: Optional[list[str]] = None
    policy_atoms: Optional[list[dict[str, Any]]] = None
    tool_policy: Optional[ToolPolicy] = None
    planning_policy: Optional[PlanningPolicy] = None
    verification_contract: Optional[VerificationContract] = None
    output_contract: Optional[OutputContract] = None
    safety_policy: Optional[SafetyPolicy] = None
    memory_policy: Optional[MemoryPolicy] = None
    tool_contracts: Optional[list[ToolContract]] = None
    policy_version: Optional[int] = None


def _load_all() -> dict[str, dict]:
    if not _STORE_PATH.exists():
        return {}
    try:
        data = json.loads(_STORE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError) as e:
        log.warning("prompt_store read error: %s", e)
        return {}


def _save_all(data: dict[str, dict]) -> None:
    atomic_write_text(_STORE_PATH, json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def get_config(namespace: str) -> PromptConfig | None:
    store = _load_all()
    entry = store.get(namespace)
    if entry is None:
        return None
    return PromptConfig(namespace=namespace, **entry)


def upsert_config(namespace: str, update: PromptConfigUpdate) -> PromptConfig:
    with _lock:
        store = _load_all()
        existing = store.get(namespace, {})
        existing.update(update.model_dump(exclude_none=True, mode="json"))
        store[namespace] = existing
        _save_all(store)
    return PromptConfig(namespace=namespace, **existing)


def set_config(namespace: str, config: PromptConfig) -> PromptConfig:
    with _lock:
        store = _load_all()
        store[namespace] = config.model_dump(exclude={"namespace"}, mode="json")
        _save_all(store)
    return config


def delete_config(namespace: str) -> bool:
    with _lock:
        store = _load_all()
        if namespace not in store:
            return False
        del store[namespace]
        _save_all(store)
    return True


def list_configs() -> list[PromptConfig]:
    store = _load_all()
    return [PromptConfig(namespace=ns, **data) for ns, data in store.items()]


def compile_config(namespace: str, base_system_prompt: str, memory_context: dict[str, Any] | None = None):
    config = get_config(namespace) or PromptConfig(namespace=namespace)
    return compile_policy(namespace, base_system_prompt, config.to_policy_bundle(), memory_context=memory_context)
