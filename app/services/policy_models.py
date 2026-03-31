from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

NormativeStrength = Literal["must", "should", "prefer", "must_not"]
SideEffectClass = Literal["read", "write", "exec", "network", "memory", "ui"]


class PolicyAtom(BaseModel):
    key: str
    text: str
    category: str = "general"
    normative_strength: NormativeStrength = "should"
    conditions: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class ToolPolicy(BaseModel):
    general_use_rule: str = "Use tools only when they increase confidence or reduce ambiguity."
    minimize_calls: bool = True
    parallelization_default: bool = True
    parallelization_exceptions: list[str] = Field(default_factory=lambda: ["shared mutable state", "same file path", "shared schema or contract"])
    must_use_tool_if_available: bool = False
    tool_name_disclosure_to_user: Literal["allow", "deny", "discouraged"] = "allow"
    pre_tool_explanation_required: bool = False
    read_parallel: bool = True
    search_parallel: bool = True
    write_parallel: Literal["never", "disjoint_only", "always"] = "disjoint_only"
    serialize_on_shared_contract: bool = True


class PlanningPolicy(BaseModel):
    requires_todo_tool: bool = False
    todo_usage_frequency: Literal["never", "for_complex_tasks", "frequent"] = "for_complex_tasks"
    plan_before_large_change: bool = True
    max_file_threshold_before_plan: int = 3
    progress_visibility_requirement: bool = True


class SafetyPolicy(BaseModel):
    path_scope_rule: str = "Operate only within allowed namespaces and active project context."
    absolute_path_required: bool = False
    no_destructive_without_approval: bool = True
    scope_escape_prevention: bool = True
    unsafe_command_definition: list[str] = Field(default_factory=lambda: ["delete_all", "drop schema", "recursive destructive operations"])
    command_auto_run_policy: Literal["deny", "allow_safe_only", "allow"] = "allow_safe_only"


class OutputContract(BaseModel):
    format: Literal["markdown", "json", "plain"] = "markdown"
    line_budget: str = "adaptive"
    status_summary_required: bool = False
    file_link_rules: bool = False
    explanation_style: Literal["brief", "balanced", "detailed"] = "balanced"
    code_block_policy: Literal["allow", "prefer", "avoid"] = "allow"


class MemoryPolicy(BaseModel):
    exists: bool = True
    memory_type: list[str] = Field(default_factory=lambda: ["project_memory", "artifacts", "skills"])
    write_policy: Literal["conservative", "balanced", "liberal"] = "balanced"
    read_before_research: bool = True
    artifact_structure: list[str] = Field(default_factory=lambda: ["resources", "memories", "skills", "runs", "summaries"])
    provenance_warning: bool = True
    layered_loading: bool = True
    layers: list[str] = Field(default_factory=lambda: ["L0_summary", "L1_overview", "L2_detail"])


class ToolContract(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any] = Field(default_factory=dict)
    required_fields: list[str] = Field(default_factory=list)
    when_to_use: list[str] = Field(default_factory=list)
    when_not_to_use: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)
    side_effect_class: list[SideEffectClass] = Field(default_factory=list)
    ui_metadata_fields: list[str] = Field(default_factory=list)
    validation_constraints: list[str] = Field(default_factory=list)
    cost_profile: Literal["cheap", "moderate", "expensive"] = "cheap"
    risk_profile: Literal["read_only", "mutating", "external", "sensitive"] = "read_only"


class VerificationGate(BaseModel):
    name: str
    enabled: bool = True
    required: bool = False
    description: str = ""


class VerificationContract(BaseModel):
    syntax_check: VerificationGate = Field(default_factory=lambda: VerificationGate(name="syntax_check", enabled=True, description="Validate payload structure and serialization boundaries."))
    style_check: VerificationGate = Field(default_factory=lambda: VerificationGate(name="style_check", enabled=True, description="Check answer and policy formatting constraints."))
    unit_test: VerificationGate = Field(default_factory=lambda: VerificationGate(name="unit_test", enabled=False, description="Reserved for mutating/code paths."))
    integration_smoke: VerificationGate = Field(default_factory=lambda: VerificationGate(name="integration_smoke", enabled=True, description="Ensure the retrieval pipeline returned coherent data."))
    runtime_dry_run: VerificationGate = Field(default_factory=lambda: VerificationGate(name="runtime_dry_run", enabled=True, description="Run non-destructive execution validation."))
    observability_assertions: VerificationGate = Field(default_factory=lambda: VerificationGate(name="observability_assertions", enabled=True, description="Ensure spans, trace ids and evidence are present."))
    cost_assertions: VerificationGate = Field(default_factory=lambda: VerificationGate(name="cost_assertions", enabled=True, description="Check for avoidable retrieval/tool waste."))
    requires_evidence_reporting: bool = True
    gate_sequence: list[str] = Field(default_factory=lambda: ["syntax_check", "style_check", "integration_smoke", "runtime_dry_run", "observability_assertions", "cost_assertions"])


class PromptPolicyBundle(BaseModel):
    role: str = "SupeRAG"
    agency_level: Literal["assistive", "mixed", "autonomous"] = "mixed"
    domain_policy: list[str] = Field(default_factory=list)
    policy_atoms: list[PolicyAtom] = Field(default_factory=list)
    tool_policy: ToolPolicy = Field(default_factory=ToolPolicy)
    planning_policy: PlanningPolicy = Field(default_factory=PlanningPolicy)
    verification_contract: VerificationContract = Field(default_factory=VerificationContract)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    safety_policy: SafetyPolicy = Field(default_factory=SafetyPolicy)
    memory_policy: MemoryPolicy = Field(default_factory=MemoryPolicy)
    tool_contracts: list[ToolContract] = Field(default_factory=list)

    @model_validator(mode="after")
    def _dedupe_tool_contracts(self) -> "PromptPolicyBundle":
        seen: set[str] = set()
        deduped: list[ToolContract] = []
        for tool in self.tool_contracts:
            key = tool.name.strip().lower()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(tool)
        self.tool_contracts = deduped
        return self


class PolicyLintFinding(BaseModel):
    severity: Literal["info", "warning", "error"] = "info"
    code: str
    message: str
    field: str = ""


class CompiledPolicy(BaseModel):
    namespace: str
    policy_version: int = 2
    system_prompt: str
    bundle: PromptPolicyBundle
    lint: list[PolicyLintFinding] = Field(default_factory=list)
    memory_context: dict[str, Any] = Field(default_factory=dict)

    @property
    def tool_contracts(self) -> list[ToolContract]:
        return list(self.bundle.tool_contracts)

    @property
    def verification_contract(self) -> VerificationContract:
        return self.bundle.verification_contract

    @property
    def output_contract(self) -> OutputContract:
        return self.bundle.output_contract

    @property
    def safety_policy(self) -> SafetyPolicy:
        return self.bundle.safety_policy

    @property
    def memory_policy(self) -> MemoryPolicy:
        return self.bundle.memory_policy

    @property
    def planning_policy(self) -> PlanningPolicy:
        return self.bundle.planning_policy

    @property
    def tool_policy(self) -> ToolPolicy:
        return self.bundle.tool_policy
