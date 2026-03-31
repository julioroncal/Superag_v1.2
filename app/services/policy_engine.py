from __future__ import annotations

from typing import Any

from app.services.policy_models import CompiledPolicy, PolicyLintFinding, PromptPolicyBundle, ToolContract

DEFAULT_TOOL_CONTRACTS = [
    ToolContract(
        name="search_knowledge_base",
        description="Search the indexed knowledge base and retrieve evidence-bearing chunks.",
        input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        required_fields=["query"],
        when_to_use=["Need authoritative evidence from the namespace knowledge base", "Need citations before answering"],
        when_not_to_use=["Pure greeting or meta conversation", "Task can be answered from attached user file only"],
        side_effect_class=["read"],
        cost_profile="cheap",
        risk_profile="read_only",
        ui_metadata_fields=["progress_stage"],
        validation_constraints=["query must be non-empty"],
    ),
    ToolContract(
        name="refine_search",
        description="Run a second-pass retrieval query when the initial search lacks coverage or precision.",
        input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        required_fields=["query"],
        when_to_use=["Initial retrieval returned sparse or weak evidence", "Need narrower evidence for follow-up questions"],
        when_not_to_use=["Initial search already returned grounded coverage"],
        side_effect_class=["read"],
        cost_profile="moderate",
        risk_profile="read_only",
        ui_metadata_fields=["progress_stage"],
        validation_constraints=["avoid identical duplicate query"],
    ),
]


def merge_tool_contracts(bundle: PromptPolicyBundle) -> list[ToolContract]:
    merged = list(DEFAULT_TOOL_CONTRACTS)
    seen = {tool.name.strip().lower() for tool in merged}
    for tool in bundle.tool_contracts:
        key = tool.name.strip().lower()
        if key in seen:
            merged = [tool if existing.name.strip().lower() == key else existing for existing in merged]
        else:
            merged.append(tool)
            seen.add(key)
    return merged


def lint_policy_bundle(bundle: PromptPolicyBundle) -> list[PolicyLintFinding]:
    findings: list[PolicyLintFinding] = []
    if bundle.tool_policy.write_parallel == "always" and bundle.tool_policy.serialize_on_shared_contract:
        findings.append(PolicyLintFinding(severity="warning", code="parallel.write_conflict", field="tool_policy.write_parallel", message="write_parallel=always conflicts with serialize_on_shared_contract=True."))
    if bundle.memory_policy.read_before_research and not bundle.memory_policy.exists:
        findings.append(PolicyLintFinding(severity="error", code="memory.read_without_memory", field="memory_policy.exists", message="read_before_research requires a memory layer to exist."))
    if not bundle.tool_contracts:
        findings.append(PolicyLintFinding(severity="info", code="tool_contracts.defaulted", field="tool_contracts", message="No custom tool contracts defined; runtime defaults will be injected."))
    return findings


def _render_tool_contracts(tools: list[ToolContract]) -> str:
    if not tools:
        return ""
    parts = ["Tool contracts:"]
    for tool in tools:
        parts.append(
            f"- {tool.name}: {tool.description} | when_to_use={'; '.join(tool.when_to_use) or 'n/a'} | "
            f"when_not_to_use={'; '.join(tool.when_not_to_use) or 'n/a'} | side_effects={', '.join(tool.side_effect_class) or 'none'} | "
            f"cost={tool.cost_profile} | risk={tool.risk_profile}"
        )
    return "\n".join(parts)


def _render_memory_context(memory_context: dict[str, Any]) -> str:
    if not memory_context:
        return ""
    lines = ["Project memory context:"]
    for key in ("L0_summary", "L1_overview", "L2_detail"):
        values = memory_context.get(key, []) or []
        if values:
            lines.append(f"- {key}: " + " | ".join(str(x) for x in values[:5]))
    preferred = memory_context.get("preferred_answers", []) or []
    negative = memory_context.get("negative_examples", []) or []
    suppressed = memory_context.get("suppressed_answers", []) or []
    if preferred:
        lines.append("- preferred_answers: " + " | ".join(str(x) for x in preferred[:4]))
    if negative:
        lines.append("- negative_examples: " + " | ".join(str(x) for x in negative[:4]))
    if suppressed:
        lines.append("- suppressed_answers: " + " | ".join(str(x) for x in suppressed[:3]))
    return "\n".join(lines)


def compile_policy(namespace: str, base_system_prompt: str, bundle: PromptPolicyBundle, memory_context: dict[str, Any] | None = None) -> CompiledPolicy:
    merged_tools = merge_tool_contracts(bundle)
    bundle.tool_contracts = merged_tools
    lint = lint_policy_bundle(bundle)

    sections = [base_system_prompt.strip()]
    sections.append(f"Role/agency: role={bundle.role}; agency_level={bundle.agency_level}.")
    if bundle.domain_policy:
        sections.append("Domain policy:\n- " + "\n- ".join(bundle.domain_policy))
    if bundle.policy_atoms:
        sections.append("Policy atoms:\n" + "\n".join(f"- [{atom.normative_strength}] {atom.text}" for atom in bundle.policy_atoms))
    sections.append(
        f"Tool governance: minimize_calls={bundle.tool_policy.minimize_calls}; parallel_default={bundle.tool_policy.parallelization_default}; "
        f"write_parallel={bundle.tool_policy.write_parallel}; serialize_on_shared_contract={bundle.tool_policy.serialize_on_shared_contract}."
    )
    sections.append(_render_tool_contracts(merged_tools))
    sections.append(
        f"Planning policy: plan_before_large_change={bundle.planning_policy.plan_before_large_change}; "
        f"progress_visibility={bundle.planning_policy.progress_visibility_requirement}; todo_usage={bundle.planning_policy.todo_usage_frequency}."
    )
    sections.append("Verification contract: " + ", ".join(bundle.verification_contract.gate_sequence) + ("; report evidence explicitly." if bundle.verification_contract.requires_evidence_reporting else ""))
    sections.append(
        f"Safety policy: scope_escape_prevention={bundle.safety_policy.scope_escape_prevention}; "
        f"no_destructive_without_approval={bundle.safety_policy.no_destructive_without_approval}; command_auto_run_policy={bundle.safety_policy.command_auto_run_policy}."
    )
    sections.append(
        f"Output contract: format={bundle.output_contract.format}; style={bundle.output_contract.explanation_style}; "
        f"status_summary_required={bundle.output_contract.status_summary_required}."
    )
    if bundle.memory_policy.exists:
        sections.append(
            f"Memory policy: read_before_research={bundle.memory_policy.read_before_research}; layered_loading={bundle.memory_policy.layered_loading}; "
            f"artifact_structure={', '.join(bundle.memory_policy.artifact_structure)}."
        )
    rendered_memory = _render_memory_context(memory_context or {})
    if rendered_memory:
        sections.append(rendered_memory)
    return CompiledPolicy(
        namespace=namespace,
        system_prompt="\n\n".join(x for x in sections if x),
        bundle=bundle,
        lint=lint,
        memory_context=memory_context or {},
    )
