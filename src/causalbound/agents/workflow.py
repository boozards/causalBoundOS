"""Typed Control-Plane Workflow with HITL Policy Deployment Gate & Persistence.

Orchestrates:
  1. PolicyCompilerAgent (Flash) -> Strict Spec Contract (+ versioned prompt metadata)
  2. policy_solver_mcp (Engine A) -> Exact optimal 16-slice thresholds
  3. Conditional escalation to PolicyCompilerAgent (Pro) ONLY on FAILED_AUDIT
  4. HITL Pause state ("AWAITING_HITL_APPROVAL") before writing to append-only Policy Ledger
  5. AppealsRecourseAgent + recourse_mcp (Engine B) with numeric grounding verification
  6. Failure capture into Postgres / in-memory store for eval promotion
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from causalbound.agents.appeals_agent import AppealsRecourseAgent
from causalbound.agents.policy_compiler import PolicyCompilerAgent
from causalbound.db import PolicyStore, build_policy_store
from causalbound.mcp_servers.policy_solver_mcp import (
    diagnose_infeasibility_tool,
    solve_merchant_policy_tool,
)
from causalbound.mcp_servers.recourse_mcp import solve_merchant_recourse_tool
from causalbound.retrieval import PlaybookRetriever
from causalbound.telemetry import init_telemetry, utc_now_iso


class CausalBoundWorkflow:
    """End-to-end neuro-symbolic workflow with explicit HITL deployment pause."""

    def __init__(
        self,
        data_dir: Path | None = None,
        store: PolicyStore | None = None,
        compiler: PolicyCompilerAgent | None = None,
        appeals: AppealsRecourseAgent | None = None,
        retriever: PlaybookRetriever | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.store: PolicyStore = store if store is not None else build_policy_store()
        self.compiler = compiler if compiler is not None else PolicyCompilerAgent()
        self.appeals = appeals if appeals is not None else AppealsRecourseAgent()
        self.retriever = retriever if retriever is not None else PlaybookRetriever()

    def propose_policy_from_prompt(
        self,
        operator_prompt: str,
        cited_sources: list[str] | None = None,
    ) -> dict[str, Any]:
        tracer = init_telemetry()
        with tracer.start_as_current_span("workflow.propose_policy") as span:
            span.set_attribute("causalbound.span_category", "workflow")
            context_chunks = self.retriever.retrieve(
                operator_prompt,
                top_k=3,
                ledger_entries=self.store.list_ledger(),
            )
            resolved_sources = (
                list(cited_sources)
                if cited_sources is not None
                else list(dict.fromkeys(c["doc_id"] for c in context_chunks))
            )
            compiled, compile_meta = self.compiler.compile_intent_with_meta(
                operator_prompt,
                context_chunks=context_chunks,
            )
            spec_dict = compiled.model_dump()

            solver_res = solve_merchant_policy_tool(
                max_global_fp=compiled.max_global_fp,
                pairwise_fairness_delta=compiled.pairwise_fairness_delta,
                max_fpr_override=compiled.max_fpr_override,
                region_abuse_multipliers=compiled.region_abuse_multipliers,
                data_dir=self.data_dir,
            )

            proposal_id = f"PROP-{uuid.uuid4().hex[:8].upper()}"
            escalation: dict[str, Any] | None = None
            status = "AWAITING_HITL_APPROVAL"

            if solver_res["audit_status"] == "FAILED_AUDIT":
                status = "INFEASIBLE"
                diagnosis = diagnose_infeasibility_tool(
                    max_global_fp=compiled.max_global_fp,
                    pairwise_fairness_delta=compiled.pairwise_fairness_delta,
                    max_fpr_override=compiled.max_fpr_override,
                    region_abuse_multipliers=compiled.region_abuse_multipliers,
                    data_dir=self.data_dir,
                )
                escalation = self.compiler.negotiate_infeasibility(operator_prompt, diagnosis)

            record: dict[str, Any] = {
                "proposal_id": proposal_id,
                "created_at_utc": utc_now_iso(),
                "operator_prompt": operator_prompt,
                "compiled_spec": spec_dict,
                "solver_result": solver_res,
                "status": status,
                "escalation_analysis": escalation,
                "prompt_version": compile_meta.get("prompt_version", "inline-v1"),
                "compile_mode": compile_meta.get("compile_mode", "deterministic_fallback"),
                "cited_sources": resolved_sources,
                "approved_by": None,
                "reviewer_notes": "",
                "deployed_at_utc": None,
            }
            self.store.save_proposal(record)

            if compile_meta.get("guardrail_rejected"):
                self.store.record_failure(
                    {
                        "source": "guardrail_rejection",
                        "reference_id": proposal_id,
                        "input_payload": {"operator_prompt": operator_prompt},
                        "output_payload": compile_meta,
                        "failure_tag": "compiler_guardrail_rejected",
                        "notes": str(compile_meta.get("failure_reason", "")),
                    }
                )

            span.set_attribute("workflow.proposal_status", status)
            span.set_attribute("workflow.store_backend", self.store.backend_name)
            return record

    def resolve_hitl(
        self,
        proposal_id: str,
        approve: bool,
        reviewer: str,
        notes: str = "",
        failure_tag: str | None = None,
    ) -> dict[str, Any]:
        """HITL deployment gate: deploys verified thresholds to append-only ledger on approval."""
        proposal = self.store.get_proposal(proposal_id)
        if proposal is None:
            raise KeyError(f"Unknown proposal_id: {proposal_id}")
        if proposal["status"] != "AWAITING_HITL_APPROVAL":
            raise ValueError(
                f"Proposal {proposal_id} is not awaiting HITL (status={proposal['status']})"
            )

        tracer = init_telemetry()
        with tracer.start_as_current_span("workflow.hitl_gate") as span:
            span.set_attribute("causalbound.span_category", "hitl")
            span.set_attribute("hitl.approved", approve)
            span.set_attribute("hitl.reviewer", reviewer)

            if approve:
                deployed_at = utc_now_iso()
                updated = self.store.update_proposal_decision(
                    proposal_id,
                    status="DEPLOYED",
                    approved_by=reviewer,
                    reviewer_notes=notes,
                    deployed_at_utc=deployed_at,
                )
                self.store.append_ledger_entry(
                    {
                        "proposal_id": proposal_id,
                        "deployed_at_utc": deployed_at,
                        "approved_by": reviewer,
                        "total_loss_cents": proposal["solver_result"]["total_loss_cents"],
                        "total_fp": proposal["solver_result"]["total_fp"],
                        "global_tpr_spread": proposal["solver_result"]["global_tpr_spread"],
                        "selected_thresholds": proposal["solver_result"]["selected_thresholds"],
                        "compiled_spec": proposal["compiled_spec"],
                    }
                )
                return updated

            updated = self.store.update_proposal_decision(
                proposal_id,
                status="REJECTED",
                approved_by=reviewer,
                reviewer_notes=notes,
                deployed_at_utc=None,
            )
            self.store.record_failure(
                {
                    "source": "hitl_rejection",
                    "reference_id": proposal_id,
                    "input_payload": {
                        "operator_prompt": proposal["operator_prompt"],
                        "compiled_spec": proposal["compiled_spec"],
                    },
                    "output_payload": {
                        "audit_status": proposal["solver_result"]["audit_status"],
                        "total_loss_cents": proposal["solver_result"]["total_loss_cents"],
                        "total_fp": proposal["solver_result"]["total_fp"],
                    },
                    "failure_tag": failure_tag or "hitl_rejected",
                    "notes": notes,
                }
            )
            return updated

    def resolve_merchant_appeal(
        self,
        merchant_id: str,
        threshold_override: float | None = None,
    ) -> dict[str, Any]:
        tracer = init_telemetry()
        with tracer.start_as_current_span("workflow.merchant_appeal") as span:
            span.set_attribute("causalbound.span_category", "workflow")
            mcp_out = solve_merchant_recourse_tool(
                merchant_id=merchant_id,
                threshold_override=threshold_override,
                include_greedy_comparison=True,
                data_dir=self.data_dir,
            )
            card = self.appeals.explain_recourse(mcp_out)
            if card.get("grounded_by") == "llm_rejected_fallback":
                self.store.record_failure(
                    {
                        "source": "guardrail_rejection",
                        "reference_id": merchant_id,
                        "input_payload": {
                            "merchant_id": merchant_id,
                            "threshold_override": threshold_override,
                        },
                        "output_payload": {
                            "guardrail_issues": card.get("guardrail_issues", []),
                            "prompt_version": card.get("prompt_version", ""),
                        },
                        "failure_tag": "appeals_ungrounded_number",
                        "notes": "LLM output rejected by deterministic numeric grounding verifier.",
                    }
                )
            return {
                "recourse": mcp_out["recourse"],
                "greedy_1d_baseline": mcp_out["greedy_1d_baseline"],
                "recovery_card": card,
            }

    def record_feedback(
        self,
        *,
        source: str,
        reference_id: str,
        failure_tag: str,
        notes: str = "",
        input_payload: dict[str, Any] | None = None,
        output_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.store.record_failure(
            {
                "source": source,
                "reference_id": reference_id,
                "input_payload": input_payload or {},
                "output_payload": output_payload or {},
                "failure_tag": failure_tag,
                "notes": notes,
            }
        )

    def list_failures(self, *, unpromoted_only: bool = False) -> list[dict[str, Any]]:
        return self.store.list_failures(unpromoted_only=unpromoted_only)

    def list_proposals(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.store.list_proposals(limit=limit)

    def list_ledger(self) -> list[dict[str, Any]]:
        return self.store.list_ledger()

    def get_ledger_diff(self, from_version: int, to_version: int) -> dict[str, Any]:
        entries = {row["version"]: row for row in self.store.list_ledger()}
        if from_version not in entries:
            raise KeyError(f"Unknown ledger version: {from_version}")
        if to_version not in entries:
            raise KeyError(f"Unknown ledger version: {to_version}")
        old = entries[from_version]
        new = entries[to_version]
        old_t = old["selected_thresholds"]
        new_t = new["selected_thresholds"]
        slice_deltas: dict[str, float] = {}
        for sid in sorted(set(old_t) | set(new_t)):
            delta = round(float(new_t.get(sid, 0.0)) - float(old_t.get(sid, 0.0)), 4)
            if delta != 0.0:
                slice_deltas[sid] = delta
        return {
            "from_version": from_version,
            "to_version": to_version,
            "loss_delta_cents": int(new["total_loss_cents"]) - int(old["total_loss_cents"]),
            "fp_delta": int(new["total_fp"]) - int(old["total_fp"]),
            "tpr_spread_delta": round(
                float(new["global_tpr_spread"]) - float(old["global_tpr_spread"]), 6
            ),
            "threshold_deltas": slice_deltas,
        }
