"""Tests for PolicyStore persistence, ledger diffs, and captured failure lifecycle."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from causalbound.agents.appeals_agent import AppealsRecourseAgent
from causalbound.agents.policy_compiler import PolicyCompilerAgent
from causalbound.agents.workflow import CausalBoundWorkflow
from causalbound.api import (
    FeedbackPayload,
    get_policy_ledger_diff,
    list_captured_failures,
    record_feedback,
)
from causalbound.db import InMemoryPolicyStore, PostgresPolicyStore, build_policy_store

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_in_memory_store_round_trip_and_immutability() -> None:
    store = InMemoryPolicyStore()
    assert store.backend_name == "memory"

    proposal = {
        "proposal_id": "PROP-TEST0001",
        "created_at_utc": "2026-12-26T10:00:00.500Z",
        "operator_prompt": "Cap fp at 100",
        "compiled_spec": {"max_global_fp": 100},
        "solver_result": {
            "audit_status": "PASSED",
            "total_loss_cents": 1000,
            "total_fp": 80,
            "global_tpr_spread": 0.12,
            "selected_thresholds": {"NA_micro": 0.55},
        },
        "status": "AWAITING_HITL_APPROVAL",
        "escalation_analysis": None,
        "prompt_version": "inline-v1",
        "compile_mode": "deterministic_fallback",
        "cited_sources": [],
        "approved_by": None,
        "reviewer_notes": "",
        "deployed_at_utc": None,
    }
    store.save_proposal(proposal)
    proposal["status"] = "MUTATED_EXTERNALLY"
    fetched = store.get_proposal("PROP-TEST0001")
    assert fetched is not None
    assert fetched["status"] == "AWAITING_HITL_APPROVAL"

    store.update_proposal_decision(
        "PROP-TEST0001",
        status="DEPLOYED",
        approved_by="lead@desk",
        reviewer_notes="looks good",
        deployed_at_utc="2026-12-26T10:01:00.500Z",
    )
    entry = store.append_ledger_entry(
        {
            "proposal_id": "PROP-TEST0001",
            "deployed_at_utc": "2026-12-26T10:01:00.500Z",
            "approved_by": "lead@desk",
            "total_loss_cents": 1000,
            "total_fp": 80,
            "global_tpr_spread": 0.12,
            "selected_thresholds": {"NA_micro": 0.55},
        }
    )
    assert entry["version"] == 1
    with pytest.raises(ValueError, match="already exists"):
        store.append_ledger_entry(entry)

    f = store.record_failure(
        {
            "source": "appeals_card",
            "reference_id": "MRC-0001",
            "failure_tag": "unclear_copy",
            "notes": "too technical",
        }
    )
    assert len(store.list_failures(unpromoted_only=True)) == 1
    assert store.mark_failures_promoted([f["failure_id"]]) == 1
    assert store.list_failures(unpromoted_only=True) == []


def test_workflow_ledger_diff_and_automatic_failure_capture() -> None:
    store = InMemoryPolicyStore()
    bad_appeals = AppealsRecourseAgent(
        llm_caller=lambda m, s, u: ('{"headline":"Fix","causal_summary":"Pay $123"}', 10, 10),
        max_retries=0,
    )
    wf = CausalBoundWorkflow(
        data_dir=DATA_DIR,
        store=store,
        compiler=PolicyCompilerAgent(),
        appeals=bad_appeals,
    )

    p1 = wf.propose_policy_from_prompt("Cap global false bans at 120 with fairness delta 0.22")
    wf.resolve_hitl(p1["proposal_id"], approve=True, reviewer="r1@desk")

    p2 = wf.propose_policy_from_prompt("Cap global false bans at 95 with fairness delta 0.18")
    wf.resolve_hitl(p2["proposal_id"], approve=True, reviewer="r2@desk")

    diff = wf.get_ledger_diff(1, 2)
    assert diff["from_version"] == 1
    assert diff["to_version"] == 2
    assert isinstance(diff["loss_delta_cents"], int)

    # Rejection automatically captures failure
    p3 = wf.propose_policy_from_prompt("Cap global false bans at 110 with fairness delta 0.20")
    wf.resolve_hitl(
        p3["proposal_id"],
        approve=False,
        reviewer="r3@desk",
        notes="Too tight on EU",
        failure_tag="bad_region_tradeoff",
    )

    # Ungrounded LLM appeals response automatically captures failure
    res = wf.resolve_merchant_appeal("MRC-0001")
    assert res["recovery_card"]["grounded_by"] == "llm_rejected_fallback"

    failures = wf.list_failures(unpromoted_only=True)
    tags = {f["failure_tag"] for f in failures}
    assert "bad_region_tradeoff" in tags
    assert "appeals_ungrounded_number" in tags


def test_api_feedback_and_ledger_diff_handlers() -> None:
    created = record_feedback(
        FeedbackPayload(
            source="appeals_card",
            reference_id="MRC-0002",
            failure_tag="tone_issue",
            notes="sounds robotic",
        )
    )
    assert created["failure_id"].startswith("FAIL-")
    listed = list_captured_failures(unpromoted_only=True)
    assert any(f["failure_id"] == created["failure_id"] for f in listed["failures"])

    with pytest.raises(Exception, match="Unknown ledger version"):
        get_policy_ledger_diff(999, 1000)


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL not configured")
def test_postgres_store_durability_across_instances() -> None:
    db_url = os.environ["DATABASE_URL"]
    store1 = build_policy_store(db_url)
    assert isinstance(store1, PostgresPolicyStore)
    assert store1.backend_name == "postgres"

    pid = f"PROP-PG-{os.getpid()}"
    if store1.get_proposal(pid) is None:
        store1.save_proposal(
            {
                "proposal_id": pid,
                "created_at_utc": "2026-12-26T12:00:00.500Z",
                "operator_prompt": "Cap global fp at 105",
                "compiled_spec": {"max_global_fp": 105},
                "solver_result": {
                    "audit_status": "PASSED",
                    "total_loss_cents": 2000,
                    "total_fp": 90,
                    "global_tpr_spread": 0.14,
                    "selected_thresholds": {"NA_micro": 0.55},
                },
                "status": "AWAITING_HITL_APPROVAL",
                "escalation_analysis": None,
                "prompt_version": "inline-v1",
                "compile_mode": "deterministic_fallback",
                "cited_sources": [],
                "approved_by": None,
                "reviewer_notes": "",
                "deployed_at_utc": None,
            }
        )

    store2 = PostgresPolicyStore(db_url)
    loaded = store2.get_proposal(pid)
    assert loaded is not None
    assert loaded["operator_prompt"] == "Cap global fp at 105"
