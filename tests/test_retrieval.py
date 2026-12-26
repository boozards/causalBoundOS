"""Tests for metadata-filtered playbook & ledger retrieval."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from causalbound.retrieval import PlaybookRetriever

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_playbook_retriever_region_and_category_filtering() -> None:
    retriever = PlaybookRetriever()
    latam_hits = retriever.retrieve("LATAM fraud wave", top_k=3, region="LATAM")
    assert latam_hits
    assert latam_hits[0]["doc_id"] == "sop_latam_fraud_waves"
    assert all(h["region"] in {"LATAM", "GLOBAL"} for h in latam_hits)

    fairness_hits = retriever.retrieve("ECE bins delta", top_k=3, category="fairness")
    assert fairness_hits
    assert all(h["category"] == "fairness" for h in fairness_hits)


def test_playbook_retriever_indexes_ledger_entries() -> None:
    retriever = PlaybookRetriever()
    ledger = [
        {
            "version": 1,
            "proposal_id": "PROP-HIST001",
            "deployed_at_utc": "2026-11-20T12:00:00.500Z",
            "approved_by": "lead@desk",
            "total_fp": 88,
            "total_loss_cents": 200000000,
            "compiled_spec": {
                "max_global_fp": 90,
                "pairwise_fairness_delta": 0.18,
                "region_abuse_multipliers": {"LATAM": 1.6},
            },
        }
    ]
    hits = retriever.retrieve("previous ledger LATAM 1.6", top_k=3, ledger_entries=ledger)
    assert any(h["doc_id"] == "ledger_v1" for h in hits)


def test_retrieval_eval_script_passes_threshold(tmp_path: Path) -> None:
    out = tmp_path / "retrieval.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "evals" / "run_retrieval_evals.py"),
            "--min-recall",
            "0.90",
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert out.is_file()
