#!/usr/bin/env python3
"""Retrieval evaluation suite measuring Recall@3, MRR, and metadata filter precision."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causalbound.retrieval import PlaybookRetriever  # noqa: E402

EVAL_QUERIES: tuple[dict[str, Any], ...] = (
    {"query": "LATAM chargeback velocity wave false negative multiplier", "expected": "sop_latam_fraud_waves", "region": "LATAM"},
    {"query": "card testing alerts spike LATAM_micro manual appeal volume", "expected": "sop_latam_fraud_waves", "region": "LATAM"},
    {"query": "LATAM wave FAILED_AUDIT diagnose_infeasibility_tool", "expected": "sop_latam_fraud_waves"},
    {"query": "pairwise TPR fairness delta across 16 slices", "expected": "sop_fairness_compliance"},
    {"query": "ECE calibration gate 10 equal-width bins fewer than 5 samples", "expected": "sop_fairness_compliance"},
    {"query": "never silently relax pairwise_fairness_delta Audit Failure Rule", "expected": "sop_fairness_compliance"},
    {"query": "APAC mid-market quadratic cross-terms reserve deposits", "expected": "sop_reserve_escalation", "region": "APAC"},
    {"query": "immutable attribute account_tenure_months recovery card", "expected": "sop_reserve_escalation"},
    {"query": "basis point reduction dollar amount Engine B grounding", "expected": "sop_reserve_escalation"},
    {"query": "What max_global_fp range should we use for LATAM peak weeks?", "expected": "sop_latam_fraud_waves", "category": "fraud_wave"},
    {"query": "compliance audit fairness standard NA EU APAC LATAM", "expected": "sop_fairness_compliance", "category": "fairness"},
    {"query": "EU and APAC single-lever reserve diminishing returns", "expected": "sop_reserve_escalation", "category": "recourse"},
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate PlaybookRetriever quality.")
    parser.add_argument("--min-recall", type=float, default=0.90)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "evals" / "retrieval_eval_report.json")
    args = parser.parse_args()

    retriever = PlaybookRetriever()
    hits_at_3 = 0
    rr_scores: list[float] = []
    filter_ok = 0
    filter_total = 0

    for item in EVAL_QUERIES:
        results = retriever.retrieve(
            item["query"],
            top_k=3,
            region=item.get("region"),
            category=item.get("category"),
        )
        # Deduplicate doc_ids preserving rank order
        ranked_docs: list[str] = []
        for r in results:
            if r["doc_id"] not in ranked_docs:
                ranked_docs.append(r["doc_id"])

        expected = item["expected"]
        if expected in ranked_docs[:3]:
            hits_at_3 += 1
            rank = ranked_docs.index(expected) + 1
            rr_scores.append(1.0 / rank)
        else:
            rr_scores.append(0.0)

        if item.get("region") or item.get("category"):
            filter_total += 1
            reg_ok = all(
                not item.get("region") or r["region"] in {item["region"], "GLOBAL"}
                for r in results
            )
            cat_ok = all(
                not item.get("category") or r["category"] == item["category"]
                for r in results
            )
            if reg_ok and cat_ok:
                filter_ok += 1

    recall_at_3 = hits_at_3 / len(EVAL_QUERIES)
    mrr = statistics.mean(rr_scores)
    filter_precision = filter_ok / max(1, filter_total)

    report = {
        "num_queries": len(EVAL_QUERIES),
        "recall_at_3": round(recall_at_3, 4),
        "mrr": round(mrr, 4),
        "metadata_filter_precision": round(filter_precision, 4),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    if recall_at_3 < args.min_recall:
        print(f"RETRIEVAL GATE FAILED: recall@3={recall_at_3:.3f} < {args.min_recall}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
