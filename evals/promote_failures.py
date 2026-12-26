#!/usr/bin/env python3
"""Promote captured production failures into reviewable eval-dataset candidates.

Closes the feedback loop: Appeals thumbs-down, HITL rejections, and guardrail
rejections recorded in `captured_failures` are converted into structured cases
in `evals/pending_promotions.json` for human label verification before merging
into `evals/prompt_eval_dataset.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causalbound.db import build_policy_store  # noqa: E402

DEFAULT_PENDING = REPO_ROOT / "evals" / "pending_promotions.json"


def _failure_to_candidate(row: dict[str, Any]) -> dict[str, Any]:
    inp = row.get("input_payload", {})
    return {
        "id": f"promoted_{row['failure_id'].lower()}",
        "category": f"captured_{row['failure_tag']}",
        "source": row["source"],
        "reference_id": row["reference_id"],
        "prompt": inp.get("operator_prompt", ""),
        "expected": inp.get("compiled_spec", {}),
        "notes": row.get("notes", ""),
        "needs_human_label_review": True,
    }


def promote_from_records(
    records: list[dict[str, Any]],
    output_path: Path = DEFAULT_PENDING,
) -> list[dict[str, Any]]:
    existing: list[dict[str, Any]] = []
    if output_path.is_file():
        existing = json.loads(output_path.read_text(encoding="utf-8")).get("candidates", [])
    seen_ids = {c["id"] for c in existing}

    added: list[dict[str, Any]] = []
    for row in records:
        if row.get("promoted_to_eval"):
            continue
        cand = _failure_to_candidate(row)
        if cand["id"] not in seen_ids:
            existing.append(cand)
            seen_ids.add(cand["id"])
            added.append(cand)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({"candidates": existing}, indent=2) + "\n",
        encoding="utf-8",
    )
    return added


def main() -> int:
    parser = argparse.ArgumentParser(description="Promote captured failures into eval candidates.")
    parser.add_argument("--from-json", type=Path, default=None, help="Optional JSON list of failures")
    parser.add_argument("--output", type=Path, default=DEFAULT_PENDING)
    args = parser.parse_args()

    if args.from_json is not None:
        raw = json.loads(args.from_json.read_text(encoding="utf-8"))
        records = raw.get("failures", raw) if isinstance(raw, dict) else raw
        added = promote_from_records(records, args.output)
        print(f"Promoted {len(added)} failure(s) from {args.from_json} -> {args.output}")
        return 0

    store = build_policy_store()
    failures = store.list_failures(unpromoted_only=True)
    added = promote_from_records(failures, args.output)
    promoted_ids = [f["failure_id"] for f in failures]
    marked = store.mark_failures_promoted(promoted_ids)
    print(
        f"Promoted {len(added)} failure(s) ({marked} marked promoted) "
        f"from {store.backend_name} store -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
