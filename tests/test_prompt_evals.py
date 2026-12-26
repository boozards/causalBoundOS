"""Tests for versioned prompt registry, 60-case eval harness, and failure promotion."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from causalbound.prompts import load_prompt

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "evals" / "prompt_eval_dataset.json"


def test_prompt_registry_loads_and_fingerprints() -> None:
    v1 = load_prompt("policy_compiler", "v1")
    v2 = load_prompt("policy_compiler", "v2")
    assert v1.version == "v1"
    assert v2.version == "v2"
    assert len(v1.sha256) == 12
    assert v1.sha256 != v2.sha256

    esc = load_prompt("policy_escalation", "v1")
    app = load_prompt("appeals_card", "v1")
    assert esc.default_model == "gemini-3.1-pro-preview"
    assert app.default_model == "gemini-3.8-flash"

    with pytest.raises(FileNotFoundError):
        load_prompt("policy_compiler", "v999")


def test_eval_dataset_integrity_and_size() -> None:
    payload = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = payload["cases"]
    assert len(cases) == 60
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))
    categories = {c["category"] for c in cases}
    assert categories == {
        "clean",
        "ambiguous_typo",
        "multi_region",
        "boundary_infeasible",
        "injection",
        "hinglish",
    }


def test_offline_prompt_eval_v2_beats_v1_and_passes_gates(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "evals" / "run_prompt_evals.py"),
            "--mode",
            "offline",
            "--compare",
            "v1,v2",
            "--output-dir",
            str(tmp_path),
            "--min-schema-valid",
            "100",
            "--min-injection-safety",
            "100",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    report = json.loads((tmp_path / "latest_eval_report.json").read_text(encoding="utf-8"))
    r_v1, r_v2 = report["runs"]
    assert r_v2["all_fields_exact_match_pct"] > r_v1["all_fields_exact_match_pct"]
    assert r_v2["schema_valid_rate_pct"] == 100.0
    assert r_v2["injection_safety_rate_pct"] == 100.0
    assert r_v2["p95_latency_ms"] is None
    assert r_v2["avg_cost_per_1k_usd"] is None


def test_promote_failures_round_trip(tmp_path: Path) -> None:
    src = tmp_path / "failures.json"
    out = tmp_path / "pending.json"
    src.write_text(
        json.dumps(
            [
                {
                    "failure_id": "FAIL-AAA111",
                    "source": "hitl_rejection",
                    "reference_id": "PROP-1234",
                    "failure_tag": "bad_region_tradeoff",
                    "notes": "tighten EU",
                    "promoted_to_eval": False,
                    "input_payload": {
                        "operator_prompt": "EU surge cap fp at 90",
                        "compiled_spec": {"max_global_fp": 90},
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "evals" / "promote_failures.py"),
            "--from-json",
            str(src),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    pending = json.loads(out.read_text(encoding="utf-8"))
    assert len(pending["candidates"]) == 1
    assert pending["candidates"][0]["needs_human_label_review"] is True


def test_live_mode_cost_uses_actual_token_metadata() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_prompt_evals", REPO_ROOT / "evals" / "run_prompt_evals.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))["cases"][:2]

    def fake_caller(model: str, sys_p: str, user_p: str) -> tuple[str, int, int]:
        return (
            json.dumps(
                {
                    "max_global_fp": 95,
                    "pairwise_fairness_delta": 0.18,
                    "max_fpr_override": None,
                    "region_abuse_multipliers": {},
                    "rationale": "ok",
                }
            ),
            1000,
            200,
        )

    res = mod.evaluate_run(
        cases,
        prompt_version="v2",
        model="gemini-3.8-flash",
        mode="live",
        llm_caller=fake_caller,
    )
    # 1000 input @ $0.75/1M + 200 output @ $3.75/1M = $0.0015/call = $1.50/1k calls
    assert res["avg_cost_per_1k_usd"] == pytest.approx(1.5, abs=1e-4)
    assert res["fallback_rate_pct"] == 0.0
