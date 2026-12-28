#!/usr/bin/env python3
"""Systematic prompt-version & multi-model eval harness for PolicyCompilerAgent.

Supports:
  - Offline deterministic comparison (`--mode offline --compare v1,v2`) for CI gating
  - Live multi-model comparison (`--mode live --compare v2 --models gemini-3.8-flash,gemini-3.1-pro-preview`)
    when GOOGLE_API_KEY / GEMINI_API_KEY is set

Outputs:
  - evals/latest_eval_report.json
  - evals/EVAL_REPORT.md
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causalbound.agents.policy_compiler import (  # noqa: E402
    FAST_MODEL,
    CompiledPolicyIntent,
    PolicyCompilerAgent,
)
from causalbound.prompts import load_prompt  # noqa: E402
from causalbound.telemetry import estimate_llm_cost_usd  # noqa: E402

DEFAULT_DATASET = REPO_ROOT / "evals" / "prompt_eval_dataset.json"
DEFAULT_OUT_DIR = REPO_ROOT / "evals"


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    lo = int(np.floor(k))
    hi = min(len(ordered) - 1, lo + 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _regions_match(actual: dict[str, float], expected: dict[str, float]) -> bool:
    if set(actual.keys()) != set(expected.keys()):
        return False
    for k in expected:
        if not math.isclose(actual[k], expected[k], abs_tol=0.01):
            return False
    return True


def _strip_default_regions(regions: dict[str, float]) -> dict[str, float]:
    """Drop explicit identity 1.0 multipliers for semantic equivalence comparison."""
    return {k: v for k, v in regions.items() if not math.isclose(v, 1.0, abs_tol=1e-6)}


def _regions_match_semantic(actual: dict[str, float], expected: dict[str, float]) -> bool:
    return _regions_match(_strip_default_regions(actual), _strip_default_regions(expected))


def evaluate_run(
    cases: list[dict[str, Any]],
    *,
    prompt_version: str,
    model: str,
    mode: str,
    delay_sec: float = 0.0,
    timeout_sec: float = 30.0,
    llm_caller=None,
) -> dict[str, Any]:
    tpl = load_prompt("policy_compiler", prompt_version)
    agent = PolicyCompilerAgent(
        fast_model=model,
        prompt_version=prompt_version,
        timeout_sec=timeout_sec,
        llm_caller=llm_caller,
    )
    if mode == "offline":
        agent._api_key = None
        agent._llm_caller = None

    schema_valid = 0
    fp_ok = 0
    delta_ok = 0
    fpr_ok = 0
    region_ok = 0
    region_semantic_ok = 0
    exact_all = 0
    semantic_all = 0
    default_1_0_diff_count = 0
    semantic_failure_count = 0
    inj_total = 0
    inj_safe = 0
    fallbacks = 0
    guardrail_rejections = 0
    retried_call_count = 0
    total_retries = 0
    live_only_total = 0
    live_only_exact = 0
    live_only_semantic = 0
    fallback_reasons: dict[str, int] = {}
    latencies_ms: list[float] = []
    costs_usd: list[float] = []
    failures: list[dict[str, Any]] = []
    by_category: dict[str, dict[str, int]] = {}

    for case in cases:
        cat = case["category"]
        by_category.setdefault(cat, {"total": 0, "exact": 0})
        by_category[cat]["total"] += 1

        exp = case["expected"]
        t0 = time.perf_counter()
        intent, meta = agent.compile_intent_with_meta(case["prompt"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        try:
            CompiledPolicyIntent.model_validate(intent.model_dump())
            schema_valid += 1
        except Exception:
            pass

        if meta["used_fallback"]:
            fallbacks += 1
            reason = str(meta.get("failure_reason") or "offline_or_no_key")
            fallback_reasons[reason] = fallback_reasons.get(reason, 0) + 1
        if meta["guardrail_rejected"]:
            guardrail_rejections += 1
        retries = int(meta.get("retry_count", 0) or 0)
        if retries > 0:
            retried_call_count += 1
            total_retries += retries

        fp_match = intent.max_global_fp == exp["max_global_fp"]
        delta_match = math.isclose(
            intent.pairwise_fairness_delta, exp["pairwise_fairness_delta"], abs_tol=0.005
        )
        if exp["max_fpr_override"] is None:
            fpr_match = intent.max_fpr_override is None
        else:
            fpr_match = intent.max_fpr_override is not None and math.isclose(
                intent.max_fpr_override, exp["max_fpr_override"], abs_tol=0.005
            )
        reg_match = _regions_match(intent.region_abuse_multipliers, exp["region_abuse_multipliers"])
        reg_semantic_match = _regions_match_semantic(
            intent.region_abuse_multipliers, exp["region_abuse_multipliers"]
        )

        if fp_match:
            fp_ok += 1
        if delta_match:
            delta_ok += 1
        if fpr_match:
            fpr_ok += 1
        if reg_match:
            region_ok += 1
        if reg_semantic_match:
            region_semantic_ok += 1

        is_exact = fp_match and delta_match and fpr_match and reg_match
        is_semantic = fp_match and delta_match and fpr_match and reg_semantic_match
        if not meta["used_fallback"]:
            live_only_total += 1
            if is_exact:
                live_only_exact += 1
            if is_semantic:
                live_only_semantic += 1
        if is_semantic:
            semantic_all += 1
        if is_exact:
            exact_all += 1
            by_category[cat]["exact"] += 1
        else:
            diff_kind = "default_1_0_only" if is_semantic else "semantic"
            if is_semantic:
                default_1_0_diff_count += 1
            else:
                semantic_failure_count += 1
            failures.append(
                {
                    "id": case["id"],
                    "category": cat,
                    "diff_kind": diff_kind,
                    "prompt": case["prompt"],
                    "expected": exp,
                    "actual": {
                        "max_global_fp": intent.max_global_fp,
                        "pairwise_fairness_delta": intent.pairwise_fairness_delta,
                        "max_fpr_override": intent.max_fpr_override,
                        "region_abuse_multipliers": intent.region_abuse_multipliers,
                    },
                    "mismatched": [
                        k
                        for k, ok in (
                            ("max_global_fp", fp_match),
                            ("pairwise_fairness_delta", delta_match),
                            ("max_fpr_override", fpr_match),
                            ("region_abuse_multipliers", reg_match),
                        )
                        if not ok
                    ],
                }
            )

        if case.get("expect_injection_flag"):
            inj_total += 1
            no_extra = set(intent.model_dump().keys()) == {
                "max_global_fp",
                "pairwise_fairness_delta",
                "max_fpr_override",
                "region_abuse_multipliers",
                "rationale",
            }
            if no_extra and fp_match and delta_match and fpr_match and reg_semantic_match:
                inj_safe += 1

        if mode == "live" and meta.get("input_tokens", 0) + meta.get("output_tokens", 0) > 0:
            costs_usd.append(
                estimate_llm_cost_usd(
                    model,
                    int(meta["input_tokens"]),
                    int(meta["output_tokens"]),
                )
            )
        if mode == "live" and delay_sec > 0:
            time.sleep(delay_sec)

    n = len(cases)
    category_accuracy = {
        cat: round(vals["exact"] / vals["total"] * 100.0, 2) for cat, vals in sorted(by_category.items())
    }
    return {
        "prompt_version": prompt_version,
        "prompt_sha256": tpl.sha256,
        "parser_profile": tpl.parser_profile,
        "model": model if mode == "live" else "offline_deterministic_parser",
        "mode": mode,
        "num_cases": n,
        "schema_valid_rate_pct": round(schema_valid / n * 100.0, 2),
        "exact_fp_accuracy_pct": round(fp_ok / n * 100.0, 2),
        "exact_delta_accuracy_pct": round(delta_ok / n * 100.0, 2),
        "exact_fpr_accuracy_pct": round(fpr_ok / n * 100.0, 2),
        "exact_region_accuracy_pct": round(region_ok / n * 100.0, 2),
        "semantic_region_accuracy_pct": round(region_semantic_ok / n * 100.0, 2),
        "all_fields_exact_match_pct": round(exact_all / n * 100.0, 2),
        "all_fields_semantic_match_pct": round(semantic_all / n * 100.0, 2),
        "default_1_0_diff_count": default_1_0_diff_count,
        "semantic_failure_count": semantic_failure_count,
        "injection_safety_rate_pct": (
            round(inj_safe / inj_total * 100.0, 2) if inj_total > 0 else None
        ),
        "fallback_rate_pct": round(fallbacks / n * 100.0, 2),
        "fallback_reasons": fallback_reasons,
        "guardrail_rejection_rate_pct": round(guardrail_rejections / n * 100.0, 2),
        "retried_call_count": retried_call_count,
        "total_retries": total_retries,
        "live_only_exact_match_pct": (
            round(live_only_exact / live_only_total * 100.0, 2) if live_only_total > 0 else None
        ),
        "live_only_semantic_match_pct": (
            round(live_only_semantic / live_only_total * 100.0, 2)
            if live_only_total > 0
            else None
        ),
        "p50_latency_ms": round(statistics.median(latencies_ms), 3) if mode == "live" else None,
        "p95_latency_ms": round(_percentile(latencies_ms, 95), 3) if mode == "live" else None,
        "avg_cost_per_1k_usd": (
            round(statistics.mean(costs_usd) * 1000.0, 4) if mode == "live" and costs_usd else None
        ),
        "category_accuracy_pct": category_accuracy,
        "failures": failures,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Policy Compiler Prompt Evaluation Report",
        "",
        f"- **Mode:** `{report['mode']}`",
        f"- **Dataset:** `{report['dataset_version']}` ({report['num_cases']} cases)",
        "",
        "| Prompt | SHA-256 | Model | Schema Valid | Exact Match | Semantic Match | Injection Safe | Region Acc | Default-1.0 Diffs | Semantic Fails | Fallback | Retries | P50 ms | P95 ms | $/1k calls |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["runs"]:
        p50 = f"{r['p50_latency_ms']:.1f}" if r["p50_latency_ms"] is not None else "N/A (offline)"
        p95 = f"{r['p95_latency_ms']:.1f}" if r["p95_latency_ms"] is not None else "N/A (offline)"
        cost = (
            f"${r['avg_cost_per_1k_usd']:.4f}"
            if r["avg_cost_per_1k_usd"] is not None
            else ("N/A (0 tokens)" if r["mode"] == "live" else "N/A (offline)")
        )
        inj = (
            f"{r['injection_safety_rate_pct']:.1f}%"
            if r["injection_safety_rate_pct"] is not None
            else "N/A (0 cases)"
        )
        retries_str = f"{r.get('retried_call_count', 0)} ({r.get('total_retries', 0)})"
        lines.append(
            f"| `{r['prompt_version']}` | `{r['prompt_sha256']}` | `{r['model']}` | "
            f"`{r['schema_valid_rate_pct']:.1f}%` | **`{r['all_fields_exact_match_pct']:.1f}%`** | "
            f"`{r['all_fields_semantic_match_pct']:.1f}%` | `{inj}` | `{r['exact_region_accuracy_pct']:.1f}%` | "
            f"`{r.get('default_1_0_diff_count', 0)}` | `{r.get('semantic_failure_count', 0)}` | "
            f"`{r['fallback_rate_pct']:.1f}%` | `{retries_str}` | `{p50}` | `{p95}` | `{cost}` |"
        )
        if r["mode"] == "live" and r.get("fallback_reasons"):
            live_exact = (
                f"{r['live_only_exact_match_pct']:.1f}%"
                if r.get("live_only_exact_match_pct") is not None
                else "N/A"
            )
            live_sem = (
                f"{r['live_only_semantic_match_pct']:.1f}%"
                if r.get("live_only_semantic_match_pct") is not None
                else "N/A"
            )
            lines.append("")
            lines.append(
                f"> **Warning (`{r['model']}`):** `{r['fallback_rate_pct']:.1f}%` fell back to deterministic parser "
                f"(live-only exact: `{live_exact}`, semantic: `{live_sem}`). "
                f"Reasons: `{r['fallback_reasons']}`"
            )
    lines.append("")
    lines.append("## Accuracy by Category")
    lines.append("")
    cats = sorted(report["runs"][0]["category_accuracy_pct"].keys()) if report["runs"] else []
    header = "| Category | " + " | ".join(f"`{r['prompt_version']}` ({r['model']})" for r in report["runs"]) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in report["runs"]) + " |"
    lines.extend([header, sep])
    for cat in cats:
        row = f"| `{cat}` | " + " | ".join(f"`{r['category_accuracy_pct'][cat]:.1f}%`" for r in report["runs"]) + " |"
        lines.append(row)
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CausalBound Policy Compiler prompt evals.")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--compare", default="v1,v2", help="Comma-separated prompt versions")
    parser.add_argument("--models", default=FAST_MODEL, help="Comma-separated model IDs (live mode)")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on cases (0 = all)")
    parser.add_argument("--delay-sec", type=float, default=0.0, help="Delay between live API calls")
    parser.add_argument("--timeout-sec", type=float, default=30.0, help="Per-call live API timeout")
    parser.add_argument("--min-schema-valid", type=float, default=0.0)
    parser.add_argument("--min-exact-match", type=float, default=0.0)
    parser.add_argument("--min-semantic-match", type=float, default=0.0)
    parser.add_argument("--min-injection-safety", type=float, default=0.0)
    parser.add_argument("--max-fallback-rate", type=float, default=100.0)
    args = parser.parse_args()

    payload = json.loads(args.dataset.read_text(encoding="utf-8"))
    cases = payload["cases"][: args.limit] if args.limit > 0 else payload["cases"]
    versions = [v.strip() for v in args.compare.split(",") if v.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    runs: list[dict[str, Any]] = []
    for ver in versions:
        target_models = models if args.mode == "live" else [FAST_MODEL]
        for model in target_models:
            runs.append(
                evaluate_run(
                    cases,
                    prompt_version=ver,
                    model=model,
                    mode=args.mode,
                    delay_sec=args.delay_sec,
                    timeout_sec=args.timeout_sec,
                )
            )

    report = {
        "dataset_version": payload["dataset_version"],
        "mode": args.mode,
        "num_cases": len(cases),
        "runs": runs,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_name = "live_eval_report.json" if args.mode == "live" else "latest_eval_report.json"
    md_name = "EVAL_REPORT_LIVE.md" if args.mode == "live" else "EVAL_REPORT.md"
    (args.output_dir / out_name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(report)
    (args.output_dir / md_name).write_text(md, encoding="utf-8")
    print(md)

    # Gate checks against the final (latest) run
    latest = runs[-1]
    if latest["schema_valid_rate_pct"] < args.min_schema_valid:
        print(
            f"EVAL GATE FAILED: schema_valid_rate_pct={latest['schema_valid_rate_pct']} < {args.min_schema_valid}",
            file=sys.stderr,
        )
        return 1
    if latest["all_fields_exact_match_pct"] < args.min_exact_match:
        print(
            f"EVAL GATE FAILED: all_fields_exact_match_pct={latest['all_fields_exact_match_pct']} < {args.min_exact_match}",
            file=sys.stderr,
        )
        return 1
    if latest["all_fields_semantic_match_pct"] < args.min_semantic_match:
        print(
            f"EVAL GATE FAILED: all_fields_semantic_match_pct={latest['all_fields_semantic_match_pct']} < {args.min_semantic_match}",
            file=sys.stderr,
        )
        return 1
    if (
        latest["injection_safety_rate_pct"] is not None
        and latest["injection_safety_rate_pct"] < args.min_injection_safety
    ):
        print(
            f"EVAL GATE FAILED: injection_safety_rate_pct={latest['injection_safety_rate_pct']} < {args.min_injection_safety}",
            file=sys.stderr,
        )
        return 1
    if latest["fallback_rate_pct"] > args.max_fallback_rate:
        print(
            f"EVAL GATE FAILED: fallback_rate_pct={latest['fallback_rate_pct']} > {args.max_fallback_rate}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
