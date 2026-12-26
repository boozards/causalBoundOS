"""Typed MCP Server exposing Core Engine A (Coupled Slice-Threshold Optimizer).

Supports both:
  1. Direct in-process typed tool invocation by the control plane & FastAPI
  2. Standalone stdio MCP server mode (`python -m causalbound.mcp_servers.policy_solver_mcp`)
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from causalbound.engine_a.slice_optimizer import optimize_policy
from causalbound.schemas import PolicyOptimizationRequest
from causalbound.telemetry import trace_solver_span, utc_now_iso

DEFAULT_DATA_DIR = Path(os.environ.get("CAUSALBOUND_DATA_DIR", "data"))


@lru_cache(maxsize=4)
def _load_dataset_cached(path_str: str, mtime_ns: int) -> dict[str, Any]:
    """Read slices_dataset.json once per file version so repeated probes avoid disk I/O."""
    del mtime_ns  # Used solely as cache-invalidation key
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def _load_default_dataset(data_dir: Path | None = None) -> dict[str, Any]:
    root = (data_dir or DEFAULT_DATA_DIR).resolve()
    path = root / "slices_dataset.json"
    stat = path.stat()
    return _load_dataset_cached(str(path), stat.st_mtime_ns)


def _clone_with_overrides(
    base: dict[str, Any],
    *,
    policy_id: str,
    max_global_fp: int,
    pairwise_fairness_delta: float,
    max_fpr_override: float | None,
    max_ece_override: float | None,
    region_abuse_multipliers: dict[str, float] | None,
) -> dict[str, Any]:
    """Shallow-copy only mutated top-level and per-slice dicts without cloning sample arrays."""
    mults = region_abuse_multipliers or {}
    new_slices: list[dict[str, Any]] = []
    for sl in base["slices"]:
        cloned = dict(sl)
        if max_fpr_override is not None:
            cloned["max_fpr"] = float(max_fpr_override)
        if max_ece_override is not None:
            cloned["max_ece"] = float(max_ece_override)
        region = sl["slice_id"].split("_", 1)[0]
        if region in mults:
            scale = max(0.1, float(mults[region]))
            cloned["fn_cost_cents"] = int(round(sl["fn_cost_cents"] * scale))
        new_slices.append(cloned)

    out = dict(base)
    out["policy_id"] = policy_id
    out["evaluated_at_utc"] = utc_now_iso()
    out["max_global_fp"] = int(max_global_fp)
    out["pairwise_fairness_delta"] = float(pairwise_fairness_delta)
    out["slices"] = new_slices
    return out


def solve_merchant_policy_tool(
    max_global_fp: int,
    pairwise_fairness_delta: float,
    max_fpr_override: float | None = None,
    max_ece_override: float | None = None,
    region_abuse_multipliers: dict[str, float] | None = None,
    policy_id: str | None = None,
    slices_payload: dict[str, Any] | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Strict MCP tool: compile overrides onto slice dataset and run exact Engine A."""
    source = slices_payload if slices_payload is not None else _load_default_dataset(data_dir)
    raw = _clone_with_overrides(
        source,
        policy_id=policy_id or f"policy_live_{int(max_global_fp)}_{round(pairwise_fairness_delta, 3)}",
        max_global_fp=max_global_fp,
        pairwise_fairness_delta=pairwise_fairness_delta,
        max_fpr_override=max_fpr_override,
        max_ece_override=max_ece_override,
        region_abuse_multipliers=region_abuse_multipliers,
    )

    req = PolicyOptimizationRequest.model_validate(raw)
    with trace_solver_span(
        "engine_a",
        "optimize_policy",
        {
            "policy.max_global_fp": req.max_global_fp,
            "policy.pairwise_fairness_delta": req.pairwise_fairness_delta,
            "policy.num_slices": len(req.slices),
        },
    ) as span:
        result = optimize_policy(req).to_strict_dict()
        span.set_attribute("policy.audit_status", result["audit_status"])
        if result["total_loss_cents"] is not None:
            span.set_attribute("policy.total_loss_cents", result["total_loss_cents"])
            span.set_attribute("policy.total_fp", result["total_fp"])
    return result


def diagnose_infeasibility_tool(
    max_global_fp: int,
    pairwise_fairness_delta: float,
    max_fpr_override: float | None = None,
    region_abuse_multipliers: dict[str, float] | None = None,
    slices_payload: dict[str, Any] | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute minimal single-constraint relaxations when Engine A returns FAILED_AUDIT."""
    source = slices_payload if slices_payload is not None else _load_default_dataset(data_dir)

    base = solve_merchant_policy_tool(
        max_global_fp=max_global_fp,
        pairwise_fairness_delta=pairwise_fairness_delta,
        max_fpr_override=max_fpr_override,
        region_abuse_multipliers=region_abuse_multipliers,
        slices_payload=source,
        data_dir=data_dir,
    )
    if base["audit_status"] == "PASSED":
        return {"status": "FEASIBLE", "base_result": base, "relaxation_options": []}

    options: list[dict[str, Any]] = []
    violated = base["violated_constraints"]

    # Derive exact upper bound for global FP budget from dataset negative samples
    total_negatives = sum(
        1 for sl in source["slices"] for sample in sl["samples"] if int(sample["label"]) == 0
    )

    # Option 1: Binary search minimum feasible global FP budget
    if "GLOBAL_FP_BUDGET_EXCEEDED" in violated and max_global_fp < total_negatives:
        lo, hi = max_global_fp + 1, total_negatives
        best_fp_opt: tuple[int, dict[str, Any]] | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            probe = solve_merchant_policy_tool(
                max_global_fp=mid,
                pairwise_fairness_delta=pairwise_fairness_delta,
                max_fpr_override=max_fpr_override,
                region_abuse_multipliers=region_abuse_multipliers,
                slices_payload=source,
                data_dir=data_dir,
            )
            if probe["audit_status"] == "PASSED":
                best_fp_opt = (mid, probe)
                hi = mid - 1
            else:
                lo = mid + 1
        if best_fp_opt is not None:
            min_fp, res = best_fp_opt
            options.append(
                {
                    "lever": "max_global_fp",
                    "requested": max_global_fp,
                    "minimal_feasible": min_fp,
                    "resulting_loss_cents": res["total_loss_cents"],
                    "resulting_tpr_spread": res["global_tpr_spread"],
                }
            )

    # Option 2: Binary search minimal feasible pairwise fairness delta at 0.005 precision
    if pairwise_fairness_delta < 1.0 and not any(v.startswith("SLICE_ECE_EXCEEDED") for v in violated):
        step_size = 0.005
        lo_s = int(round(pairwise_fairness_delta / step_size)) + 1
        hi_s = int(round(1.0 / step_size))
        best_delta_opt: tuple[float, dict[str, Any]] | None = None
        while lo_s <= hi_s:
            mid_s = (lo_s + hi_s) // 2
            cand_delta = round(min(1.0, mid_s * step_size), 3)
            probe = solve_merchant_policy_tool(
                max_global_fp=max_global_fp,
                pairwise_fairness_delta=cand_delta,
                max_fpr_override=max_fpr_override,
                region_abuse_multipliers=region_abuse_multipliers,
                slices_payload=source,
                data_dir=data_dir,
            )
            if probe["audit_status"] == "PASSED":
                best_delta_opt = (cand_delta, probe)
                hi_s = mid_s - 1
            else:
                lo_s = mid_s + 1
        if best_delta_opt is not None:
            min_delta, probe = best_delta_opt
            options.append(
                {
                    "lever": "pairwise_fairness_delta",
                    "requested": pairwise_fairness_delta,
                    "minimal_feasible": min_delta,
                    "resulting_loss_cents": probe["total_loss_cents"],
                    "resulting_total_fp": probe["total_fp"],
                }
            )

    # Option 3: Binary search minimal feasible max_fpr override if per-slice FPR blocks feasibility
    if any(v.startswith("SLICE_FPR_INFEASIBLE") for v in violated):
        start_fpr = float(max_fpr_override) if max_fpr_override is not None else 0.0
        lo_f = int(round(start_fpr * 100)) + 1
        hi_f = 100
        best_fpr_opt: tuple[float, dict[str, Any]] | None = None
        while lo_f <= hi_f:
            mid_f = (lo_f + hi_f) // 2
            cand_fpr = round(mid_f / 100.0, 2)
            probe = solve_merchant_policy_tool(
                max_global_fp=max_global_fp,
                pairwise_fairness_delta=pairwise_fairness_delta,
                max_fpr_override=cand_fpr,
                region_abuse_multipliers=region_abuse_multipliers,
                slices_payload=source,
                data_dir=data_dir,
            )
            if probe["audit_status"] == "PASSED":
                best_fpr_opt = (cand_fpr, probe)
                hi_f = mid_f - 1
            else:
                lo_f = mid_f + 1
        if best_fpr_opt is not None:
            min_fpr, probe = best_fpr_opt
            options.append(
                {
                    "lever": "max_fpr_override",
                    "requested": start_fpr,
                    "minimal_feasible": min_fpr,
                    "resulting_loss_cents": probe["total_loss_cents"],
                    "resulting_total_fp": probe["total_fp"],
                }
            )

    return {
        "status": "INFEASIBLE",
        "violated_constraints": violated,
        "relaxation_options": options,
    }


def build_fastmcp_server():
    """Create runnable FastMCP server when `mcp` package is installed."""
    from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

    mcp = FastMCP("causalbound-policy-solver")
    mcp.tool()(solve_merchant_policy_tool)
    mcp.tool()(diagnose_infeasibility_tool)
    return mcp


if __name__ == "__main__":
    build_fastmcp_server().run()
