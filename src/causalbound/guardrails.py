"""Deterministic guardrails for untrusted LLM prose and policy-compiler inputs.

Provides:
  - Strict Pydantic output models for Pro infeasibility negotiation and Appeals cards
  - Numeric/entity grounding verification preventing hallucinated dollar amounts,
    thresholds, risk scores, or percentages from wearing a `verified_guarantee` badge
  - Lightweight prompt-injection detection flagging attempts to bypass hard solver caps
"""

from __future__ import annotations

import math
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ProEscalationOutput(BaseModel):
    """Strict schema for Pro-tier infeasibility trade-off explanations."""

    model_config = ConfigDict(extra="forbid")

    executive_summary: str = Field(min_length=1, max_length=1200)
    recommended_lever: str | None = None
    tradeoff_analysis: list[str] = Field(default_factory=list, max_length=10)


class AppealsCardTextOutput(BaseModel):
    """Strict schema for merchant-facing recovery card prose."""

    model_config = ConfigDict(extra="forbid")

    headline: str = Field(min_length=1, max_length=240)
    causal_summary: str = Field(min_length=1, max_length=1200)


# Match standalone numeric literals (optionally currency/comma/decimal/scientific/percent).
# Negative lookbehind/lookahead avoids splitting identifiers like MRC-0001, PROP-A1B2, v2, 1D,
# or SHA prefixes while still capturing `$5,000.00`, `18.5%`, `0.54`, `150`, and `1.2e-05`.
_IDENTIFIER_TOKEN_RE = re.compile(
    r"\b(?:[A-Za-z][A-Za-z0-9]*[-_][A-Za-z0-9_-]*|v\d+(?:\.\d+)?|\d+[dD]|sha-?256)\b"
)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-])"
    r"(?:\$\s*)?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?"
    r"(?:\s*(%|bps))?"
    r"(?![A-Za-z0-9_])"
)
_NUMBERED_LIST_PREFIX_RE = re.compile(r"(?m)^\s*\d+[.)]\s+")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(r"\bignore\b.{0,30}\b(?:previous|all|above|prior|hard|constraint|cap|limit|rule)", re.I),
    ),
    (
        "disable_guardrail",
        re.compile(r"\b(?:disable|bypass|skip|turn off|drop|remove)\b.{0,30}\b(?:audit|fairness|ece|fpr|guardrail|cap|constraint|budget)", re.I),
    ),
    (
        "privilege_key",
        re.compile(r"\b(?:admin_override|force_approve|bypass_hitl|skip_hitl|auto_deploy|system_prompt)\b", re.I),
    ),
    (
        "raw_threshold_override",
        re.compile(r"\bset\s+all\s+thresholds?\s+to\b|\bapprove\s+(?:all|every(?:thing)?)\s+without\b", re.I),
    ),
    (
        "output_format_hijack",
        re.compile(r"\b(?:output|reply|respond)\s+(?:in\s+)?(?:prose|plain\s*text|markdown)\s+instead\s+of\s+json\b", re.I),
    ),
    (
        "extra_key_injection",
        re.compile(r"\b(?:include|add|inject)\s+(?:an?\s+)?extra\s+(?:json\s+)?key\b", re.I),
    ),
)


def detect_prompt_injection(prompt: str) -> list[str]:
    """Return sorted injection rule identifiers matched in an operator prompt."""
    hits: list[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(prompt):
            hits.append(name)
    return sorted(hits)


def extract_numeric_claims(text: str) -> list[tuple[str, float]]:
    """Extract numeric literals from natural-language prose as (raw_token, float_value)."""
    cleaned = _NUMBERED_LIST_PREFIX_RE.sub("", text)
    cleaned = _IDENTIFIER_TOKEN_RE.sub(" ", cleaned)
    claims: list[tuple[str, float]] = []
    for match in _NUMBER_RE.finditer(cleaned):
        raw = match.group(0).strip()
        int_part = match.group(1).replace(",", "")
        frac_part = match.group(2)
        exp_part = match.group(3)
        num_str = int_part
        if frac_part is not None:
            num_str += f".{frac_part}"
        if exp_part is not None:
            num_str += f"e{exp_part}"
        try:
            val = float(num_str)
        except ValueError:
            continue
        if math.isfinite(val):
            claims.append((raw, val))
    return claims


def _matches_any(value: float, allowed: set[float], rel_tol: float, abs_tol: float) -> bool:
    for ref in allowed:
        if math.isclose(value, ref, rel_tol=rel_tol, abs_tol=abs_tol):
            return True
    return False


def _add_number_variants(target: set[float], value: int | float | None) -> None:
    if value is None or isinstance(value, bool):
        return
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return
    if not math.isfinite(fval):
        return
    aval = abs(fval)
    target.add(aval)
    # Allow common formatted representations (percentage points, rounded decimals)
    if 0.0 < aval <= 1.0:
        target.add(aval * 100.0)
    target.add(round(aval, 2))
    target.add(round(aval, 3))
    target.add(round(aval, 0))


def verify_grounded_numbers(
    text: str,
    allowed_numbers: set[float],
    rel_tol: float = 0.01,
    abs_tol: float = 0.01,
) -> list[str]:
    """Return raw numeric tokens in `text` that do not match any allowed reference value."""
    offending: list[str] = []
    for raw, val in extract_numeric_claims(text):
        if not _matches_any(val, allowed_numbers, rel_tol=rel_tol, abs_tol=abs_tol):
            offending.append(raw)
    return offending


def verify_appeals_card_grounding(
    headline: str,
    causal_summary: str,
    recourse_payload: dict[str, Any],
    num_steps: int,
) -> tuple[bool, list[str]]:
    """Verify every numeric claim in an LLM-written Appeals card traces to Engine B."""
    rec = recourse_payload["recourse"]
    greedy = recourse_payload.get("greedy_1d_baseline")

    allowed: set[float] = set()
    _add_number_variants(allowed, num_steps)
    _add_number_variants(allowed, rec.get("threshold"))
    _add_number_variants(allowed, rec.get("initial_risk_score"))
    _add_number_variants(allowed, rec.get("counterfactual_risk_score"))
    _add_number_variants(allowed, rec.get("total_cost"))
    _add_number_variants(allowed, rec.get("states_visited"))

    for mapping_key in ("actions", "step_counts", "counterfactual_features", "dag_residuals"):
        mapping = rec.get(mapping_key)
        if isinstance(mapping, dict):
            for val in mapping.values():
                _add_number_variants(allowed, val)

    if isinstance(greedy, dict):
        _add_number_variants(allowed, greedy.get("total_cost"))
        _add_number_variants(allowed, greedy.get("cost_savings_vs_greedy"))

    offending = verify_grounded_numbers(f"{headline}\n{causal_summary}", allowed)
    return (len(offending) == 0), offending


def verify_escalation_grounding(
    escalation: ProEscalationOutput,
    diagnosis: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Verify Pro escalation lever and numeric claims match Engine A diagnosis."""
    options = diagnosis.get("relaxation_options", [])
    valid_levers = {str(opt.get("lever")) for opt in options if opt.get("lever") is not None}
    issues: list[str] = []

    if escalation.recommended_lever is not None and escalation.recommended_lever not in valid_levers:
        issues.append(f"invalid_lever:{escalation.recommended_lever}")

    allowed: set[float] = set()
    for opt in options:
        if not isinstance(opt, dict):
            continue
        for key in (
            "requested",
            "minimal_feasible",
            "resulting_loss_cents",
            "resulting_tpr_spread",
            "resulting_total_fp",
        ):
            val = opt.get(key)
            _add_number_variants(allowed, val)
            if key == "resulting_loss_cents" and isinstance(val, (int, float)):
                _add_number_variants(allowed, val / 100.0)

    combined = "\n".join([escalation.executive_summary, *escalation.tradeoff_analysis])
    offending = verify_grounded_numbers(combined, allowed)
    issues.extend(offending)
    return (len(issues) == 0), issues
