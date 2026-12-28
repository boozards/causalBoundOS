"""Appeals & Recourse Agent (`google-genai` Flash + numeric grounding guardrail).

Never invents account-recovery advice: translates the exact verified Engine B
intervention vector and SCM DAG residuals into a plain-language merchant recovery card.
Every LLM-authored headline/summary is checked against Engine B's numeric facts before
receiving `verified_guarantee: True`.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from typing import Any

from causalbound.guardrails import AppealsCardTextOutput, verify_appeals_card_grounding
from causalbound.prompts import load_prompt
from causalbound.telemetry import trace_genai_span

FAST_MODEL = os.environ.get("CAUSALBOUND_FAST_MODEL", "gemini-3.8-flash")
LLMCaller = Callable[[str, str, str], tuple[str, int, int]]


class _RetryExhaustedError(Exception):
    """Wraps the terminal LLM error alongside actual retries performed."""

    def __init__(self, cause: Exception, retry_count: int) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.retry_count = retry_count


class AppealsRecourseAgent:
    """Translates exact Engine B counterfactuals into grounded merchant recovery cards."""

    def __init__(
        self,
        model_name: str = FAST_MODEL,
        *,
        prompt_version: str | None = None,
        max_retries: int = 2,
        retry_backoff_sec: float = 0.2,
        timeout_sec: float = 15.0,
        llm_caller: LLMCaller | None = None,
    ) -> None:
        self.model_name = model_name
        self.prompt_version = prompt_version
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        self.timeout_sec = timeout_sec
        self._api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        self._llm_caller = llm_caller
        self._cached_client: Any | None = None

    def _has_live_backend(self) -> bool:
        return self._llm_caller is not None or bool(self._api_key)

    def _call_gemini_json(self, model: str, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        if self._llm_caller is not None:
            return self._llm_caller(model, system_prompt, user_prompt)

        from google import genai  # type: ignore[import-not-found]
        from google.genai import types  # type: ignore[import-not-found]

        if self._cached_client is None:
            self._cached_client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=int(self.timeout_sec * 1000)),
            )
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "response_mime_type": "application/json",
            "temperature": 0.1,
        }
        if "flash" in model.lower() and hasattr(types, "ThinkingConfig"):
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

        resp = self._cached_client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        text = resp.text or "{}"
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or len(user_prompt.split()) * 2)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or len(text.split()) * 2)
        return text, in_tok, out_tok

    def _call_with_retry(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int, int]:
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                text, in_tok, out_tok = self._call_gemini_json(
                    self.model_name, system_prompt, user_prompt
                )
                return text, in_tok, out_tok, attempt
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries and self.retry_backoff_sec > 0:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
        assert last_err is not None
        raise _RetryExhaustedError(last_err, self.max_retries) from last_err

    @staticmethod
    def _build_template_copy(
        rec: dict[str, Any],
        steps_human: list[str],
        greedy: dict[str, Any] | None,
    ) -> tuple[str, str]:
        headline = (
            f"Verified {len(steps_human)}-Step Recovery Path "
            f"(Risk {rec['initial_risk_score']:.3f} -> {rec['counterfactual_risk_score']:.3f})"
        )
        cf = rec["counterfactual_features"]
        savings_note = ""
        if greedy and greedy.get("cost_savings_vs_greedy") is not None and greedy["cost_savings_vs_greedy"] > 0:
            savings_note = (
                f" Coupled optimization saved {greedy['cost_savings_vs_greedy']:.2f} cost units "
                "compared to single-lever 1D recourse."
            )
        elif greedy and not greedy.get("feasible"):
            savings_note = " Single-lever 1D recourse is infeasible for this account."
        causal_summary = (
            f"Executing these steps lowers effective risk ratio to {cf['effective_risk_ratio']:.3f} "
            f"and raises liquidity coverage to {cf['liquidity_coverage_index']:.3f}, clearing the "
            f"{rec['threshold']:.2f} slice threshold at globally optimal cost {rec['total_cost']:.2f}."
            + savings_note
        )
        return headline, causal_summary

    def explain_recourse(self, recourse_payload: dict[str, Any]) -> dict[str, Any]:
        rec = recourse_payload["recourse"]
        greedy = recourse_payload.get("greedy_1d_baseline")
        tpl = load_prompt("appeals_card", self.prompt_version)

        with trace_genai_span("appeals_agent", self.model_name, "draft_recovery_card") as metrics:
            metrics["prompt_version"] = tpl.version
            metrics["prompt_sha256"] = tpl.sha256
            status = rec["audit_status"]
            if status == "FAILED_AUDIT":
                metrics["used_fallback"] = True
                return {
                    "merchant_id": rec["merchant_id"],
                    "headline": "Automated Recourse Unavailable — Escalated to Risk Officer",
                    "action_steps": [],
                    "causal_summary": (
                        f"No feasible intervention within policy bounds reduces risk score "
                        f"({rec['initial_risk_score']:.3f}) below slice threshold ({rec['threshold']:.2f})."
                    ),
                    "verified_guarantee": False,
                    "grounded_by": "template",
                    "prompt_version": tpl.version,
                }

            if status == "ALREADY_APPROVED":
                metrics["used_fallback"] = True
                return {
                    "merchant_id": rec["merchant_id"],
                    "headline": "Account Already Within Approved Risk Threshold",
                    "action_steps": ["No changes required; account clears current slice threshold."],
                    "causal_summary": (
                        f"Current risk score ({rec['initial_risk_score']:.3f}) is already below "
                        f"threshold ({rec['threshold']:.2f})."
                    ),
                    "verified_guarantee": True,
                    "grounded_by": "template",
                    "prompt_version": tpl.version,
                }

            actions = rec["actions"]
            steps_human: list[str] = []
            if actions["kyc_tier_delta"] > 0:
                steps_human.append(
                    f"Complete KYC verification upgrade (+{actions['kyc_tier_delta']} tier "
                    f"to Tier {rec['counterfactual_features']['kyc_tier']})."
                )
            if actions["reserve_deposit_usd_delta"] > 0:
                steps_human.append(
                    f"Post an additional ${actions['reserve_deposit_usd_delta']:,.0f} rolling reserve "
                    f"(new reserve: ${rec['counterfactual_features']['reserve_deposit_usd']:,.0f})."
                )
            if actions["dispute_reduction_bps"] > 0:
                steps_human.append(
                    f"Reduce dispute rate by {actions['dispute_reduction_bps']} bps "
                    f"(target: {rec['counterfactual_features']['dispute_rate_bps']:.0f} bps)."
                )
            if actions["settlement_hold_days_delta"] > 0:
                steps_human.append(
                    f"Accept +{actions['settlement_hold_days_delta']} settlement hold days "
                    f"(total hold: {rec['counterfactual_features']['settlement_hold_days']} days)."
                )

            tpl_headline, tpl_summary = self._build_template_copy(rec, steps_human, greedy)
            grounded_by = "template"
            headline = tpl_headline
            causal_summary = tpl_summary
            guardrail_issues: list[str] = []

            if self._has_live_backend():
                user_prompt = json.dumps(
                    {
                        "merchant_id": rec["merchant_id"],
                        "initial_risk_score": rec["initial_risk_score"],
                        "counterfactual_risk_score": rec["counterfactual_risk_score"],
                        "threshold": rec["threshold"],
                        "steps": steps_human,
                        "total_cost": rec["total_cost"],
                        "counterfactual_features": rec["counterfactual_features"],
                        "greedy_savings": greedy.get("cost_savings_vs_greedy") if greedy else None,
                    },
                    indent=2,
                )
                try:
                    raw_text, in_tok, out_tok, retries = self._call_with_retry(
                        tpl.system_prompt, user_prompt
                    )
                    metrics["input_tokens"] = in_tok
                    metrics["output_tokens"] = out_tok
                    metrics["retry_count"] = retries

                    parsed = AppealsCardTextOutput.model_validate(json.loads(raw_text))
                    is_grounded, offending = verify_appeals_card_grounding(
                        parsed.headline,
                        parsed.causal_summary,
                        recourse_payload,
                        num_steps=len(steps_human),
                    )
                    if is_grounded:
                        headline = parsed.headline
                        causal_summary = parsed.causal_summary
                        grounded_by = "llm_verified"
                    else:
                        guardrail_issues = offending
                        grounded_by = "llm_rejected_fallback"
                        metrics["guardrail_rejected"] = True
                        metrics["used_fallback"] = True
                        metrics["failure_reason"] = f"ungrounded_numbers: {offending[:5]}"
                except Exception as exc:
                    if isinstance(exc, _RetryExhaustedError):
                        cause: Exception = exc.cause
                        metrics["retry_count"] = exc.retry_count
                    else:
                        cause = exc
                    grounded_by = "error_fallback"
                    metrics["used_fallback"] = True
                    metrics["guardrail_rejected"] = isinstance(
                        cause, (ValueError, json.JSONDecodeError)
                    )
                    metrics["failure_reason"] = f"{type(cause).__name__}: {cause}"[:200]
            else:
                metrics["used_fallback"] = True

            card: dict[str, Any] = {
                "merchant_id": rec["merchant_id"],
                "headline": headline,
                "action_steps": steps_human,
                "causal_summary": causal_summary,
                "verified_guarantee": True,
                "grounded_by": grounded_by,
                "prompt_version": tpl.version,
                "dag_residuals": rec["dag_residuals"],
            }
            if guardrail_issues:
                card["guardrail_issues"] = guardrail_issues
            return card
