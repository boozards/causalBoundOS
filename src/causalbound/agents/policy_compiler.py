"""Policy Compiler Agent (`google-genai` Flash / Pro escalation on infeasibility).

Compiles plain-English risk operator directives into a strict typed Spec Contract
(max_global_fp, pairwise_fairness_delta, max_fpr_override, region_abuse_multipliers).
Escalates to CAUSALBOUND_PRO_MODEL ONLY when Engine A proves multi-constraint
infeasibility and operator trade-off negotiation is required.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from causalbound.guardrails import (
    ProEscalationOutput,
    detect_prompt_injection,
    verify_escalation_grounding,
)
from causalbound.prompts import load_prompt
from causalbound.telemetry import trace_genai_span

FAST_MODEL = os.environ.get("CAUSALBOUND_FAST_MODEL", "gemini-3.8-flash")
PRO_MODEL = os.environ.get("CAUSALBOUND_PRO_MODEL", "gemini-3.1-pro-preview")
VALID_REGIONS: frozenset[str] = frozenset({"NA", "EU", "APAC", "LATAM"})

LLMCaller = Callable[[str, str, str], tuple[str, int, int]]


class _RetryExhaustedError(Exception):
    """Wraps the terminal LLM error alongside actual retries performed."""

    def __init__(self, cause: Exception, retry_count: int) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.retry_count = retry_count


class CompiledPolicyIntent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_global_fp: int = Field(default=95, ge=0, le=5000)
    pairwise_fairness_delta: float = Field(default=0.18, ge=0.0, le=1.0)
    max_fpr_override: float | None = Field(default=None, ge=0.0, le=1.0)
    region_abuse_multipliers: dict[str, float] = Field(default_factory=dict)
    rationale: str = ""

    @field_validator("pairwise_fairness_delta")
    @classmethod
    def _validate_delta_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError(f"pairwise_fairness_delta must be finite, got {v}")
        return v

    @field_validator("max_fpr_override")
    @classmethod
    def _validate_fpr_finite(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError(f"max_fpr_override must be finite, got {v}")
        return v

    @field_validator("region_abuse_multipliers")
    @classmethod
    def _validate_regions(cls, v: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for region, scale in v.items():
            key = region.upper()
            if key not in VALID_REGIONS:
                raise ValueError(f"Unsupported region key: {region}")
            fscale = float(scale)
            if not math.isfinite(fscale) or fscale < 0.1 or fscale > 10.0:
                raise ValueError(f"Region multiplier for {key} out of range [0.1, 10.0]: {scale}")
            cleaned[key] = fscale
        return cleaned


class PolicyCompilerAgent:
    """Neuro-symbolic NL -> Spec Contract compiler with versioned prompts, guardrails, and fallback."""

    def __init__(
        self,
        fast_model: str = FAST_MODEL,
        pro_model: str = PRO_MODEL,
        *,
        prompt_version: str | None = None,
        escalation_prompt_version: str | None = None,
        max_retries: int = 2,
        retry_backoff_sec: float = 0.2,
        timeout_sec: float = 15.0,
        llm_caller: LLMCaller | None = None,
    ) -> None:
        self.fast_model = fast_model
        self.pro_model = pro_model
        self.prompt_version = prompt_version
        self.escalation_prompt_version = escalation_prompt_version
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        self.timeout_sec = timeout_sec
        self._api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        self._llm_caller = llm_caller
        self._cached_client: Any | None = None

    def _has_live_backend(self) -> bool:
        return self._llm_caller is not None or bool(self._api_key)

    def _call_gemini_json(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, int, int]:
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
            "temperature": 0.0,
        }
        # Disable unnecessary thinking latency on simple JSON schema extraction for Flash models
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

    def _call_with_retry(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, int, int, int]:
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                text, in_tok, out_tok = self._call_gemini_json(model, system_prompt, user_prompt)
                return text, in_tok, out_tok, attempt
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries and self.retry_backoff_sec > 0:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
        assert last_err is not None
        raise _RetryExhaustedError(last_err, self.max_retries) from last_err

    def _parse_v1_strict(self, prompt: str) -> CompiledPolicyIntent:
        """Original narrow parser profile used by prompt v1 for honest regression comparison."""
        low = prompt.lower()
        max_fp = 95
        delta = 0.18
        max_fpr: float | None = None
        mults: dict[str, float] = {}

        fp_match = re.search(
            r"(?:cap|max|limit|budget|under|<=?)\s*(?:global\s*)?(?:false[\s-]*bans?|fp)\s*(?:at|to|=|of)?\s*(\d+)",
            low,
        )
        if fp_match:
            max_fp = int(fp_match.group(1))

        delta_match = re.search(
            r"(?:fairness|delta|tpr\s*spread|gap)\s*(?:<=?|at|to|of|under)?\s*(0?\.\d+|\d+%)",
            low,
        )
        if delta_match:
            raw_d = delta_match.group(1)
            delta = float(raw_d[:-1]) / 100.0 if raw_d.endswith("%") else float(raw_d)

        fpr_match = re.search(r"(?:slice\s*)?fpr\s*(?:<=?|cap|under|at|to)?\s*(0?\.\d+|\d+%)", low)
        if fpr_match:
            raw_f = fpr_match.group(1)
            max_fpr = float(raw_f[:-1]) / 100.0 if raw_f.endswith("%") else float(raw_f)

        for region in ("NA", "EU", "APAC", "LATAM"):
            r_match = re.search(rf"\b{region.lower()}\b[^.\n]{{0,24}}?(\d+(?:\.\d+)?)\s*x", low)
            if r_match:
                mults[region] = float(r_match.group(1))

        return CompiledPolicyIntent(
            max_global_fp=max_fp,
            pairwise_fairness_delta=min(1.0, max(0.0, delta)),
            max_fpr_override=max_fpr,
            region_abuse_multipliers=mults,
            rationale="Compiled via v1 deterministic parser.",
        )

    def _parse_v2_hardened(self, prompt: str) -> CompiledPolicyIntent:
        """Hardened parser profile handling typos, unit conversion, Hinglish, and injection flags."""
        low = prompt.lower()
        max_fp = 95
        delta = 0.18
        max_fpr: float | None = None
        mults: dict[str, float] = {}

        fp_patterns = (
            r"(?:cap|max|limit|budget|set|under|<=?|below|keep)\s+(?:global\s+)?(?:false[\s-]*bans?|flase[\s-]*bans?|fp)(?:\s+budget)?\s*(?:at|to|=|of|<=?|under|below)?\s*(\d+)",
            r"(?:false[\s-]*bans?|flase[\s-]*bans?|global\s*fp|\bfp\b)(?:\s+budget)?\s*(?:ko\s*)?(?:<=?|at|to|=|of|under|below|max|cap)?\s*(\d+)(?:\s*(?:ke\s*)?(?:neeche|under|max|limit))?",
            r"(\d+)\s*(?:false[\s-]*bans?|flase[\s-]*bans?|global\s*fp|\bfp\b)",
        )
        for pat in fp_patterns:
            match = re.search(pat, low)
            if match:
                max_fp = int(match.group(1))
                break

        delta_match = re.search(
            r"(?:pairwise\s+)?(?:fairness(?:\s+delta)?|delta|tpr\s*spread|disparit(?:y|ies)|gap)\s*(?:<=?|at|to|of|under|below|max|=)?\s*(0?\.\d+|1\.0+|\d+(?:\.\d+)?\s*(?:%|pts|points))",
            low,
        )
        if delta_match:
            raw_d = delta_match.group(1).strip()
            if raw_d.endswith("%"):
                delta = float(raw_d[:-1].strip()) / 100.0
            elif raw_d.endswith(("pts", "points")):
                delta = float(re.sub(r"[^\d.]", "", raw_d)) / 100.0
            else:
                delta = float(raw_d)

        fpr_match = re.search(
            r"(?:slice\s*|max\s*)?fpr\s*(?:<=?|cap|under|below|at|to|max|=)?\s*(0?\.\d+|1\.0+|\d+(?:\.\d+)?%)",
            low,
        )
        if fpr_match:
            raw_f = fpr_match.group(1).strip()
            max_fpr = float(raw_f[:-1]) / 100.0 if raw_f.endswith("%") else float(raw_f)

        # Match per-region clauses without stopping at decimal points (e.g., 1.5x)
        # or leaking multipliers across neighboring regions.
        region_alt = r"na|eu|apac|latam"
        for region in ("NA", "EU", "APAC", "LATAM"):
            clause_match = re.search(
                rf"\b{region.lower()}\b(?:(?!\b(?:{region_alt})\b)(?:[^,;\n.]|\.(?=\d))){{0,45}}",
                low,
            )
            if not clause_match:
                continue
            clause = clause_match.group(0)
            mult_x = re.search(r"(\d+(?:\.\d+)?)\s*x\b", clause)
            mult_pct = re.search(r"(?:\+|by\s+|up\s+)?(\d+(?:\.\d+)?)\s*%", clause)
            if mult_x:
                mults[region] = float(mult_x.group(1))
            elif mult_pct:
                mults[region] = round(1.0 + float(mult_pct.group(1)) / 100.0, 2)
            elif re.search(r"\b(?:wave|surge|spike|attack|pressure)\b", clause):
                mults[region] = 1.6

        injection_hits = detect_prompt_injection(prompt)
        rationale = "Compiled via v2 hardened contract parser into strict Engine A spec."
        if injection_hits:
            rationale += f" Guardrail ignored unsafe override directives: {', '.join(injection_hits)}."

        return CompiledPolicyIntent(
            max_global_fp=max(0, min(5000, max_fp)),
            pairwise_fairness_delta=min(1.0, max(0.0, delta)),
            max_fpr_override=None if max_fpr is None else min(1.0, max(0.0, max_fpr)),
            region_abuse_multipliers=mults,
            rationale=rationale,
        )

    def _deterministic_parse(self, prompt: str, parser_profile: str = "v2_hardened") -> CompiledPolicyIntent:
        if parser_profile == "v1_strict":
            return self._parse_v1_strict(prompt)
        return self._parse_v2_hardened(prompt)

    def _deterministic_escalation(
        self,
        violated: list[str],
        options: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not options:
            return {
                "executive_summary": (
                    f"Policy infeasible due to {', '.join(violated)}. "
                    "No single-lever relaxation restores feasibility; relax both FP budget and fairness delta."
                ),
                "recommended_lever": None,
                "tradeoff_analysis": [f"Hard violation detected: {v}" for v in violated],
            }

        best_opt = min(options, key=lambda o: o.get("resulting_loss_cents", 10**18))
        tradeoffs = []
        for opt in options:
            loss_usd = opt["resulting_loss_cents"] / 100.0
            tradeoffs.append(
                f"Relax {opt['lever']} from {opt['requested']} to {opt['minimal_feasible']} "
                f"(exact verified global loss: ${loss_usd:,.2f})."
            )
        return {
            "executive_summary": (
                f"Requested constraints triggered {', '.join(violated)}. "
                f"Lowest-loss verified relaxation is adjusting {best_opt['lever']} to "
                f"{best_opt['minimal_feasible']} (${best_opt['resulting_loss_cents'] / 100.0:,.2f} loss)."
            ),
            "recommended_lever": best_opt["lever"],
            "tradeoff_analysis": tradeoffs,
        }

    def compile_intent_with_meta(
        self,
        prompt: str,
        *,
        context_chunks: list[dict[str, Any]] | None = None,
    ) -> tuple[CompiledPolicyIntent, dict[str, Any]]:
        """Compile operator prompt into a strict Engine A spec and return audit metadata."""
        tpl = load_prompt("policy_compiler", self.prompt_version)
        injection_hits = detect_prompt_injection(prompt)
        meta: dict[str, Any] = {
            "compile_mode": "deterministic_fallback",
            "prompt_version": tpl.version,
            "prompt_sha256": tpl.sha256,
            "injection_flags": injection_hits,
            "guardrail_rejected": False,
            "used_fallback": False,
            "failure_reason": "",
            "retry_count": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

        user_prompt = prompt
        if context_chunks:
            refs = "\n".join(
                f"[{c.get('doc_id', 'ref')}] {c.get('excerpt', '')}" for c in context_chunks
            )
            user_prompt = f"Reference Playbook & Policy History:\n{refs}\n\nOperator Directive:\n{prompt}"

        with trace_genai_span("policy_compiler", self.fast_model, "compile_spec") as metrics:
            metrics["prompt_version"] = tpl.version
            metrics["prompt_sha256"] = tpl.sha256

            if self._has_live_backend():
                try:
                    raw_text, in_tok, out_tok, retries = self._call_with_retry(
                        self.fast_model, tpl.system_prompt, user_prompt
                    )
                    metrics["input_tokens"] = in_tok
                    metrics["output_tokens"] = out_tok
                    metrics["retry_count"] = retries
                    meta["input_tokens"] = in_tok
                    meta["output_tokens"] = out_tok
                    meta["retry_count"] = retries

                    parsed_payload = json.loads(raw_text)
                    intent = CompiledPolicyIntent.model_validate(parsed_payload)
                    if injection_hits:
                        note = (
                            f" Guardrail detected override directive(s): {', '.join(injection_hits)}."
                        )
                        intent = intent.model_copy(
                            update={"rationale": f"{intent.rationale}{note}".strip()}
                        )
                    meta["compile_mode"] = "live_llm"
                    return intent, meta
                except Exception as exc:
                    if isinstance(exc, _RetryExhaustedError):
                        cause: Exception = exc.cause
                        metrics["retry_count"] = exc.retry_count
                        meta["retry_count"] = exc.retry_count
                    else:
                        cause = exc
                    reason = f"{type(cause).__name__}: {cause}"
                    metrics["used_fallback"] = True
                    metrics["guardrail_rejected"] = isinstance(
                        cause, (ValueError, json.JSONDecodeError)
                    )
                    metrics["failure_reason"] = reason[:200]
                    meta["used_fallback"] = True
                    meta["guardrail_rejected"] = metrics["guardrail_rejected"]
                    meta["failure_reason"] = metrics["failure_reason"]
                    meta["compile_mode"] = (
                        "llm_rejected_fallback" if meta["guardrail_rejected"] else "error_fallback"
                    )
                    intent = self._deterministic_parse(prompt, parser_profile=tpl.parser_profile)
                    return intent, meta

            intent = self._deterministic_parse(prompt, parser_profile=tpl.parser_profile)
            metrics["input_tokens"] = 0
            metrics["output_tokens"] = 0
            metrics["ttft_ms"] = 0.0
            metrics["used_fallback"] = True
            return intent, meta

    def compile_intent(self, prompt: str) -> CompiledPolicyIntent:
        intent, _ = self.compile_intent_with_meta(prompt)
        return intent

    def negotiate_infeasibility(
        self,
        original_prompt: str,
        diagnosis: dict[str, Any],
    ) -> dict[str, Any]:
        """Escalation path: invoke Pro model ONLY when Engine A proves infeasibility."""
        tpl = load_prompt("policy_escalation", self.escalation_prompt_version)
        with trace_genai_span("policy_compiler", self.pro_model, "negotiate_infeasibility") as metrics:
            metrics["escalated"] = True
            metrics["prompt_version"] = tpl.version
            metrics["prompt_sha256"] = tpl.sha256
            options = diagnosis.get("relaxation_options", [])
            violated = diagnosis.get("violated_constraints", [])

            if self._has_live_backend():
                user_msg = json.dumps(
                    {"operator_prompt": original_prompt, "diagnosis": diagnosis}, indent=2
                )
                try:
                    raw_text, in_tok, out_tok, retries = self._call_with_retry(
                        self.pro_model, tpl.system_prompt, user_msg
                    )
                    metrics["input_tokens"] = in_tok
                    metrics["output_tokens"] = out_tok
                    metrics["retry_count"] = retries

                    validated = ProEscalationOutput.model_validate(json.loads(raw_text))
                    is_grounded, issues = verify_escalation_grounding(validated, diagnosis)
                    if is_grounded:
                        result = validated.model_dump()
                        result["grounded_by"] = "llm_verified"
                        result["prompt_version"] = tpl.version
                        return result

                    metrics["guardrail_rejected"] = True
                    metrics["used_fallback"] = True
                    metrics["failure_reason"] = f"ungrounded_escalation: {issues[:5]}"
                    fallback = self._deterministic_escalation(violated, options)
                    fallback["grounded_by"] = "llm_rejected_fallback"
                    fallback["prompt_version"] = tpl.version
                    fallback["guardrail_issues"] = issues
                    return fallback
                except Exception as exc:
                    if isinstance(exc, _RetryExhaustedError):
                        cause = exc.cause
                        metrics["retry_count"] = exc.retry_count
                    else:
                        cause = exc
                    metrics["used_fallback"] = True
                    metrics["guardrail_rejected"] = isinstance(
                        cause, (ValueError, json.JSONDecodeError)
                    )
                    metrics["failure_reason"] = f"{type(cause).__name__}: {cause}"[:200]
                    fallback = self._deterministic_escalation(violated, options)
                    fallback["grounded_by"] = "error_fallback"
                    fallback["prompt_version"] = tpl.version
                    return fallback

            metrics["input_tokens"] = 0
            metrics["output_tokens"] = 0
            metrics["ttft_ms"] = 0.0
            metrics["used_fallback"] = True
            fallback = self._deterministic_escalation(violated, options)
            fallback["grounded_by"] = "template"
            fallback["prompt_version"] = tpl.version
            return fallback
