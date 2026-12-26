---
doc_id: sop_latam_fraud_waves
region: LATAM
category: fraud_wave
effective_date: 2026-10-15
---

## Trigger Criteria

Activate LATAM wave posture whenever chargeback velocity exceeds baseline by 1.4x or cross-border card-testing alerts spike across `LATAM_micro` and `LATAM_smb`.

## Recommended Policy Levers

- Scale `LATAM` false-negative loss multiplier to `1.5x`–`1.8x` rather than raising global `max_global_fp` unconditionally.
- Hold global false-ban budget between `88` and `96` during peak weeks to cap manual appeal volume.
- Maintain pairwise fairness `delta <= 0.18` so tighter `LATAM` screening does not drift disproportionately relative to `NA` and `EU` cohorts.

## Escalation Protocol

If Engine A returns `FAILED_AUDIT` under a LATAM wave, escalate only verified single-lever relaxation options returned by `diagnose_infeasibility_tool` and pause for HITL approval.
