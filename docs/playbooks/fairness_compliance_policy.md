---
doc_id: sop_fairness_compliance
region: GLOBAL
category: fairness
effective_date: 2026-11-01
---

## Pairwise TPR Fairness Standard

All 16 merchant slices (`NA`, `EU`, `APAC`, `LATAM` across `micro`, `smb`, `mid_market`, `enterprise`) must satisfy `|TPR_i - TPR_j| <= delta` simultaneously before policy deployment.

## Calibration Gate Requirements

Every slice must pass `ECE <= max_ece` across 10 equal-width bins prior to threshold optimization. Slices with fewer than 5 samples fall back to `ECE = 0.0` per `SPEC_CONTRACT.md`.

## Audit Failure Rule

Never silently relax `pairwise_fairness_delta` or `max_fpr` to force a deployment. Any infeasible policy must return `FAILED_AUDIT` with strictly `null` thresholds and require explicit reviewer sign-off after re-running the solver with adjusted bounds.
