# CausalBound Benchmark: V1: Live Pure-LLM vs. V2 (CausalBound)

- **Mode:** `live_llm` (LLM latency/cost reported only in `--live` mode — zero synthetic estimates)
- **Model:** `gemini-3.1-flash-lite` | **V1 Live Errors:** `0` | **V2 Fallbacks:** `0`
- **Workload:** **25 coupled 16-slice policy scenarios** + **30 blocked merchant non-linear SCM recourse cases** (`2.20e7` discrete candidates/merchant)

| Metric | V1: Live Pure-LLM | V2: CausalBound (Neuro-Symbolic) |
| :--- | :---: | :---: |
| **Uniform Feasible V1 Scenarios** | `None / 25` | **`25 / 25`** |
| **Policy Hard Constraint Violation Rate** | `100.00%` | **`0.00%`** |
| **Recourse 1D Infeasibility Rate** | `0.00%` | **`0.00%`** |
| **Combined Constraint Violation Rate** | `45.45%` | **`0.00%`** |
| **Mean Recourse Cost Gap vs. Exact B&B** | `153.52%` | **`0.00%`** |
| **Recourse Cases Where B&B Beats 1D Greedy** | `0 / 30` | **`19 / 30`** (max `261.55` units) |
| **Exact Dollar Loss Saved (vs. Feasible V1)** | `$0.00` | **`$0.00`** |
| **Engine B States Visited / `2.20e7` Space** | `N/A (1D heuristic)` | **`6.88e-06`** |
| **P95 Policy Solver Latency (ms)** | `5623.0 ms` | **`1447.3 ms`** |
| **P95 Recourse Solver Latency (ms)** | `N/A` | **`271.7 ms`** |
| **Avg Cost per Policy Update ($)** | `$0.000600` | `$0.000339` |
