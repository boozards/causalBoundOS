# CausalBound Benchmark: V1: Independent / Uniform Baseline vs. V2 (CausalBound)

- **Mode:** `deterministic_solver_only` (LLM latency/cost reported only in `--live` mode — zero synthetic estimates)
- **Model:** `N/A (offline)` | **V1 Live Errors:** `0` | **V2 Fallbacks:** `0`
- **Workload:** **25 coupled 16-slice policy scenarios** + **30 blocked merchant non-linear SCM recourse cases** (`2.20e7` discrete candidates/merchant)

| Metric | V1: Independent / Uniform Baseline | V2: CausalBound (Neuro-Symbolic) |
| :--- | :---: | :---: |
| **Uniform Feasible V1 Scenarios** | `25 / 25` | **`25 / 25`** |
| **Policy Hard Constraint Violation Rate** | `100.00%` | **`0.00%`** |
| **Recourse 1D Infeasibility Rate** | `0.00%` | **`0.00%`** |
| **Combined Constraint Violation Rate** | `45.45%` | **`0.00%`** |
| **Mean Recourse Cost Gap vs. Exact B&B** | `153.52%` | **`0.00%`** |
| **Recourse Cases Where B&B Beats 1D Greedy** | `0 / 30` | **`19 / 30`** (max `261.55` units) |
| **Exact Dollar Loss Saved (vs. Feasible V1)** | `$0.00` | **`$8,147,769.00`** |
| **Engine B States Visited / `2.20e7` Space** | `N/A (1D heuristic)` | **`6.88e-06`** |
| **P95 Policy Solver Latency (ms)** | `N/A (offline)` | **`30.0 ms`** |
| **P95 Recourse Solver Latency (ms)** | `N/A` | **`195.5 ms`** |
| **Avg Cost per Policy Update ($)** | `N/A (offline)` | `N/A (offline)` |
