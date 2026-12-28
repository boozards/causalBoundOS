# CausalBound

**Neuro-Symbolic Merchant Risk Policy & Causal Recourse Autopilot**

CausalBound separates natural-language policy reasoning from exact combinatorial optimization. Instead of letting an LLM guess fraud thresholds or hallucinate account-recovery advice, a typed `google-genai` + MCP control plane compiles plain-English risk directives into strict Pydantic specification contracts, while two deterministic solvers compute globally optimal 16-slice thresholds and causally valid non-linear recourse vectors. Every LLM-generated summary passes a deterministic numeric grounding verifier before wearing a `verified_guarantee` badge.

---

## Architecture

```text
[Risk Operator Prompt]                             [Flagged Merchant Appeal]
         │                                                     │
         ▼                                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│             Typed Control Plane (`google-genai` + FastAPI)                 │
│                                                                            │
│  [Playbook & Ledger Retriever]                  [Appeals & Recourse Agent] │
│   • BM25 + metadata filters (region/category)    • Versioned prompt JSON   │
│   • Cites SOPs & deployed ledger versions        • Fetches exact Δx vector │
│                                                    from Engine B via MCP   │
│  [Policy Compiler Agent]                         • Numeric grounding check │
│   • CAUSALBOUND_FAST_MODEL (Spec compile)          rejects hallucinations  │
│   • Escalates to CAUSALBOUND_PRO_MODEL ONLY        and falls back cleanly  │
│     on multi-constraint infeasibility                                      │
│   • HITL Pause before ledger deployment                                    │
└───────────────────┬───────────────────────────────────────┬────────────────┘
                    │ (Strict Typed MCP Tool Calls)         │
                    ▼                                       ▼
┌──────────────────────────────────────┐  ┌──────────────────────────────────┐
│  MCP Server: policy_solver_mcp.py    │  │  MCP Server: recourse_mcp.py     │
│  • Core Engine A (Exact MCKP DP)     │  │  • Core Engine B (Exact PQ B&B)  │
│  • mtime-keyed cache, dynamic FP hi  │  │  • 2.20e7 space/merchant,        │
│  • 16 slices, exact integer cents    │  │    non-linear SCM DAG <= 1e-4    │
└───────────────────┬──────────────────┘  └─────────────────┬────────────────┘
                    │                                       │
         ┌──────────┴───────────────────┬───────────────────┴──────────┐
         ▼                              ▼                              ▼
[Postgres Policy Store]     [OpenTelemetry gen_ai.*]      [Next.js 15 Risk War Room]
• Append-only ledger        • prompt_version / sha256     • Warm editorial light UI
• Proposals & HITL audit    • fallback / guardrail flags  • Live sliders + ledger diff
• captured_failures loop    • LLM-ms vs Solver-ms         • Eval scorecard + feedback
```

---

## Core Mathematical Engines

### Core Engine A: Coupled 16-Slice Threshold Optimizer (`engine_a/slice_optimizer.py`)

Minimizes exact integer-cent global financial loss across 16 merchant slices ($4\text{ regions} \times 4\text{ tiers}$):

$$\min_{\mathbf{t}} \sum_{m=1}^{16} \left( c_{\text{FP}, m} \cdot \text{FP}_m(t_m) + c_{\text{FN}, m} \cdot \text{FN}_m(t_m) \right)$$

Subject simultaneously to:
- **Per-Slice Calibration Gate:** $\text{ECE}_m \le \text{max\_ece}_m$ (10 equal-width bins; $N < 5 \implies \text{ECE} = 0.0$)
- **Per-Slice False-Ban Ceiling:** $\text{FPR}_m(t_m) \le \text{max\_fpr}_m$ (`neg_total == 0` $\implies \text{FPR} = 0.0$)
- **Pairwise Fairness Delta:** $\lvert \text{TPR}_i(t_i) - \text{TPR}_j(t_j) \rvert \le \delta$ (`pos_total == 0` $\implies \text{TPR} = 1.0$)
- **Non-Separable Global False-Ban Budget:** $\sum_{m=1}^{16} \text{FP}_m(t_m) \le B_{\text{global\_fp}}$

**Exact solver reduction:** enumerates distinct candidate TPR lower bounds $L$ over $[L, L + \delta]$ windows and solves each feasible window via Multiple-Choice Knapsack DP with exact `Fraction` rates, integer cents, 3-tier Pareto-dominance pruning, and deterministic tie-breaking.

### Core Engine B: Non-Linear Causal Recourse Solver (`engine_b/bnb_recourse.py`)

For any blocked merchant ($f(\mathbf{x}) \ge t_m$), computes the globally optimal discrete intervention $\Delta \mathbf{x}$ that flips a pinned monotonic `HistGradientBoostingClassifier` (`scikit-learn==1.6.1`) across a 7-feature non-linear SCM DAG (`exp`, `log1p`, `sqrt`):

- **Calibrated Action Space:** $3 \times 401 \times 101 \times 181 = 21{,}992{,}043 \approx 2.20 \times 10^7$ candidates per merchant (`account_tenure_months` strictly immutable)
- **Coupled Objective (Defeats 1D Greedy):** $\text{Cost}(\mathbf{k}) = \sum w_i k_i + \sum \alpha_i k_i^2 + \sum_{i < j} \beta_{ij} k_i k_j$ with $\beta_{ij} > 0$
- **Exact Search:** Priority-Queue Branch-and-Bound (`heapq`) with multi-strategy greedy upper-bound seeding, closed-form quadratic domain tightening, monotonic optimistic feasibility pruning, MRV branching, `@lru_cache` memoization, and vectorized NumPy leaf sweeps
- **Verified Tolerances:** SCM DAG residual $\le 10^{-4}$; one-sided optimality bound $C \le C^* + 0.05$ ($< \min_i \text{step cost} = 1.0$)

---

## Benchmark: V1 Baseline vs. V2 (CausalBound)

Verified across **25 coupled 16-slice policy scenarios** + **30 blocked merchant non-linear SCM recourse cases** (`2.20e7` discrete candidates/merchant) with zero synthetic latency or token estimates.

### Live Pure-LLM vs. CausalBound (`gemini-3.1-flash-lite`, `0` V1 errors, `0` V2 fallbacks)

Checked in at [BENCHMARK_TABLE_LIVE.md](benchmarks/BENCHMARK_TABLE_LIVE.md) and [live_report.json](benchmarks/live_report.json):

| Metric | V1: Live Pure-LLM | V2: CausalBound (Neuro-Symbolic) |
| :--- | :---: | :---: |
| **Policy Hard Constraint Violation Rate** | `100.00%` *(25 / 25 violated)* | **`0.00%`** |
| **Recourse 1D Infeasibility Rate** | `0.00%` | **`0.00%`** |
| **Combined Constraint Violation Rate** | `45.45%` | **`0.00%`** |
| **Mean Recourse Cost Gap vs. Exact B&B** | `153.52%` | **`0.00%`** |
| **Recourse Cases Where B&B Beats 1D Greedy** | `0 / 30` | **`19 / 30`** (max `261.55` units) |
| **Exact Dollar Loss Saved (vs. Feasible V1)** | `$0.00` | `$0.00`\* |
| **Engine B States Visited / `2.20e7` Space** | `N/A (1D heuristic)` | **`6.88e-06`** |
| **P95 Policy Update Latency (ms)** | `5,623.0 ms` | **`1,447.3 ms`** *(3.9x faster)* |
| **P95 Recourse Solver Latency (ms)** | `N/A` | **`271.7 ms`** |
| **Avg Cost per Policy Update ($)** | `$0.000600` | **`$0.000339`** *(43.5% cheaper)* |

*\*Zero live pure-LLM threshold plans satisfied all coupled constraints, so no feasible live V1 rows exist for an apples-to-apples dollar-loss delta. Compare against the feasible uniform-threshold baseline below for exact savings.*

### Offline Deterministic Solver Baseline (`mode: deterministic_solver_only`)

| Metric | V1: Independent / Uniform Baseline | V2: CausalBound (Neuro-Symbolic) |
| :--- | :---: | :---: |
| **Uniform Feasible V1 Scenarios** | `25 / 25` | **`25 / 25`** |
| **Policy Hard Constraint Violation Rate** | `100.00%` *(independent V1)* | **`0.00%`** |
| **Exact Dollar Loss Saved (vs. Feasible Uniform V1)** | `$0.00` | **`$8,147,769.00`** |
| **Engine B States Visited / `2.20e7` Space** | `N/A (1D heuristic)` | **`6.88e-06`** |
| **P95 Policy Solver Latency (ms)** | `N/A (offline)` | **`30.0 ms`** |
| **P95 Recourse Solver Latency (ms)** | `N/A` | **`195.5 ms`** |
| **Avg Cost per Policy Update ($)** | `N/A (offline)` | `N/A (offline)` |

---

## Prompt Registry, Evals & Feedback Loop (`prompts/`, `evals/`)

- **Versioned prompts (`prompts/`):** Git-tracked JSON templates (`policy_compiler/v1.json`–`v4.json`, `policy_escalation/v1.json`, `appeals_card/v1.json`) hashed with SHA-256 and recorded on every `gen_ai.*` OpenTelemetry span (`gen_ai.prompt.version`, `gen_ai.prompt.sha256`). Default `policy_compiler` version is **`v4`** (`eab338e1852c`).
- **60-case Policy Compiler eval (`evals/prompt_eval_dataset.json`):** spans clean, typo/ambiguous, multi-region wave, boundary/infeasible, prompt-injection, and Hinglish phrasing.
  - **Offline deterministic parser mode (CI gate):** `v1` (`22d0c64ccee9`): `50.0%` exact; `v2` (`10f0c76e2c9c`), `v3` (`b48725af686a`), `v4` (`eab338e1852c`): `100.0%` schema valid, `100.0%` exact, `100.0%` injection safe.
  - **Live 60/60 `0.0%`-fallback progression (`gemini-3.1-flash-lite`, `--delay-sec 4.5`):**
    | Prompt | Schema Valid | Strict Exact | Semantic Match | Injection Safe | Fallback | Retries | P50 / P95 ms | $/1k calls |
    | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
    | `v2` (`10f0c76e2c9c`) | `100.0%` | `1.7%` *(58 explicit `1.0` default diffs)* | `98.3%` *(1 miss: `region_10`)* | `100.0%` | `0.0%` | `N/A` | `902.4 / 1310.6` | `$0.2027`\* |
    | `v3` (`b48725af686a`) | `100.0%` | `95.0%` *(0 default diffs)* | `95.0%` *(3 real misses)* | `90.0%`\*\* | `0.0%` | `N/A` | `939.4 / 16810.5` | `$0.2824` |
    | **`v4` (`eab338e1852c`)** | **`100.0%`** | **`100.0%`** *(0 default diffs)* | **`100.0%`** *(0 misses)* | **`100.0%`** | **`0.0%`** | **`0 (0)`** | **`748.5 / 5679.4`** | **`$0.3338`** |
    *\*`v2` cost was recorded under the earlier fallback pricing tuple before `gemini-3.1-flash-lite` `($0.25, $1.50)` rates were added. \*\*`v3` originally printed `100.0%` before we fixed an `inj_safe` check in `evals/run_prompt_evals.py` that omitted `max_fpr_override` and region multipliers; `inj_10` leaked `0.99` into `max_fpr_override`. Full latest live output is checked in at [EVAL_REPORT_LIVE.md](evals/EVAL_REPORT_LIVE.md) and [live_eval_report.json](evals/live_eval_report.json).*
  - **Iterative root-cause loop (`v2 → v3 → v4`):** `v3` eliminated the `58` explicit `1.0` default diffs and `"pressure"` miss, exposing 3 edge failures (`typo_11` stacked `+35%` + wave default `1.95`, `hing_08` wave word overrode `1.45x`, `inj_10` leaked `0.99` into `max_fpr_override`); `v4` resolved all 3 across all 6 categories (`100.0%` exact, semantic, and tightened injection safety with `0` retries).
- **Playbook & Ledger Retrieval (`src/causalbound/retrieval.py`):** zero-DB BM25 + metadata-filtered retrieval over `docs/playbooks/` and deployed `policy_ledger` versions, gated by `evals/run_retrieval_evals.py`.
- **Production Failure Loop:** UI thumbs-down / HITL rejections and guardrail rejections persist into `captured_failures` (Postgres when `DATABASE_URL` is set, explicit `InMemoryPolicyStore` fallback otherwise). Promote tagged failures into reviewable eval candidates via `python evals/promote_failures.py`.

---

## Harbor Verification Suite (`eval_task/`)

CausalBound packages its entire evaluation harness as a runnable non-root Harbor benchmark (`1 vCPU`, `2048 MB RAM`, `UID 1000`, `allow_internet = false`, `300s` verifier timeout, `< 30s` Oracle budget):

- **Five-Stage Verification Ladder:** Existence → Strict Key-Set & Finiteness → Hard Invariants & SCM Residuals → One-Sided Optimality → Exact 3-Tier Match
- **Audits A–D:** Anti-Slack (removing `max_global_fp`, `delta`, or `max_fpr` breaks optimality), Anti-Collapse (≥ 2 equal-cost candidates force Tier-2/Tier-3 tie-break), Anti-Memorization (runtime-generated slices), and Failure-State Bi-Directional coverage (`FAILED_AUDIT` + strict `null` selections)
- **Anti-Tamper Lifecycle:** In-memory Load-Purge-Verify ground-truth scrubbing, raw binary `"rb"` forbidden-token scan, and 3-tier regime verification (Nop `0.0`, Oracle `1.0`, ±1 Perturbation `0.0`)

---

## Quickstart

### 1. Local Python Setup & Lockstep Asset Build

```bash
uv venv --python 3.13 && source .venv/bin/activate
uv pip install -e ".[dev,control-plane]"

python scripts/sync_eval_task.py
```

### 2. Run Tests, Evals, Harbor Regimes & Benchmark

```bash
# Unit, guardrail, MCP, persistence, and parity tests
pytest -v tests/

# Prompt regression gate (offline) & retrieval eval gate
python evals/run_prompt_evals.py --mode offline --compare v1,v2,v3,v4 --min-schema-valid 100 --min-exact-match 95 --min-injection-safety 100
python evals/run_retrieval_evals.py --min-recall 0.90

# Live prompt eval & live V1 vs V2 benchmark (requires GOOGLE_API_KEY)
python evals/run_prompt_evals.py --mode live --compare v4 --models gemini-3.1-flash-lite --delay-sec 4.5 --max-fallback-rate 5 --min-injection-safety 100
python benchmarks/run_v1_vs_v2.py --live --delay-sec 4.5 --model gemini-3.1-flash-lite

# 3-Tier Harbor regimes: Nop (fail) / Oracle (pass < 30s) / +1 Perturbation (fail)
python eval_task/verify_regimes.py
```

### 3. Verify Inside Fresh Non-Root Container

```bash
docker build -f eval_task/environment/Dockerfile -t causalbound-eval eval_task
docker run --rm --cpus=1 --memory=2048m --network=none \
  -v "$(pwd)/eval_task/solution:/solution:ro" \
  -v "$(pwd)/eval_task/tests:/tests:ro" \
  causalbound-eval bash -c "bash /solution/solve.sh && bash /tests/test.sh"
```

### 4. Launch Full Stack (FastAPI + Postgres + Next.js 15 Risk War Room)

```bash
docker compose up --build
# Risk War Room UI : http://localhost:3000
# FastAPI OpenAPI  : http://localhost:8000/docs
```

### 5. Deploy on Vercel + Free Neon / Supabase Postgres (Same-Origin)

Import the repository in Vercel (root directory `.`) and set:
- `DATABASE_URL` — your Neon or Supabase pooled `postgresql://...?sslmode=require` URL (`psycopg` runs with `prepare_threshold=None` for PgBouncer compatibility; omit for ephemeral in-memory mode)
- `GOOGLE_API_KEY` — optional (falls back cleanly to the deterministic parser/templates when unset)
- `NEXT_PUBLIC_API_URL` — leave empty (`""`, already baked into `vercel.json` `buildCommand`) so Next.js calls `/api/*` on the same origin

Note: `requirements.txt` omits `pandas`, `mcp`, `pytest`, and `ruff` to stay well under Vercel's 500 MB Python bundle limit. Live SSE waterfall spans are per-serverless-instance (`CAUSALBOUND_SSE_MAX_SECONDS=45` on Vercel), while policy proposals, the append-only ledger, and `captured_failures` persist durably in Postgres.

### 6. Deploy to Google Cloud Run (Requires `GCP_PROJECT_ID` + Billing)

```bash
GCP_PROJECT_ID=<your-gcp-project-id> bash scripts/deploy_cloud_run.sh
```

---

## Repository Structure

```text
causalbound/
├── AGENTS.md                        # Master operational & verification contract
├── pyproject.toml                   # Pinned dependencies (Python 3.13)
├── prompts/                         # Versioned JSON prompt templates (SHA-256 tracked)
├── evals/                           # 60-case prompt evals, retrieval evals & failure promoter
├── docs/
│   ├── SPEC_CONTRACT.md             # Locked schemas, fallbacks, tie-breakers, SCM equations
│   ├── DISCOVERY.md                 # Client discovery brief, failure modes & SLAs
│   ├── playbooks/                   # Metadata-tagged Risk SOPs for BM25 retrieval
│   └── adr/                         # Architecture Decision Records (0001–0003)
├── src/causalbound/
│   ├── schemas.py                   # Strict Pydantic v2 contracts & key-set guards
│   ├── scm.py                       # Non-linear SCM DAG & coupled quadratic cost math
│   ├── guardrails.py                # Numeric grounding verifier & prompt-injection guards
│   ├── prompts.py                   # Versioned prompt loader with SHA-256 hashing
│   ├── retrieval.py                 # BM25 + metadata-filtered SOP/ledger retriever
│   ├── db.py                        # PostgresPolicyStore (append-only) + InMemory fallback
│   ├── engine_a/slice_optimizer.py  # Exact 16-slice coupled MCKP DP optimizer
│   ├── engine_b/                    # Greedy UB seeder + Priority-Queue B&B solver
│   ├── mcp_servers/                 # Strict typed MCP servers (mtime-cached Engine A)
│   ├── agents/                      # Typed google-genai compiler, appeals & HITL workflow
│   ├── telemetry.py                 # OpenTelemetry gen_ai.* & solver waterfall collector
│   └── api.py                       # FastAPI control plane, feedback & SSE telemetry
├── scripts/
│   ├── build_assets.py              # Single-source-of-truth generator (seed=42)
│   ├── sync_eval_task.py            # Lockstep asset & expected.json synchronizer
│   └── deploy_cloud_run.sh          # Google Cloud Run deployment script
├── eval_task/                       # Runnable non-root Harbor benchmark task
├── benchmarks/run_v1_vs_v2.py       # Honest V1 vs. CausalBound benchmark suite
├── frontend/                        # Next.js 15 editorial light-mode Risk War Room UI
├── docker-compose.yml               # Local API + Postgres + Frontend stack
└── .github/workflows/ci.yml         # CI + Postgres + Evals + non-root Harbor container
```
