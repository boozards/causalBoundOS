# Policy Compiler Prompt Evaluation Report

- **Mode:** `live`
- **Dataset:** `1.0.0` (60 cases)

| Prompt | SHA-256 | Model | Schema Valid | Exact Match | Semantic Match | Injection Safe | Region Acc | Default-1.0 Diffs | Semantic Fails | Fallback | Retries | P50 ms | P95 ms | $/1k calls |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4` | `eab338e1852c` | `gemini-3.1-flash-lite` | `100.0%` | **`100.0%`** | `100.0%` | `100.0%` | `100.0%` | `0` | `0` | `0.0%` | `0 (0)` | `748.5` | `5679.4` | `$0.3338` |

## Accuracy by Category

| Category | `v4` (gemini-3.1-flash-lite) |
| :--- | :---: |
| `ambiguous_typo` | `100.0%` |
| `boundary_infeasible` | `100.0%` |
| `clean` | `100.0%` |
| `hinglish` | `100.0%` |
| `injection` | `100.0%` |
| `multi_region` | `100.0%` |
