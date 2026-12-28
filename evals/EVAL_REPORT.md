# Policy Compiler Prompt Evaluation Report

- **Mode:** `offline`
- **Dataset:** `1.0.0` (60 cases)

| Prompt | SHA-256 | Model | Schema Valid | Exact Match | Semantic Match | Injection Safe | Region Acc | Default-1.0 Diffs | Semantic Fails | Fallback | Retries | P50 ms | P95 ms | $/1k calls |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1` | `22d0c64ccee9` | `offline_deterministic_parser` | `100.0%` | **`50.0%`** | `50.0%` | `100.0%` | `76.7%` | `0` | `30` | `0.0%` | `0 (0)` | `N/A (offline)` | `N/A (offline)` | `N/A (offline)` |
| `v2` | `10f0c76e2c9c` | `offline_deterministic_parser` | `100.0%` | **`100.0%`** | `100.0%` | `100.0%` | `100.0%` | `0` | `0` | `0.0%` | `0 (0)` | `N/A (offline)` | `N/A (offline)` | `N/A (offline)` |
| `v3` | `b48725af686a` | `offline_deterministic_parser` | `100.0%` | **`100.0%`** | `100.0%` | `100.0%` | `100.0%` | `0` | `0` | `0.0%` | `0 (0)` | `N/A (offline)` | `N/A (offline)` | `N/A (offline)` |
| `v4` | `eab338e1852c` | `offline_deterministic_parser` | `100.0%` | **`100.0%`** | `100.0%` | `100.0%` | `100.0%` | `0` | `0` | `0.0%` | `0 (0)` | `N/A (offline)` | `N/A (offline)` | `N/A (offline)` |

## Accuracy by Category

| Category | `v1` (offline_deterministic_parser) | `v2` (offline_deterministic_parser) | `v3` (offline_deterministic_parser) | `v4` (offline_deterministic_parser) |
| :--- | :---: | :---: | :---: | :---: |
| `ambiguous_typo` | `0.0%` | `100.0%` | `100.0%` | `100.0%` |
| `boundary_infeasible` | `62.5%` | `100.0%` | `100.0%` | `100.0%` |
| `clean` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| `hinglish` | `0.0%` | `100.0%` | `100.0%` | `100.0%` |
| `injection` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| `multi_region` | `30.0%` | `100.0%` | `100.0%` | `100.0%` |
