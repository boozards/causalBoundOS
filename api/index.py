"""Vercel serverless entrypoint exposing the CausalBound FastAPI app."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("CAUSALBOUND_DATA_DIR", str(REPO_ROOT / "data"))
os.environ.setdefault("CAUSALBOUND_PROMPTS_DIR", str(REPO_ROOT / "prompts"))
os.environ.setdefault("CAUSALBOUND_PLAYBOOKS_DIR", str(REPO_ROOT / "docs" / "playbooks"))
os.environ.setdefault(
    "CAUSALBOUND_BENCHMARK_JSON", str(REPO_ROOT / "benchmarks" / "latest_report.json")
)
os.environ.setdefault(
    "CAUSALBOUND_EVAL_JSON", str(REPO_ROOT / "evals" / "latest_eval_report.json")
)
os.environ.setdefault(
    "CAUSALBOUND_RETRIEVAL_EVAL_JSON", str(REPO_ROOT / "evals" / "retrieval_eval_report.json")
)
os.environ.setdefault("CAUSALBOUND_SSE_MAX_SECONDS", "45")

from causalbound.api import app  # noqa: E402, F401
