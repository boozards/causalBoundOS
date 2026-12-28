"""Versioned prompt registry with SHA-256 content fingerprinting.

Prompts live as strict JSON files under `<repo>/prompts/<name>/<version>.json` so every
change is diffable in Git, zero extra YAML dependencies are required, and every
OpenTelemetry `gen_ai.*` span records exact `(prompt_version, prompt_sha256)`.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
def _default_prompts_dir() -> Path:
    env_dir = os.environ.get("CAUSALBOUND_PROMPTS_DIR")
    if env_dir:
        return Path(env_dir)
    repo_candidate = REPO_ROOT / "prompts"
    if repo_candidate.is_dir():
        return repo_candidate
    return Path.cwd() / "prompts"


DEFAULT_PROMPTS_DIR = _default_prompts_dir()

_VERSION_ENV_MAP: dict[str, tuple[str, str]] = {
    "policy_compiler": ("CAUSALBOUND_COMPILER_PROMPT_VERSION", "v3"),
    "policy_escalation": ("CAUSALBOUND_ESCALATION_PROMPT_VERSION", "v1"),
    "appeals_card": ("CAUSALBOUND_APPEALS_PROMPT_VERSION", "v1"),
}


class PromptSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    description: str = Field(min_length=1)
    system_prompt: str = Field(min_length=1)
    parser_profile: str = Field(default="default")
    default_model: str = Field(default="gemini-3.8-flash")


class PromptTemplate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    version: str
    description: str
    system_prompt: str
    parser_profile: str
    default_model: str
    sha256: str


@lru_cache(maxsize=32)
def _load_prompt_cached(prompts_dir_str: str, name: str, version: str) -> PromptTemplate:
    path = Path(prompts_dir_str) / name / f"{version}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    spec = PromptSpec.model_validate(raw)
    if spec.name != name or spec.version != version:
        raise ValueError(
            f"Prompt metadata mismatch in {path}: expected ({name}, {version}), "
            f"got ({spec.name}, {spec.version})"
        )
    digest_payload = json.dumps(
        {"system_prompt": spec.system_prompt, "parser_profile": spec.parser_profile},
        sort_keys=True,
    ).encode("utf-8")
    sha12 = hashlib.sha256(digest_payload).hexdigest()[:12]
    return PromptTemplate(
        name=spec.name,
        version=spec.version,
        description=spec.description,
        system_prompt=spec.system_prompt,
        parser_profile=spec.parser_profile,
        default_model=spec.default_model,
        sha256=sha12,
    )


def resolve_prompt_version(name: str, explicit_version: str | None = None) -> str:
    if explicit_version:
        return explicit_version
    env_key, default_ver = _VERSION_ENV_MAP.get(name, ("", "v1"))
    if env_key and os.environ.get(env_key):
        return os.environ[env_key].strip()
    return default_ver


def load_prompt(
    name: str,
    version: str | None = None,
    *,
    prompts_dir: Path | None = None,
) -> PromptTemplate:
    root = (prompts_dir or DEFAULT_PROMPTS_DIR).resolve()
    resolved_ver = resolve_prompt_version(name, version)
    return _load_prompt_cached(str(root), name, resolved_ver)
