"""Metadata-filtered BM25 retriever over Risk Policy SOP playbooks & deployed ledger history.

Zero external vector-DB dependencies: chunks markdown playbooks by section header,
parses YAML-style frontmatter metadata (`doc_id`, `region`, `category`, `effective_date`),
and merges deployed `policy_ledger` entries as retrievable context chunks.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
def _default_playbooks_dir() -> Path:
    env_dir = os.environ.get("CAUSALBOUND_PLAYBOOKS_DIR")
    if env_dir:
        return Path(env_dir)
    repo_candidate = REPO_ROOT / "docs" / "playbooks"
    if repo_candidate.is_dir():
        return repo_candidate
    return Path.cwd() / "docs" / "playbooks"


DEFAULT_PLAYBOOKS_DIR = _default_playbooks_dir()

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip()] = val.strip()
    return meta, text[match.end() :]


@dataclass(frozen=True, slots=True)
class PlaybookChunk:
    doc_id: str
    section: str
    source_type: str  # "playbook" | "ledger"
    region: str
    category: str
    effective_date: str
    text: str


class PlaybookRetriever:
    """Lightweight BM25 + metadata-filter retriever for grounded policy context."""

    def __init__(self, playbooks_dir: Path | None = None) -> None:
        self.playbooks_dir = (playbooks_dir or DEFAULT_PLAYBOOKS_DIR).resolve()
        self._base_chunks = self._load_playbook_chunks()

    def _load_playbook_chunks(self) -> list[PlaybookChunk]:
        chunks: list[PlaybookChunk] = []
        if not self.playbooks_dir.is_dir():
            return chunks
        for md_path in sorted(self.playbooks_dir.glob("*.md")):
            raw = md_path.read_text(encoding="utf-8")
            meta, body = _parse_frontmatter(raw)
            doc_id = meta.get("doc_id", md_path.stem)
            region = meta.get("region", "GLOBAL").upper()
            category = meta.get("category", "general").lower()
            effective_date = meta.get("effective_date", "")

            current_section = "Overview"
            buffer: list[str] = []
            for line in body.splitlines():
                if line.startswith("## "):
                    if buffer:
                        text = "\n".join(buffer).strip()
                        if text:
                            chunks.append(
                                PlaybookChunk(
                                    doc_id=doc_id,
                                    section=current_section,
                                    source_type="playbook",
                                    region=region,
                                    category=category,
                                    effective_date=effective_date,
                                    text=text,
                                )
                            )
                        buffer = []
                    current_section = line[3:].strip()
                else:
                    buffer.append(line)
            if buffer:
                text = "\n".join(buffer).strip()
                if text:
                    chunks.append(
                        PlaybookChunk(
                            doc_id=doc_id,
                            section=current_section,
                            source_type="playbook",
                            region=region,
                            category=category,
                            effective_date=effective_date,
                            text=text,
                        )
                    )
        return chunks

    @staticmethod
    def _ledger_to_chunks(ledger_entries: list[dict[str, Any]]) -> list[PlaybookChunk]:
        chunks: list[PlaybookChunk] = []
        for entry in ledger_entries:
            spec = entry.get("compiled_spec", {}) or {}
            mults = spec.get("region_abuse_multipliers", {}) or {}
            region = next(iter(mults.keys()), "GLOBAL").upper() if mults else "GLOBAL"
            text = (
                f"Deployed policy v{entry['version']} ({entry['proposal_id']}) approved by "
                f"{entry['approved_by']}: max_global_fp={spec.get('max_global_fp')}, "
                f"delta={spec.get('pairwise_fairness_delta')}, "
                f"regions={mults}, total_fp={entry['total_fp']}, "
                f"loss_cents={entry['total_loss_cents']}."
            )
            chunks.append(
                PlaybookChunk(
                    doc_id=f"ledger_v{entry['version']}",
                    section="Deployed Policy Ledger",
                    source_type="ledger",
                    region=region,
                    category="ledger",
                    effective_date=str(entry.get("deployed_at_utc", ""))[:10],
                    text=text,
                )
            )
        return chunks

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        region: str | None = None,
        category: str | None = None,
        ledger_entries: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        corpus = list(self._base_chunks)
        if ledger_entries:
            corpus.extend(self._ledger_to_chunks(ledger_entries))

        # Apply strict metadata filters (GLOBAL docs apply across regions unless excluded)
        filtered: list[PlaybookChunk] = []
        reg_filter = region.upper() if region else None
        cat_filter = category.lower() if category else None
        for ch in corpus:
            if reg_filter and ch.region not in {reg_filter, "GLOBAL"}:
                continue
            if cat_filter and ch.category != cat_filter:
                continue
            filtered.append(ch)

        if not filtered:
            return []

        query_tokens = _tokenize(query)
        doc_tokens = [_tokenize(f"{c.doc_id} {c.section} {c.region} {c.category} {c.text}") for c in filtered]
        n_docs = len(doc_tokens)
        avg_dl = sum(len(dt) for dt in doc_tokens) / max(1, n_docs)

        df: Counter[str] = Counter()
        for dt in doc_tokens:
            for tok in set(dt):
                df[tok] += 1

        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, PlaybookChunk]] = []
        for ch, dt in zip(filtered, doc_tokens):
            tf = Counter(dt)
            dl = len(dt)
            score = 0.0
            for q in query_tokens:
                if q not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
                denom = tf[q] + k1 * (1.0 - b + b * dl / max(1.0, avg_dl))
                score += idf * (tf[q] * (k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((score, ch))

        scored.sort(key=lambda item: (-item[0], item[1].doc_id, item[1].section))
        return [
            {
                "doc_id": ch.doc_id,
                "section": ch.section,
                "source_type": ch.source_type,
                "region": ch.region,
                "category": ch.category,
                "effective_date": ch.effective_date,
                "score": round(score, 4),
                "excerpt": ch.text[:280],
            }
            for score, ch in scored[:top_k]
        ]
