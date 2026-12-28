"""Persistence layer for policy proposals, append-only policy ledger, and captured failures.

Supports:
  - PostgresPolicyStore (psycopg v3) when DATABASE_URL is configured
  - InMemoryPolicyStore fallback for offline unit tests and zero-infra local dev
"""

from __future__ import annotations

import copy
import json
import os
import threading
import uuid
from typing import Any, Protocol

from causalbound.telemetry import utc_now_iso

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS policy_proposals (
    proposal_id TEXT PRIMARY KEY,
    created_at_utc TIMESTAMPTZ NOT NULL,
    operator_prompt TEXT NOT NULL,
    compiled_spec JSONB NOT NULL,
    solver_result JSONB NOT NULL,
    status TEXT NOT NULL,
    escalation_analysis JSONB,
    prompt_version TEXT NOT NULL DEFAULT 'inline-v1',
    compile_mode TEXT NOT NULL DEFAULT 'deterministic_fallback',
    cited_sources JSONB NOT NULL DEFAULT '[]'::jsonb,
    approved_by TEXT,
    reviewer_notes TEXT NOT NULL DEFAULT '',
    deployed_at_utc TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS policy_ledger (
    version SERIAL PRIMARY KEY,
    proposal_id TEXT UNIQUE NOT NULL REFERENCES policy_proposals(proposal_id),
    deployed_at_utc TIMESTAMPTZ NOT NULL,
    approved_by TEXT NOT NULL,
    total_loss_cents BIGINT NOT NULL,
    total_fp INTEGER NOT NULL,
    global_tpr_spread DOUBLE PRECISION NOT NULL,
    selected_thresholds JSONB NOT NULL,
    compiled_spec JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS captured_failures (
    failure_id TEXT PRIMARY KEY,
    created_at_utc TIMESTAMPTZ NOT NULL,
    source TEXT NOT NULL,
    reference_id TEXT NOT NULL,
    input_payload JSONB NOT NULL,
    output_payload JSONB NOT NULL,
    failure_tag TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    promoted_to_eval BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE OR REPLACE FUNCTION forbid_policy_ledger_mutation()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'policy_ledger is append-only; % is forbidden', TG_OP;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_policy_ledger_append_only ON policy_ledger;
CREATE TRIGGER trg_policy_ledger_append_only
BEFORE UPDATE OR DELETE ON policy_ledger
FOR EACH ROW EXECUTE FUNCTION forbid_policy_ledger_mutation();
"""


class PolicyStore(Protocol):
    @property
    def backend_name(self) -> str: ...

    def save_proposal(self, record: dict[str, Any]) -> None: ...

    def get_proposal(self, proposal_id: str) -> dict[str, Any] | None: ...

    def list_proposals(self, limit: int = 50) -> list[dict[str, Any]]: ...

    def update_proposal_decision(
        self,
        proposal_id: str,
        *,
        status: str,
        approved_by: str,
        reviewer_notes: str = "",
        deployed_at_utc: str | None = None,
    ) -> dict[str, Any]: ...

    def append_ledger_entry(self, entry: dict[str, Any]) -> dict[str, Any]: ...

    def list_ledger(self) -> list[dict[str, Any]]: ...

    def record_failure(self, record: dict[str, Any]) -> dict[str, Any]: ...

    def list_failures(self, *, unpromoted_only: bool = False) -> list[dict[str, Any]]: ...

    def mark_failures_promoted(self, failure_ids: list[str]) -> int: ...


class InMemoryPolicyStore:
    """Thread-safe in-memory store mirroring PostgresPolicyStore contracts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proposals: dict[str, dict[str, Any]] = {}
        self._ledger: list[dict[str, Any]] = []
        self._failures: dict[str, dict[str, Any]] = {}

    @property
    def backend_name(self) -> str:
        return "memory"

    def save_proposal(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._proposals[record["proposal_id"]] = copy.deepcopy(record)

    def get_proposal(self, proposal_id: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._proposals.get(proposal_id)
            return copy.deepcopy(item) if item is not None else None

    def list_proposals(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(
                self._proposals.values(),
                key=lambda r: r["created_at_utc"],
                reverse=True,
            )[:limit]
            return copy.deepcopy(items)

    def update_proposal_decision(
        self,
        proposal_id: str,
        *,
        status: str,
        approved_by: str,
        reviewer_notes: str = "",
        deployed_at_utc: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if proposal_id not in self._proposals:
                raise KeyError(f"Unknown proposal_id: {proposal_id}")
            rec = self._proposals[proposal_id]
            rec["status"] = status
            rec["approved_by"] = approved_by
            rec["reviewer_notes"] = reviewer_notes
            rec["deployed_at_utc"] = deployed_at_utc
            return copy.deepcopy(rec)

    def append_ledger_entry(self, entry: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if any(row["proposal_id"] == entry["proposal_id"] for row in self._ledger):
                raise ValueError(f"Proposal {entry['proposal_id']} already exists in policy_ledger")
            stored = copy.deepcopy(entry)
            stored["version"] = len(self._ledger) + 1
            self._ledger.append(stored)
            return copy.deepcopy(stored)

    def list_ledger(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._ledger)

    def record_failure(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            stored = {
                "failure_id": record.get("failure_id") or f"FAIL-{uuid.uuid4().hex[:8].upper()}",
                "created_at_utc": record.get("created_at_utc") or utc_now_iso(),
                "source": str(record["source"]),
                "reference_id": str(record["reference_id"]),
                "input_payload": copy.deepcopy(record.get("input_payload", {})),
                "output_payload": copy.deepcopy(record.get("output_payload", {})),
                "failure_tag": str(record["failure_tag"]),
                "notes": str(record.get("notes", "")),
                "promoted_to_eval": bool(record.get("promoted_to_eval", False)),
            }
            self._failures[stored["failure_id"]] = stored
            return copy.deepcopy(stored)

    def list_failures(self, *, unpromoted_only: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._failures.values())
            if unpromoted_only:
                items = [f for f in items if not f["promoted_to_eval"]]
            items.sort(key=lambda r: r["created_at_utc"], reverse=True)
            return copy.deepcopy(items)

    def mark_failures_promoted(self, failure_ids: list[str]) -> int:
        with self._lock:
            count = 0
            for fid in failure_ids:
                if fid in self._failures and not self._failures[fid]["promoted_to_eval"]:
                    self._failures[fid]["promoted_to_eval"] = True
                    count += 1
            return count


def _iso_or_none(val: Any) -> str | None:
    if val is None:
        return None
    if hasattr(val, "isoformat"):
        text = val.isoformat()
        return text.replace("+00:00", "Z")
    return str(val)


class PostgresPolicyStore:
    """Append-only Postgres store powered by psycopg v3."""

    def __init__(self, database_url: str) -> None:
        import psycopg  # type: ignore[import-not-found]
        from psycopg.rows import dict_row  # type: ignore[import-not-found]

        normalized_url = (
            "postgresql://" + database_url[len("postgres://") :]
            if database_url.startswith("postgres://")
            else database_url
        )
        self._database_url = normalized_url
        self._psycopg = psycopg
        self._dict_row = dict_row
        self._init_schema()

    @property
    def backend_name(self) -> str:
        return "postgres"

    def _connect(self):
        return self._psycopg.connect(
            self._database_url,
            row_factory=self._dict_row,
            prepare_threshold=None,
        )

    def _init_schema(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(_SCHEMA_SQL)
            conn.commit()

    def _normalize_proposal(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "proposal_id": row["proposal_id"],
            "created_at_utc": _iso_or_none(row["created_at_utc"]),
            "operator_prompt": row["operator_prompt"],
            "compiled_spec": row["compiled_spec"],
            "solver_result": row["solver_result"],
            "status": row["status"],
            "escalation_analysis": row["escalation_analysis"],
            "prompt_version": row["prompt_version"],
            "compile_mode": row["compile_mode"],
            "cited_sources": row["cited_sources"] or [],
            "approved_by": row["approved_by"],
            "reviewer_notes": row["reviewer_notes"] or "",
            "deployed_at_utc": _iso_or_none(row["deployed_at_utc"]),
        }

    def save_proposal(self, record: dict[str, Any]) -> None:
        sql = """
        INSERT INTO policy_proposals (
            proposal_id, created_at_utc, operator_prompt, compiled_spec,
            solver_result, status, escalation_analysis, prompt_version,
            compile_mode, cited_sources, approved_by, reviewer_notes, deployed_at_utc
        ) VALUES (
            %(proposal_id)s, %(created_at_utc)s, %(operator_prompt)s, %(compiled_spec)s::jsonb,
            %(solver_result)s::jsonb, %(status)s, %(escalation_analysis)s::jsonb, %(prompt_version)s,
            %(compile_mode)s, %(cited_sources)s::jsonb, %(approved_by)s, %(reviewer_notes)s,
            %(deployed_at_utc)s
        )
        """
        params = {
            "proposal_id": record["proposal_id"],
            "created_at_utc": record["created_at_utc"],
            "operator_prompt": record["operator_prompt"],
            "compiled_spec": json.dumps(record["compiled_spec"]),
            "solver_result": json.dumps(record["solver_result"]),
            "status": record["status"],
            "escalation_analysis": json.dumps(record["escalation_analysis"])
            if record.get("escalation_analysis") is not None
            else None,
            "prompt_version": record.get("prompt_version", "inline-v1"),
            "compile_mode": record.get("compile_mode", "deterministic_fallback"),
            "cited_sources": json.dumps(record.get("cited_sources", [])),
            "approved_by": record.get("approved_by"),
            "reviewer_notes": record.get("reviewer_notes", ""),
            "deployed_at_utc": record.get("deployed_at_utc"),
        }
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
            conn.commit()

    def get_proposal(self, proposal_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM policy_proposals WHERE proposal_id = %s",
                    (proposal_id,),
                )
                row = cur.fetchone()
        return self._normalize_proposal(row) if row is not None else None

    def list_proposals(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM policy_proposals ORDER BY created_at_utc DESC LIMIT %s",
                    (int(limit),),
                )
                rows = cur.fetchall()
        return [self._normalize_proposal(r) for r in rows]

    def update_proposal_decision(
        self,
        proposal_id: str,
        *,
        status: str,
        approved_by: str,
        reviewer_notes: str = "",
        deployed_at_utc: str | None = None,
    ) -> dict[str, Any]:
        sql = """
        UPDATE policy_proposals
        SET status = %s,
            approved_by = %s,
            reviewer_notes = %s,
            deployed_at_utc = %s
        WHERE proposal_id = %s
        RETURNING *
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (status, approved_by, reviewer_notes, deployed_at_utc, proposal_id))
                row = cur.fetchone()
            conn.commit()
        if row is None:
            raise KeyError(f"Unknown proposal_id: {proposal_id}")
        return self._normalize_proposal(row)

    def append_ledger_entry(self, entry: dict[str, Any]) -> dict[str, Any]:
        sql = """
        INSERT INTO policy_ledger (
            proposal_id, deployed_at_utc, approved_by, total_loss_cents,
            total_fp, global_tpr_spread, selected_thresholds, compiled_spec
        ) VALUES (
            %(proposal_id)s, %(deployed_at_utc)s, %(approved_by)s, %(total_loss_cents)s,
            %(total_fp)s, %(global_tpr_spread)s, %(selected_thresholds)s::jsonb, %(compiled_spec)s::jsonb
        )
        RETURNING *
        """
        params = {
            "proposal_id": entry["proposal_id"],
            "deployed_at_utc": entry["deployed_at_utc"],
            "approved_by": entry["approved_by"],
            "total_loss_cents": int(entry["total_loss_cents"]),
            "total_fp": int(entry["total_fp"]),
            "global_tpr_spread": float(entry["global_tpr_spread"]),
            "selected_thresholds": json.dumps(entry["selected_thresholds"]),
            "compiled_spec": json.dumps(entry.get("compiled_spec", {})),
        }
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                row = cur.fetchone()
            conn.commit()
        return {
            "version": int(row["version"]),
            "proposal_id": row["proposal_id"],
            "deployed_at_utc": _iso_or_none(row["deployed_at_utc"]),
            "approved_by": row["approved_by"],
            "total_loss_cents": int(row["total_loss_cents"]),
            "total_fp": int(row["total_fp"]),
            "global_tpr_spread": float(row["global_tpr_spread"]),
            "selected_thresholds": row["selected_thresholds"],
            "compiled_spec": row["compiled_spec"] or {},
        }

    def list_ledger(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM policy_ledger ORDER BY version ASC")
                rows = cur.fetchall()
        return [
            {
                "version": int(r["version"]),
                "proposal_id": r["proposal_id"],
                "deployed_at_utc": _iso_or_none(r["deployed_at_utc"]),
                "approved_by": r["approved_by"],
                "total_loss_cents": int(r["total_loss_cents"]),
                "total_fp": int(r["total_fp"]),
                "global_tpr_spread": float(r["global_tpr_spread"]),
                "selected_thresholds": r["selected_thresholds"],
                "compiled_spec": r["compiled_spec"] or {},
            }
            for r in rows
        ]

    def record_failure(self, record: dict[str, Any]) -> dict[str, Any]:
        failure_id = record.get("failure_id") or f"FAIL-{uuid.uuid4().hex[:8].upper()}"
        created_at = record.get("created_at_utc") or utc_now_iso()
        sql = """
        INSERT INTO captured_failures (
            failure_id, created_at_utc, source, reference_id,
            input_payload, output_payload, failure_tag, notes, promoted_to_eval
        ) VALUES (
            %(failure_id)s, %(created_at_utc)s, %(source)s, %(reference_id)s,
            %(input_payload)s::jsonb, %(output_payload)s::jsonb, %(failure_tag)s,
            %(notes)s, %(promoted_to_eval)s
        )
        RETURNING *
        """
        params = {
            "failure_id": failure_id,
            "created_at_utc": created_at,
            "source": str(record["source"]),
            "reference_id": str(record["reference_id"]),
            "input_payload": json.dumps(record.get("input_payload", {})),
            "output_payload": json.dumps(record.get("output_payload", {})),
            "failure_tag": str(record["failure_tag"]),
            "notes": str(record.get("notes", "")),
            "promoted_to_eval": bool(record.get("promoted_to_eval", False)),
        }
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                row = cur.fetchone()
            conn.commit()
        return {
            "failure_id": row["failure_id"],
            "created_at_utc": _iso_or_none(row["created_at_utc"]),
            "source": row["source"],
            "reference_id": row["reference_id"],
            "input_payload": row["input_payload"],
            "output_payload": row["output_payload"],
            "failure_tag": row["failure_tag"],
            "notes": row["notes"],
            "promoted_to_eval": bool(row["promoted_to_eval"]),
        }

    def list_failures(self, *, unpromoted_only: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM captured_failures"
        if unpromoted_only:
            query += " WHERE promoted_to_eval = FALSE"
        query += " ORDER BY created_at_utc DESC"
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query)
                rows = cur.fetchall()
        return [
            {
                "failure_id": r["failure_id"],
                "created_at_utc": _iso_or_none(r["created_at_utc"]),
                "source": r["source"],
                "reference_id": r["reference_id"],
                "input_payload": r["input_payload"],
                "output_payload": r["output_payload"],
                "failure_tag": r["failure_tag"],
                "notes": r["notes"],
                "promoted_to_eval": bool(r["promoted_to_eval"]),
            }
            for r in rows
        ]

    def mark_failures_promoted(self, failure_ids: list[str]) -> int:
        if not failure_ids:
            return 0
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE captured_failures
                    SET promoted_to_eval = TRUE
                    WHERE failure_id = ANY(%s) AND promoted_to_eval = FALSE
                    """,
                    (failure_ids,),
                )
                updated = cur.rowcount or 0
            conn.commit()
        return int(updated)


def build_policy_store(database_url: str | None = None) -> PolicyStore:
    """Select PostgresPolicyStore when DATABASE_URL is set, otherwise InMemoryPolicyStore."""
    resolved = database_url if database_url is not None else os.environ.get("DATABASE_URL")
    if resolved and resolved.strip():
        return PostgresPolicyStore(resolved.strip())
    return InMemoryPolicyStore()
