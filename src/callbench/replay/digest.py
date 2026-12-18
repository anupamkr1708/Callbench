"""Logical-output digests. Exclude wall clocks, monotonic stamps, paths, hardware and run ids."""

from __future__ import annotations

import json
from typing import Any

from callbench.canonical import digest_of
from callbench.errors import ScorerError
from callbench.scoring.receipts import VERSION, receipt_case_digest
from callbench.storage import Store


def logical_case_view(store: Store, run_id: str, case_id: str, attempt: int) -> dict[str, Any]:
    tenant = f"{run_id}/{case_id}/{attempt}"
    case = store.query_one(
        "SELECT case_sha256, label_sha256 FROM cases WHERE run_id=? AND case_id=?",
        (run_id, case_id),
    )
    att = store.query_one(
        "SELECT status FROM attempts WHERE run_id=? AND case_id=? AND attempt=?",
        (run_id, case_id, attempt),
    )
    if case is None or att is None:
        raise ScorerError(f"Missing case or attempt for {case_id}")
    events = [
        {
            "seq": r["seq"],
            "turn_id": r["turn_id"],
            "type": r["event_type"],
            "t_ms": r["logical_time_ms"],
            "schema": r["payload_schema"],
            "payload": json.loads(r["payload_json"]),
            "parents": json.loads(r["causal_parent_ids"]),
        }
        for r in store.query(
            "SELECT * FROM events WHERE run_id=? AND case_id=? AND attempt=? ORDER BY seq",
            (run_id, case_id, attempt),
        )
    ]
    operations = [
        {
            "operation_id": r["operation_id"],
            "idempotency_key": r["idempotency_key"],
            "args_sha256": r["args_sha256"],
            "committed": r["committed"],
        }
        for r in store.query(
            "SELECT * FROM tool_operations WHERE tenant=? ORDER BY op_index", (tenant,)
        )
    ]
    bookings = [
        {"booking_id": r["booking_id"], "slot_utc": r["slot_utc"], "seq": r["server_event_id"]}
        for r in store.query(
            "SELECT * FROM bookings WHERE tenant=? ORDER BY server_event_id", (tenant,)
        )
    ]
    scores = [
        {
            "metric_id": r["metric_id"],
            "num": r["numerator"],
            "den": r["denominator"],
            "status": r["status"],
            "reason": r["reason"],
            "evidence": json.loads(r["evidence_event_ids"]),
            "scorer_version": r["scorer_version"],
        }
        for r in store.query(
            "SELECT * FROM scores WHERE run_id=? AND case_id=? AND attempt=? ORDER BY metric_id",
            (run_id, case_id, attempt),
        )
    ]
    return {
        "case_sha256": case["case_sha256"],
        "label_sha256": case["label_sha256"],
        "attempt_status": att["status"],
        "events": events,
        "operations": operations,
        "bookings": bookings,
        "scores": scores,
    }


def logical_case_digest(store: Store, run_id: str, case_id: str, attempt: int) -> str:
    return digest_of(logical_case_view(store, run_id, case_id, attempt))


def latest_attempts(store: Store, run_id: str) -> dict[str, int]:
    rows = store.query(
        "SELECT case_id, MAX(attempt) AS a FROM attempts WHERE run_id=? GROUP BY case_id", (run_id,)
    )
    return {str(r["case_id"]): int(r["a"]) for r in rows}


def receipt_run_digest(store: Store, run_id: str) -> str:
    latest = latest_attempts(store, run_id)
    rows = store.query("SELECT case_id FROM cases WHERE run_id=?", (run_id,))
    cases = {r["case_id"] for r in rows}
    if not latest or set(latest) != cases:
        raise ScorerError("Missing or orphaned receipt evidence scope")
    by_case = {
        case: receipt_case_digest(store, run_id, case, attempt)
        for case, attempt in sorted(latest.items())
    }
    return digest_of({"version": VERSION, "cases": by_case})


def logical_run_digest(store: Store, run_id: str) -> str:
    per_case = {
        case_id: logical_case_digest(store, run_id, case_id, attempt)
        for case_id, attempt in sorted(latest_attempts(store, run_id).items())
    }
    return digest_of(per_case)
