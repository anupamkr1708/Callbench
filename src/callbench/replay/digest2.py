"""Logical and receipt digests for schema-2 runs (versions `logical_v2` / `receipt_v2`).

Legacy digests (`replay/digest.py`) are untouched. These views exclude only wall-clock noise
(`observed_ns`, timestamps, run ids in tenants) so that two runs of the same case are byte-identical.
The operation ledger is keyed by case, not by run, so run ids never leak into the view.
"""

from __future__ import annotations

import json
from typing import Any

from callbench.canonical import digest_of
from callbench.errors import ScorerError
from callbench.replay.digest import latest_attempts
from callbench.scoring.receipts2 import receipt_v2_case_digest
from callbench.storage import Store

LOGICAL_VERSION = "logical_v2"
RECEIPT_VERSION = "receipt_v2"


def logical_case_view_v2(store: Store, run_id: str, case_id: str, attempt: int) -> dict[str, Any]:
    tenant = f"{run_id}/{case_id}"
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
            "op_type": r["op_type"],
            "attempt": r["attempt"],
            "idempotency_key": r["idempotency_key"],
            "args_sha256": r["args_sha256"],
            "log": [
                [x["step"], x["state"], x["server_event_id"]]
                for x in store.query(
                    "SELECT step, state, server_event_id FROM operation_log WHERE tenant=?"
                    " AND operation_id=? ORDER BY step",
                    (tenant, r["operation_id"]),
                )
            ],
        }
        for r in store.query(
            "SELECT * FROM workflow_operations WHERE tenant=? ORDER BY op_index", (tenant,)
        )
    ]
    effects = [
        [r["effect_id"], r["effect_type"], r["operation_id"], r["payload_json"]]
        for r in store.query("SELECT * FROM effects WHERE tenant=? ORDER BY effect_id", (tenant,))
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
        "version": LOGICAL_VERSION,
        "case_sha256": case["case_sha256"],
        "label_sha256": case["label_sha256"],
        "attempt_status": att["status"],
        "events": events,
        "operations": operations,
        "effects": effects,
        "scores": scores,
    }


def logical_run_digest_v2(store: Store, run_id: str) -> str:
    latest = latest_attempts(store, run_id)
    per_case = {
        c: digest_of(logical_case_view_v2(store, run_id, c, a)) for c, a in sorted(latest.items())
    }
    return digest_of({"version": LOGICAL_VERSION, "cases": per_case})


def receipt_run_digest_v2(store: Store, run_id: str) -> str:
    latest = latest_attempts(store, run_id)
    cases = {
        str(r["case_id"])
        for r in store.query("SELECT case_id FROM cases WHERE run_id=?", (run_id,))
    }
    if not latest or set(latest) != cases:
        raise ScorerError("Missing or orphaned receipt evidence scope")
    try:
        per_case = {
            c: receipt_v2_case_digest(store, run_id, c, a) for c, a in sorted(latest.items())
        }
    except ValueError as exc:
        raise ScorerError(f"receipt_v2 evidence is invalid: {exc}") from exc
    return digest_of({"version": RECEIPT_VERSION, "cases": per_case})
