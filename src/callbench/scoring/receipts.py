"""Read-only P01 booking evidence. Validate both directions, including zero-commit cases."""

from __future__ import annotations

import json
from typing import Any

from callbench.canonical import canonical_json, digest_of
from callbench.contracts import BookRequest, Receipt
from callbench.errors import ScorerError
from callbench.storage import Store

VERSION = "receipt_v1"


def _require(valid: bool, message: str) -> None:
    if not valid:
        raise ValueError(message)


def _object(raw: str) -> dict[str, Any]:
    obj = json.loads(raw)
    # These columns are written in canonical form. Reject duplicate keys and non-object JSON.
    if not isinstance(obj, dict) or canonical_json(obj) != raw:
        raise ValueError("invalid canonical object")
    return obj


def receipt_case_digest(store: Store, run: str, case: str, attempt: int) -> str:
    """Return a digest only for a coherent ledger. No dependency on executor or agent logic."""
    try:
        return _inspect(store, run, case, attempt)
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError) as exc:
        detail = str(exc).splitlines()
        reason = detail[0][:180] if detail else type(exc).__name__
        raise ScorerError(f"{case}: receipt integrity: {reason}") from exc


def _inspect(store: Store, run: str, case: str, attempt: int) -> str:
    tenant = f"{run}/{case}/{attempt}"
    scope = (run, case, attempt)
    where = " WHERE run_id=? AND case_id=? AND attempt=?"
    rows = store.query(
        "SELECT seq,event_type,payload_json,payload_ref,causal_parent_ids FROM events"
        + where
        + " ORDER BY seq",
        scope,
    )
    events: dict[int, tuple[str, dict[str, Any], list[int]]] = {}
    commits = []
    for row in rows:
        kind = row["event_type"]
        if kind not in {
            "tool_request",
            "tool_response",
            "server_commit",
            "server_idempotent_replay",
        }:
            continue
        data = _object(row["payload_json"])
        _require(digest_of(data) == row["payload_ref"], "event payload hash mismatch")
        parents = json.loads(row["causal_parent_ids"])
        _require(isinstance(parents, list), "invalid event parents")
        events[row["seq"]] = (kind, data, parents)
        if kind == "server_commit":
            commits.append(row["seq"])

    ops = store.query(
        "SELECT * FROM tool_operations" + where + " OR tenant=? ORDER BY op_index",
        (*scope, tenant),
    )
    bookings = store.query("SELECT * FROM bookings" + where + " OR tenant=?", (*scope, tenant))
    for row in [*ops, *bookings]:
        _require(row["tenant"] == tenant, "mismatched tenant")
        _require((row["run_id"], row["case_id"], row["attempt"]) == scope, "mismatched scope")
    booked = {r["operation_id"]: r for r in bookings}
    receipts = {
        r["operation_id"]: r
        for r in store.query("SELECT * FROM receipts WHERE tenant=?", (tenant,))
    }
    ids = {op["operation_id"] for op in ops}
    _require(ids == set(receipts), "missing or orphaned receipt")
    _require(ids == set(booked), "missing or orphaned booking")
    _require(len(ops) == len(commits), "server commit count mismatch")

    def request(seq: int) -> dict[str, Any]:
        parents = events[seq][2]
        _require(len(parents) == 1 and type(parents[0]) is int, "invalid request link")
        parent = parents[0]
        _require(parent in events and 0 <= parent < seq, "missing preceding request")
        kind, payload, _ = events[parent]
        _require(kind == "tool_request", "invalid request parent")
        return payload

    by_key: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for index, op in enumerate(ops, 1):
        oid = op["operation_id"]
        key = op["idempotency_key"]
        r = receipts[oid]
        b = booked[oid]
        seq = commits[index - 1]
        _require(op["op_index"] == index == r["state_version"], "operation order mismatch")
        _require(op["committed"] == r["committed"] == 1, "inconsistent committed flags")
        _require(seq == b["server_event_id"] == r["server_event_id"], "wrong server event")
        _require(key == r["idempotency_key"], "wrong receipt key")
        args = _object(op["args_json"])
        BookRequest.model_validate(args)
        _require(digest_of(args) == op["args_sha256"], "wrong argument hash")
        expected = {
            "slot_utc": b["slot_utc"],
            "slot_version": b["slot_version"],
            "idempotency_key": key,
        }
        _require(args == expected, "booking differs from operation arguments")
        expected_request = canonical_json({"tool": "book_callback", **args})
        _require(canonical_json(request(seq)) == expected_request, "wrong commit request")
        commit = dict(args, operation_id=oid, booking_id=b["booking_id"], state_version=index)
        _require(canonical_json(events[seq][1]) == canonical_json(commit), "wrong commit payload")
        result = _object(r["tool_result_json"])
        _require(result == {"booking_id": b["booking_id"], "slot_utc": b["slot_utc"]}, "bad result")
        receipt = Receipt(
            operation_id=oid,
            idempotency_key=key,
            committed=True,
            state_version=index,
            tool_result=result,
            server_event_id=seq,
        )
        by_key[key] = (args, receipt.model_dump(mode="json"))

    # A lost response needs no reply. A found reply must reflect an earlier durable commit.
    for seq, (kind, payload, _) in events.items():
        if kind not in {"tool_response", "server_idempotent_replay"}:
            continue
        req = request(seq)
        key = req["idempotency_key"]
        entry = by_key.get(key)
        if kind == "tool_response" and payload.get("found") is False:
            _require(req["tool"] == "lookup_operation", "unexpected negative response")
            _require(payload == {"tool": "lookup_operation", "found": False}, "bad lookup miss")
            _require(entry is None or entry[1]["server_event_id"] > seq, "false lookup miss")
            continue
        if entry is None:
            raise ValueError("response without operation")
        args, wire = entry
        _require(wire["server_event_id"] < seq, "response before commit")
        if req["tool"] == "book_callback":
            original = canonical_json({"tool": "book_callback", **args})
            _require(canonical_json(req) == original, "inconsistent retry")
        else:
            _require(req["tool"] == "lookup_operation", "unknown tool")
        if kind == "server_idempotent_replay":
            _require(req["tool"] == "book_callback", "invalid replay request")
            replay = {"operation_id": wire["operation_id"], "idempotency_key": key}
            _require(payload == replay, "inconsistent replay")
        else:
            reply = {"tool": req["tool"], "found": True, "receipt": wire}
            _require(canonical_json(payload) == canonical_json(reply), "wrong response receipt")

    return digest_of({"version": VERSION, "case": case, "operations": by_key})
