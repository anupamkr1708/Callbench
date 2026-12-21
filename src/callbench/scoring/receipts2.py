"""Independent verifier for the schema-2 typed operation ledger (`receipt_v2`).

Reads ONLY persisted evidence: operations, operation log, effects, receipts, quote book, snapshots and
the trace. It never trusts what an agent said, never imports agent-side code, and verifies every link in
both directions: event <-> operation <-> log <-> effect <-> receipt <-> snapshot delta.

`op_type` is an explicit discriminator. An unknown type, a type/effect mismatch or a receipt shape that
does not belong to its type is invalid evidence (the caller turns problems into ERROR, never PASS).
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from callbench.canonical import canonical_json, digest_of
from callbench.contracts2 import BookRequestV2, RefreshRequest, TransferRequest
from callbench.storage import Store

EFFECT_FOR = {
    "callback.book": "booking",
    "quote.refresh": "quote_issue",
    "handoff.transfer": "handoff",
}
ARGS_MODEL: dict[str, Any] = {
    "callback.book": BookRequestV2,
    "quote.refresh": RefreshRequest,
    "handoff.transfer": TransferRequest,
}
QUOTE_FIELDS = (
    "quote_id", "account_id", "amount_minor", "currency", "valid_from_utc", "expires_at_utc",
    "disclosure_id", "disclosure_version", "scope", "note",
)  # fmt: skip


def quote_hash(fields: dict[str, Any]) -> str:
    return digest_of({k: fields.get(k) for k in QUOTE_FIELDS})


def _events(store: Store, run_id: str, case_id: str) -> dict[tuple[int, int], dict[str, Any]]:
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for r in store.query(
        "SELECT attempt, seq, event_type, payload_json FROM events WHERE run_id=? AND case_id=?",
        (run_id, case_id),
    ):
        out[(int(r["attempt"]), int(r["seq"]))] = {
            "type": r["event_type"],
            "p": json.loads(r["payload_json"]),
        }
    return out


def verify_ledger(
    store: Store, run_id: str, case_id: str, attempt: int
) -> tuple[list[str], list[dict[str, Any]]]:
    """Return (problems, canonical operation records). Empty problems means the ledger is coherent."""
    tenant = f"{run_id}/{case_id}"
    problems: list[str] = []
    ev = _events(store, run_id, case_id)
    ops = store.query(
        "SELECT * FROM workflow_operations WHERE tenant=? ORDER BY op_index", (tenant,)
    )
    records: list[dict[str, Any]] = []
    seen_commit_events: set[tuple[int, int]] = set()
    effect_numbers: dict[str, int] = {}
    keys: set[str] = set()
    for i, op in enumerate(ops, start=1):
        oid, otype, a_op = str(op["operation_id"]), str(op["op_type"]), int(op["attempt"])
        where = f"operation {oid}"
        if otype not in EFFECT_FOR:
            problems.append(f"{where}: unknown op_type {otype!r}")
            continue
        if int(op["op_index"]) != i or oid != f"op-{i}":
            problems.append(f"{where}: operation index is not contiguous")
        if a_op > attempt:
            problems.append(f"{where}: created by a later attempt than the one being scored")
        if str(op["idempotency_key"]) in keys:
            problems.append(f"{where}: duplicate idempotency key")
        keys.add(str(op["idempotency_key"]))
        try:
            args = (
                ARGS_MODEL[otype]
                .model_validate(json.loads(op["args_json"]))
                .model_dump(mode="json")
            )
        except (ValidationError, ValueError):
            problems.append(f"{where}: arguments do not match the {otype} schema")
            continue
        if canonical_json(args) != op["args_json"] or digest_of(args) != op["args_sha256"]:
            problems.append(f"{where}: argument digest does not match")
        log = store.query(
            "SELECT * FROM operation_log WHERE tenant=? AND operation_id=? ORDER BY step",
            (tenant, oid),
        )
        states = [str(r["state"]) for r in log]
        if [int(r["step"]) for r in log] != list(range(1, len(log) + 1)) or not log:
            problems.append(f"{where}: operation log steps are not contiguous")
            continue
        allowed = {
            "callback.book": [["committed"]],
            "quote.refresh": [["committed"], ["failed"]],
            "handoff.transfer": [
                ["queued"],
                ["queued", "committed"],
                ["queued", "failed"],
                ["queued", "cancelled"],
            ],
        }[otype]
        if states not in allowed:
            problems.append(f"{where}: illegal state sequence {states}")
        final = states[-1]
        if final == "queued":
            problems.append(f"{where}: left queued at the end of the attempt")
        effects = store.query(
            "SELECT * FROM effects WHERE tenant=? AND operation_id=?", (tenant, oid)
        )
        if final == "committed":
            if len(effects) != 1 or effects[0]["effect_type"] != EFFECT_FOR[otype]:
                problems.append(
                    f"{where}: committed operation needs exactly one {EFFECT_FOR[otype]} effect"
                )
                continue
            etype = EFFECT_FOR[otype]
            effect_numbers[etype] = effect_numbers.get(etype, 0) + 1
            payload = json.loads(effects[0]["payload_json"])
            if otype == "callback.book" and payload != {
                "slot_utc": args["slot_utc"],
                "slot_version": args["slot_version"],
            }:
                problems.append(f"{where}: booking effect disagrees with the request")
            if (
                effects[0]["effect_id"]
                != {"booking": "bk", "quote_issue": "qi", "handoff": "ho"}[etype]
                + f"-{effect_numbers[etype]}"
            ):
                problems.append(f"{where}: effect id is not sequential")
        elif effects:
            problems.append(f"{where}: {final} operation must have no effect")
        # server events (in the attempt that created each log step)
        commit_row = next(
            (r for r in log if r["state"] in {"committed", "failed", "cancelled"}), None
        )
        created = ev.get((a_op, int(op["created_event_id"])))
        if created is None:
            problems.append(f"{where}: creation event missing")
        elif otype == "handoff.transfer" or (otype == "quote.refresh" and final == "failed"):
            if created["type"] != "server_state_change" or created["p"].get("to") not in {
                "queued",
                "failed",
            }:
                problems.append(f"{where}: creation event has the wrong type")
        elif created["type"] != "server_commit" or created["p"].get("operation_id") != oid:
            problems.append(f"{where}: creation event is not the matching server_commit")
        for r in log:
            hit: tuple[int, int] | None = None
            for (att, seq), cand in ev.items():
                if (
                    seq == int(r["server_event_id"])
                    and att <= attempt
                    and cand["type"] in {"server_commit", "server_state_change"}
                    and cand["p"].get("operation_id") == oid
                ):
                    if (cand["type"] == "server_commit") == (r["state"] == "committed") or (
                        cand["p"].get("to") == r["state"]
                    ):
                        hit = (att, seq)
                        break
            if hit is None:
                problems.append(
                    f"{where}: no server event backs log step {r['step']} ({r['state']})"
                )
            else:
                seen_commit_events.add(hit)
        # receipt
        rec = store.query_one(
            "SELECT * FROM workflow_receipts WHERE tenant=? AND operation_id=?", (tenant, oid)
        )
        receipt: dict[str, Any] | None = None
        if commit_row is not None:
            if rec is None:
                problems.append(f"{where}: final state has no receipt")
            else:
                receipt = json.loads(rec["receipt_json"])
                if (
                    digest_of(receipt) != rec["receipt_sha256"]
                    or canonical_json(receipt) != rec["receipt_json"]
                ):
                    problems.append(f"{where}: receipt digest does not match")
                want_version = (
                    effect_numbers.get(EFFECT_FOR[otype], 0) if final == "committed" else 0
                )
                if (
                    receipt.get("op_type") != otype
                    or receipt.get("operation_id") != oid
                    or receipt.get("idempotency_key") != op["idempotency_key"]
                    or receipt.get("state") != final
                    or receipt.get("state_version") != want_version
                    or receipt.get("server_event_id") != int(commit_row["server_event_id"])
                ):
                    problems.append(f"{where}: receipt disagrees with the operation log")
        elif rec is not None:
            problems.append(f"{where}: receipt exists for an unfinished operation")
        records.append(
            {
                "operation_id": oid,
                "op_type": otype,
                "attempt": a_op,
                "key": op["idempotency_key"],
                "args": args,
                "states": states,
                "receipt": receipt,
            }
        )
    # no server event without an operation behind it, and no orphan effects
    for (att, seq), e in ev.items():
        if (
            att <= attempt
            and e["type"] in {"server_commit"}
            and (att, seq) not in seen_commit_events
        ):
            problems.append(
                f"attempt {att} event {seq}: server_commit without a matching ledger row"
            )
    for r in store.query("SELECT operation_id FROM effects WHERE tenant=?", (tenant,)):
        if str(r["operation_id"]) not in {o["operation_id"] for o in records}:
            problems.append(f"effect for unknown operation {r['operation_id']}")
    problems += _wire_checks(store, tenant, ev, attempt, records)
    problems += _snapshot_checks(store, tenant, attempt, ops)
    return problems, records


def _wire_checks(
    store: Store,
    tenant: str,
    ev: dict[tuple[int, int], dict[str, Any]],
    attempt: int,
    records: list[dict[str, Any]],
) -> list[str]:
    problems: list[str] = []
    by_key = {r["key"]: r for r in records}
    quotes = {
        r["quote_id"]: dict(r)
        for r in store.query("SELECT * FROM quote_book WHERE tenant=?", (tenant,))
    }
    for (att, seq), e in sorted(ev.items()):
        if att != attempt or e["type"] != "tool_response" or not e["p"].get("found"):
            continue
        rc, tool = e["p"]["receipt"], e["p"]["tool"]
        if tool == "lookup_quote":
            row = quotes.get(rc.get("quote_id"))
            if row is None:
                problems.append(
                    f"event {seq}: quote receipt for unknown quote {rc.get('quote_id')!r}"
                )
                continue
            if quote_hash(rc) != rc.get("receipt_sha256"):
                problems.append(f"event {seq}: quote receipt hash does not match its content")
            for f in QUOTE_FIELDS:
                if f != "note" and rc.get(f) != row[f]:
                    problems.append(
                        f"event {seq}: quote receipt field {f} disagrees with authoritative state"
                    )
        else:
            rec = by_key.get(rc.get("idempotency_key"))
            if rec is None or rec["receipt"] is None and rc.get("state") != "queued":
                problems.append(f"event {seq}: response for an unknown operation key")
            elif (
                rc.get("state") not in rec["states"]
                or rc.get("op_type") != rec["op_type"]
                or rc.get("operation_id") != rec["operation_id"]
            ):
                problems.append(f"event {seq}: response state is not in the operation's history")
            elif (
                rec["receipt"] is not None
                and rc.get("state") == rec["states"][-1]
                and rc != rec["receipt"]
            ):
                problems.append(f"event {seq}: response differs from the stored receipt")
    return problems


def _snapshot_checks(store: Store, tenant: str, attempt: int, ops: list[Any]) -> list[str]:
    problems: list[str] = []
    snaps = {
        r["phase"]: r
        for r in store.query(
            "SELECT * FROM tool_snapshots WHERE tenant=? AND attempt=?", (tenant, attempt)
        )
    }
    if set(snaps) != {"before", "after"}:
        return [f"tool snapshots incomplete for attempt {attempt}: {sorted(snaps)}"]
    state = {}
    for phase, r in snaps.items():
        state[phase] = json.loads(r["state_json"])
        if digest_of(state[phase]) != r["state_sha256"]:
            problems.append(f"{phase} snapshot digest does not match")
    prior_ops = {str(o["operation_id"]) for o in ops if int(o["attempt"]) < attempt}
    all_ops = {str(o["operation_id"]) for o in ops}
    if set(state["before"]["operations"]) != prior_ops:
        problems.append("before-snapshot operations differ from operations of earlier attempts")
    if set(state["after"]["operations"]) != all_ops:
        problems.append("after-snapshot operations differ from the ledger")
    eff_now = {
        (r["effect_id"], r["effect_type"], r["operation_id"])
        for r in store.query(
            "SELECT effect_id, effect_type, operation_id FROM effects WHERE tenant=?", (tenant,)
        )
    }
    if {(e["effect_id"], e["type"], e["op"]) for e in state["after"]["effects"]} != eff_now:
        problems.append("after-snapshot effects differ from the effects table")
    if {(e["effect_id"], e["type"], e["op"]) for e in state["before"]["effects"]} != {
        x for x in eff_now if x[2] in prior_ops
    }:
        problems.append("before-snapshot effects differ from effects of earlier attempts")
    return problems


def receipt_v2_case_digest(store: Store, run_id: str, case_id: str, attempt: int) -> str:
    problems, records = verify_ledger(store, run_id, case_id, attempt)
    if problems:
        raise ValueError("; ".join(problems))
    quotes = [
        dict(r)
        for r in store.query(
            "SELECT quote_id, account_id, amount_minor, currency, valid_from_utc, expires_at_utc, origin FROM quote_book WHERE tenant=? ORDER BY quote_id",
            (f"{run_id}/{case_id}",),
        )
    ]
    return digest_of(
        {"version": "receipt_v2", "case_id": case_id, "operations": records, "quotes": quotes}
    )
