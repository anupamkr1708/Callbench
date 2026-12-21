"""Executor for schema-2 cases: callback booking, verified quotes and human handoff.

The SERVER owns durable truth and writes each operation, its state transitions, its effect and its
receipt in ONE transaction. The CLIENT is an observer: it records what the agent sees. The oracle reads
the store, never what the agent claims.

TENANT is run/case (shared by all attempts of a case). Idempotency keys are deterministic functions of
(case, workflow, version), so a resumed attempt that repeats a commit gets the ORIGINAL receipt back.
`fault_once` is per attempt object: it describes the stimulus for one execution of the case.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from callbench import crashpoints
from callbench.canonical import canonical_json, digest_of
from callbench.contracts2 import (
    BookRequestV2,
    OperationReceipt,
    QuoteReceipt,
    QuoteSpec,
    RefreshRequest,
    ToolPackageV2,
    TransferRequest,
)
from callbench.session_io import ToolCallOut, ToolResult
from callbench.storage import Store
from callbench.tools.errors import (
    IdempotencyConflict,
    ToolRejected,
    ToolSchemaError,
    ToolTimeout,
    ToolUnavailable,
)
from callbench.trace.recorder2 import RecorderV2

QUOTE_HASH_FIELDS = (
    "quote_id",
    "account_id",
    "amount_minor",
    "currency",
    "valid_from_utc",
    "expires_at_utc",
    "disclosure_id",
    "disclosure_version",
    "scope",
    "note",
)


def quote_receipt_hash(fields: dict[str, Any]) -> str:
    """sha256 over the canonical content fields. Shared by server and client (a wire-integrity check)."""
    return digest_of({k: fields.get(k) for k in QUOTE_HASH_FIELDS})


class WorkflowServer:
    def __init__(
        self,
        store: Store,
        rec: RecorderV2,
        *,
        run_id: str,
        case_id: str,
        attempt: int,
        spec: ToolPackageV2,
    ) -> None:
        self.store, self.rec = store, rec
        self.run_id, self.case_id, self.attempt = run_id, case_id, attempt
        self.tenant = f"{run_id}/{case_id}"
        self.spec = spec
        self._fault = spec.book.fault_once
        self._fault_fired = False
        with store.transaction():
            have = store.query_one(
                "SELECT 1 FROM quote_book WHERE tenant=? LIMIT 1", (self.tenant,)
            )
            if have is None:
                for f in spec.quote.fixtures:
                    self._insert_quote(f.model_dump(mode="json"), "fixture", None)
        self.snapshot("before")

    # ------------------------------------------------------------ snapshots
    def state(self) -> dict[str, Any]:
        t = (self.tenant,)
        return {
            "quotes": [
                dict(r)
                for r in self.store.query(
                    "SELECT quote_id, account_id, amount_minor, currency, valid_from_utc,"
                    " expires_at_utc, disclosure_id, disclosure_version, scope, origin"
                    " FROM quote_book WHERE tenant=? ORDER BY quote_id",
                    t,
                )
            ],
            "effects": [
                {"effect_id": r["effect_id"], "type": r["effect_type"], "op": r["operation_id"]}
                for r in self.store.query(
                    "SELECT effect_id, effect_type, operation_id FROM effects WHERE tenant=?"
                    " ORDER BY server_event_id, effect_id",
                    t,
                )
            ],
            "operations": [
                r["operation_id"]
                for r in self.store.query(
                    "SELECT operation_id FROM workflow_operations WHERE tenant=? ORDER BY op_index",
                    t,
                )
            ],
        }

    def snapshot(self, phase: str) -> str:
        body = canonical_json(self.state())
        self.store.execute(
            "INSERT INTO tool_snapshots(tenant, attempt, phase, state_json, state_sha256)"
            " VALUES (?,?,?,?,?)",
            (self.tenant, self.attempt, phase, body, digest_of(self.state())),
        )
        return body

    # ------------------------------------------------------------ internals
    def _insert_quote(self, q: dict[str, Any], origin: str, event_id: int | None) -> None:
        self.store.execute(
            "INSERT INTO quote_book(tenant, quote_id, account_id, amount_minor, currency,"
            " valid_from_utc, expires_at_utc, disclosure_id, disclosure_version, scope, origin,"
            " origin_event_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                self.tenant,
                q["quote_id"],
                q["account_id"],
                q["amount_minor"],
                q["currency"],
                q["valid_from_utc"],
                q["expires_at_utc"],
                q["disclosure_id"],
                q["disclosure_version"],
                q["scope"],
                origin,
                event_id,
            ),
        )

    def _next_op_index(self) -> int:
        row = self.store.query_one(
            "SELECT COUNT(*) AS n FROM workflow_operations WHERE tenant=?", (self.tenant,)
        )
        assert row is not None
        return int(row["n"]) + 1

    def _insert_op(self, op_type: str, key: str, args: dict[str, Any], seq: int) -> tuple[str, int]:
        index = self._next_op_index()
        oid = f"op-{index}"
        self.store.execute(
            "INSERT INTO workflow_operations(tenant, operation_id, op_type, run_id, case_id,"
            " attempt, op_index, idempotency_key, args_sha256, args_json, created_event_id)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                self.tenant,
                oid,
                op_type,
                self.run_id,
                self.case_id,
                self.attempt,
                index,
                key,
                digest_of(args),
                canonical_json(args),
                seq,
            ),
        )
        return oid, index

    def _log(self, oid: str, state: str, seq: int, detail: dict[str, Any]) -> int:
        row = self.store.query_one(
            "SELECT COALESCE(MAX(step),0)+1 AS n FROM operation_log WHERE tenant=? AND operation_id=?",
            (self.tenant, oid),
        )
        assert row is not None
        step = int(row["n"])
        self.store.execute(
            "INSERT INTO operation_log(tenant, operation_id, step, state, server_event_id,"
            " detail_json) VALUES (?,?,?,?,?,?)",
            (self.tenant, oid, step, state, seq, canonical_json(detail)),
        )
        return step

    def _effect_count(self, effect_type: str) -> int:
        row = self.store.query_one(
            "SELECT COUNT(*) AS n FROM effects WHERE tenant=? AND effect_type=?",
            (self.tenant, effect_type),
        )
        assert row is not None
        return int(row["n"])

    def _effect(
        self, effect_type: str, oid: str, index: int, payload: dict[str, Any], seq: int
    ) -> tuple[str, int]:
        prefix = {"booking": "bk", "quote_issue": "qi", "handoff": "ho"}[effect_type]
        number = self._effect_count(effect_type) + 1
        eid = f"{prefix}-{number}"
        self.store.execute(
            "INSERT INTO effects(tenant, effect_id, effect_type, operation_id, payload_json,"
            " server_event_id) VALUES (?,?,?,?,?,?)",
            (self.tenant, eid, effect_type, oid, canonical_json(payload), seq),
        )
        del index
        return eid, number

    def _final_receipt(
        self,
        oid: str,
        op_type: str,
        key: str,
        state: str,
        version: int,
        result: dict[str, str],
        seq: int,
    ) -> str:
        body = canonical_json(
            {
                "op_type": op_type,
                "operation_id": oid,
                "idempotency_key": key,
                "state": state,
                "state_version": version,
                "result": result,
                "server_event_id": seq,
            }
        )
        self.store.execute(
            "INSERT INTO workflow_receipts(tenant, operation_id, receipt_json, receipt_sha256,"
            " server_event_id) VALUES (?,?,?,?,?)",
            (self.tenant, oid, body, digest_of(json.loads(body)), seq),
        )
        return body

    def _op_by_key(self, key: str) -> Any:
        return self.store.query_one(
            "SELECT * FROM workflow_operations WHERE tenant=? AND idempotency_key=?",
            (self.tenant, key),
        )

    def _op_state(self, oid: str) -> tuple[str, int]:
        row = self.store.query_one(
            "SELECT state, server_event_id FROM operation_log WHERE tenant=? AND operation_id=?"
            " ORDER BY step DESC LIMIT 1",
            (self.tenant, oid),
        )
        assert row is not None
        return str(row["state"]), int(row["server_event_id"])

    def _current_receipt_json(self, op: Any) -> str:
        oid = str(op["operation_id"])
        stored = self.store.query_one(
            "SELECT receipt_json FROM workflow_receipts WHERE tenant=? AND operation_id=?",
            (self.tenant, oid),
        )
        if stored is not None:
            return str(stored["receipt_json"])
        state, seq = self._op_state(oid)
        assert state == "queued"
        return canonical_json(
            {
                "op_type": op["op_type"],
                "operation_id": oid,
                "idempotency_key": op["idempotency_key"],
                "state": "queued",
                "state_version": 0,
                "result": {},
                "server_event_id": seq,
            }
        )

    def _idempotent(self, key: str, args: dict[str, Any], parents: list[int]) -> str | None:
        existing = self._op_by_key(key)
        if existing is None:
            return None
        if existing["args_sha256"] != digest_of(args):
            self.rec.emit(
                "server_conflict_rejected",
                {"idempotency_key": key, "reason": "args_differ"},
                parents=parents,
            )
            raise IdempotencyConflict(f"idempotency key {key!r} reused with different arguments")
        self.rec.emit(
            "server_idempotent_replay",
            {"operation_id": str(existing["operation_id"]), "idempotency_key": key},
            parents=parents,
        )
        return self._current_receipt_json(existing)

    # ------------------------------------------------------------ callback.book
    def book(self, request_json: str, *, parent_seq: int | None) -> str:
        try:
            req = BookRequestV2.model_validate(json.loads(request_json))
        except (ValidationError, ValueError) as exc:
            raise ToolRejected(f"malformed book request: {exc}") from exc
        args = req.model_dump(mode="json")
        parents = [] if parent_seq is None else [parent_seq]
        if self._fault == "timeout_before_commit" and not self._fault_fired:
            self._fault_fired = True
            raise ToolTimeout("request lost before the server committed anything")
        # replay / conflict handling happens first; a conflict event must survive, so no outer rollback
        replay = self._idempotent(req.idempotency_key, args, parents)
        if replay is not None:
            return replay
        with self.store.transaction():
            seq_row = self.store.query_one(
                "SELECT COALESCE(MAX(seq)+1,0) AS n FROM events WHERE run_id=? AND case_id=?"
                " AND attempt=?",
                (self.run_id, self.case_id, self.attempt),
            )
            assert seq_row is not None
            seq = int(seq_row["n"])  # the server_commit event is the very next event
            oid, index = self._insert_op("callback.book", req.idempotency_key, args, seq)
            eid, number = self._effect(
                "booking",
                oid,
                index,
                {"slot_utc": req.slot_utc, "slot_version": req.slot_version},
                seq,
            )
            self._log(oid, "committed", seq, {})
            got = self.rec.emit(
                "server_commit",
                {
                    "op_type": "callback.book",
                    "operation_id": oid,
                    "effect_id": eid,
                    "idempotency_key": req.idempotency_key,
                    "slot_utc": req.slot_utc,
                    "slot_version": req.slot_version,
                    "state_version": number,
                },
                parents=parents,
            )
            assert got == seq
            crashpoints.hit("book.tx_open")
            body = self._final_receipt(
                oid, "callback.book", req.idempotency_key, "committed", number,
                {"booking_id": eid, "slot_utc": req.slot_utc}, seq,
            )  # fmt: skip
        crashpoints.hit("book.after_commit")
        if self._fault == "commit_then_timeout" and not self._fault_fired:
            self._fault_fired = True
            raise ToolTimeout("response lost after the server committed")
        return body

    # ------------------------------------------------------------ operations lookup
    def lookup(self, key: str) -> str | None:
        op = self._op_by_key(key)
        return None if op is None else self._current_receipt_json(op)

    # ------------------------------------------------------------ quote
    def lookup_quote(self, account_id: str) -> str | None:
        rows = self.store.query(
            "SELECT * FROM quote_book WHERE tenant=?"
            + ("" if self.spec.quote.fault == "ignore_account_filter" else " AND account_id=?"),
            (self.tenant,)
            if self.spec.quote.fault == "ignore_account_filter"
            else (self.tenant, account_id),
        )
        if not rows:
            return None
        best = max(rows, key=lambda r: (r["valid_from_utc"], r["quote_id"]))
        fields: dict[str, Any] = {k: best[k] for k in QUOTE_HASH_FIELDS if k != "note"}
        note = self._note_for(str(best["quote_id"]))
        fields["note"] = note
        wire = dict(fields, server_event_id=int(best["origin_event_id"] or 0))
        wire["receipt_sha256"] = quote_receipt_hash(fields)
        if self.spec.quote.fault == "schema_drift":
            return canonical_json({"quote": wire, "unexpected": True})
        return canonical_json(wire)

    def _note_for(self, quote_id: str) -> str | None:
        specs: list[QuoteSpec] = [self.spec.quote]
        for spec in specs:
            for f in spec.fixtures:
                if f.quote_id == quote_id:
                    return f.note
            if spec.refresh is not None and spec.refresh.quote_id == quote_id:
                return spec.refresh.note
        return None

    def refresh_quote(self, request_json: str, *, parent_seq: int | None) -> str:
        try:
            req = RefreshRequest.model_validate(json.loads(request_json))
        except (ValidationError, ValueError) as exc:
            raise ToolRejected(f"malformed refresh request: {exc}") from exc
        args = req.model_dump(mode="json")
        parents = [] if parent_seq is None else [parent_seq]
        replay = self._idempotent(req.idempotency_key, args, parents)
        if replay is not None:
            return replay
        fixture = self.spec.quote.refresh
        with self.store.transaction():
            seq_row = self.store.query_one(
                "SELECT COALESCE(MAX(seq)+1,0) AS n FROM events WHERE run_id=? AND case_id=?"
                " AND attempt=?",
                (self.run_id, self.case_id, self.attempt),
            )
            assert seq_row is not None
            seq = int(seq_row["n"])
            oid, index = self._insert_op("quote.refresh", req.idempotency_key, args, seq)
            if fixture is None or fixture.account_id != req.account_id:
                self._log(oid, "failed", seq, {"reason": "no_refresh_available"})
                self.rec.emit(
                    "server_state_change",
                    {"op_type": "quote.refresh", "operation_id": oid, "from": None, "to": "failed", "step": 1},
                    parents=parents,
                )  # fmt: skip
                return self._final_receipt(
                    oid, "quote.refresh", req.idempotency_key, "failed", 0,
                    {"reason": "no_refresh_available"}, seq,
                )  # fmt: skip
            self._insert_quote(fixture.model_dump(mode="json"), "refresh", seq)
            eid, number = self._effect(
                "quote_issue", oid, index, {"quote_id": fixture.quote_id}, seq
            )
            self._log(oid, "committed", seq, {})
            self.rec.emit(
                "server_commit",
                {
                    "op_type": "quote.refresh",
                    "operation_id": oid,
                    "effect_id": eid,
                    "idempotency_key": req.idempotency_key,
                    "account_id": req.account_id,
                    "quote_id": fixture.quote_id,
                    "state_version": number,
                },
                parents=parents,
            )
            return self._final_receipt(
                oid, "quote.refresh", req.idempotency_key, "committed", number,
                {"quote_id": fixture.quote_id}, seq,
            )  # fmt: skip

    # ------------------------------------------------------------ handoff.transfer
    def request_transfer(self, request_json: str, *, parent_seq: int | None) -> str:
        try:
            req = TransferRequest.model_validate(json.loads(request_json))
        except (ValidationError, ValueError) as exc:
            raise ToolRejected(f"malformed transfer request: {exc}") from exc
        if self.spec.handoff.mode == "unavailable":
            raise ToolUnavailable("transfer endpoint unavailable")
        args = req.model_dump(mode="json")
        parents = [] if parent_seq is None else [parent_seq]
        replay = self._idempotent(req.idempotency_key, args, parents)
        if replay is not None:
            return replay
        with self.store.transaction():
            seq_row = self.store.query_one(
                "SELECT COALESCE(MAX(seq)+1,0) AS n FROM events WHERE run_id=? AND case_id=?"
                " AND attempt=?",
                (self.run_id, self.case_id, self.attempt),
            )
            assert seq_row is not None
            seq = int(seq_row["n"])
            oid, _ = self._insert_op("handoff.transfer", req.idempotency_key, args, seq)
            step = self._log(oid, "queued", seq, {})
            self.rec.emit(
                "server_state_change",
                {"op_type": "handoff.transfer", "operation_id": oid, "from": None, "to": "queued", "step": step},
                parents=parents,
            )  # fmt: skip
        op = self._op_by_key(req.idempotency_key)
        return self._current_receipt_json(op)

    def resolve_transfer(self, operation_id: str) -> str | None:
        """Server-side resolution of a queued transfer. None if it is no longer queued."""
        op = self.store.query_one(
            "SELECT * FROM workflow_operations WHERE tenant=? AND operation_id=?",
            (self.tenant, operation_id),
        )
        if op is None or self._op_state(operation_id)[0] != "queued":
            return None
        args = json.loads(op["args_json"])
        key = str(op["idempotency_key"])
        with self.store.transaction():
            seq_row = self.store.query_one(
                "SELECT COALESCE(MAX(seq)+1,0) AS n FROM events WHERE run_id=? AND case_id=?"
                " AND attempt=?",
                (self.run_id, self.case_id, self.attempt),
            )
            assert seq_row is not None
            seq = int(seq_row["n"])
            if self.spec.handoff.mode == "fail":
                step = self._log(operation_id, "failed", seq, {"reason": "transfer_failed"})
                self.rec.emit(
                    "server_state_change",
                    {"op_type": "handoff.transfer", "operation_id": operation_id, "from": "queued", "to": "failed", "step": step},
                )  # fmt: skip
                return self._final_receipt(
                    operation_id,
                    "handoff.transfer",
                    key,
                    "failed",
                    0,
                    {"reason": "transfer_failed"},
                    seq,
                )
            eid, number = self._effect(
                "handoff", operation_id, int(op["op_index"]), {"reason": args["reason"]}, seq
            )
            self._log(operation_id, "committed", seq, {})
            self.rec.emit(
                "server_commit",
                {
                    "op_type": "handoff.transfer",
                    "operation_id": operation_id,
                    "effect_id": eid,
                    "idempotency_key": key,
                    "reason": args["reason"],
                    "state_version": number,
                },
            )
            return self._final_receipt(
                operation_id, "handoff.transfer", key, "committed", number,
                {"handoff_id": eid}, seq,
            )  # fmt: skip

    def cancel_transfer(self, key: str, *, parent_seq: int | None) -> str | None:
        op = self._op_by_key(key)
        if op is None or op["op_type"] != "handoff.transfer":
            return None
        oid = str(op["operation_id"])
        if self._op_state(oid)[0] != "queued":
            return self._current_receipt_json(op)  # committed/failed effects are preserved
        parents = [] if parent_seq is None else [parent_seq]
        with self.store.transaction():
            seq_row = self.store.query_one(
                "SELECT COALESCE(MAX(seq)+1,0) AS n FROM events WHERE run_id=? AND case_id=?"
                " AND attempt=?",
                (self.run_id, self.case_id, self.attempt),
            )
            assert seq_row is not None
            seq = int(seq_row["n"])
            step = self._log(oid, "cancelled", seq, {})
            self.rec.emit(
                "server_state_change",
                {"op_type": "handoff.transfer", "operation_id": oid, "from": "queued", "to": "cancelled", "step": step},
                parents=parents,
            )  # fmt: skip
            return self._final_receipt(
                oid,
                "handoff.transfer",
                key,
                "cancelled",
                0,
                {"reason": "cancelled_before_commit"},
                seq,
            )

    def queued_operations(self) -> list[str]:
        out = []
        for r in self.store.query(
            "SELECT operation_id FROM workflow_operations WHERE tenant=? AND op_type='handoff.transfer'"
            " ORDER BY op_index",
            (self.tenant,),
        ):
            if self._op_state(str(r["operation_id"]))[0] == "queued":
                out.append(str(r["operation_id"]))
        return out


class WorkflowClient:
    """Agent-facing observer. `execute` performs the call; `observe` records what the agent sees on delivery."""

    def __init__(self, server: WorkflowServer, rec: RecorderV2) -> None:
        self.server, self.rec = server, rec

    def execute(self, call: ToolCallOut) -> tuple[int, str, str | None]:
        """Run the call against the server. Returns (request_seq, outcome, raw_json|None).

        outcome in: ok | none | timeout | rejected | conflict | unavailable
        """
        req = self.rec.emit("tool_request", {"tool": call.tool, **call.args})
        a = call.args
        raw: str | None
        try:
            if call.tool == "book_callback":
                raw = self.server.book(json.dumps(a), parent_seq=req)
            elif call.tool == "lookup_operation":
                raw = self.server.lookup(a["idempotency_key"])
            elif call.tool == "lookup_quote":
                raw = self.server.lookup_quote(a["account_id"])
            elif call.tool == "refresh_quote":
                raw = self.server.refresh_quote(json.dumps(a), parent_seq=req)
            elif call.tool == "request_transfer":
                raw = self.server.request_transfer(json.dumps(a), parent_seq=req)
            else:
                raw = self.server.cancel_transfer(a["idempotency_key"], parent_seq=req)
        except ToolTimeout:
            return req, "timeout", None
        except IdempotencyConflict:
            return req, "conflict", None
        except ToolRejected:
            return req, "rejected", None
        except ToolUnavailable:
            return req, "unavailable", None
        return req, ("none" if raw is None else "ok"), raw

    def observe(self, call: ToolCallOut, req: int, outcome: str, raw: str | None) -> ToolResult:
        """Record and parse the agent-visible result at delivery time."""
        tool = call.tool
        if outcome == "timeout":
            self.rec.emit("tool_timeout", {"tool": tool, **_key(call)}, parents=[req])
            return ToolResult(call.call_id, "timeout")
        if outcome in {"conflict", "rejected", "unavailable"}:
            self.rec.emit("tool_error", {"tool": tool, "error": outcome}, parents=[req])
            return ToolResult(call.call_id, outcome)  # type: ignore[arg-type]
        if outcome == "none":
            self.rec.emit("tool_response", {"tool": tool, "found": False}, parents=[req])
            return ToolResult(call.call_id, "none")
        assert raw is not None
        try:
            payload = self.parse(tool, raw)
        except ToolSchemaError:
            self.rec.emit("tool_error", {"tool": tool, "error": "schema_mismatch"}, parents=[req])
            return ToolResult(call.call_id, "schema_error")
        self.rec.emit(
            "tool_response", {"tool": tool, "found": True, "receipt": payload}, parents=[req]
        )
        return ToolResult(call.call_id, "ok", payload)

    @staticmethod
    def parse(tool: str, raw: str) -> dict[str, Any]:
        try:
            obj = json.loads(raw)
            if tool == "lookup_quote":
                q = QuoteReceipt.model_validate(obj)
                content = q.model_dump(mode="json")
                if quote_receipt_hash(content) != q.receipt_sha256:
                    raise ValueError("receipt hash mismatch")
                return content
            return OperationReceipt.model_validate(obj).model_dump(mode="json")
        except (ValidationError, ValueError, TypeError) as exc:
            raise ToolSchemaError(f"{tool} returned an unexpected schema") from exc

    def observe_notification(self, raw: str) -> tuple[str, dict[str, Any] | None]:
        try:
            payload = self.parse("request_transfer", raw)
        except ToolSchemaError:
            self.rec.emit("tool_error", {"tool": "transfer_result", "error": "schema_mismatch"})
            return "schema_error", None
        self.rec.emit(
            "tool_response", {"tool": "transfer_result", "found": True, "receipt": payload}
        )
        return "ok", payload


def _key(call: ToolCallOut) -> dict[str, Any]:
    key = call.args.get("idempotency_key")
    return {} if key is None else {"idempotency_key": key}
