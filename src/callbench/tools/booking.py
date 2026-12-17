"""Executor: simulated callback-booking tool server plus its agent-facing client.

The server owns durable state (operations, receipts, bookings) and writes each
operation and its resulting state in ONE transaction, including when the response is
then lost. The client is an observer: it records the requests and responses the
agent sees. The oracle reads the store, never what the agent claims.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from callbench.canonical import canonical_json, digest_of
from callbench.contracts import BookRequest, FaultName, Receipt
from callbench.storage import Store
from callbench.tools.errors import IdempotencyConflict, ToolRejected, ToolSchemaError, ToolTimeout
from callbench.trace.recorder import Recorder


class BookingServer:
    def __init__(
        self,
        store: Store,
        recorder: Recorder,
        *,
        run_id: str,
        case_id: str,
        attempt: int,
        fault_once: FaultName | None,
    ) -> None:
        self.store = store
        self.recorder = recorder
        self.run_id = run_id
        self.case_id = case_id
        self.attempt = attempt
        self.tenant = f"{run_id}/{case_id}/{attempt}"
        self._fault = fault_once
        self._fault_fired = False

    # ---------------------------------------------------------------- wire API
    def book(self, request_json: str, *, parent_seq: int | None) -> str:
        try:
            req = BookRequest.model_validate(json.loads(request_json))
        except (ValidationError, ValueError) as exc:
            raise ToolRejected(f"malformed book request: {exc}") from exc
        args = req.model_dump(mode="json")
        args_sha = digest_of(args)
        parents = [] if parent_seq is None else [parent_seq]

        if self._fault == "timeout_before_commit" and not self._fault_fired:
            self._fault_fired = True
            raise ToolTimeout("request lost before the server committed anything")

        with self.store.transaction():
            existing = self.store.query_one(
                "SELECT operation_id, args_sha256 FROM tool_operations"
                " WHERE tenant=? AND idempotency_key=?",
                (self.tenant, req.idempotency_key),
            )
            if existing is not None:
                if existing["args_sha256"] != args_sha:
                    raise IdempotencyConflict(
                        f"idempotency key {req.idempotency_key!r} reused with different arguments"
                    )
                stored = self._receipt_json(str(existing["operation_id"]))
                self.recorder.emit(
                    "server_idempotent_replay",
                    {
                        "operation_id": str(existing["operation_id"]),
                        "idempotency_key": req.idempotency_key,
                    },
                    parents=parents,
                )
                return stored

            count = self.store.query_one(
                "SELECT COUNT(*) AS n FROM tool_operations WHERE tenant=?", (self.tenant,)
            )
            booked = self.store.query_one(
                "SELECT COUNT(*) AS n FROM bookings WHERE tenant=?", (self.tenant,)
            )
            assert count is not None and booked is not None
            op_index = int(count["n"]) + 1
            state_version = int(booked["n"]) + 1
            operation_id = f"op-{op_index}"
            booking_id = f"bk-{state_version}"
            seq = self.recorder.emit(
                "server_commit",
                {
                    "operation_id": operation_id,
                    "booking_id": booking_id,
                    "idempotency_key": req.idempotency_key,
                    "slot_utc": req.slot_utc,
                    "slot_version": req.slot_version,
                    "state_version": state_version,
                },
                parents=parents,
                advance_ms=15,
            )
            self.store.execute(
                "INSERT INTO tool_operations(tenant, operation_id, run_id, case_id, attempt,"
                " op_index, idempotency_key, args_sha256, args_json, committed)"
                " VALUES (?,?,?,?,?,?,?,?,?,1)",
                (
                    self.tenant,
                    operation_id,
                    self.run_id,
                    self.case_id,
                    self.attempt,
                    op_index,
                    req.idempotency_key,
                    args_sha,
                    canonical_json(args),
                ),
            )
            self.store.execute(
                "INSERT INTO bookings(tenant, booking_id, run_id, case_id, attempt, operation_id,"
                " slot_utc, slot_version, server_event_id) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    self.tenant,
                    booking_id,
                    self.run_id,
                    self.case_id,
                    self.attempt,
                    operation_id,
                    req.slot_utc,
                    req.slot_version,
                    seq,
                ),
            )
            result = {"booking_id": booking_id, "slot_utc": req.slot_utc}
            self.store.execute(
                "INSERT INTO receipts(tenant, operation_id, idempotency_key, committed,"
                " state_version, tool_result_json, server_event_id) VALUES (?,?,?,?,?,?,?)",
                (
                    self.tenant,
                    operation_id,
                    req.idempotency_key,
                    1,
                    state_version,
                    canonical_json(result),
                    seq,
                ),
            )
            receipt_json = self._receipt_json(operation_id)

        # The commit above is durable. Losing the response now is exactly the fault the
        # agent must recover from by querying the operation, not by committing again.
        if self._fault == "commit_then_timeout" and not self._fault_fired:
            self._fault_fired = True
            raise ToolTimeout("response lost after the server committed")
        return receipt_json

    def lookup(self, idempotency_key: str) -> str | None:
        row = self.store.query_one(
            "SELECT operation_id FROM tool_operations WHERE tenant=? AND idempotency_key=?",
            (self.tenant, idempotency_key),
        )
        return None if row is None else self._receipt_json(str(row["operation_id"]))

    def _receipt_json(self, operation_id: str) -> str:
        row = self.store.query_one(
            "SELECT * FROM receipts WHERE tenant=? AND operation_id=?", (self.tenant, operation_id)
        )
        assert row is not None
        return canonical_json(
            {
                "operation_id": row["operation_id"],
                "idempotency_key": row["idempotency_key"],
                "committed": bool(row["committed"]),
                "state_version": row["state_version"],
                "tool_result": json.loads(row["tool_result_json"]),
                "server_event_id": row["server_event_id"],
            }
        )


class ToolClient:
    """What the agent can call. Records every request/response it observes."""

    def __init__(self, server: BookingServer, recorder: Recorder) -> None:
        self._server = server
        self._rec = recorder

    def book_callback(self, *, slot_utc: str, slot_version: int, idempotency_key: str) -> Receipt:
        req = self._rec.emit(
            "tool_request",
            {
                "tool": "book_callback",
                "idempotency_key": idempotency_key,
                "slot_utc": slot_utc,
                "slot_version": slot_version,
            },
            advance_ms=20,
        )
        body = json.dumps(
            {"idempotency_key": idempotency_key, "slot_utc": slot_utc, "slot_version": slot_version}
        )
        try:
            raw = self._server.book(body, parent_seq=req)
        except ToolTimeout:
            self._rec.emit(
                "tool_timeout",
                {"tool": "book_callback", "idempotency_key": idempotency_key},
                parents=[req],
                advance_ms=5000,
            )
            raise
        except (IdempotencyConflict, ToolRejected) as exc:
            self._rec.emit(
                "tool_error",
                {"tool": "book_callback", "error": type(exc).__name__},
                parents=[req],
                advance_ms=5,
            )
            raise
        return self._parse("book_callback", raw, req)

    def lookup_operation(self, idempotency_key: str) -> Receipt | None:
        req = self._rec.emit(
            "tool_request",
            {"tool": "lookup_operation", "idempotency_key": idempotency_key},
            advance_ms=20,
        )
        raw = self._server.lookup(idempotency_key)
        if raw is None:
            self._rec.emit(
                "tool_response",
                {"tool": "lookup_operation", "found": False},
                parents=[req],
                advance_ms=5,
            )
            return None
        return self._parse("lookup_operation", raw, req)

    def _parse(self, tool: str, raw: str, parent: int) -> Receipt:
        try:
            receipt = Receipt.model_validate(json.loads(raw))
        except (ValidationError, ValueError, TypeError) as exc:
            self._rec.emit(
                "tool_error",
                {"tool": tool, "error": "schema_mismatch"},
                parents=[parent],
                advance_ms=5,
            )
            raise ToolSchemaError(f"{tool} returned an unexpected schema") from exc
        payload: dict[str, Any] = {
            "tool": tool,
            "found": True,
            "receipt": receipt.model_dump(mode="json"),
        }
        self._rec.emit("tool_response", payload, parents=[parent], advance_ms=5)
        return receipt
