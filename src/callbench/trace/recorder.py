"""Append-only trace recorder (observer). Sequence numbers come from the database."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from typing import Any

from callbench.canonical import canonical_json, digest_of
from callbench.contracts import Event, EventType
from callbench.storage import Store


class Recorder:
    def __init__(self, store: Store, run_id: str, case_id: str, attempt: int) -> None:
        self.store = store
        self.run_id = run_id
        self.case_id = case_id
        self.attempt = attempt
        self.logical_ms = 0
        self.turn_id = "t0"

    def emit(
        self,
        event_type: EventType,
        payload: dict[str, Any],
        *,
        parents: Sequence[int] = (),
        advance_ms: int = 0,
    ) -> int:
        """Persist one event and return its sequence number (usable inside a transaction)."""
        self.logical_ms += advance_ms
        with self.store.transaction():
            row = self.store.query_one(
                "SELECT COALESCE(MAX(seq) + 1, 0) AS n FROM events"
                " WHERE run_id=? AND case_id=? AND attempt=?",
                (self.run_id, self.case_id, self.attempt),
            )
            assert row is not None
            seq = int(row["n"])
            event = Event(
                run_id=self.run_id,
                case_id=self.case_id,
                seq=seq,
                turn_id=self.turn_id,
                event_type=event_type,
                logical_time_ms=self.logical_ms,
                observed_ns=time.monotonic_ns(),
                payload_schema=f"{event_type}/1",
                payload_ref=digest_of(payload),
                causal_parent_ids=list(parents),
                payload=payload,
            )
            self.store.execute(
                "INSERT INTO events(run_id, case_id, attempt, seq, turn_id, event_type,"
                " logical_time_ms, observed_ns, payload_schema, payload_ref, payload_json,"
                " causal_parent_ids) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    self.run_id,
                    self.case_id,
                    self.attempt,
                    seq,
                    event.turn_id,
                    event.event_type,
                    event.logical_time_ms,
                    event.observed_ns,
                    event.payload_schema,
                    event.payload_ref,
                    canonical_json(payload),
                    json.dumps(event.causal_parent_ids),
                ),
            )
        return seq
