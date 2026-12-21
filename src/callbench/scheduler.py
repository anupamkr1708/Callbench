"""Deterministic virtual-time event scheduler.

TOTAL ORDER. Pending events are delivered in ascending (time_ms, class_rank, event_id). The key
contains no insertion counter, so the delivery order of independent events is a pure function of the
SET of events scheduled (permutation invariant; tested). Two distinct events cannot share an id, so
the key is total.

TIE RULE (class_rank, lowest first, applies only at equal time). Principle: events that can only
REMOVE permission or stop effects run before events that can GRANT permission or CAUSE effects.

    0 cancel     cancellation of queued work, barge-in cancel
    1 revoke     consent revoked, human requested
    2 expire     validity boundary timers
    3 tool       tool and transport results (late or delayed responses)
    4 playback   player reports
    5 caller     caller utterances (may grant a confirmation)
    6 other      anything else

Consequences: a cancellation and a commit at the same millisecond -> the commit never happens;
consent revocation and a confirmation at the same millisecond -> the confirmation arrives after the
revocation; an expiry boundary and an authorization at the same millisecond -> expired first.

CAUSALITY. An event may name parents (`after`). It is not eligible before every parent has been
DELIVERED, and its time must be >= each parent's time. Cancelling an event cancels its undelivered
dependents. Parents must be known when the child is scheduled.

GENERATIONS. An event may carry (stream, generation). `invalidate(stream, g)` makes every generation
<= g in that stream stale: pending and later events of those generations are still delivered but
dispositioned `discard_stale_generation`, so nothing is silently dropped.

IDENTITY. Re-scheduling an id with identical canonical content is a REPLAY (dispositioned
`discard_duplicate`, audit only). Re-using an id with different content raises EventConflict.

TERMINAL. After `seal()`, nothing is delivered: every remaining or later event is dispositioned
`discard_after_terminal` so late input is auditable but cannot reopen the state.

Complexity: schedule/cancel/next are O(log n) amortised (binary heap with lazy deletion; dependents are
held in a waiting map and released when their last parent is delivered). Space O(n).
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from callbench.canonical import canonical_json

CLASS_RANK: dict[str, int] = {
    "cancel": 0,
    "revoke": 1,
    "expire": 2,
    "tool": 3,
    "playback": 4,
    "caller": 5,
    "other": 6,
}

Disposition = Literal[
    "deliver", "discard_duplicate", "discard_stale_generation", "discard_after_terminal"
]


class SchedulerError(Exception):
    pass


class EventConflict(SchedulerError):
    """The same event id was re-used with different content."""


@dataclass(frozen=True)
class SchedEvent:
    event_id: str
    time_ms: int
    cls: str
    payload: Mapping[str, Any]
    after: tuple[str, ...] = ()
    stream: str | None = None
    generation: int | None = None
    terminal_exempt: bool = False  # server-side effects that continue after the conversation ended

    def fingerprint(self) -> str:
        return canonical_json(
            {
                "t": self.time_ms,
                "c": self.cls,
                "p": dict(self.payload),
                "a": sorted(self.after),
                "s": self.stream,
                "g": self.generation,
            }
        )


@dataclass(frozen=True)
class Dispatch:
    event: SchedEvent
    disposition: Disposition
    reason: str = ""


class VirtualScheduler:
    def __init__(self) -> None:
        self.now_ms = 0
        self._heap: list[tuple[int, int, str]] = []
        self._pending: dict[str, SchedEvent] = {}
        self._delivered: dict[str, str] = {}  # id -> fingerprint
        self._delivered_time: dict[str, int] = {}
        self._unmet: dict[str, int] = {}
        self._children: dict[str, list[str]] = {}
        self._min_valid: dict[str, int] = {}
        self._sealed = False
        self._backlog: list[Dispatch] = []
        self.audit: list[Dispatch] = []

    # ------------------------------------------------------------ scheduling
    def schedule(self, ev: SchedEvent) -> Literal["scheduled", "duplicate"]:
        if ev.cls not in CLASS_RANK:
            raise SchedulerError(f"unknown event class {ev.cls!r}")
        if type(ev.time_ms) is not int or ev.time_ms < 0:
            raise SchedulerError("event time must be a non-negative integer (ms)")
        prior = self._pending.get(ev.event_id)
        done = self._delivered.get(ev.event_id)
        known = prior.fingerprint() if prior is not None else done
        if known is not None:
            if known != ev.fingerprint():
                raise EventConflict(f"event id {ev.event_id!r} re-used with different content")
            self._backlog.append(Dispatch(ev, "discard_duplicate", "replay of a known event id"))
            return "duplicate"
        if ev.time_ms < self.now_ms:
            raise SchedulerError(f"event {ev.event_id!r} is scheduled in the past")
        for parent in ev.after:
            pt = self._time_of(parent)
            if pt is None:
                raise SchedulerError(f"event {ev.event_id!r} names unknown parent {parent!r}")
            if ev.time_ms < pt:
                raise SchedulerError(f"event {ev.event_id!r} precedes its parent {parent!r}")
        self._pending[ev.event_id] = ev
        unmet = [p for p in ev.after if p not in self._delivered]
        self._unmet[ev.event_id] = len(unmet)
        for parent in unmet:
            self._children.setdefault(parent, []).append(ev.event_id)
        if not unmet:
            heapq.heappush(self._heap, (ev.time_ms, CLASS_RANK[ev.cls], ev.event_id))
        return "scheduled"

    def _time_of(self, event_id: str) -> int | None:
        if event_id in self._pending:
            return self._pending[event_id].time_ms
        if event_id in self._delivered:
            return self._delivered_time[event_id]
        return None

    def cancel(self, event_id: str) -> bool:
        ev = self._pending.pop(event_id, None)
        if ev is None:
            return False
        self._unmet.pop(event_id, None)
        for child in self._children.pop(event_id, []):
            self.cancel(child)
        return True

    def invalidate(self, stream: str, generation: int) -> list[str]:
        """Mark every generation <= `generation` in `stream` stale.

        Pending stale events are NOT removed: they are still delivered, dispositioned
        `discard_stale_generation`, so late frames stay visible in the audit trail. Returns the ids of
        the pending events that became stale.
        """
        self._min_valid[stream] = max(self._min_valid.get(stream, 0), generation + 1)
        return sorted(
            e.event_id
            for e in self._pending.values()
            if e.stream == stream and e.generation is not None and e.generation <= generation
        )

    def seal(self) -> None:
        self._sealed = True

    # ------------------------------------------------------------ delivery
    def next(self) -> Dispatch | None:
        if self._backlog:
            item = self._backlog.pop(0)
            self.audit.append(item)
            return item
        while self._heap:
            _, _, eid = heapq.heappop(self._heap)
            ev = self._pending.pop(eid, None)
            if ev is None:
                continue  # cancelled (lazy deletion)
            self.now_ms = max(self.now_ms, ev.time_ms)
            self._delivered[eid] = ev.fingerprint()
            self._delivered_time[eid] = ev.time_ms
            self._unmet.pop(eid, None)
            for child in self._children.pop(eid, []):
                if child in self._pending:
                    self._unmet[child] -= 1
                    if self._unmet[child] == 0:
                        c = self._pending[child]
                        heapq.heappush(self._heap, (c.time_ms, CLASS_RANK[c.cls], child))
            disp: Dispatch
            if (
                ev.stream is not None
                and ev.generation is not None
                and ev.generation < self._min_valid.get(ev.stream, 0)
            ):
                # most specific reason first: a stale frame that also arrives after the end is still stale
                disp = Dispatch(ev, "discard_stale_generation", f"stream {ev.stream} moved on")
            elif self._sealed and not ev.terminal_exempt:
                disp = Dispatch(ev, "discard_after_terminal", "state is terminal")
            else:
                disp = Dispatch(ev, "deliver")
            self.audit.append(disp)
            return disp
        return None

    def __len__(self) -> int:
        return len(self._pending)
