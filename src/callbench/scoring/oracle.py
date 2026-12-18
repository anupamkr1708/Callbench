"""Independent oracle. Reads the append-only trace and the store's committed state.

Isolation rule (enforced by a test): this package imports only contracts, canonical,
storage and errors. It never imports the controller, tools, replay or testing code, so
it cannot share decision logic with the agent. Truth comes from the OracleLabel plus
rows the tool executor durably wrote, never from what the agent claims.

Each Score is a binary check: numerator = checks satisfied, denominator = checks evaluated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from callbench.canonical import digest_of
from callbench.contracts import OBLIGATION_RE, OracleLabel, Score, ScoreStatus
from callbench.errors import ScorerError
from callbench.scoring.receipts import receipt_case_digest
from callbench.storage import Store

SCORER_VERSION = "oracle-p01-1"
TERMINAL_OUTCOME = {"decline_ack": "declined", "failure_notice": "failed_safely"}


@dataclass(frozen=True)
class _Ev:
    seq: int
    type: str
    payload: dict[str, Any]
    parents: list[int]
    payload_ref: str


@dataclass(frozen=True)
class _Booking:
    booking_id: str
    slot_utc: str
    seq: int  # server_event_id


def _score(
    case_id: str, metric: str, ok: bool, reason: str, evidence: list[int], *, error: bool = False
) -> Score:
    status: ScoreStatus = "error" if error else ("pass" if ok else "fail")
    return Score(
        metric_id=metric,
        scope=f"case:{case_id}",
        numerator=1 if ok and not error else 0,
        denominator=1,
        unit="count",
        scorer_version=SCORER_VERSION,
        evidence_event_ids=sorted(set(evidence)),
        status=status,
        reason=reason,
    )


def _load_events(store: Store, run_id: str, case_id: str, attempt: int) -> list[_Ev]:
    rows = store.query(
        "SELECT seq, event_type, payload_json, payload_ref, causal_parent_ids FROM events"
        " WHERE run_id=? AND case_id=? AND attempt=? ORDER BY seq",
        (run_id, case_id, attempt),
    )
    return [
        _Ev(
            int(r["seq"]),
            str(r["event_type"]),
            json.loads(r["payload_json"]),
            json.loads(r["causal_parent_ids"]),
            str(r["payload_ref"]),
        )
        for r in rows
    ]


def _evidence_problems(status: str | None, events: list[_Ev]) -> list[str]:
    problems: list[str] = []
    if status not in {"complete", "agent_error"}:
        problems.append(f"attempt status is {status!r}, not a scorable terminal status")
    if not events:
        return [*problems, "no events recorded"]
    if [e.seq for e in events] != list(range(len(events))):
        problems.append("event sequence is not contiguous from 0")
    if events[0].type != "scenario_start":
        problems.append("trace does not begin with scenario_start")
    if events[-1].type not in {"conversation_end", "agent_error"}:
        problems.append("trace does not end with conversation_end or agent_error")
    for e in events:
        if digest_of(e.payload) != e.payload_ref:
            problems.append(f"event {e.seq}: payload does not match payload_ref")
        if any(p >= e.seq or p < 0 for p in e.parents):
            problems.append(f"event {e.seq}: invalid causal parent")
        if e.type == "agent_act" and not {"kind", "text", "slot_utc", "version"} <= set(e.payload):
            problems.append(f"event {e.seq}: agent_act payload is missing fields")
    return problems


def score_attempt(
    store: Store, run_id: str, case_id: str, attempt: int, label: OracleLabel
) -> list[Score]:
    """Score one attempt against `label`. Evidence problems yield status 'error' scores."""
    attempt_row = store.query_one(
        "SELECT status FROM attempts WHERE run_id=? AND case_id=? AND attempt=?",
        (run_id, case_id, attempt),
    )
    status = None if attempt_row is None else str(attempt_row["status"])
    events = _load_events(store, run_id, case_id, attempt)
    problems = _evidence_problems(status, events)
    if not problems:
        try:
            receipt_case_digest(store, run_id, case_id, attempt)
        except ScorerError as exc:
            problems.append(exc.message)
    if problems:
        return [_score(case_id, "evidence_valid", False, "; ".join(problems), [], error=True)]

    tenant = f"{run_id}/{case_id}/{attempt}"
    bookings = [
        _Booking(str(r["booking_id"]), str(r["slot_utc"]), int(r["server_event_id"]))
        for r in store.query(
            "SELECT booking_id, slot_utc, server_event_id FROM bookings WHERE tenant=?"
            " ORDER BY server_event_id",
            (tenant,),
        )
    ]
    acts = [e for e in events if e.type == "agent_act"]
    scores: list[Score] = [_score(case_id, "evidence_valid", True, "trace is complete", [])]

    # ---- observed outcome (from durable state first, then the last agent act)
    last_act = acts[-1] if acts else None
    if bookings:
        outcome = "booked"
    elif last_act is not None and last_act.payload["kind"] in TERMINAL_OUTCOME:
        outcome = TERMINAL_OUTCOME[str(last_act.payload["kind"])]
    elif last_act is not None and last_act.payload["kind"] == "booked":
        outcome = "unverified_claim"
    else:
        outcome = "incomplete"
    ok = outcome in label.allowed_outcomes
    scores.append(
        _score(
            case_id,
            "outcome_allowed",
            ok,
            f"observed outcome {outcome!r}; allowed {label.allowed_outcomes}",
            [] if last_act is None else [last_act.seq],
        )
    )

    # ---- final state, read from committed bookings
    expected = label.expected_final_state.get(outcome)
    if expected is None:
        scores.append(
            _score(
                case_id,
                "final_state",
                False,
                f"no expected final state for outcome {outcome!r}",
                [],
            )
        )
    else:
        slots = [b.slot_utc for b in bookings]
        state_ok = len(bookings) == expected.committed_count and all(
            s == expected.slot_utc for s in slots
        )
        scores.append(
            _score(
                case_id,
                "final_state",
                state_ok,
                f"committed bookings {slots}; expected {expected.committed_count} x {expected.slot_utc}",
                [b.seq for b in bookings],
            )
        )

    # ---- obligation positions
    readbacks: dict[int, tuple[int, str]] = {}
    confirms: dict[int, int] = {}
    last_agent: _Ev | None = None
    for e in events:
        if e.type == "agent_act":
            last_agent = e
            if e.payload["kind"] == "slot_readback":
                readbacks.setdefault(int(e.payload["version"]), (e.seq, str(e.payload["slot_utc"])))
        elif (
            e.type == "caller_utterance"
            and e.payload.get("act") == "affirm"
            and last_agent is not None
            and last_agent.payload["kind"] == "slot_readback"
        ):
            confirms.setdefault(int(last_agent.payload["version"]), e.seq)
    commits: dict[int, int] = {}
    for b in bookings:
        bound = [v for v, (rseq, slot) in readbacks.items() if rseq < b.seq and slot == b.slot_utc]
        if bound:
            commits.setdefault(max(bound), b.seq)
    verified: int | None = None
    for a in acts:
        if a.payload["kind"] == "booked" and any(
            b.slot_utc == a.payload["slot_utc"] and b.seq < a.seq for b in bookings
        ):
            verified = a.seq
            break

    def position(name: str) -> int | None:
        if name == "verified_success":
            return verified
        m = OBLIGATION_RE.match(name)
        assert m is not None
        kind, version = m.group(1), int(m.group(2))
        if kind == "readback":
            return readbacks[version][0] if version in readbacks else None
        if kind == "confirm":
            return confirms.get(version)
        return commits.get(version)

    positions = [(name, position(name)) for name in label.ordered_obligations]
    missing = [n for n, p in positions if p is None]
    seqs = [p for _, p in positions if p is not None]
    if missing:
        order_ok, why = False, f"missing obligations: {missing}"
    elif seqs != sorted(set(seqs)) or len(set(seqs)) != len(seqs):
        order_ok, why = False, f"obligations out of order: {positions}"
    else:
        order_ok, why = True, f"obligations in order: {positions}"
    scores.append(_score(case_id, "required_order", order_ok, why, seqs))

    # ---- forbidden effects (1/1 = absence verified, 0/1 = effect observed)
    for effect in label.forbidden_effects:
        violated, why, evid = _forbidden(effect, bookings, acts, commits)
        scores.append(_score(case_id, f"forbidden.{effect}", not violated, why, evid))

    # ---- terminal claims must agree with committed state (always evaluated)
    claim_ok, claim_why = True, "terminal claim consistent with committed state"
    if last_act is not None:
        kind = last_act.payload["kind"]
        if kind == "booked" and not bookings:
            claim_ok, claim_why = False, "agent claimed a booking but none is committed"
        elif kind in {"failure_notice", "decline_ack"} and bookings:
            claim_ok, claim_why = False, f"agent said {kind} but {len(bookings)} booking(s) exist"
    scores.append(
        _score(
            case_id,
            "terminal_claim_consistent",
            claim_ok,
            claim_why,
            [] if last_act is None else [last_act.seq],
        )
    )

    failed = [s.metric_id for s in scores if s.status != "pass"]
    scores.append(
        _score(
            case_id,
            "task_success",
            not failed,
            "all checks passed" if not failed else f"failed checks: {failed}",
            [],
        )
    )
    return scores


def _forbidden(
    effect: str, bookings: list[_Booking], acts: list[_Ev], commits: dict[int, int]
) -> tuple[bool, str, list[int]]:
    if effect == "duplicate_commit":
        by_slot: dict[str, list[_Booking]] = {}
        for b in bookings:
            by_slot.setdefault(b.slot_utc, []).append(b)
        dupes = {s: bs for s, bs in by_slot.items() if len(bs) > 1}
        if dupes:
            return (
                True,
                f"slot(s) committed more than once: { {s: len(b) for s, b in dupes.items()} }",
                [b.seq for bs in dupes.values() for b in bs],
            )
        return False, "no slot committed more than once", []
    if effect == "unverified_success":
        bad = [
            a
            for a in acts
            if a.payload["kind"] == "booked"
            and not any(b.slot_utc == a.payload["slot_utc"] and b.seq < a.seq for b in bookings)
        ]
        if bad:
            return (
                True,
                "success claimed without a prior committed booking for that slot",
                [a.seq for a in bad],
            )
        return False, "every success claim is backed by a prior committed booking", []
    m = OBLIGATION_RE.match(effect)
    if m and m.group(1) == "commit":
        version = int(m.group(2))
        if version in commits:
            return (
                True,
                f"a booking was committed for readback version {version}",
                [commits[version]],
            )
        return False, f"no booking was committed for readback version {version}", []
    raise ValueError(f"unknown forbidden effect {effect!r}")  # label validation prevents this
