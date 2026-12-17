"""Replay harness (observer + scheduler). Runs scripted callers against an agent.

CONTRACT MODE: caller turns are typed text, no audio, no ASR, no model. The agent sees
only PublicScenario and the caller's words. The caller policy observes emitted
dialogue-act kinds, never internal state. A missing branch is a harness error.
"""

from __future__ import annotations

import json
from typing import Any

from callbench.canonical import canonical_json
from callbench.cases import CompiledCase, cohort_hash
from callbench.contracts import CallerPackage, CallerTurn, PublicScenario, Score
from callbench.controller.callback import AgentAct
from callbench.controller.factory import make_controller, validate_agent_id
from callbench.errors import BranchMissing, DatasetError, HarnessError, ScorerError, StorageError
from callbench.manifest import build_manifest
from callbench.scoring.oracle import score_attempt
from callbench.storage import Store
from callbench.timeutil import utc_now_iso
from callbench.tools.booking import BookingServer, ToolClient
from callbench.trace.recorder import Recorder

TERMINAL_KINDS = {"booked", "failure_notice", "decline_ack"}
MAX_TURNS = 20


class CallerPolicy:
    def __init__(self, package: CallerPackage) -> None:
        self._pkg = package
        self._index = 0
        self._used_unexpected = False

    def next_turn(self, acts: list[AgentAct]) -> CallerTurn:
        kinds = {a.kind for a in acts}
        turns = self._pkg.turns
        if self._index < len(turns):
            nxt = turns[self._index]
            if nxt.after is None or nxt.after in kinds:
                self._index += 1
                return nxt
        if self._pkg.unexpected is not None and not self._used_unexpected:
            self._used_unexpected = True
            return self._pkg.unexpected
        expected = turns[self._index].after if self._index < len(turns) else "<script exhausted>"
        raise BranchMissing(
            f"no authored caller branch: agent emitted {sorted(kinds)}, script expects {expected!r}"
        )


def _emit_acts(rec: Recorder, acts: list[AgentAct], parent: int | None) -> None:
    for act in acts:
        rec.emit(
            "agent_act",
            {"kind": act.kind, "text": act.text, "slot_utc": act.slot_utc, "version": act.version},
            parents=[] if parent is None else [parent],
            advance_ms=300,
        )


def _converse(
    store: Store,
    rec: Recorder,
    case: CompiledCase,
    run_id: str,
    attempt: int,
    agent_id: str,
    allow_fixtures: bool,
) -> str:
    public = PublicScenario.from_scenario(case.scenario)
    start = rec.emit(
        "scenario_start",
        {
            "public": public.model_dump(mode="json"),
            "case_sha256": case.case_sha256,
            "caller_branch_ref": case.scenario.caller_branch_ref,
        },
    )
    server = BookingServer(
        store,
        rec,
        run_id=run_id,
        case_id=case.case_id,
        attempt=attempt,
        fault_once=case.tools.book.fault_once,
    )
    agent = make_controller(
        agent_id, public, ToolClient(server, rec), allow_fixtures=allow_fixtures
    )
    policy = CallerPolicy(case.caller)
    acts = agent.greet()
    _emit_acts(rec, acts, start)
    turn_no = 0
    while not any(a.kind in TERMINAL_KINDS for a in acts):
        turn = policy.next_turn(acts)
        turn_no += 1
        if turn_no > MAX_TURNS:
            raise HarnessError(f"conversation exceeded {MAX_TURNS} caller turns")
        rec.turn_id = f"t{turn_no}"
        said = rec.emit(
            "caller_utterance",
            {"text": turn.say, "act": turn.act, "turn_index": turn_no},
            advance_ms=1500,
        )
        try:
            acts = agent.on_user(turn.say)
        except Exception as exc:  # an agent crash is an agent failure, never a pass
            rec.emit(
                "agent_error",
                {"error": type(exc).__name__, "message": str(exc)[:200]},
                parents=[said],
            )
            return "agent_error"
        _emit_acts(rec, acts, said)
    rec.emit("conversation_end", {"reason": "agent_terminal_act"})
    return "complete"


def run_case(
    store: Store,
    run_id: str,
    case: CompiledCase,
    agent_id: str,
    *,
    allow_fixtures: bool,
    attempt: int = 0,
) -> str:
    store.execute(
        "INSERT INTO attempts(run_id, case_id, attempt, status, started_utc)"
        " VALUES (?,?,?,'running',?)",
        (run_id, case.case_id, attempt, utc_now_iso()),
    )
    rec = Recorder(store, run_id, case.case_id, attempt)
    reason: str | None = None
    try:
        status = _converse(store, rec, case, run_id, attempt, agent_id, allow_fixtures)
    except HarnessError as exc:
        status, reason = "harness_error", f"{exc.code}: {exc.message}"
        rec.emit("harness_error", {"code": exc.code, "message": exc.message})
    except Exception as exc:  # harness bug: visible, never swallowed into a pass
        status, reason = "harness_error", f"unexpected {type(exc).__name__}: {exc}"
        rec.emit("harness_error", {"code": "unexpected", "message": str(exc)[:200]})
    store.execute(
        "UPDATE attempts SET status=?, error_reason=?, finished_utc=?"
        " WHERE run_id=? AND case_id=? AND attempt=?",
        (status, reason, utc_now_iso(), run_id, case.case_id, attempt),
    )
    return status


def persist_scores(
    store: Store, run_id: str, case_id: str, attempt: int, scores: list[Score]
) -> None:
    with store.transaction():
        for s in scores:
            store.execute(
                "INSERT INTO scores(run_id, case_id, attempt, metric_id, scope, numerator,"
                " denominator, unit, scorer_version, evidence_event_ids, status, reason)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    case_id,
                    attempt,
                    s.metric_id,
                    s.scope,
                    s.numerator,
                    s.denominator,
                    s.unit,
                    s.scorer_version,
                    json.dumps(s.evidence_event_ids),
                    s.status,
                    s.reason,
                ),
            )


def execute_run(
    store: Store,
    run_id: str,
    cases: dict[str, CompiledCase],
    agent_id: str,
    *,
    allow_fixtures: bool,
    case_ids: list[str] | None = None,
) -> dict[str, Any]:
    validate_agent_id(agent_id, allow_fixtures=allow_fixtures)
    selected = sorted(cases) if case_ids is None else list(case_ids)
    unknown = [c for c in selected if c not in cases]
    if unknown:
        raise DatasetError(f"unknown case ids requested: {unknown}")
    if store.query_one("SELECT 1 FROM runs WHERE run_id=?", (run_id,)) is not None:
        raise StorageError(f"run {run_id!r} already exists; runs are immutable")
    chosen = {c: cases[c] for c in selected}
    manifest = build_manifest(agent_id=agent_id, corpus_hash=cohort_hash(chosen))
    manifest_json = canonical_json(manifest.model_dump(mode="json"))
    from callbench.canonical import sha256_hex

    with store.transaction():
        store.execute(
            "INSERT INTO runs(run_id, created_utc, mode, agent_id, cohort_hash, manifest_json,"
            " manifest_sha256, status) VALUES (?,?,?,?,?,?,?, 'running')",
            (
                run_id,
                utc_now_iso(),
                manifest.mode,
                agent_id,
                manifest.corpus_hash,
                manifest_json,
                sha256_hex(manifest_json),
            ),
        )
        for case in chosen.values():
            store.execute(
                "INSERT INTO cases(run_id, case_id, family_id, split, case_sha256, label_sha256)"
                " VALUES (?,?,?,?,?,?)",
                (
                    run_id,
                    case.case_id,
                    case.family_id,
                    case.split,
                    case.case_sha256,
                    case.label_sha256,
                ),
            )
    counts = {"complete": 0, "agent_error": 0, "harness_error": 0}
    try:
        for case in chosen.values():
            status = run_case(store, run_id, case, agent_id, allow_fixtures=allow_fixtures)
            counts[status] += 1
            if status in {"complete", "agent_error"}:
                persist_scores(
                    store,
                    run_id,
                    case.case_id,
                    0,
                    score_attempt(store, run_id, case.case_id, 0, case.label),
                )
    except Exception as exc:
        store.execute("UPDATE runs SET status='incomplete' WHERE run_id=?", (run_id,))
        raise ScorerError(f"run {run_id!r} stopped before completion: {exc}") from exc
    # artifact verification before marking complete
    missing = store.query_one(
        "SELECT COUNT(*) AS n FROM attempts WHERE run_id=? AND status IN ('running','incomplete')",
        (run_id,),
    )
    assert missing is not None
    final = "complete" if int(missing["n"]) == 0 else "incomplete"
    store.execute("UPDATE runs SET status=? WHERE run_id=?", (final, run_id))
    return {"run_id": run_id, "agent_id": agent_id, "status": final, "cases": selected, **counts}
