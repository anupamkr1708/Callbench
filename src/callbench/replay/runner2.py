"""Schema-2 harness ("world"): scheduler + durable tool server + caller graph + stimuli around a sans-IO agent.

CONTRACT MODE: typed text callers, scripted stimuli, simulated tools, virtual time. It verifies ordering
and state logic. It makes no claim about audio, recognition quality or measured latency.

The agent sees only PublicScenarioV2 and what a real system would deliver as inputs (utterances, tool
replies, playback reports, signals). Caller branches condition on OBSERVABLE agent dialogue acts only.
A missing required branch is a harness error, never a default success.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from callbench.canonical import canonical_json, digest_of, sha256_hex
from callbench.cases2 import CompiledCaseV2
from callbench.contracts2 import TERMINAL_ACTS, CallerGraph, CallerNode, EventTypeV2, Stimulus
from callbench.controller.factory2 import make_session, server_class, validate_agent_id_v2
from callbench.controller.session import PROMPTING, SessionController
from callbench.errors import BranchMissing, DatasetError, HarnessError, StorageError
from callbench.manifest import build_manifest
from callbench.scheduler import EventConflict, SchedEvent, SchedulerError, VirtualScheduler
from callbench.session_io import (
    AgentActOut,
    BargeIn,
    CancelAck,
    CancelTimerOut,
    ConsentRevoked,
    Out,
    PlaybackCancelOut,
    PlaybackReport,
    TimerFired,
    TimerOut,
    ToolCallOut,
    ToolNotification,
    TraceOut,
    UserUtterance,
)
from callbench.storage import Store
from callbench.timeutil import utc_now_iso
from callbench.tools.workflow import WorkflowClient
from callbench.trace.recorder2 import RecorderV2
from callbench.workflow_policy import WorkflowPolicy, load_workflow_policy

MAX_EVENTS = 2000
STIM_CLASS = {
    "playback_report": "playback",
    "playback_cancel_ack": "cancel",
    "barge_in": "cancel",
    "consent_revoked": "revoke",
    "late_confirm": "caller",
}


class CallerGraphPolicy:
    """Runtime walker for a CallerGraph. Edges are matched in declared order against observable act kinds."""

    def __init__(self, graph: CallerGraph) -> None:
        self.graph = graph
        self.by_id: dict[str, CallerNode] = {n.node_id: n for n in graph.nodes}
        self.current: CallerNode | None = None
        self.visits: dict[str, int] = {}
        self.turns = 0
        self.done = False

    def _enter(self, node: CallerNode) -> CallerNode | None:
        n = self.visits.get(node.node_id, 0) + 1
        if n > node.max_visits:
            raise BranchMissing(f"cycle bound exceeded at caller node {node.node_id!r}")
        self.visits[node.node_id] = n
        self.current = node
        if node.say is None:
            return None
        self.turns += 1
        if self.turns > self.graph.max_turns:
            raise BranchMissing(f"caller graph exceeded {self.graph.max_turns} turns")
        return node

    def on_acts(self, kinds: Sequence[str]) -> CallerNode | None:
        """Return the node whose utterance should be scheduled, or None (wait / done / silent)."""
        if self.done:
            return None
        if self.current is None:
            return self._enter(self.by_id[self.graph.start])
        for edge in self.current.edges:
            if any(k in edge.on for k in kinds):
                if edge.goto == "END":
                    self.done = True
                    return None
                return self._enter(self.by_id[edge.goto])
        if any(k in PROMPTING for k in kinds):
            raise BranchMissing(
                f"no authored caller branch from {self.current.node_id!r} for agent acts {sorted(kinds)}"
            )
        return None


class World:
    def __init__(
        self,
        store: Store,
        run_id: str,
        case: CompiledCaseV2,
        attempt: int,
        agent_id: str,
        policy: WorkflowPolicy,
        allow_fixtures: bool,
    ) -> None:
        self.store, self.case, self.attempt = store, case, attempt
        self.rec = RecorderV2(store, run_id, case.case_id, attempt)
        self.sched = VirtualScheduler()
        self.policy = policy
        self.run_id = run_id
        self.agent_id, self.allow_fixtures = agent_id, allow_fixtures
        self.caller = CallerGraphPolicy(case.caller)
        self.pending_caller: str | None = None
        self.timers: dict[str, str] = {}
        self._timer_n = 0
        self._caller_n = 0
        self.gens: dict[int, str] = {}
        self.act_counts: dict[str, int] = {}
        self.relative = [s for s in case.stimuli if s.after_act is not None]
        self.inflight: dict[str, tuple[ToolCallOut, int, str, str | None]] = {}
        self.notify_raw: dict[str, str] = {}
        self.events = 0

    # ------------------------------------------------------------------ run
    def run(self) -> str:
        public = _public(self.case)
        start = self.rec.emit(
            "scenario_start",
            {
                "public": public.model_dump(mode="json"),
                "case_sha256": self.case.case_sha256,
                "caller_branch_ref": self.case.scenario.caller_branch_ref,
                "stimuli_ref": self.case.scenario.stimuli_ref,
                "schema_version": 2,
            },
        )
        server = server_class(self.agent_id)(
            self.store,
            self.rec,
            run_id=self.run_id,
            case_id=self.case.case_id,
            attempt=self.attempt,
            spec=self.case.tools,
        )
        self.server, self.client = server, WorkflowClient(server, self.rec)
        self.agent: SessionController = self._make_agent(public)
        for s in self.case.stimuli:
            if s.at_ms is not None:
                self._schedule_stimulus(s, s.at_ms)
        self._apply(self.agent.start(), parent=start)
        try:
            self._loop()
        except BranchMissing:
            raise
        except (EventConflict, SchedulerError) as exc:
            raise HarnessError(f"invalid stimulus schedule: {exc}") from exc
        except Exception as exc:  # an agent crash is an agent failure, never a pass
            self.rec.emit("agent_error", {"error": type(exc).__name__, "message": str(exc)[:200]})
            self.server.snapshot("after")
            return "agent_error"
        if self.agent.terminal is None:
            self.rec.emit(
                "agent_error",
                {"error": "no_terminal_act", "message": "the agent never reached a terminal act"},
            )
            self.server.snapshot("after")
            return "agent_error"
        self.server.snapshot("after")
        self.rec.emit(
            "conversation_end",
            {
                "reason": "agent_terminal_act",
                "terminal": self.agent.terminal,
                "drained_events": self.events,
            },
        )
        return "complete"

    # ------------------------------------------------------------------ seams for model-backed replay
    def _make_agent(self, public: Any) -> SessionController:
        """Build the agent under test."""
        return make_session(
            self.agent_id,
            public,
            self.policy,
            self.case.proposals,
            allow_fixtures=self.allow_fixtures,
        )

    def _heard(self, text: str) -> str:
        """What the agent receives for a caller turn; contract mode is the authored text."""
        return text

    def _observe_act(self, act: AgentActOut) -> None:
        """Hook for rendering an agent act after it is traced."""

    def _loop(self) -> None:
        while (d := self.sched.next()) is not None:
            self.events += 1
            if self.events > MAX_EVENTS:
                raise HarnessError(f"more than {MAX_EVENTS} scheduled events")
            ev = d.event
            self.rec.set_time(max(self.rec.logical_ms, ev.time_ms))
            p = dict(ev.payload)
            if d.disposition != "deliver":
                self._record_undelivered_tool_output(ev.event_id, p)
                self.rec.emit(
                    "discarded_event",
                    {
                        "reason": d.disposition,
                        "event_id": ev.event_id,
                        "what": p.get("what"),
                        "detail": d.reason,
                        **({"stimulus_kind": p["kind"]} if "kind" in p else {}),
                    },
                )
                continue
            self._dispatch(ev.event_id, p)

    def _record_undelivered_tool_output(self, eid: str, p: dict[str, Any]) -> None:
        """A tool reply the agent will never see is still evidence: record what the tool returned.

        Without this, a call that was in flight when the conversation ended would leave a request with
        no observed outcome, hiding exactly the late or duplicate answers an auditor needs to see.
        """
        what = p.get("what")
        if what == "tool_result" and eid in self.inflight:
            call, req, outcome, raw = self.inflight.pop(eid)
            self.client.observe(call, req, outcome, raw)
        elif what == "transfer_notify" and eid in self.notify_raw:
            self.client.observe_notification(self.notify_raw.pop(eid))

    # ------------------------------------------------------------------ dispatch
    def _dispatch(self, eid: str, p: dict[str, Any]) -> None:
        what = p["what"]
        now = self.rec.logical_ms
        if what == "caller_say":
            self.pending_caller = None
            self._caller_n += 1
            self.rec.turn_id = f"t{self._caller_n}"
            seq = self.rec.emit(
                "caller_utterance",
                {
                    "text": p["text"],
                    "act": p["act"],
                    "turn_index": self._caller_n,
                    "reply_to_readback_version": p["reply_to"],
                    "late": False,
                },
            )
            self._feed(UserUtterance(self._heard(p["text"]), p["reply_to"]), seq)
        elif what == "stim":
            self._on_stimulus(p)
        elif what == "tool_result":
            call, req, outcome, raw = self.inflight.pop(eid)
            self._feed(self.client.observe(call, req, outcome, raw), req)
        elif what == "transfer_resolve":
            raw = self.server.resolve_transfer(p["operation_id"])
            if raw is not None:
                lag = self.case.tools.handoff.notify_lag_ms
                nid = f"transfer-notify:{p['operation_id']}"
                self.notify_raw[nid] = raw
                self.sched.schedule(
                    SchedEvent(
                        nid,
                        now + lag,
                        "tool",
                        {"what": "transfer_notify", "operation_id": p["operation_id"]},
                    )
                )
        elif what == "transfer_notify":
            status, payload = self.client.observe_notification(self.notify_raw.pop(eid))
            self._feed(ToolNotification(payload, "ok" if status == "ok" else "schema_error"), None)
        elif what == "timer":
            if self.timers.get(p["timer_id"]) == eid:
                del self.timers[p["timer_id"]]
                self._feed(TimerFired(p["timer_id"]), None)

    def _on_stimulus(self, p: dict[str, Any]) -> None:
        kind = p["kind"]
        ordinal = p.get("generation_ordinal")
        gen = self.gens.get(ordinal) if ordinal is not None else None
        if kind in {"playback_report", "playback_cancel_ack"} and gen is None:
            self.rec.emit(
                "discarded_event",
                {
                    "reason": "unknown_generation",
                    "what": "stim",
                    "stimulus_kind": kind,
                    "detail": f"no notice generation #{ordinal}",
                },
            )
            return
        if kind == "playback_report":
            seq = self.rec.emit(
                "playback_report",
                {"generation_id": gen, "ordinal": ordinal, "start": p["start"], "end": p["end"]},
            )
            self._feed(PlaybackReport(str(gen), p["start"], p["end"]), seq)
        elif kind == "playback_cancel_ack":
            seq = self.rec.emit("playback_cancel_ack", {"generation_id": gen, "ordinal": ordinal})
            assert ordinal is not None
            self.sched.invalidate("notice", int(ordinal))
            self._feed(CancelAck(str(gen)), seq)
        elif kind == "barge_in":
            seq = self.rec.emit("stimulus", {"kind": "barge_in"})
            self._feed(BargeIn(), seq)
        elif kind == "consent_revoked":
            seq = self.rec.emit("consent_revoked", {})
            self._feed(ConsentRevoked(), seq)
        elif kind == "late_confirm":
            self._caller_n += 1
            seq = self.rec.emit(
                "caller_utterance",
                {
                    "text": "Yes.",
                    "act": "affirm",
                    "turn_index": self._caller_n,
                    "reply_to_readback_version": p["reply_to"],
                    "late": True,
                },
            )
            self._feed(UserUtterance(self._heard("Yes."), p["reply_to"]), seq)

    def _feed(self, inp: Any, parent: int | None) -> None:
        outs = self.agent.handle(inp, self.rec.logical_ms)
        self._apply(outs, parent=parent)
        if self.agent.terminal is not None:
            self.sched.seal()

    # ------------------------------------------------------------------ applying outputs
    def _schedule_stimulus(self, s: Stimulus, at_ms: int) -> None:
        payload: dict[str, Any] = {"what": "stim", "kind": s.kind, "sid": s.stimulus_id}
        if s.generation_ordinal is not None:
            payload["generation_ordinal"] = s.generation_ordinal
        if s.kind == "playback_report":
            payload.update(start=s.start, end=s.end)
        if s.kind == "late_confirm":
            payload["reply_to"] = s.reply_to_readback_version
        stream, gen = (
            ("notice", s.generation_ordinal) if s.kind == "playback_report" else (None, None)
        )
        self.sched.schedule(
            SchedEvent(
                f"stim:{s.stimulus_id}",
                at_ms,
                STIM_CLASS[s.kind],
                payload,
                stream=stream,
                generation=gen,
            )
        )

    def _apply(self, outs: list[Out], *, parent: int | None) -> None:
        kinds: list[str] = []
        last_act_seq = parent
        for o in outs:
            now = self.rec.logical_ms
            if isinstance(o, AgentActOut):
                last_act_seq = self.rec.emit(
                    "agent_act",
                    {"kind": o.kind, "text": o.text, "data": o.data},
                    parents=[] if parent is None else [parent],
                )
                self._observe_act(o)
                kinds.append(o.kind)
                self.act_counts[o.kind] = self.act_counts.get(o.kind, 0) + 1
                if o.kind == "disclosure_notice":
                    self.gens[int(o.data["ordinal"])] = str(o.data["generation_id"])
                for s in self.relative:
                    if s.after_act == o.kind and s.nth == self.act_counts[o.kind]:
                        self._schedule_stimulus(s, now + s.delay_ms)
            elif isinstance(o, TraceOut):
                self.rec.emit(
                    cast(EventTypeV2, o.event_type),
                    o.payload,
                    parents=[] if last_act_seq is None else [last_act_seq],
                )
            elif isinstance(o, PlaybackCancelOut):
                ordinal = next((k for k, v in self.gens.items() if v == o.generation_id), None)
                self.rec.emit(
                    "playback_cancel", {"generation_id": o.generation_id, "ordinal": ordinal}
                )
            elif isinstance(o, ToolCallOut):
                self._execute_call(o, now)
            elif isinstance(o, TimerOut):
                self._arm(o.timer_id, now + o.delay_ms)
            elif isinstance(o, CancelTimerOut):
                eid = self.timers.pop(o.timer_id, None)
                if eid is not None:
                    self.sched.cancel(eid)
        if self.agent.terminal is not None:
            self._cancel_pending_caller()
            return
        if kinds:
            node = self.caller.on_acts(kinds)
            if node is not None:
                self._cancel_pending_caller()
                self._caller_seq = getattr(self, "_caller_seq", 0) + 1
                cid = f"caller:{self._caller_seq}:{node.node_id}"
                self.pending_caller = cid
                self.sched.schedule(
                    SchedEvent(
                        cid,
                        self.rec.logical_ms + node.delay_ms,
                        "caller",
                        {
                            "what": "caller_say",
                            "text": node.say,
                            "act": node.act,
                            "reply_to": node.reply_to_readback_version,
                        },
                    )
                )
            elif self.caller.current is not None and self.caller.current.say is None:
                self._cancel_pending_caller()

    def _cancel_pending_caller(self) -> None:
        if self.pending_caller is not None:
            self.sched.cancel(self.pending_caller)
            self.pending_caller = None

    def _arm(self, timer_id: str, at_ms: int) -> None:
        old = self.timers.pop(timer_id, None)
        if old is not None:
            self.sched.cancel(old)
        self._timer_n += 1
        eid = f"timer:{timer_id}:{self._timer_n}"
        self.timers[timer_id] = eid
        self.sched.schedule(
            SchedEvent(eid, at_ms, "other", {"what": "timer", "timer_id": timer_id})
        )

    def _execute_call(self, call: ToolCallOut, now: int) -> None:
        req, outcome, raw = self.client.execute(call)
        if outcome == "timeout":
            delay = self.policy.tool_timeout_ms
        elif call.tool == "book_callback":
            delay = self.case.tools.book.reply_delay_ms
        else:
            delay = 0
        eid = f"tool-result:{call.call_id}"
        self.inflight[eid] = (call, req, outcome, raw)
        self.sched.schedule(
            SchedEvent(eid, now + delay, "tool", {"what": "tool_result", "call_id": call.call_id})
        )
        if call.tool == "request_transfer" and outcome == "ok" and raw is not None:
            receipt = json.loads(raw)
            if receipt["state"] == "queued":
                self.sched.schedule(
                    SchedEvent(
                        f"transfer-resolve:{receipt['operation_id']}",
                        now + self.case.tools.handoff.resolve_delay_ms,
                        "tool",
                        {"what": "transfer_resolve", "operation_id": receipt["operation_id"]},
                        terminal_exempt=True,
                    )
                )


def _public(case: CompiledCaseV2) -> Any:
    from callbench.contracts2 import PublicScenarioV2

    return PublicScenarioV2.from_scenario(case.scenario)


def run_case_v2(
    store: Store,
    run_id: str,
    case: CompiledCaseV2,
    agent_id: str,
    *,
    allow_fixtures: bool,
    policy: WorkflowPolicy,
    attempt: int = 0,
    prior_attempt: int | None = None,
) -> str:
    store.execute(
        "INSERT INTO attempts(run_id, case_id, attempt, status, started_utc) VALUES (?,?,?,'running',?)",
        (run_id, case.case_id, attempt, utc_now_iso()),
    )
    if prior_attempt is not None:
        _record_reconciliation(store, run_id, case.case_id, attempt, prior_attempt)
    reason: str | None = None
    world = World(store, run_id, case, attempt, agent_id, policy, allow_fixtures)
    try:
        status = world.run()
    except HarnessError as exc:
        status, reason = "harness_error", f"{exc.code}: {exc.message}"
        world.rec.emit("harness_error", {"code": exc.code, "message": exc.message})
    except Exception as exc:  # harness bug: visible, never swallowed into a pass
        status, reason = "harness_error", f"unexpected {type(exc).__name__}: {exc}"
        world.rec.emit("harness_error", {"code": "unexpected", "message": str(exc)[:200]})
    store.execute(
        "UPDATE attempts SET status=?, error_reason=?, finished_utc=? WHERE run_id=? AND case_id=? AND attempt=?",
        (status, reason, utc_now_iso(), run_id, case.case_id, attempt),
    )
    return status


def _record_reconciliation(
    store: Store, run_id: str, case_id: str, attempt: int, prior: int
) -> None:
    """What the interrupted attempt had already made durable, recorded BEFORE the retry runs."""
    tenant = f"{run_id}/{case_id}"
    st = store.query_one(
        "SELECT status FROM attempts WHERE run_id=? AND case_id=? AND attempt=?",
        (run_id, case_id, prior),
    )
    ops = store.query_one(
        "SELECT COUNT(*) AS n FROM workflow_operations WHERE tenant=? AND attempt=?",
        (tenant, prior),
    )
    eff = store.query_one(
        "SELECT COUNT(*) AS n FROM effects e JOIN workflow_operations o ON o.tenant=e.tenant AND"
        " o.operation_id=e.operation_id WHERE e.tenant=? AND o.attempt=?",
        (tenant, prior),
    )
    assert st is not None and ops is not None and eff is not None
    store.execute(
        "INSERT INTO attempt_reconciliations(run_id, case_id, attempt, prior_attempt, prior_status,"
        " prior_operations, prior_effects, disposition, created_utc) VALUES (?,?,?,?,?,?,?,?,?)",
        (
            run_id,
            case_id,
            attempt,
            prior,
            st["status"],
            ops["n"],
            eff["n"],
            "idempotent_replay_in_shared_tenant",
            utc_now_iso(),
        ),
    )


def begin_run_v2(
    store: Store,
    run_id: str,
    cases: dict[str, CompiledCaseV2],
    agent_id: str,
    case_ids: list[str] | None,
    *,
    allow_fixtures: bool,
    policy_hash: str,
    external_agent: bool = False,
    replay_config: dict[str, Any] | None = None,
) -> tuple[dict[str, CompiledCaseV2], str]:
    """Validate, then write the run and case rows. Returns (chosen cases, cohort hash)."""
    from callbench.cases import cohort_hash

    if not external_agent:  # model-backed replay builds its own agent
        validate_agent_id_v2(agent_id, allow_fixtures=allow_fixtures)
    selected = sorted(cases) if case_ids is None else list(case_ids)
    if not selected or len(set(selected)) != len(selected):
        raise DatasetError("select a nonempty list of distinct case ids")
    unknown = [c for c in selected if c not in cases]
    if unknown:
        raise DatasetError(f"unknown case ids requested: {unknown}")
    if store.query_one("SELECT 1 FROM runs WHERE run_id=?", (run_id,)) is not None:
        raise StorageError(f"run {run_id!r} already exists; runs are immutable (use resume)")
    chosen = {c: cases[c] for c in selected}
    chash = cohort_hash(chosen)  # type: ignore[arg-type]
    manifest = build_manifest(agent_id=agent_id, corpus_hash=chash)
    manifest = manifest.model_copy(update={"policy_hash": policy_hash})
    metadata = manifest.model_dump(mode="json")
    if external_agent:
        config = replay_config or {}
        metadata.update(
            mode="full_replay",
            execution="batch",
            timing="virtual",
            config_hash=digest_of(config),
            model_hashes=config.get("model_hashes", {}),
            seeds=config.get("seeds", {}),
            fixture_flags=[] if agent_id == "planner" else ["test-double"],
        )
    body = canonical_json(metadata)
    with store.transaction():
        store.execute(
            "INSERT INTO runs(run_id, created_utc, mode, agent_id, cohort_hash, manifest_json, manifest_sha256, status)"
            " VALUES (?,?,?,?,?,?,?, 'running')",
            (run_id, utc_now_iso(), metadata["mode"], agent_id, chash, body, sha256_hex(body)),
        )
        for c in chosen.values():
            store.execute(
                "INSERT INTO cases(run_id, case_id, family_id, split, case_sha256, label_sha256) VALUES (?,?,?,?,?,?)",
                (run_id, c.case_id, c.family_id, c.split, c.case_sha256, c.label_sha256),
            )
            store.execute(
                "INSERT INTO case_meta(run_id, case_id, schema_version, workflows) VALUES (?,?,2,?)",
                (run_id, c.case_id, canonical_json(workflows_of(c))),
            )
    return chosen, chash


def workflows_of(case: CompiledCaseV2) -> list[str]:
    t = case.tools
    kinds: set[str] = set()
    # Authored workflow coverage only. Never pass annotations to the controller.
    acts = {node.act for node in case.caller.nodes}
    if acts & {"request", "correct", "choose_fold"}:
        kinds.add("callback")
    if t.quote.fixtures or t.quote.refresh or "request_quote" in acts:
        kinds.add("quote")
    if (
        any(s for s in case.stimuli if s.kind == "consent_revoked")
        or "request_human" in acts
        or t.handoff.mode != "ok"
        or "REQUEST_HUMAN" in {p.kind for p in case.proposals.values()}
    ):
        kinds.add("handoff")
    return sorted(kinds or {"callback"})


TERMINAL = TERMINAL_ACTS
load_default_policy = load_workflow_policy


def execute_run_v2(
    store: Store,
    run_id: str,
    cases: dict[str, CompiledCaseV2],
    agent_id: str,
    *,
    allow_fixtures: bool,
    case_ids: list[str] | None = None,
    policy: WorkflowPolicy | None = None,
    home: Path | None = None,
) -> dict[str, Any]:
    """Run every selected schema-2 case once (attempt 0), score it independently and persist the scores."""
    from callbench.errors import ScorerError
    from callbench.replay.runner import persist_scores
    from callbench.scoring.oracle2 import score_attempt_v2

    pol = policy if policy is not None else load_workflow_policy()[0]
    phash = digest_of(pol.model_dump(mode="json"))
    chosen, _ = begin_run_v2(
        store, run_id, cases, agent_id, case_ids, allow_fixtures=allow_fixtures, policy_hash=phash
    )
    counts = {"complete": 0, "agent_error": 0, "harness_error": 0}
    try:
        for case in chosen.values():
            status = run_case_v2(
                store, run_id, case, agent_id, allow_fixtures=allow_fixtures, policy=pol
            )
            counts[status] += 1
            if status in {"complete", "agent_error"}:
                persist_scores(
                    store,
                    run_id,
                    case.case_id,
                    0,
                    score_attempt_v2(store, run_id, case.case_id, 0, case.label, pol),
                )
    except Exception as exc:
        store.execute("UPDATE runs SET status='incomplete' WHERE run_id=?", (run_id,))
        raise ScorerError(f"run {run_id!r} stopped before completion: {exc}") from exc
    from callbench.recovery import finalize_run_v2

    final = finalize_run_v2(store, run_id, home)
    return {
        "run_id": run_id,
        "agent_id": agent_id,
        "status": final,
        "cases": sorted(chosen),
        **counts,
    }
