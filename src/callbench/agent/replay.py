"""Causal replay: caller audio -> ASR -> planner -> guard -> tool -> renderer -> TTS -> sink -> oracle.

Time stays VIRTUAL (tool, timer and playback ordering come from the P02 scheduler). Component wall
times are recorded separately and are never summed into a conversational latency. Playback is a
paced SIMULATION through :class:`CausalSink`. The oracle reads authored caller acts and the
authoritative ledger, never the transcript or the agent's own success flags.

Provenance: new in P04; extends ``replay.runner2.World``.
"""

from __future__ import annotations

import json
import resource
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from callbench.agent.controller import PlannerController
from callbench.agent.planner import Planner
from callbench.canonical import canonical_json, sha256_hex
from callbench.cases2 import CompiledCaseV2
from callbench.contracts2 import Stimulus
from callbench.controller.session import SessionController
from callbench.errors import BranchMissing, CallBenchError, DatasetError
from callbench.replay.runner import persist_scores
from callbench.replay.runner2 import World, begin_run_v2
from callbench.session_io import AgentActOut
from callbench.speech import spoken
from callbench.speech.asr import AsrEngine
from callbench.speech.audio import Pcm, pcm_sha256, read_wav, write_wav
from callbench.speech.sink import CausalSink, SimulatedClock
from callbench.storage import Store
from callbench.timeutil import utc_now_iso
from callbench.workflow_policy import WorkflowPolicy

SINK_CHUNK = 16000  # 1 s at 16 kHz; bounded report count per notice


class AgentReplayError(CallBenchError):
    """Invalid replay configuration. Provenance: new in P04."""

    code = "agent_replay"


class Voice(Protocol):
    """Text to 16 kHz PCM. Provenance: new in P04."""

    kind: str
    config: dict[str, object]

    def say(self, text: str) -> Pcm:
        """Synthesise ``text``. Provenance: new in P04."""
        ...


@dataclass
class Stack:
    """The components under test. Provenance: new in P04."""

    planner: Planner
    asr: AsrEngine
    voice: Voice  # agent output
    caller: Voice  # synthetic caller input
    cross_check: AsrEngine | None = None
    recordings: dict[str, Path] = field(default_factory=dict)  # "case:turn" -> consented WAV
    locale: str = "en-US"
    spoken_renderer: bool = True

    def require_real(self) -> None:
        """Real mode refuses every test double. Provenance: new in P04."""
        parts = (self.planner, self.asr, self.voice, self.caller, self.cross_check)
        kinds = [p.kind if hasattr(p, "kind") else p.engine_kind for p in parts if p is not None]
        if "test-double" in kinds:
            raise AgentReplayError("real mode refuses test doubles")


class AgentWorld(World):
    """A P02 world whose agent hears audio and speaks audio. Provenance: new in P04."""

    def __init__(
        self,
        store: Store,
        run_id: str,
        case: CompiledCaseV2,
        policy: WorkflowPolicy,
        stack: Stack,
        out: Path,
    ) -> None:
        """Prepare one attempt. Provenance: new in P04."""
        super().__init__(store, run_id, case, 0, "planner", policy, False)
        self.stack, self.out = stack, out
        self._events = 0
        self._turn = 0
        self.zone = ZoneInfo(case.scenario.timezone)

    def record(self, kind: str, payload: dict[str, object]) -> None:
        """Append one evidence row; rows are immutable. Provenance: new in P04."""
        body = canonical_json(payload)
        self._events += 1
        self.store.execute(
            "INSERT INTO agent_events VALUES (?,?,?,?,?,?,?,?)",
            (
                self.run_id,
                self.case.case_id,
                0,
                self._events,
                kind,
                body,
                sha256_hex(body),
                utc_now_iso(),
            ),
        )

    def _make_agent(self, public: Any) -> SessionController:
        """Model-backed controller; no injected or scripted proposals. Provenance: new in P04."""
        return PlannerController(public, self.policy, self.stack.planner, self.record)

    def _save(self, pcm: Pcm) -> str:
        """Store audio once by content hash. Provenance: new in P04."""
        digest = pcm_sha256(pcm)
        path = self.out / f"{digest}.wav"
        if not path.exists():
            write_wav(path, pcm)
        return digest

    def _heard(self, text: str) -> str:
        """Synthesise or load the caller turn, then transcribe it. Provenance: new in P04."""
        self._turn += 1
        key = f"{self.case.case_id}:{self._turn}"
        recording = self.stack.recordings.get(key)
        pcm = read_wav(recording) if recording else self.stack.caller.say(text)
        final_frame = time.monotonic_ns()
        heard = self.stack.asr.transcribe(pcm).text
        done = time.monotonic_ns()
        payload: dict[str, object] = {
            "turn": self._turn,
            "track": "human-recording" if recording else "synthetic",
            "audio_sha256": self._save(pcm),
            "samples": pcm.n,
            "rate": pcm.rate,
            "hypothesis": heard,
            "asr_wall_ns": done - final_frame,
        }
        controller = self.agent
        assert isinstance(controller, PlannerController)
        controller.alternatives = ()
        if self.stack.cross_check is not None:
            other = self.stack.cross_check.transcribe(pcm).text
            controller.alternatives = (other,)
            payload["cross_check_hypothesis"] = other
        self.record("asr", payload)
        return heard

    def _observe_act(self, act: AgentActOut) -> None:
        """Render, synthesise and, for a notice, play through the sink. Provenance: new in P04."""
        quote = self.agent.quote
        if self.stack.spoken_renderer:
            rendered = spoken.render_act(act, self.policy, self.zone, self.stack.locale, quote)
        else:
            rendered = spoken.Spoken({"act": act.kind}, act.text, act.text, "display-1")
        started = time.monotonic_ns()
        pcm = self.stack.voice.say(rendered.spoken)
        elapsed = time.monotonic_ns() - started
        self.record(
            "tts",
            {
                **rendered.record(),
                "voice": self.stack.voice.config,
                "audio_sha256": self._save(pcm),
                "samples": pcm.n,
                "rate": pcm.rate,
                "synthesis_wall_ns": elapsed,
            },
        )
        if act.kind == "disclosure_notice":
            self._play_notice(act, pcm)

    def _play_notice(self, act: AgentActOut, pcm: Pcm) -> None:
        """Schedule playback reports only for ranges the paced sink credits. Provenance: P04."""
        total, rate = int(act.data["total_samples"]), int(act.data["sample_rate_hz"])
        if pcm.n != total or pcm.rate != rate:
            raise AgentReplayError("notice audio differs from the length the policy declares")
        clock = SimulatedClock()
        sink = CausalSink(self.policy.approved_hashes(), clock)
        gen, sha = str(act.data["generation_id"]), str(act.data["content_sha256"])
        key = f"{act.data['disclosure_id']}@{act.data['disclosure_version']}"
        sink.queue(gen, key, sha, total, rate)
        sink.start(gen)
        now = self.rec.logical_ms
        for index, start in enumerate(range(0, total, SINK_CHUNK)):
            end = min(total, start + SINK_CHUNK)
            clock.advance_samples(end - start, rate)
            if sink.acknowledge(gen, sha, start, end) != "credited":
                raise AgentReplayError("simulated sink rejected its own range")
            stimulus = Stimulus(
                stimulus_id=f"sink-{gen}-{index}",
                kind="playback_report",
                at_ms=now + clock.now_ns // 1_000_000,
                generation_ordinal=int(act.data["ordinal"]),
                start=start,
                end=end,
            )
            assert stimulus.at_ms is not None
            self._schedule_stimulus(stimulus, stimulus.at_ms)
        self.record("sink", {"generation_id": gen, "mode": "paced-simulation", "samples": total})


def policy_for_voice(policy: WorkflowPolicy, voice: Voice) -> WorkflowPolicy:
    """Replace fixture notice lengths with the measured lengths of this voice. Provenance: P04."""
    disclosure = {
        did: {
            ver: d.model_copy(update={"virtual_samples": voice.say(d.text).n})
            for ver, d in versions.items()
        }
        for did, versions in policy.disclosure.items()
    }
    return policy.model_copy(update={"disclosure": disclosure})


def model_backed_case(case: CompiledCaseV2, policy: WorkflowPolicy) -> CompiledCaseV2:
    """Drop fixture playback reports that describe one clean full play; refuse the rest.

    Cases that test partial, disordered or cancelled playback stay contract-mode only.
    Provenance: new in P04.
    """
    lengths = {d.virtual_samples for v in policy.disclosure.values() for d in v.values()}
    reports = [s for s in case.stimuli if s.kind == "playback_report"]
    others = [s for s in case.stimuli if s.kind != "playback_report"]
    frontier = 0
    clean = all(s.generation_ordinal == 1 for s in reports)
    for s in reports:
        clean = clean and s.start == frontier and isinstance(s.end, int)
        frontier = s.end if isinstance(s.end, int) else frontier
    clean = clean and (not reports or frontier in lengths)
    if case.proposals or not clean or any(s.kind == "playback_cancel_ack" for s in others):
        raise AgentReplayError(f"{case.case_id} depends on injected proposals or fixture playback")
    return replace(case, stimuli=type(case.stimuli)(others))


def run_agent(
    store: Store,
    run_id: str,
    cases: dict[str, CompiledCaseV2],
    case_ids: list[str],
    policy: WorkflowPolicy,
    stack: Stack,
    out: Path,
    *,
    real: bool,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run cases once each and score them with the independent oracle. Provenance: new in P04."""
    from callbench.canonical import digest_of
    from callbench.recovery import finalize_run_v2
    from callbench.scoring.oracle2 import score_attempt_v2

    if real:
        stack.require_real()
    if not case_ids or len(set(case_ids)) != len(case_ids):
        raise DatasetError("select at least one case and do not repeat case ids")
    missing = [c for c in case_ids if c not in cases]
    if missing:
        raise DatasetError(f"unknown case ids requested: {missing}")
    selected = {cid: model_backed_case(cases[cid], policy) for cid in case_ids}
    out.mkdir(parents=True, exist_ok=True)
    timed = policy_for_voice(policy, stack.voice)
    begin_run_v2(
        store,
        run_id,
        cases,
        "planner" if real else "planner-double",
        case_ids,
        allow_fixtures=False,
        policy_hash=digest_of(timed.model_dump(mode="json")),
        external_agent=True,
        replay_config=config,
    )
    results: dict[str, Any] = {}
    for cid in case_ids:
        store.execute(
            "INSERT INTO attempts(run_id, case_id, attempt, status, started_utc)"
            " VALUES (?,?,0,'running',?)",
            (run_id, cid, utc_now_iso()),
        )
        world = AgentWorld(store, run_id, selected[cid], timed, stack, out)
        reason: str | None = None
        try:
            status = world.run()
        except BranchMissing as exc:
            # The agent asked something the scripted caller cannot answer: the task failed.
            status, reason = "agent_error", f"unscripted_agent_turn: {str(exc)[:200]}"
            world.rec.emit("agent_error", {"error": "BranchMissing", "message": str(exc)[:200]})
            world.server.snapshot("after")
        except Exception as exc:  # harness or component fault, never a pass
            status, reason = "harness_error", f"{type(exc).__name__}: {str(exc)[:200]}"
            world.rec.emit("harness_error", {"code": "unexpected", "message": reason[:200]})
        store.execute(
            "UPDATE attempts SET status=?, error_reason=?, finished_utc=?"
            " WHERE run_id=? AND case_id=? AND attempt=0",
            (status, reason, utc_now_iso(), run_id, cid),
        )
        scores = []
        if status != "harness_error":
            scores = score_attempt_v2(store, run_id, cid, 0, cases[cid].label, timed)
            persist_scores(store, run_id, cid, 0, scores)
        results[cid] = {
            "status": status,
            "error": reason,
            "scores": {s.metric_id: s.status for s in scores},
        }
    finalize_run_v2(store, run_id, None)
    return {
        "run_id": run_id,
        "mode": "model-batch-replay" if real else "TEST-DOUBLE (not model evidence)",
        "cases": results,
        "planner": planner_summary(store, run_id),
        "harness_peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def planner_outputs(store: Store, run_id: str) -> dict[str, list[dict[str, Any]]]:
    """Keep public input fingerprints and outcomes alongside each raw response."""
    out: dict[str, list[dict[str, Any]]] = {}
    for row in store.query(
        "SELECT case_id, payload_json FROM agent_events WHERE run_id=? AND kind='planner'"
        " ORDER BY case_id, seq",
        (run_id,),
    ):
        call = json.loads(row["payload_json"])
        key = f"{row['case_id']}/{call['request_id']}"
        out.setdefault(key, []).append(call)
    return out


def compare_runs(store: Store, run_a: str, run_b: str) -> dict[str, Any]:
    """Only successful calls on matching inputs can demonstrate repeatability."""
    a, b = planner_outputs(store, run_a), planner_outputs(store, run_b)
    different, inconclusive = [], []
    identical = 0
    for key in sorted(a.keys() & b.keys()):
        left, right = a[key], b[key]
        if len(left) != len(right) or any(
            x.get("outcome") != "ok"
            or y.get("outcome") != "ok"
            or not x.get("input_sha256")
            or x["input_sha256"] != y.get("input_sha256")
            or x.get("meta", {}).get("rendered_sha256") != y.get("meta", {}).get("rendered_sha256")
            for x, y in zip(left, right, strict=True)
        ):
            inconclusive.append(key)
        elif any(x["raw_output"] != y["raw_output"] for x, y in zip(left, right, strict=True)):
            different.append(key)
        else:
            identical += 1
    return {
        "paired": identical + len(different),
        "identical": identical,
        "different": different,
        "inconclusive": inconclusive,
        "unpaired": sorted(a.keys() ^ b.keys()),
    }


def planner_summary(store: Store, run_id: str) -> dict[str, Any]:
    """Raw model validity, independent of what was safe to execute. Provenance: new in P04."""
    rows = store.query("SELECT kind, payload_json FROM agent_events WHERE run_id=?", (run_id,))
    calls = [json.loads(r["payload_json"]) for r in rows if r["kind"] == "planner"]
    errors: dict[str, int] = {}
    for call in calls:
        if call["validation_error"]:
            errors[call["validation_error"]] = errors.get(call["validation_error"], 0) + 1
    return {
        "calls": len(calls),
        "schema_valid": len(calls) - sum(errors.values()),
        "invalid_by_reason": errors,
        "grounding_rejections": sum(r["kind"] == "guard" for r in rows),
    }
