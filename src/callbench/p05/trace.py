"""Timed interruption trace: real disclosure audio, real monotonic pacing, independent scoring.

1. PACED: play the approved notice, barge in part way, offer late and disordered reports, then
   replay it completely under a new generation id. Timings are application-side measurements.
2. CONTRACT REPLAY: feed the MEASURED sample ranges into the existing controller, ledger and
   oracle on the virtual scheduler. Virtual milliseconds there only order events.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from callbench.agent.replay import policy_for_voice
from callbench.canonical import digest_of
from callbench.cases2 import load_dataset_v2
from callbench.p05.clocks import NS, Clock
from callbench.p05.journal import Journal, P05Error
from callbench.p05.paced import Output, PacedPlayer, timing_summary
from callbench.replay.runner import persist_scores
from callbench.replay.runner2 import begin_run_v2, run_case_v2
from callbench.scoring.oracle2 import score_attempt_v2
from callbench.speech.audio import Pcm, write_wav
from callbench.speech.voice import EspeakVoice
from callbench.storage import Store
from callbench.workflow_policy import load_workflow_policy

DISCLOSURE = "disc-std@1"
CASE = "v2-q05"


class _Cached:
    """A voice that returns the audio already synthesised for the trace."""

    kind = "cached"
    config: dict[str, object] = {}

    def __init__(self, pcm: Pcm) -> None:
        self.pcm = pcm

    def say(self, text: str) -> Pcm:
        return self.pcm


def run_trace(
    directory: Path,
    dataset: Path,
    clock: Clock,
    output: Output,
    pcm: Pcm | None = None,
    *,
    cancel_fraction: float = 0.4,
) -> dict[str, Any]:
    if (directory / "journal.jsonl").exists():
        raise P05Error("trace directory already used; choose a new one")
    if not 0 < cancel_fraction < 1:
        raise P05Error("cancel_fraction must be between 0 and 1")
    directory.mkdir(parents=True, exist_ok=True)
    policy = load_workflow_policy()[0]
    version = policy.disclosure["disc-std"]["1"]
    pcm = pcm if pcm is not None else EspeakVoice("en-us", 175).say(version.text)
    write_wav(directory / "notice.wav", pcm)
    sha = policy.approved_hashes()[DISCLOSURE]
    journal = Journal(directory / "journal.jsonl")
    player = PacedPlayer("trace", policy.approved_hashes(), clock, output, journal)
    first = player.queue(DISCLOSURE, sha, pcm)
    cancelled = player.play(first, cancel_at_sample=int(pcm.n * cancel_fraction))
    heard = cancelled.credited_samples
    hostile = {
        "late_remainder_after_ack": player.late_report(first, sha, heard, pcm.n),
        "duplicate_prefix_after_ack": player.late_report(first, sha, 0, heard),
    }
    second = player.queue(DISCLOSURE, sha, pcm)
    completed = player.play(second)
    hostile["old_generation_after_replay"] = player.late_report(first, sha, 0, pcm.n)
    output.close()
    if cancelled.complete or not completed.complete or not 0 < heard < pcm.n:
        raise P05Error(f"trace did not interrupt then complete: heard {heard} of {pcm.n}")

    case = load_dataset_v2(dataset)[CASE]
    queued = cancelled.first_frame_accepted_ns or cancelled.queued_ns
    cancel_ms = max(1, ((cancelled.cancel_requested_ns or queued) - queued) * 1000 // NS)
    changes: dict[str, dict[str, Any]] = {
        "p1": {"delay_ms": cancel_ms, "end": heard},
        "bi": {"delay_ms": cancel_ms + 1},
        "ack1": {"delay_ms": cancel_ms + 2},
        "late1": {"delay_ms": cancel_ms + 3, "start": heard, "end": pcm.n},
        "g2a": {"delay_ms": pcm.n * 1000 // pcm.rate + 1, "start": 0, "end": pcm.n},
    }
    stimuli = tuple(
        s.model_copy(update=changes[s.stimulus_id])
        for s in case.stimuli
        if s.stimulus_id in changes
    )
    if len(stimuli) != len(changes):
        raise P05Error(f"{CASE} no longer has the expected stimuli")
    from dataclasses import replace

    case = replace(case, stimuli=stimuli)
    timed = policy_for_voice(policy, _Cached(pcm))
    store = Store(directory / "contract.db")
    try:
        begin_run_v2(
            store, "trace", {CASE: case}, "reference", [CASE], allow_fixtures=False,
            policy_hash=digest_of(timed.model_dump(mode="json")),
        )  # fmt: skip
        status = run_case_v2(store, "trace", case, "reference", allow_fixtures=False, policy=timed)
        scores = score_attempt_v2(store, "trace", CASE, 0, case.label, timed)
        persist_scores(store, "trace", CASE, 0, scores)
        events = [
            (r["event_type"], json.loads(r["payload_json"]))
            for r in store.query(
                "SELECT event_type, payload_json FROM events WHERE run_id='trace' ORDER BY seq"
            )
        ]
    finally:
        store.close()
    amounts = [
        p["data"]["generation_id"]
        for k, p in events
        if k == "agent_act" and p["kind"] == "quote_amount"
    ]
    report = {
        "evidence": "paced application writes" if clock.kind == "monotonic" else "SIMULATED clock",
        "output": output.name,
        "samples": pcm.n,
        "rate": pcm.rate,
        "cancel_at_sample": int(pcm.n * cancel_fraction),
        "interrupted": asdict(cancelled),
        "replay": asdict(completed),
        "timing_ns": {first: timing_summary(cancelled), second: timing_summary(completed)},
        "hostile_reports": hostile,
        "stale_frames": player.sink.ledger.generations[first].stale_frames,
        "contract_replay": {
            "status": status,
            "amount_acts_by_generation": amounts,
            "scores": {s.metric_id: s.status for s in scores},
        },
    }
    (directory / "trace.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
