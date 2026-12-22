"""Print traced P05 edge cases from the production functions. Simulated clock; no models."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from callbench.p05 import metrics, stats
from callbench.p05.clocks import NS, FakeClock
from callbench.p05.journal import EvidenceError, Journal, read_journal
from callbench.p05.paced import NullOutput, PacedPlayer
from callbench.speech.audio import Pcm

SHA = "a" * 64


def show(title: str, value: object) -> None:
    print(f"{title}: {json.dumps(value, sort_keys=True)}")


def main() -> None:
    pcm = Pcm(np.ones(1600, np.int16), 16000)
    with tempfile.TemporaryDirectory() as tmp:
        clock = FakeClock()
        journal = Journal(Path(tmp) / "j.jsonl")
        player = PacedPlayer("edge", {"d@1": SHA}, clock, NullOutput(), journal)
        for label, at in (("barge-in at sample 0", 0), ("barge-in at last sample", 1599),
                          ("barge-in after the end", 1600)):  # fmt: skip
            r = player.play(player.queue("d@1", SHA, pcm), cancel_at_sample=at)
            show(label, {"credited": r.credited_samples, "complete": r.complete})
        first = "edge:g0001"
        show("stale frame after cancel ack", player.late_report(first, SHA, 0, 1600))
        again = PacedPlayer("edge", {"d@1": SHA}, clock, NullOutput(), journal)
        show("id after restart", again.queue("d@1", SHA, pcm))
        show("old id after restart", again.late_report(first, SHA, 0, 1))
        gen = again.queue("d@1", SHA, pcm)
        again.sink.start(gen)
        clock.advance_ns(NS)
        show("gap then fill", [again.late_report(gen, SHA, 800, 1600),
                               again.late_report(gen, SHA, 0, 1600), again.sink.complete(gen)])  # fmt: skip
        try:
            journal.append("playback", first, "fixture", {})
        except EvidenceError as exc:
            show("duplicate receipt", exc.message)
        with open(journal.path, "a", encoding="utf-8") as fh:
            fh.write('{"torn')
        try:
            read_journal(journal.path)
        except EvidenceError as exc:
            show("torn journal", exc.message)

    def asr(item: str, ref: str | None, hyp: str) -> metrics.AsrObs:
        return metrics.AsrObs(item, item, "completed", ref, hyp, ref is None, (), 1, 1)

    for title, rows in (("zero reference words", [asr("s", None, "thank you")]),
                        ("WER above 100%", [asr("a", "yes", "no not at all")])):  # fmt: skip
        m = metrics.asr_metrics(rows)[0]
        show(title, {k: m[k] for k in ("numerator", "denominator", "value", "status")})
    missing = stats.paired_summary({"a": ("f", 1.0, None)}, seed=1)
    show("missing arm", {k: missing[k] for k in ("paired", "status", "unpaired_ids")})
    ids = {f"big{i}": ("big", 0.0, 1.0) for i in range(30)}
    ids |= {f"s{i}": (f"small{i}", 1.0, 1.0) for i in range(10)}
    dom = stats.paired_summary(ids, seed=3)
    show("dominating family", {k: dom[k] for k in (
        "case_weighted_difference", "family_weighted_difference", "largest_family_share")})  # fmt: skip


if __name__ == "__main__":
    main()
