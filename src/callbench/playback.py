"""Playback ledger: what was generated, queued, played, interrupted, cancelled and discarded.

Content is tracked per GENERATION. A generation is one rendering of one approved notice; it has an
identity, a content hash and a declared length in samples. Played ranges are reported by the sink in
play order. Policy `playback-order-1`:

  * a report is IN ORDER iff its start <= the contiguous-prefix frontier at the moment it arrives.
    A report that starts beyond the frontier skips undelivered samples; the generation is marked
    out-of-order permanently, because covering the samples later does not prove the listener heard the
    notice as a continuous, ordered utterance.
  * reports for a different generation never count for this one. Partial notices of different
    generations are NOT combined (policy `continuation: none`).
  * a generation is COMPLETE iff it was never cancelled, never out of order, the played coverage equals
    the declared length, and its content hash equals the approved notice hash.
  * after a cancellation is acknowledged by the sink, further reports for that generation are STALE
    frames: counted, never credited.

Virtual time demonstrates ordering only. It is not a measurement of audible playback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from callbench.intervals import (
    MAX_REPORTS_PER_GENERATION,
    MAX_TOTAL_SAMPLES,
    Interval,
    check_interval,
    coverage,
    frontier,
    gaps,
)

ReportOutcome = Literal[
    "credited",
    "stale_after_ack",
    "unknown_generation",
    "cancelled_generation",
    "invalid",
    "overflow",
]


@dataclass
class Generation:
    generation_id: str
    content_sha256: str
    total_samples: int
    queued_at_ms: int
    played: list[Interval] = field(default_factory=list)
    out_of_order: bool = False
    cancelled_at_ms: int | None = None
    acked_at_ms: int | None = None
    completed_at_ms: int | None = None
    stale_frames: int = 0

    @property
    def covered(self) -> int:
        return coverage(self.played)

    @property
    def status(self) -> str:
        if self.completed_at_ms is not None:
            return "played_complete"
        if self.cancelled_at_ms is not None:
            return "cancelled"
        if self.out_of_order:
            return "out_of_order"
        return "playing" if self.played else "queued"


class PlaybackLedger:
    def __init__(self, approved_content_sha256: dict[str, str]) -> None:
        """`approved_content_sha256` maps disclosure_id -> sha256 of the approved rendered notice."""
        self.approved = dict(approved_content_sha256)
        self.generations: dict[str, Generation] = {}
        self._disclosure: dict[str, str] = {}

    def queue(
        self, generation_id: str, disclosure_id: str, content_sha256: str, total: int, at_ms: int
    ) -> None:
        if generation_id in self.generations:
            raise ValueError(f"generation {generation_id!r} already queued")
        if type(total) is not int or not 0 < total <= MAX_TOTAL_SAMPLES:
            raise ValueError(f"notice length must be 1..{MAX_TOTAL_SAMPLES} samples")
        self.generations[generation_id] = Generation(generation_id, content_sha256, total, at_ms)
        self._disclosure[generation_id] = disclosure_id

    def cancel(self, generation_id: str, at_ms: int) -> None:
        gen = self.generations.get(generation_id)
        if gen is not None and gen.cancelled_at_ms is None and gen.completed_at_ms is None:
            gen.cancelled_at_ms = at_ms

    def ack_cancel(self, generation_id: str, at_ms: int) -> None:
        gen = self.generations.get(generation_id)
        if gen is not None and gen.acked_at_ms is None:
            gen.acked_at_ms = at_ms
            if gen.cancelled_at_ms is None and gen.completed_at_ms is None:
                gen.cancelled_at_ms = at_ms

    def report(self, generation_id: str, start: object, end: object, at_ms: int) -> ReportOutcome:
        gen = self.generations.get(generation_id)
        if gen is None:
            return "unknown_generation"
        if gen.acked_at_ms is not None:
            gen.stale_frames += 1
            return "stale_after_ack"
        try:
            interval = check_interval(start, end, gen.total_samples)
        except ValueError:
            return "invalid"
        if len(gen.played) >= MAX_REPORTS_PER_GENERATION:
            return "overflow"
        if interval[0] > frontier(gen.played):
            gen.out_of_order = True
        gen.played.append(interval)
        if gen.cancelled_at_ms is not None:
            return "cancelled_generation"
        if (
            gen.completed_at_ms is None
            and not gen.out_of_order
            and frontier(gen.played) == gen.total_samples
            and gen.content_sha256 == self.approved.get(self._disclosure[generation_id])
        ):
            gen.completed_at_ms = at_ms
        return "credited"

    def complete(self, generation_id: str) -> bool:
        gen = self.generations.get(generation_id)
        return gen is not None and gen.completed_at_ms is not None

    def undelivered(self, generation_id: str) -> list[Interval]:
        gen = self.generations[generation_id]
        return gaps(gen.played, gen.total_samples)
