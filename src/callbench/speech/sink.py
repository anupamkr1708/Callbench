"""Causal playback sink accounting over the P02 :class:`PlaybackLedger`.

A queued buffer proves nothing. A range is credited only if the sink acknowledges it for the right
generation and content hash, and the monotonic time since playback started makes it feasible.
``PacedSink`` results are SIMULATED playback; they cannot prove what a person heard.

Provenance: new in P04; interval and ordering rules are delegated to ``callbench.playback``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from callbench.playback import PlaybackLedger

NS = 1_000_000_000


@dataclass
class _Stream:
    """State of one generation. Provenance: new in P04."""

    content_sha256: str
    total: int
    rate: int
    started_ns: int | None = None


class CausalSink:
    """Validate sink acknowledgements against elapsed monotonic time. Provenance: new in P04."""

    def __init__(self, approved: dict[str, str], clock_ns: Callable[[], int]) -> None:
        """Create a sink with approved ``disclosure -> sha256``. Provenance: new in P04."""
        self.ledger = PlaybackLedger(approved)
        self._clock = clock_ns
        self._streams: dict[str, _Stream] = {}

    def queue(self, gen: str, disclosure: str, sha256: str, total: int, rate: int) -> None:
        """Register audio that has NOT been heard yet. Provenance: new in P04."""
        if type(rate) is not int or rate <= 0:
            raise ValueError("sample rate must be a positive integer")
        self.ledger.queue(gen, disclosure, sha256, total, self._clock() // 1_000_000)
        self._streams[gen] = _Stream(sha256, total, rate)

    def start(self, gen: str) -> None:
        """Record the moment the first sample was handed to the device. Provenance: new in P04."""
        stream = self._streams[gen]
        if stream.started_ns is None:
            stream.started_ns = self._clock()

    def acknowledge(self, gen: str, sha256: str, start: int, end: int) -> str:
        """Credit ``[start, end)`` only if it could have been played. Provenance: new in P04."""
        stream = self._streams.get(gen)
        if stream is None:
            return "unknown_generation"
        if sha256 != stream.content_sha256:
            return "wrong_hash"
        if stream.started_ns is None:
            return "not_started"
        now = self._clock()
        feasible = (now - stream.started_ns) * stream.rate // NS  # floor: never round up
        if type(end) is int and end > feasible:
            return "infeasible"
        return self.ledger.report(gen, start, end, now // 1_000_000)

    def cancel(self, gen: str) -> None:
        """Request cancellation. Provenance: new in P04."""
        self.ledger.cancel(gen, self._clock() // 1_000_000)

    def ack_cancel(self, gen: str) -> None:
        """Sink confirmed it stopped; later frames are stale. Provenance: new in P04."""
        self.ledger.ack_cancel(gen, self._clock() // 1_000_000)

    def complete(self, gen: str) -> bool:
        """True only for in-order, full, approved, feasible playback. Provenance: new in P04."""
        return self.ledger.complete(gen)


class SimulatedClock:
    """Deterministic monotonic nanosecond clock for paced simulation. Provenance: new in P04."""

    def __init__(self) -> None:
        """Start at zero. Provenance: new in P04."""
        self.now_ns = 0

    def __call__(self) -> int:
        """Return current simulated time. Provenance: new in P04."""
        return self.now_ns

    def advance_samples(self, samples: int, rate: int) -> None:
        """Advance by the duration of ``samples``, rounding up. Provenance: new in P04."""
        self.now_ns += (samples * NS + rate - 1) // rate
