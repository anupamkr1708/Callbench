"""Injectable monotonic clocks. All times are integer nanoseconds from ``time.monotonic_ns``.

A clock value is meaningful only within one process. It is never comparable with logical
(contract-mode) milliseconds or with wall-clock dates.
"""

from __future__ import annotations

import time
from typing import Protocol

NS = 1_000_000_000


class Clock(Protocol):
    kind: str  # "monotonic" (measured) or "simulated" (never a measurement)

    def now_ns(self) -> int: ...
    def sleep_until_ns(self, deadline_ns: int) -> None: ...


class RealClock:
    kind = "monotonic"

    def now_ns(self) -> int:
        return time.monotonic_ns()

    def sleep_until_ns(self, deadline_ns: int) -> None:
        while (left := deadline_ns - time.monotonic_ns()) > 0:
            time.sleep(left / NS)


class FakeClock:
    """Deterministic clock for protocol tests. Its readings are not latency evidence."""

    kind = "simulated"

    def __init__(self) -> None:
        self._now = 0

    def now_ns(self) -> int:
        return self._now

    def sleep_until_ns(self, deadline_ns: int) -> None:
        self._now = max(self._now, deadline_ns)

    def advance_ns(self, delta: int) -> None:
        self._now += delta
