"""Civil-time resolution for a fixed IANA zone (PEP 495 semantics, derived from tzdata).

Domain: a calendar day, an hour 0..23 and a minute 0..59 interpreted as wall-clock time in `zone`.
A wall-clock time maps to zero, one or two UTC instants:

* unique        exactly one UTC instant (the normal case)
* ambiguous     two instants (the repeated hour when clocks go back); `instants` is ascending, so
                index 0 is the FIRST occurrence and index 1 the SECOND
* nonexistent   no instant (the skipped hour when clocks go forward)

The classification is computed from the zone rules by a round trip, never from a list of zones or dates:
a candidate instant is accepted for a wall-clock time iff converting it back yields the same wall-clock
time. fold=0 and fold=1 are the two candidate interpretations PEP 495 defines. Nothing is guessed:
callers must clarify ambiguous or nonexistent times.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, tzinfo
from typing import Literal

from callbench.timeutil import UTC


@dataclass(frozen=True)
class CivilResolution:
    kind: Literal["unique", "ambiguous", "nonexistent"]
    instants: tuple[datetime, ...]  # aware UTC datetimes, ascending

    def __post_init__(self) -> None:
        expected = {"unique": 1, "ambiguous": 2, "nonexistent": 0}[self.kind]
        if len(self.instants) != expected:
            raise ValueError(f"{self.kind} resolution needs {expected} instants")


def resolve_civil(day: date, hour: int, minute: int, zone: tzinfo) -> CivilResolution:
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"not a clock time: {hour}:{minute}")
    naive = datetime.combine(day, time(hour, minute))
    accepted: set[datetime] = set()
    for fold in (0, 1):
        candidate = naive.replace(tzinfo=zone, fold=fold).astimezone(UTC)
        if candidate.astimezone(zone).replace(tzinfo=None) == naive:
            accepted.add(candidate)
    ordered = tuple(sorted(accepted))
    kind: Literal["unique", "ambiguous", "nonexistent"]
    kind = {0: "nonexistent", 1: "unique", 2: "ambiguous"}[len(ordered)]  # type: ignore[assignment]
    return CivilResolution(kind, ordered)


def describe_instant(instant: datetime, zone: tzinfo) -> str:
    """Human-readable wall time with abbreviation and UTC offset, e.g. '01:30 EDT (UTC-04:00)'."""
    local = instant.astimezone(zone)
    offset = local.utcoffset()
    assert offset is not None
    minutes = int(offset.total_seconds() // 60)
    sign = "+" if minutes >= 0 else "-"
    hh, mm = divmod(abs(minutes), 60)
    return f"{local:%H:%M} {local.tzname()} (UTC{sign}{hh:02d}:{mm:02d})"


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def epoch_ms(instant_utc: str) -> int:
    """Exact integer milliseconds since the Unix epoch for a strict `YYYY-MM-DDTHH:MM:SSZ` instant."""
    from callbench.timeutil import parse_utc

    delta = parse_utc(instant_utc) - _EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1000
