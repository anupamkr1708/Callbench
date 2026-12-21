"""Integer half-open sample intervals [start, end) in one declared clock domain.

Clock domain: the sample index of the approved notice's own media timeline, counted at
`sample_rate_hz` (declared by the notice). Intervals are plain integer pairs; no floats exist here.

Invariants enforced:
  I1  every interval satisfies 0 <= start < end <= total (empty/negative/overflowing ranges are invalid)
  I2  merging coalesces ONLY overlapping or touching intervals ([0,4) + [4,9) -> [0,9)); a gap of even
      one sample keeps two intervals
  I3  coverage counts each sample once, so duplicate or overlapping reports never inflate it

Complexity: `merge` sorts, O(n log n); `insert` into a sorted disjoint list is O(n) worst case (binary
search + splice). n is bounded by MAX_REPORTS_PER_GENERATION, so the ledger is O(n) space.
"""

from __future__ import annotations

from collections.abc import Iterable

Interval = tuple[int, int]

# Resource limits (declared, not discovered): a 60 s notice at 16 kHz and 10,000 playback reports.
MAX_TOTAL_SAMPLES = 16_000 * 60
MAX_REPORTS_PER_GENERATION = 10_000


def check_interval(start: object, end: object, total: int) -> Interval:
    if type(start) is not int or type(end) is not int:  # bool and float are rejected
        raise ValueError("interval bounds must be integers")
    if start < 0 or end <= start:
        raise ValueError(f"invalid interval [{start}, {end})")
    if end > total:
        raise ValueError(f"interval [{start}, {end}) exceeds the {total}-sample notice")
    return (start, end)


def merge(intervals: Iterable[Interval]) -> list[Interval]:
    out: list[Interval] = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            if end > out[-1][1]:
                out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    return out


def coverage(intervals: Iterable[Interval]) -> int:
    return sum(end - start for start, end in merge(intervals))


def frontier(intervals: Iterable[Interval]) -> int:
    """End of the contiguous covered prefix starting at sample 0 (0 if sample 0 is uncovered)."""
    merged = merge(intervals)
    return merged[0][1] if merged and merged[0][0] == 0 else 0


def gaps(intervals: Iterable[Interval], total: int) -> list[Interval]:
    out: list[Interval] = []
    cursor = 0
    for start, end in merge(intervals):
        if start > cursor:
            out.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < total:
        out.append((cursor, total))
    return out
