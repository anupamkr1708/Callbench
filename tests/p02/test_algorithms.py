"""P02 core algorithms: civil time, interval algebra, playback ledger, virtual scheduler.

Expected values are computed by brute force or by an independent method, never copied from the
implementation under test.
"""

from __future__ import annotations

import itertools
import random
from datetime import date
from zoneinfo import ZoneInfo

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from callbench.civil_time import describe_instant, resolve_civil
from callbench.intervals import check_interval, coverage, frontier, gaps, merge
from callbench.playback import PlaybackLedger
from callbench.scheduler import (
    CLASS_RANK,
    EventConflict,
    SchedEvent,
    SchedulerError,
    VirtualScheduler,
)

# ----------------------------------------------------------------------------- civil time


def _brute_utc_offsets(day: date, hour: int, minute: int, zone: ZoneInfo) -> set[int]:
    """Independent oracle: scan every UTC minute of a 3-day window; keep those whose local wall time matches."""
    from datetime import datetime, timedelta, timezone

    start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) - timedelta(days=1)
    found = set()
    for i in range(3 * 24 * 60):
        utc = start + timedelta(minutes=i)
        loc = utc.astimezone(zone)
        if (loc.year, loc.month, loc.day, loc.hour, loc.minute) == (
            day.year, day.month, day.day, hour, minute
        ):  # fmt: skip
            found.add(i)
    return found


@pytest.mark.parametrize(
    "zone,day,expected",
    [
        ("America/New_York", date(2026, 11, 1), {(1, 30): "ambiguous", (2, 30): "unique"}),
        ("America/New_York", date(2026, 3, 8), {(2, 30): "nonexistent", (3, 30): "unique"}),
        ("Europe/London", date(2027, 3, 28), {(1, 30): "nonexistent", (0, 30): "unique"}),
        ("Europe/London", date(2026, 10, 25), {(1, 30): "ambiguous"}),
        ("Australia/Lord_Howe", date(2026, 4, 5), {(1, 45): "ambiguous"}),  # 30-minute DST shift
        ("Asia/Kolkata", date(2026, 12, 18), {(2, 30): "unique", (0, 0): "unique"}),
    ],
)
def test_civil_classification_matches_brute_force_scan(zone, day, expected):
    z = ZoneInfo(zone)
    for (h, m), kind in expected.items():
        got = resolve_civil(day, h, m, z)
        brute = _brute_utc_offsets(day, h, m, z)
        assert got.kind == kind, (zone, day, h, m)
        assert len(got.instants) == len(brute)
        assert list(got.instants) == sorted(got.instants)


def test_civil_classification_property_over_many_zones_and_days():
    rng = random.Random(20261218)
    zones = [
        "America/New_York",
        "Europe/Paris",
        "Australia/Sydney",
        "Asia/Kolkata",
        "Pacific/Auckland",
    ]
    for _ in range(40):
        z = ZoneInfo(rng.choice(zones))
        d = date(2026, rng.randint(1, 12), rng.randint(1, 28))
        h, m = rng.randint(0, 23), rng.choice([0, 15, 30, 45])
        got = resolve_civil(d, h, m, z)
        assert len(got.instants) == len(_brute_utc_offsets(d, h, m, z))


def test_describe_instant_shows_offset():
    ny = ZoneInfo("America/New_York")
    first, second = resolve_civil(date(2026, 11, 1), 1, 30, ny).instants
    assert describe_instant(first, ny) == "01:30 EDT (UTC-04:00)"
    assert describe_instant(second, ny) == "01:30 EST (UTC-05:00)"


def test_resolve_civil_rejects_non_clock_values():
    with pytest.raises(ValueError):
        resolve_civil(date(2026, 1, 1), 24, 0, ZoneInfo("UTC"))


# ----------------------------------------------------------------------------- intervals


def _sample_set(intervals):
    out = set()
    for s, e in intervals:
        out |= set(range(s, e))
    return out


iv = st.tuples(st.integers(0, 60), st.integers(1, 20)).map(lambda t: (t[0], t[0] + t[1]))


@given(st.lists(iv, max_size=12))
@settings(max_examples=300, deadline=None)
def test_merge_and_coverage_equal_brute_force_sample_sets(intervals):
    samples = _sample_set(intervals)
    assert coverage(intervals) == len(samples)
    merged = merge(intervals)
    assert _sample_set(merged) == samples
    # disjoint, ascending, and never touching (touching would have been coalesced)
    assert all(a[1] < b[0] for a, b in zip(merged, merged[1:], strict=False))
    # frontier equals the longest prefix 0..k-1 contained in the sample set
    k = 0
    while k in samples:
        k += 1
    assert frontier(intervals) == k


@given(st.lists(iv, max_size=10), st.integers(1, 90))
@settings(max_examples=200, deadline=None)
def test_gaps_partition_the_complement(intervals, total):
    clipped = [(s, min(e, total)) for s, e in intervals if s < total]
    covered = _sample_set(clipped)
    gap_samples = _sample_set(gaps(clipped, total))
    assert covered | gap_samples == set(range(total))
    assert covered & gap_samples == set()


def test_prompt_example_1100_summed_but_900_covered():
    reports = [(0, 400), (200, 600), (600, 900)]
    assert sum(e - s for s, e in reports) == 1100
    assert coverage(reports) == 900 and merge(reports) == [(0, 900)]
    assert gaps(reports, 1000) == [(900, 1000)]


def test_one_sample_gap_is_never_coalesced():
    assert merge([(0, 400), (401, 1000)]) == [(0, 400), (401, 1000)]
    assert gaps([(0, 400), (401, 1000)], 1000) == [(400, 401)]


@pytest.mark.parametrize("bad", [(-1, 3), (3, 3), (5, 4), (0, 101), (True, 5), (0.0, 5), (None, 5)])
def test_check_interval_rejects_invalid_ranges(bad):
    with pytest.raises(ValueError):
        check_interval(bad[0], bad[1], 100)


# ----------------------------------------------------------------------------- playback ledger

SHA = "a" * 64


def _ledger(total=1000):
    led = PlaybackLedger({"disc-1": SHA})
    led.queue("g1", "disc-1", SHA, total, at_ms=0)
    return led


def test_in_order_full_coverage_completes_once():
    led = _ledger()
    assert led.report("g1", 0, 600, 10) == "credited"
    assert not led.complete("g1")
    assert led.report("g1", 500, 1000, 20) == "credited"
    assert led.complete("g1") and led.generations["g1"].completed_at_ms == 20
    led.report("g1", 0, 1000, 30)  # replays do not move the completion time
    assert led.generations["g1"].completed_at_ms == 20


def test_duplicate_overlap_summing_to_total_is_not_complete_when_a_sample_is_missing():
    led = _ledger()
    for start, end in [(0, 400), (0, 400), (200, 600), (600, 999)]:
        led.report("g1", start, end, 5)
    assert sum(e - s for s, e in led.generations["g1"].played) > 1000
    assert led.generations["g1"].covered == 999 and not led.complete("g1")
    assert led.undelivered("g1") == [(999, 1000)]


def test_out_of_order_coverage_is_not_credited_even_when_every_sample_is_covered_later():
    led = _ledger()
    led.report("g1", 500, 1000, 5)  # skips the start
    led.report("g1", 0, 500, 6)  # fills it afterwards
    gen = led.generations["g1"]
    assert gen.covered == 1000 and gen.out_of_order and not led.complete("g1")


def test_generations_are_never_combined():
    led = _ledger()
    led.queue("g2", "disc-1", SHA, 1000, 50)
    led.report("g1", 0, 600, 10)
    led.report("g2", 600, 1000, 60)  # would complete g1 if combined; also out of order for g2
    assert not led.complete("g1") and not led.complete("g2")


def test_wrong_content_hash_never_completes():
    led = PlaybackLedger({"disc-1": SHA})
    led.queue("g1", "disc-1", "b" * 64, 100, 0)
    led.report("g1", 0, 100, 5)
    assert not led.complete("g1")


def test_stale_frames_after_cancel_ack_are_counted_not_credited():
    led = _ledger()
    led.report("g1", 0, 300, 5)
    led.cancel("g1", 6)
    led.ack_cancel("g1", 8)
    assert led.report("g1", 300, 1000, 9) == "stale_after_ack"
    gen = led.generations["g1"]
    assert gen.stale_frames == 1 and gen.covered == 300 and not led.complete("g1")


def test_frames_between_cancel_and_ack_do_not_complete_a_cancelled_generation():
    led = _ledger()
    led.cancel("g1", 1)
    led.report("g1", 0, 1000, 2)
    assert not led.complete("g1")


def test_invalid_and_unknown_reports():
    led = _ledger()
    assert led.report("nope", 0, 5, 1) == "unknown_generation"
    assert led.report("g1", 5, 5, 1) == "invalid"
    assert led.report("g1", 0, 5000, 1) == "invalid"
    with pytest.raises(ValueError):
        led.queue("g1", "disc-1", SHA, 1000, 2)
    with pytest.raises(ValueError):
        led.queue("g9", "disc-1", SHA, 0, 2)


# ----------------------------------------------------------------------------- scheduler


def _ev(eid, t, cls="other", **kw):
    return SchedEvent(eid, t, cls, kw.pop("payload", {"v": eid}), **kw)


def _drain(s):
    out = []
    while (d := s.next()) is not None:
        out.append((d.event.event_id, d.disposition))
    return out


def test_total_order_time_then_class_then_id():
    s = VirtualScheduler()
    for ev in [
        _ev("z", 5, "caller"),
        _ev("a", 5, "caller"),
        _ev("m", 5, "cancel"),
        _ev("q", 4, "other"),
    ]:
        s.schedule(ev)
    assert [e for e, _ in _drain(s)] == ["q", "m", "a", "z"]


def test_permutation_invariance_of_independent_events():
    events = [
        _ev(f"e{i}", t, cls)
        for i, (t, cls) in enumerate(
            itertools.islice(itertools.cycle(itertools.product([0, 3, 3, 7], CLASS_RANK)), 18)
        )
    ]
    reference = None
    rng = random.Random(7)
    for _ in range(25):
        rng.shuffle(events)
        s = VirtualScheduler()
        for e in events:
            s.schedule(e)
        order = _drain(s)
        reference = reference or order
        assert order == reference


def test_cancel_precedes_commit_and_revoke_precedes_confirmation_on_ties():
    s = VirtualScheduler()
    s.schedule(_ev("commit", 10, "tool"))
    s.schedule(_ev("cancel", 10, "cancel"))
    s.schedule(_ev("yes", 20, "caller"))
    s.schedule(_ev("revoke", 20, "revoke"))
    s.schedule(_ev("expiry", 30, "expire"))
    s.schedule(_ev("authorize", 30, "caller"))
    assert [e for e, _ in _drain(s)] == ["cancel", "commit", "revoke", "yes", "expiry", "authorize"]


def test_causal_child_waits_for_parent_even_if_it_sorts_first():
    s = VirtualScheduler()
    s.schedule(_ev("parent", 10, "caller"))  # rank 5
    s.schedule(_ev("child", 10, "cancel", after=("parent",)))  # rank 0 would sort first
    assert [e for e, _ in _drain(s)] == ["parent", "child"]


def test_causality_validation():
    s = VirtualScheduler()
    s.schedule(_ev("p", 10))
    with pytest.raises(SchedulerError):
        s.schedule(_ev("c", 5, after=("p",)))  # precedes parent
    with pytest.raises(SchedulerError):
        s.schedule(_ev("c2", 20, after=("ghost",)))  # unknown parent


def test_cancel_cascades_to_dependents():
    s = VirtualScheduler()
    s.schedule(_ev("p", 10))
    s.schedule(_ev("c", 11, after=("p",)))
    s.schedule(_ev("gc", 12, after=("c",)))
    s.schedule(_ev("other", 13))
    assert s.cancel("p") and not s.cancel("p")
    assert [e for e, _ in _drain(s)] == ["other"]


def test_duplicate_vs_conflict():
    s = VirtualScheduler()
    assert s.schedule(_ev("x", 5, payload={"a": 1})) == "scheduled"
    assert s.schedule(_ev("x", 5, payload={"a": 1})) == "duplicate"  # pending replay
    with pytest.raises(EventConflict):
        s.schedule(_ev("x", 5, payload={"a": 2}))
    # replay audit entries surface first, then the single real delivery
    assert _drain(s) == [("x", "discard_duplicate"), ("x", "deliver")]
    # replay of an already DELIVERED id is also a duplicate, and a changed one a conflict
    s2 = VirtualScheduler()
    s2.schedule(_ev("y", 1))
    assert s2.next().disposition == "deliver"
    assert s2.schedule(_ev("y", 1)) == "duplicate"
    assert s2.next().disposition == "discard_duplicate"
    with pytest.raises(EventConflict):
        s2.schedule(_ev("y", 9))


def test_generation_invalidation_dispositions_pending_and_late_events_as_stale():
    s = VirtualScheduler()
    s.schedule(_ev("old-frame", 10, "playback", stream="notice", generation=1))
    s.schedule(_ev("new-frame", 11, "playback", stream="notice", generation=2))
    assert s.invalidate("notice", 1) == ["old-frame"]
    # nothing is silently dropped: the stale pending frame is still delivered, as a discard
    assert _drain(s) == [("old-frame", "discard_stale_generation"), ("new-frame", "deliver")]
    s.schedule(_ev("late-old", 12, "playback", stream="notice", generation=1))
    assert _drain(s) == [("late-old", "discard_stale_generation")]


def test_terminal_seal_discards_everything_afterwards_but_keeps_the_audit():
    s = VirtualScheduler()
    s.schedule(_ev("a", 1))
    s.schedule(_ev("b", 2))
    assert s.next().disposition == "deliver"
    s.seal()
    assert _drain(s) == [("b", "discard_after_terminal")]
    s.schedule(_ev("c", 9))
    assert _drain(s) == [("c", "discard_after_terminal")]
    assert [d.event.event_id for d in s.audit] == ["a", "b", "c"]


def test_rejects_bad_times_classes_and_past_events():
    s = VirtualScheduler()
    for bad in (_ev("n", -1), _ev("f", 1.5), _ev("k", 1, "nonsense")):  # type: ignore[arg-type]
        with pytest.raises(SchedulerError):
            s.schedule(bad)
    s.schedule(_ev("a", 10))
    s.next()
    with pytest.raises(SchedulerError):
        s.schedule(_ev("past", 3))


def test_scheduler_handles_many_events_in_exactly_sorted_order():
    rng = random.Random(3)
    s = VirtualScheduler()
    events = [
        _ev(f"e{i:06d}", rng.randint(0, 5000), rng.choice(list(CLASS_RANK))) for i in range(20_000)
    ]
    for e in events:
        s.schedule(e)
    got = [d.event.event_id for d in iter(s.next, None)]
    want = [
        e.event_id for e in sorted(events, key=lambda e: (e.time_ms, CLASS_RANK[e.cls], e.event_id))
    ]
    assert got == want


def test_scheduler_causal_chain_of_thousands_is_delivered_in_order():
    s = VirtualScheduler()
    s.schedule(_ev("n0", 0))
    for i in range(1, 3000):
        s.schedule(
            _ev(f"n{i}", 0, "cancel", after=(f"n{i - 1}",))
        )  # rank 0 would sort first without causality
    got = [d.event.event_id for d in iter(s.next, None)]
    assert got == [f"n{i}" for i in range(3000)]
