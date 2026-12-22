"""Roadmap section 8.3, computed by the production functions."""

from __future__ import annotations

import pytest

from callbench.p05 import metrics, stats


def obs(
    item: str,
    ref: str | None,
    hyp: str,
    slots: tuple[tuple[str, str], ...] = (),
    status: str = "completed",
    audio_us: int = 1_000_000,
    proc_us: int | None = 100_000,
) -> metrics.AsrObs:
    return metrics.AsrObs(item, item, status, ref, hyp, ref is None, slots, audio_us, proc_us)


def by_name(rows: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    return {str(r["metric"]): r for r in rows}


def test_one_substitution_gives_wer_quarter_and_failed_time_slot() -> None:
    o = obs(
        "a",
        "book friday at three",
        "book friday at two",
        (("weekday", "friday"), ("time", "03:00?")),
    )
    m = by_name(metrics.asr_metrics([o]))
    assert (m["corpus_wer"]["numerator"], m["corpus_wer"]["denominator"]) == (1, 4)
    assert m["corpus_wer"]["value"] == 0.25
    slot = m["critical_slot_accuracy"]
    assert (slot["numerator"], slot["denominator"], slot["invented_slots"]) == (1, 2, 1)
    assert metrics.item_pass(o) == 0.0


def test_rtf_four_over_ten() -> None:
    m = by_name(
        metrics.asr_metrics([obs("a", "hello", "hello", audio_us=10_000_000, proc_us=4_000_000)])
    )
    assert m["asr_rtf"]["value"] == pytest.approx(0.4)
    assert metrics.tts_rtf([("completed", 4_000_000, 10_000_000)])["value"] == pytest.approx(0.4)


def test_paired_twenty_cases() -> None:
    cells = [(1, 1)] * 14 + [(0, 1)] * 3 + [(1, 0)] + [(0, 0)] * 2
    ids = {f"c{i:02d}": (f"f{i:02d}", float(b), float(c)) for i, (b, c) in enumerate(cells)}
    r = stats.paired_summary(ids, seed=7)
    assert (r["baseline_total"], r["candidate_total"], r["paired"]) == (15, 17, 20)
    assert r["family_weighted_difference"] == pytest.approx(0.10)
    assert r["regression_ids"] == ["c17"] and len(r["improvement_ids"]) == 3
    assert (r["both_pass"], r["both_fail"]) == (14, 2)
    assert r["exact_test"]["p_value"] == pytest.approx(0.625)


def test_zero_failures_in_forty_independent_trials() -> None:
    assert stats.zero_failure_upper_bound(40) == pytest.approx(1 - 0.05 ** (1 / 40))
    assert stats.zero_failure_upper_bound(40) == pytest.approx(0.0722, abs=1e-4)
    assert stats.zero_failure_upper_bound(0) is None


def test_correlated_variants_do_not_add_independent_samples() -> None:
    """40 variants of ONE family are one independent unit: no interval, no exact test."""
    ids = {f"v{i}": ("one-family", 1.0, 1.0) for i in range(40)}
    r = stats.paired_summary(ids, seed=1)
    assert r["interval"]["families"] == 1 and r["interval"]["low"] is None
    assert r["exact_test"]["p_value"] is None
    assert stats.zero_failure_upper_bound(r["interval"]["families"]) == pytest.approx(0.95)
