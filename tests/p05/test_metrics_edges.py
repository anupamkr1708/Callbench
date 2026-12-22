from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from p05util import make_items
from test_golden import by_name, obs

from callbench.p05 import metrics, stats
from callbench.p05.journal import EvidenceError


def test_zero_reference_words_is_na_not_zero() -> None:
    m = by_name(metrics.asr_metrics([obs("s", None, "thank you")]))
    assert m["corpus_wer"]["value"] is None and m["corpus_wer"]["status"] == "NA"
    assert m["false_speech_on_silence"]["value"] == 1.0
    assert m["false_speech_on_silence"]["hallucinated_words"] == 2


def test_no_silent_clips_gives_na() -> None:
    m = by_name(metrics.asr_metrics([obs("a", "hello", "hello")]))
    assert m["false_speech_on_silence"]["status"] == "NA"


def test_wer_above_one_is_not_capped() -> None:
    m = by_name(metrics.asr_metrics([obs("a", "yes", "no not at all")]))
    assert m["corpus_wer"]["value"] == 4.0


def test_agent_failure_stays_in_denominator_and_missing_is_inconclusive() -> None:
    failed = obs("a", "one two", "", status="failed", proc_us=None)
    m = by_name(metrics.asr_metrics([failed]))
    assert m["corpus_wer"]["value"] == 1.0 and m["corpus_wer"]["failed"] == 1
    missing = obs("b", "one two", "", status="missing", proc_us=None)
    m = by_name(metrics.asr_metrics([failed, missing]))
    assert m["corpus_wer"]["status"] == "inconclusive" and m["corpus_wer"]["missing"] == 1


def test_duplicate_attempt_is_refused() -> None:
    with pytest.raises(EvidenceError, match="duplicate"):
        metrics.asr_metrics([obs("a", "x", "x"), obs("a", "x", "x")])


def test_missing_arm_is_listed_and_inconclusive() -> None:
    r = stats.paired_summary({"a": ("f", 1.0, None), "b": ("g", 1.0, 1.0)}, seed=1)
    assert r["unpaired_ids"] == ["a"] and r["paired"] == 1 and r["status"] == "inconclusive"


def test_one_family_dominating_does_not_dominate_the_family_weighted_estimate() -> None:
    ids = {f"big{i}": ("big", 0.0, 1.0) for i in range(30)}
    ids |= {f"s{i}": (f"small{i}", 1.0, 1.0) for i in range(10)}
    r = stats.paired_summary(ids, seed=3)
    assert r["case_weighted_difference"] == pytest.approx(30 / 40)
    assert r["family_weighted_difference"] == pytest.approx(1 / 11)
    assert r["largest_family_share"] == pytest.approx(0.75)


outcomes = st.sampled_from([0.0, 1.0])


@settings(max_examples=25, deadline=None)
@given(st.dictionaries(st.integers(0, 40), st.tuples(outcomes, outcomes), min_size=10, max_size=20))
def test_reversing_arms_mirrors_the_estimate_and_interval(
    data: dict[int, tuple[float, float]],
) -> None:
    forward = {f"u{k}": (f"f{k}", b, c) for k, (b, c) in data.items()}
    reverse = {k: (f, c, b) for k, (f, b, c) in forward.items()}
    a = stats.paired_summary(forward, seed=11, replicates=200)
    z = stats.paired_summary(reverse, seed=11, replicates=200)
    assert a["family_weighted_difference"] == -z["family_weighted_difference"]
    assert (a["interval"]["low"], a["interval"]["high"]) == (
        -z["interval"]["high"],
        -z["interval"]["low"],
    )
    assert a["regression_ids"] == z["improvement_ids"]


@given(st.lists(st.integers(0, 10**9), min_size=1, max_size=200))
def test_nearest_rank_percentiles_are_observed_values(values: list[int]) -> None:
    d = stats.distribution(values)
    assert d["p50"] in values and d["p95"] in values and d["p50"] <= d["p95"] <= d["max"]


def test_turn_latency_ignores_virtual_and_fixture_time() -> None:
    r = metrics.turn_latency([("virtual", 0, 5), ("batch", 0, 5), ("fixture", 0, 5)])
    assert r["value"] is None and r["status"] == "NA"
    r = metrics.turn_latency([("paced", 10, 25), ("paced", 10, None)])
    assert (r["value"], r["missing_responses"]) == (15, 1)


def test_items_without_slots_do_not_enter_the_slot_denominator(tmp_path: object) -> None:
    from pathlib import Path

    items = make_items(Path(str(tmp_path)), [("a", "f", "no thanks", [])])
    assert items[0].slots == []
    m = by_name(metrics.asr_metrics([obs("a", "no thanks", "no thanks")]))
    assert m["critical_slot_accuracy"]["status"] == "NA"
