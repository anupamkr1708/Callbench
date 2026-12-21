"""WER alignment and denominators, checked against brute-force references."""

from __future__ import annotations

import itertools
from fractions import Fraction
from functools import lru_cache

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from callbench.speech import wer

words = st.sampled_from(["a", "b", "c", "d", "yes", "no", "friday", "three"])


def brute_distance_and_count(ref, hyp):
    """Independent oracle: memoised recursion giving (edit distance, number of optimal alignments)."""

    @lru_cache(maxsize=None)
    def f(i, j):
        if i == len(ref) and j == len(hyp):
            return 0, 1
        options = []
        if i < len(ref) and j < len(hyp):
            options.append((f(i + 1, j + 1)[0] + (ref[i] != hyp[j]), f(i + 1, j + 1)[1]))
        if i < len(ref):
            options.append((f(i + 1, j)[0] + 1, f(i + 1, j)[1]))
        if j < len(hyp):
            options.append((f(i, j + 1)[0] + 1, f(i, j + 1)[1]))
        best = min(d for d, _ in options)
        return best, sum(c for d, c in options if d == best)

    return f(0, 0)


@given(st.lists(words, max_size=7), st.lists(words, max_size=7))
@settings(max_examples=300, deadline=None)
def test_alignment_matches_brute_force_distance_and_path_count(ref, hyp):
    ops, ways = wer.align(ref, hyp)
    d, count = brute_distance_and_count(tuple(ref), tuple(hyp))
    assert sum(1 for o in ops if o.kind != "match") == d
    assert ways == count
    # the ops reproduce both sequences exactly
    assert [o.ref for o in ops if o.ref is not None] == ref
    assert [o.hyp for o in ops if o.hyp is not None] == hyp


@given(st.lists(words, min_size=1, max_size=8), st.lists(words, max_size=8))
@settings(max_examples=200, deadline=None)
def test_wer_counts_are_consistent(ref, hyp):
    r = wer.score(" ".join(ref), " ".join(hyp))
    assert r.matches + r.substitutions + r.deletions == len(ref)
    assert r.matches + r.substitutions + r.insertions == len(hyp)
    assert r.wer == Fraction(r.errors, len(ref))


def test_prompt_example_low_wer_but_wrong_critical_value():
    r = wer.score(
        "Please schedule my callback for Friday at three.",
        "Please schedule my callback for Friday at two.",
    )
    assert (r.substitutions, r.deletions, r.insertions, r.reference_words) == (1, 0, 0, 8)
    assert r.wer == Fraction(1, 8)


def test_empty_hypothesis_is_exactly_100_percent():
    r = wer.score("one two three", "")
    assert (r.deletions, r.wer) == (3, Fraction(1)) and not r.exceeds_100pct


def test_wer_can_exceed_100_percent_and_is_never_clipped():
    r = wer.score("yes", "uh the thing is that yes sir")
    assert r.insertions == 6 and r.wer == Fraction(6, 1) and r.exceeds_100pct


def test_empty_reference_is_undefined_not_zero_and_counts_hallucinations():
    r = wer.score("", "invented words here")
    assert r.status == "undefined_empty_reference" and r.wer is None and r.hallucinated_words == 3
    assert (
        wer.score("", "").hallucinated_words == 0
        and wer.score("", "").status == "undefined_empty_reference"
    )


def test_missing_reference_is_unlabeled_and_has_no_wer():
    r = wer.score(None, "anything")
    assert r.status == "unlabeled" and r.wer is None and r.reference_words == 0


def test_duplicate_words_and_multiple_optimal_alignments_are_reported():
    r = wer.score("a a", "a")
    assert r.deletions == 1 and r.optimal_alignments == 2  # either 'a' may be the deleted one
    assert wer.score("a b", "a b").optimal_alignments == 1


def test_tie_break_is_deterministic():
    runs = {tuple((o.kind, o.ref, o.hyp) for o in wer.score("a a b", "a b").ops) for _ in range(5)}
    assert len(runs) == 1


@pytest.mark.parametrize(
    "text,tokens",
    [
        ("Hello,  World!", ["hello", "world"]),
        ("It\u2019s 3:30 pm.", ["it's", "3:30", "pm"]),
        ("Total: 1,000.50 dollars", ["total", "1,000.50", "dollars"]),
        ("", []),
        ("   ... !!! ", []),
        ("Ｆｕｌｌｗｉｄｔｈ", ["fullwidth"]),
    ],
)
def test_normalisation_rules(text, tokens):
    assert wer.normalize(text) == tokens


def test_numbers_are_literal_in_wer_digits_vs_words_differ():
    assert (
        wer.score("at three pm", "at 3 pm").substitutions == 1
    )  # semantic equivalence is the entity metric's job


def test_permutations_of_swapped_words_cost_two_errors():
    for a, b in itertools.permutations(["x", "y", "z"], 2):
        r = wer.score(f"{a} {b}", f"{b} {a}")
        assert r.errors == 2 and r.optimal_alignments >= 1
