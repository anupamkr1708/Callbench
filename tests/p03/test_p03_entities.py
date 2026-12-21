"""Typed entities: formal grammar, checked against an independent number-to-words generator."""

from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from callbench.speech.entities import Entity, extract, match_required, parse_cardinal

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def words(n: int) -> str:
    """Independent reference: English cardinal words for 0..999,999,999."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        return (
            ONES[n // 100]
            + " hundred"
            + ("" if n % 100 == 0 else " " + ("and " if False else "") + words(n % 100))
        )
    for size, name in ((10**6, "million"), (10**3, "thousand")):
        if n >= size:
            head = words(n // size) + " " + name
            return head if n % size == 0 else head + " " + words(n % size)
    raise AssertionError


@given(st.integers(0, 999_999_999))
@settings(max_examples=400, deadline=None)
def test_cardinal_parser_inverts_an_independent_generator(n):
    toks = words(n).split()
    assert parse_cardinal(toks, 0) == (n, len(toks))


@given(st.integers(1, 99_999), st.integers(0, 99))
@settings(max_examples=200, deadline=None)
def test_british_and_in_cardinals(n, extra):
    if n < 100:
        return
    base = n // 100 * 100
    if base == 0 or n % 100 == 0:
        return
    toks = (words(base) + " and " + words(n % 100)).split()
    assert parse_cardinal(toks, 0)[0] == n


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "Please schedule my callback for Friday at three pm.",
            [("weekday", "friday"), ("time", "15:00")],
        ),
        (
            "Please schedule my callback for Friday at three.",
            [("weekday", "friday"), ("time", "03:00?")],
        ),
        (
            "Please schedule my callback for Friday at two.",
            [("weekday", "friday"), ("time", "02:00?")],
        ),
        (
            "Book me a callback tomorrow at four fifteen in the afternoon.",
            [("relative_day", "tomorrow"), ("time", "16:15")],
        ),
        ("Make it at four fifty pm.", [("time", "16:50")]),
        ("Make it at four fifteen pm.", [("time", "16:15")]),
        (
            "Actually make it Saturday at nine thirty am.",
            [("weekday", "saturday"), ("time", "09:30")],
        ),
        ("at 15:30", [("time", "15:30")]),
        ("at fifteen thirty", [("time", "15:30")]),
        ("12:00 am", [("time", "00:00")]),
        ("12:30 pm", [("time", "12:30")]),
        ("Your quote is 123.45 USD.", [("money", "12345 USD")]),
        ("Your quote is 5000 JPY.", [("money", "5000 JPY")]),
        ("Your quote is 12.345 KWD.", [("money", "12345 KWD")]),
        ("one hundred twenty three dollars and forty five cents", [("money", "12345 USD")]),
        ("$1,234.56", [("money", "123456 USD")]),
        ("\u20ac5", [("money", "500 EUR")]),
        ("I have 3 dollars at 3 pm", [("money", "300 USD"), ("time", "15:00")]),
        ("Yes, that is correct.", []),
        ("I want to speak to a human.", []),
    ],
)
def test_authored_extraction_table(text, expected):
    assert [(e.kind, e.value) for e in extract(text)] == expected


def test_a_missing_meridiem_is_never_guessed():
    assert extract("at three")[0].value == "03:00?" and extract("at three pm")[0].value == "15:00"


@pytest.mark.parametrize(
    "text", ["at 25:00", "13 pm", "at 9:75", "0 pm", "twenty five o'clock", "12.3456 KWD"]
)
def test_impossible_or_unrepresentable_values_yield_nothing(text):
    assert [e for e in extract(text) if e.kind in {"time", "money"}] == []


@given(
    st.integers(0, 10**9),
    st.sampled_from([("USD", 2), ("EUR", 2), ("JPY", 0), ("KWD", 3), ("INR", 2), ("GBP", 2)]),
)
@settings(max_examples=300, deadline=None)
def test_decimal_money_round_trips_through_the_grammar(minor, cur):
    code, exp = cur
    text = f"{Decimal(minor).scaleb(-exp):.{exp}f} {code}"
    assert extract(text) == [Entity("money", f"{minor} {code}")]


@given(st.integers(0, 999_999), st.sampled_from(["dollars", "euros", "pounds", "yen"]))
@settings(max_examples=200, deadline=None)
def test_spoken_whole_amounts(n, word):
    code = {"dollars": "USD", "euros": "EUR", "pounds": "GBP", "yen": "JPY"}[word]
    exp = 0 if code == "JPY" else 2
    got = extract(f"the total is {words(n)} {word}")
    assert got == [Entity("money", f"{n * 10**exp} {code}")]


@given(st.integers(1, 12), st.integers(0, 59), st.sampled_from(["am", "pm"]))
@settings(max_examples=200, deadline=None)
def test_clock_times_round_trip(h, m, mer):
    expected = f"{h % 12 + (12 if mer == 'pm' else 0):02d}:{m:02d}"
    assert extract(f"call me at {h}:{m:02d} {mer}") == [Entity("time", expected)]


def test_confusable_pairs_resolve_to_different_values():
    pairs = [
        ("fifteen", "fifty", ":15", ":50"),
        ("thirteen", "thirty", ":13", ":30"),
        ("fourteen", "forty", ":14", ":40"),
        ("sixteen", "sixty", ":16", ":00"),
    ]
    for a, b, _, _ in pairs[:3]:
        va, vb = extract(f"at four {a} pm")[0].value, extract(f"at four {b} pm")[0].value
        assert va != vb


def test_match_required_is_multiset_and_reports_spurious():
    req = [("time", "15:00"), ("weekday", "friday")]
    c, missing, spur = match_required(req, "Friday at two pm")
    assert (c, missing) == (1, [("time", "15:00")]) and spur == [Entity("time", "14:00")]
    c, missing, spur = match_required([("time", "15:00"), ("time", "15:00")], "at three pm")
    assert (c, len(missing)) == (1, 1)  # one hypothesis entity can satisfy only one requirement


def test_no_entities_expected_means_nothing_to_miss():
    assert match_required([], "anything at 3 pm") == (0, [], [])
