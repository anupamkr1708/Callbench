"""Notation tests use mathematical clock conversion and unseen amounts."""

import pytest

from callbench.speech.entities import match_required
from callbench.speech.entity_audit import notation


@pytest.mark.parametrize("suffix", ["a.m.", "P.M.", "pm", "a. m."])
def test_all_minute_values(suffix):
    for hour in range(1, 13):
        for minute in range(60):
            value = hour % 12 + (12 if suffix.lower().startswith("p") else 0)
            wanted = [("time", f"{value:02d}:{minute:02d}")]
            for sep in [".", ":", ""]:
                s = f"around {hour}{sep}{minute:02d}{suffix}"
                assert match_required(wanted, notation(s)) == (1, [], [])


@pytest.mark.parametrize(
    "value",
    [
        "17.89",
        "19.70 pm",
        "3.0 pm",
        "14.25 pm",
        "2.45 USD",
        "$4.30 pm",
        "9.05",
        "31.04.2020",
        "7.60am",
        "9.00 p.m.x",
        "K-W-B",
        "A-B-C",
        "K-W.D",
    ],
)
def test_do_not_repair_unrecognized_notation(value):
    assert notation(value) == value


def test_iso_minor_units_and_multiplicity():
    text = notation("8.901 K-W-D and 77 J.P.Y.")
    required = [("money", "8901 KWD"), ("money", "77 JPY")]
    assert match_required(required, text) == (2, [], [])
    assert match_required(required * 2, text) == (2, required, [])


def test_unequal_minutes_not_interchangeable():
    text = notation("at 6.52 in the evening")
    assert match_required([("time", "18:25")], text)[0] == 0
    assert match_required([("time", "18:52")], text)[0] == 1
    assert notation(text) == text
