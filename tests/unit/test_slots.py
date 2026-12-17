from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from callbench.controller.slots import is_affirm, is_cancel, parse_slot_fragment

NOW = datetime(2026, 12, 17, 4, 30, tzinfo=timezone.utc)  # Thursday 10:00 in Kolkata
KOL = ZoneInfo("Asia/Kolkata")


def parse(text):
    return parse_slot_fragment(text, NOW, KOL)


@pytest.mark.parametrize(
    "text,day,hour,minute",
    [
        ("Book a callback tomorrow at two in the afternoon.", (2026, 12, 18), 14, 0),
        ("Actually make that three in the afternoon.", None, 15, 0),
        ("Friday at 3 pm", (2026, 12, 18), 15, 0),
        ("Monday at 11 am", (2026, 12, 21), 11, 0),
        ("on Thursday at noon", (2026, 12, 24), 12, 0),  # same weekday -> next week
        ("tomorrow at 10:30 am", (2026, 12, 18), 10, 30),
        ("day after tomorrow at 9 in the morning", (2026, 12, 19), 9, 0),
        ("tomorrow at 12 am", (2026, 12, 18), 0, 0),
        ("tomorrow at 14:15", (2026, 12, 18), 14, 15),
    ],
)
def test_parse_resolves(text, day, hour, minute):
    p = parse(text)
    assert p.ambiguity is None and p.ambiguous_hour is None
    assert (p.day.timetuple()[:3] if p.day else None) == day
    assert (p.hour, p.minute) == (hour, minute)


def test_time_without_period_is_ambiguous_not_guessed():
    p = parse("tomorrow at three")
    assert p.ambiguous_hour == 3 and p.hour is None


@pytest.mark.parametrize("text", ["tomorrow or saturday at 3 pm", "tomorrow at 2 pm or 4 pm"])
def test_conflicting_content_is_flagged(text):
    assert parse(text).ambiguity


def test_out_of_grammar_yields_nothing():
    assert not parse("whenever works for you").has_content


@pytest.mark.parametrize("t", ["Yes, that is correct.", "yeah", "Yes please.", "sounds good", "OK"])
def test_affirmations(t):
    assert is_affirm(t)


@pytest.mark.parametrize("t", ["No, that is wrong", "no", "not correct", "yes but no", "maybe"])
def test_non_affirmations(t):
    assert not is_affirm(t)


def test_cancel_detection():
    assert is_cancel("No, never mind.") and is_cancel("please cancel")
    assert not is_cancel("make it three")
