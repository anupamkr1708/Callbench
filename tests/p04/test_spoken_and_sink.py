"""Independent arithmetic oracle for money; exact-boundary oracle for playback."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest
from hypothesis import given
from hypothesis import strategies as st

from callbench.session_io import AgentActOut
from callbench.speech import spoken
from callbench.speech.sink import CausalSink, SimulatedClock
from callbench.workflow_policy import load_workflow_policy

POLICY = load_workflow_policy()[0]
EXPONENTS = {"USD": 2, "EUR": 2, "GBP": 2, "INR": 2, "JPY": 0, "KWD": 3}


@given(st.integers(0, 10**12), st.sampled_from(sorted(EXPONENTS)))
def test_spoken_money_preserves_the_amount(amount: int, currency: str) -> None:
    numbers = [int(n) for n in re.findall(r"\d+", spoken.money(amount, currency, POLICY))]
    exponent = EXPONENTS[currency]
    assert len(numbers) == (2 if exponent else 1)
    total = numbers[0] * 10**exponent + (numbers[1] if exponent else 0)
    assert total == amount


def test_plurals_zeros_and_meridiem() -> None:
    assert spoken.money(101, "GBP", POLICY) == "1 British pound and 1 penny"
    assert spoken.money(200, "USD", POLICY) == "2 US dollars and 0 cents"
    assert spoken.identifier("Q-007-A") == "Q, 0, 0, 7, A"
    assert [spoken.clock(h, m) for h, m in ((0, 0), (12, 0), (9, 5), (15, 0), (0, 30))] == [
        "12 midnight",
        "12 noon",
        "9 oh 5 AM",
        "3 PM",
        "12 30 AM",
    ]


@pytest.mark.parametrize("call", [lambda: spoken.clock(24, 0), lambda: spoken.identifier("--")])
def test_unsupported_values_are_refused(call: object) -> None:
    with pytest.raises(spoken.SpokenError):
        call()  # type: ignore[operator]


def test_naive_time_unknown_zone_and_locale_are_refused() -> None:
    aware = datetime(2027, 1, 1, tzinfo=timezone.utc)
    for value, zone, locale in (
        (datetime(2027, 1, 1), "UTC", "en-US"),
        (aware, "Asia/Tokyo", "en-US"),
        (aware, "UTC", "fr-FR"),
    ):
        with pytest.raises(spoken.SpokenError):
            spoken.instant(value, ZoneInfo(zone), locale)


def test_disclosure_is_never_rewritten() -> None:
    text = POLICY.disclosure["disc-std"]["1"].text
    act = AgentActOut("disclosure_notice", text, {})
    assert spoken.render_act(act, POLICY, ZoneInfo("UTC"), "en-US").spoken == text


def _sink() -> tuple[CausalSink, SimulatedClock]:
    clock = SimulatedClock()
    sink = CausalSink({"d@1": "h"}, clock)
    sink.queue("g", "d@1", "h", 16000, 16000)
    return sink, clock


def test_exact_boundary_and_one_sample_short() -> None:
    sink, clock = _sink()
    assert sink.acknowledge("g", "h", 0, 1) == "not_started"
    sink.start("g")
    clock.now_ns = 999_999_999  # one nanosecond short of the last sample
    assert sink.acknowledge("g", "h", 0, 16000) == "infeasible"
    assert sink.acknowledge("g", "h", 0, 15999) == "credited" and not sink.complete("g")
    clock.now_ns = 1_000_000_000
    assert sink.acknowledge("g", "h", 15999, 16000) == "credited" and sink.complete("g")


def test_gap_wrong_hash_stale_and_cancel() -> None:
    sink, clock = _sink()
    sink.start("g")
    clock.now_ns = 2_000_000_000
    assert sink.acknowledge("g", "other", 0, 16000) == "wrong_hash"
    assert sink.acknowledge("x", "h", 0, 1) == "unknown_generation"
    sink.acknowledge("g", "h", 8000, 16000)
    sink.acknowledge("g", "h", 0, 8000)
    assert not sink.complete("g"), "disordered playback must not complete"
    sink, clock = _sink()
    sink.start("g")
    clock.now_ns = 2_000_000_000
    sink.cancel("g")
    sink.ack_cancel("g")
    assert sink.acknowledge("g", "h", 0, 16000) == "stale_after_ack"
