"""Strict output validation, grounding guard and loopback/context limits."""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from callbench.agent.contracts import PlannerResult, to_proposal, validate_output
from callbench.agent.guard import grounding_error
from callbench.agent.planner import LlamaServerPlanner, PlannerError
from callbench.contracts2 import Proposal

NOW = datetime(2026, 3, 2, 12, tzinfo=timezone.utc)
ZONE = ZoneInfo("America/New_York")
ALL = ("SET_SLOT", "CONFIRM", "ABSTAIN")


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "[]",
        "null",
        '{"action":"CONFIRM","action":"CONFIRM","evidence":"yes"}',
        '{"action":"CONFIRM","evidence":"yes","confidence":1}',
        '{"action":"CONFIRM","evidence":""}',
        '{"action":"SET_SLOT","evidence":"x"}',
        '{"action":"SET_SLOT","hour":24,"evidence":"x"}',
        '{"action":"SET_SLOT","hour":"3","evidence":"x"}',
        '{"action":"SET_SLOT","hour":3.0,"evidence":"x"}',
        '{"action":"CONFIRM","evidence":"yes"} trailing',
    ],
)
def test_invalid_outputs_are_refused(raw: str) -> None:
    assert validate_output(PlannerResult("ok", raw, {}), ALL).action is None


@pytest.mark.parametrize("outcome", ["timeout", "truncated", "overflow", "error"])
def test_runtime_outcomes_stay_distinct(outcome: str) -> None:
    result = PlannerResult(outcome, '{"action":"CONFIRM","evidence":"y"}', {})  # type: ignore[arg-type]
    assert validate_output(result, ALL).error == outcome


def test_disallowed_action_and_absent_evidence() -> None:
    checked = validate_output(PlannerResult("ok", '{"action":"CANCEL","evidence":"no"}', {}), ALL)
    assert checked.error == "unsupported_action"
    ok = validate_output(PlannerResult("ok", '{"action":"CONFIRM","evidence":"yes"}', {}), ALL)
    assert ok.action is not None
    assert to_proposal(ok.action, "r", "nothing here").evidence_span is None


@pytest.mark.parametrize(
    "text, confirms",
    [
        ("No, that is not correct.", False),
        ("Is that right?", False),
        ("Yes, but make it four pm.", False),
        ("Correct, cancel it.", False),
        ("Yes, that is correct.", True),
    ],
)
def test_only_an_unqualified_affirmation_confirms(text: str, confirms: bool) -> None:
    proposal = Proposal(request_id="r", kind="CONFIRM", args={})
    assert (grounding_error(proposal, text, NOW, ZONE) is None) == confirms


@settings(max_examples=200, deadline=None)
@given(st.integers(0, 23), st.sampled_from([0, 15, 30, 45]))
def test_only_the_stated_time_is_accepted(hour: int, minute: int) -> None:
    proposal = Proposal(request_id="r", kind="SET_SLOT", args={"hour": hour, "minute": minute})
    accepted = grounding_error(proposal, "Make it at 4:15 pm.", NOW, ZONE) is None
    assert accepted == ((hour, minute) == (16, 15))


@pytest.mark.parametrize("url", ["http://example.com:80", "http://10.0.0.1:8080"])
def test_non_loopback_planner_is_refused(url: str) -> None:
    with pytest.raises(PlannerError):
        LlamaServerPlanner(url)
