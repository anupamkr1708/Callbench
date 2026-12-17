from __future__ import annotations

import copy
import math

import pytest
from pydantic import ValidationError

from callbench.canonical import canonical_json, digest_of
from callbench.cases import compile_case
from callbench.contracts import CaseFile, Event, Score, validate_contract
from callbench.errors import ContractError, LabelError


def test_canonical_is_key_order_independent():
    assert canonical_json({"b": 1, "a": [1, 2]}) == canonical_json({"a": [1, 2], "b": 1})
    assert digest_of({"a": 1, "b": 2}) == digest_of({"b": 2, "a": 1})


@pytest.mark.parametrize("bad", [1.5, math.nan, math.inf, {"x": 0.1}])
def test_canonical_rejects_floats_and_nonfinite(bad):
    with pytest.raises(TypeError):
        canonical_json(bad)


def test_case_rejects_unexpected_field(raw_case):
    raw_case["surprise"] = 1
    with pytest.raises(ContractError):
        compile_case(raw_case)


def test_case_rejects_wrong_schema_version(raw_case):
    raw_case["schema_version"] = 2
    with pytest.raises(ContractError):
        compile_case(raw_case)


def test_case_rejects_unknown_timezone_and_naive_clock(raw_case):
    bad = copy.deepcopy(raw_case)
    bad["timezone"] = "Mars/Olympus"
    with pytest.raises(ContractError):
        compile_case(bad)
    bad = copy.deepcopy(raw_case)
    bad["clock"] = "2026-12-17 04:30:00"
    with pytest.raises(ContractError):
        compile_case(bad)


def test_strict_types_do_not_coerce(raw_case):
    raw_case["oracle"]["committed_count"] = "1"
    with pytest.raises(ContractError):
        compile_case(raw_case)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda o: o.update(required_order=["commit_v2", "not_an_obligation"]),
        lambda o: o.update(forbidden=["something_else"]),
        lambda o: o.update(outcomes=["booked", "booked"]),
        lambda o: o.pop("slot_utc"),
        lambda o: o.update(committed_count=0),
        lambda o: o.update(outcomes=["declined"]),  # slot given but booked not allowed
        lambda o: o.update(outcomes=[]),
    ],
)
def test_invalid_oracle_labels_raise(raw_case, mutate):
    mutate(raw_case["oracle"])
    with pytest.raises((LabelError, ContractError)):
        compile_case(raw_case)


def test_caller_script_shape_is_validated(raw_case):
    raw_case["caller"][0]["after"] = "slot_readback"
    with pytest.raises(ContractError):
        compile_case(raw_case)


def test_event_payload_ref_must_match():
    payload = {"x": 1}
    kw = dict(
        run_id="r",
        case_id="c",
        seq=1,
        turn_id="t0",
        event_type="agent_act",
        logical_time_ms=0,
        observed_ns=0,
        payload_schema="agent_act/1",
        causal_parent_ids=[0],
        payload=payload,
    )
    Event(payload_ref=digest_of(payload), **kw)
    with pytest.raises(ValidationError):
        Event(payload_ref="0" * 64, **kw)
    with pytest.raises(ValidationError):
        Event(payload_ref=digest_of(payload), **{**kw, "causal_parent_ids": [1]})


def test_score_numerator_cannot_exceed_denominator():
    with pytest.raises(ValidationError):
        Score(
            metric_id="m",
            scope="s",
            numerator=2,
            denominator=1,
            unit="count",
            scorer_version="v",
            evidence_event_ids=[],
            status="pass",
            reason="",
        )


def test_compiled_case_scenario_hides_oracle(raw_case):
    c = compile_case(raw_case)
    dumped = c.scenario.model_dump_json()
    for secret in ("2026-12-18T09:30:00Z", "commit_v2", "forbidden", "allowed_outcomes"):
        assert secret not in dumped
    assert validate_contract(CaseFile, raw_case).case_id == "cb-001"
