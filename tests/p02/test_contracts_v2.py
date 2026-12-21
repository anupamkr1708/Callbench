"""Schema-2 contracts: strictness, static caller-graph validation, label consistency, schema drift."""

from __future__ import annotations

import copy
import json

import pytest
from p02util import ROOT, raw_case

from callbench.cases2 import compile_case_v2
from callbench.contracts2 import MODELS_V2, CallerGraph, Stimulus
from callbench.errors import ContractError, LabelError


def _graph(nodes, start="a", **kw):
    return {"version": 2, "start": start, "nodes": nodes, **kw}


def N(nid, say="hi", edges=None, **kw):
    return {"node_id": nid, "say": say, "edges": edges or [], **kw}


def E(on, goto):
    return {"on": on, "goto": goto}


# ----------------------------------------------------------------- schema files
@pytest.mark.parametrize("name", sorted(MODELS_V2))
def test_v2_schema_files_are_current(name):
    on_disk = json.loads((ROOT / "schemas" / "v2" / f"{name}.schema.json").read_text())
    assert on_disk == json.loads(json.dumps(MODELS_V2[name].model_json_schema()))


def test_legacy_schema_files_are_untouched():
    assert len(list((ROOT / "schemas").glob("*.schema.json"))) == 12


@pytest.mark.parametrize("name", sorted(MODELS_V2))
def test_every_v2_contract_forbids_extra_fields(name):
    assert MODELS_V2[name].model_json_schema().get("additionalProperties") is False


# ----------------------------------------------------------------- caller graph static validation
def test_valid_graph_compiles():
    CallerGraph.model_validate(
        _graph([N("a", edges=[E(["slot_readback"], "b")]), N("b", edges=[E(["booked"], "END")])])
    )


@pytest.mark.parametrize(
    "nodes,start,problem",
    [
        ([N("a", edges=[E(["booked"], "END")]), N("a")], "a", "duplicate"),
        ([N("a", edges=[E(["booked"], "zzz")])], "a", "unknown node"),
        ([N("a", edges=[E(["booked"], "END")])], "missing", "start node"),
        (
            [N("a", edges=[E(["booked"], "END")]), N("orphan", edges=[E(["booked"], "END")])],
            "a",
            "unreachable",
        ),
        (
            [N("a", edges=[E(["booked"], "END"), E(["booked", "failure_notice"], "END")])],
            "a",
            "conflicting predicates",
        ),
        (
            [N("a", edges=[E(["ask_slot"], "b")]), N("b", edges=[E(["ask_slot"], "a")])],
            "a",
            "cannot reach END",
        ),
        ([N("a", say=None)], "a", "silent node needs"),
    ],
)
def test_invalid_graphs_are_rejected_at_compile_time(nodes, start, problem):
    with pytest.raises(ValueError, match=problem):
        CallerGraph.model_validate(_graph(nodes, start))


def test_bounded_cycle_is_allowed_only_with_an_exit():
    ok = _graph([N("a", edges=[E(["clarify"], "a"), E(["failure_notice"], "END")], max_visits=3)])
    CallerGraph.model_validate(ok)


def test_max_visits_and_turns_are_bounded_by_the_schema():
    with pytest.raises(ValueError):
        CallerGraph.model_validate(_graph([N("a", edges=[E(["booked"], "END")], max_visits=11)]))
    with pytest.raises(ValueError):
        CallerGraph.model_validate(_graph([N("a", edges=[E(["booked"], "END")])], max_turns=51))


# ----------------------------------------------------------------- stimuli
@pytest.mark.parametrize(
    "kw",
    [
        {"kind": "consent_revoked"},  # neither at_ms nor after_act
        {"kind": "consent_revoked", "at_ms": 5, "after_act": "greeting"},  # both
        {"kind": "consent_revoked", "at_ms": 5, "delay_ms": 3},  # delay with absolute time
        {"kind": "playback_report", "at_ms": 5, "generation_ordinal": 1, "start": 0},  # missing end
        {"kind": "playback_cancel_ack", "at_ms": 5},
        {"kind": "late_confirm", "at_ms": 5},
    ],
)
def test_malformed_stimuli_are_rejected(kw):
    with pytest.raises(ValueError):
        Stimulus.model_validate({"stimulus_id": "s", **kw})


# ----------------------------------------------------------------- case/label consistency
def test_compile_roundtrip_and_hashes_are_stable():
    a, b = compile_case_v2(raw_case("v2-c01")), compile_case_v2(raw_case("v2-c01"))
    assert (a.case_sha256, a.label_sha256) == (b.case_sha256, b.label_sha256)


@pytest.mark.parametrize(
    "mutate,why",
    [
        (lambda o: o["outcomes"].update({"booked": {}}), "booking slot"),
        (
            lambda o: o["outcomes"].update(
                {"declined": {"booking_slots_utc": ["2026-12-18T09:30:00Z"]}}
            ),
            "no bookings",
        ),
        (lambda o: o["outcomes"].update({"handoff": {}}), "handoffs_committed"),
        (lambda o: o["outcomes"].update({"quote_delivered": {}}), "amounts_delivered"),
        (
            lambda o: o["outcomes"].update({"declined": {"handoffs_committed": 1}}),
            "no committed handoffs",
        ),
        (lambda o: o.update({"required_order": ["readback_v1", "readback_v1"]}), "duplicates"),
    ],
)
def test_inconsistent_labels_are_rejected(mutate, why):
    raw = raw_case("v2-c01")
    mutate(raw["oracle"])
    with pytest.raises((LabelError, ContractError)) as exc:
        compile_case_v2(raw)
    assert why in str(exc.value) or why in json.dumps(getattr(exc.value, "details", ""))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c.update({"schema_version": 1}),
        lambda c: c.update({"extra": 1}),
        lambda c: c.update({"clock": "2026-12-17 04:30"}),
        lambda c: c.update({"timezone": "Not/AZone"}),
        lambda c: c.update({"matrix_ids": ["c1"]}),
        lambda c: c["oracle"].update({"forbidden": ["not_an_effect"]}),
        lambda c: c["oracle"]["outcomes"]["booked"].update({"booking_slots_utc": ["tomorrow"]}),
    ],
)
def test_invalid_cases_are_rejected(mutate):
    raw = raw_case("v2-c01")
    mutate(raw)
    with pytest.raises(ContractError):
        compile_case_v2(raw)


def test_two_injected_proposals_for_one_opportunity_are_rejected():
    raw = raw_case("v2-r04")
    raw["proposals"].append(copy.deepcopy(raw["proposals"][0]))
    with pytest.raises(LabelError):
        compile_case_v2(raw)


def test_quote_fixture_interval_must_be_positive():
    raw = raw_case("v2-q01")
    raw["tools"]["quote"]["fixtures"][0]["expires_at_utc"] = raw["tools"]["quote"]["fixtures"][0][
        "valid_from_utc"
    ]
    with pytest.raises(ContractError):
        compile_case_v2(raw)


def test_duplicate_quote_ids_are_rejected():
    raw = raw_case("v2-q06")
    raw["tools"]["quote"]["refresh"]["quote_id"] = raw["tools"]["quote"]["fixtures"][0]["quote_id"]
    with pytest.raises(ContractError):
        compile_case_v2(raw)
