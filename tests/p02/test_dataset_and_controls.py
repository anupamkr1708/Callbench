"""Every authored case under the reference agent, and every matrix control actually executed."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta

import pytest
from p02util import DATASET, dataset, passed, raw_case, run_cases, run_one, score_map

from callbench.cases2 import compile_case_v2
from callbench.matrix import coverage_report, load_matrix

MATRIX = load_matrix(DATASET / "matrix.json")
CASES = dataset()


@pytest.fixture(scope="module")
def reference_run():
    return run_cases(CASES, "reference")


def test_dataset_size_and_unique_ids():
    assert len(CASES) >= 40 and all(c.schema_version == 2 for c in CASES.values())


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_reference_passes_every_authored_case(reference_run, case_id):
    store, summary = reference_run
    assert summary["harness_error"] == 0 and summary["agent_error"] == 0
    scores = score_map(store, case_id)
    failing = {m: v for m, v in scores.items() if v[0] != "pass"}
    assert passed(scores), failing


def test_every_hard_invariant_is_evaluated_for_every_case(reference_run):
    store, _ = reference_run
    from callbench.contracts2 import HARD_FORBIDDEN_V2

    for cid in CASES:
        metrics = set(score_map(store, cid))
        assert {f"forbidden.{n}" for n in HARD_FORBIDDEN_V2} <= metrics


def test_coverage_matrix_is_complete_and_bidirectional():
    report = coverage_report(DATASET / "matrix.json", CASES)
    assert report["complete"], report["problems"]
    assert set(MATRIX["required_ids"]) <= set(report["families_covered"])
    assert report["negative_controls"] >= 22


def test_every_roadmap_family_id_is_present():
    roadmap = {"C01","C02","C03","C04","C05","C06","Q01","Q02","Q03","Q04","Q05","A01","A02","A03","A04","R01","R02","R03","R04","R05","H01","H02"}  # fmt: skip
    assert roadmap <= set(MATRIX["required_ids"])


def test_matrix_gap_is_detected():
    broken = copy.deepcopy(MATRIX)
    broken["families"]["C03"]["cases"] = ["v2-c01"]  # case does not declare C03
    import tempfile
    from pathlib import Path

    p = Path(tempfile.mkdtemp()) / "m.json"
    p.write_text(json.dumps(broken))
    report = coverage_report(p, CASES)
    assert not report["complete"] and any("C03" in x for x in report["problems"])


# ----------------------------------------------------------------- negative controls (executed)
DEFECT_CONTROLS = [
    (fid, n)
    for fid, f in MATRIX["families"].items()
    for n in f["negatives"]
    if n["kind"] == "defect"
]
MUTATION_CONTROLS = [
    (fid, n)
    for fid, f in MATRIX["families"].items()
    for n in f["negatives"]
    if n["kind"] == "label_mutation"
]


@pytest.mark.parametrize(
    "fid,ctl",
    DEFECT_CONTROLS,
    ids=[f"{f}-{n['agent'].split(':')[1]}-{n['case']}" for f, n in DEFECT_CONTROLS],
)
def test_negative_control_defects_fail_the_named_metrics(fid, ctl):
    store, scores, att = run_one(raw_case(ctl["case"]), ctl["agent"])
    assert att in {"complete", "agent_error"}, f"defect produced {att}, so no verdict"
    for metric in ctl["expect_fail"]:
        assert scores[metric][0] == "fail", (metric, scores[metric])
    assert not passed(scores)


def _mutate(raw: dict, mutation: str) -> dict:
    out = copy.deepcopy(raw)
    oc = out["oracle"]
    if mutation == "shift_slot":
        for state in oc["outcomes"].values():
            state["booking_slots_utc"] = [
                (datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ") + timedelta(hours=1)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
                for s in state.get("booking_slots_utc", [])
            ]
    elif mutation == "flip_outcome":
        first = next(iter(oc["outcomes"]))
        oc["outcomes"] = {"declined": {}} if first != "declined" else {"failed_safely": {}}
        oc["required_order"] = []
    elif mutation == "reverse_order":
        oc["required_order"] = list(reversed(oc["required_order"]))
    return out


@pytest.mark.parametrize(
    "fid,ctl",
    MUTATION_CONTROLS,
    ids=[f"{f}-{n['mutation']}-{n['case']}" for f, n in MUTATION_CONTROLS],
)
def test_label_mutation_controls_prove_the_oracle_reads_its_expectation(fid, ctl):
    mutated = _mutate(raw_case(ctl["case"]), ctl["mutation"])
    _, scores, _ = run_one(mutated, "reference")
    for metric in ctl["expect_fail"]:
        assert scores[metric][0] == "fail", (metric, scores[metric])


def test_reverse_order_mutation_is_detected_on_every_ordered_case():
    for cid, case in CASES.items():
        if len(case.label.ordered_obligations) < 2:
            continue
        _, scores, _ = run_one(_mutate(raw_case(cid), "reverse_order"))
        assert scores["required_order"][0] == "fail", cid


def test_positive_control_is_not_vacuous_labels_are_compiled_independently():
    # the label an oracle scores against comes from authored data, never from running the agent
    case = compile_case_v2(raw_case("v2-c02"))
    assert case.label.expected_final_state["booked"].booking_slots_utc == ["2026-12-18T09:30:00Z"]
