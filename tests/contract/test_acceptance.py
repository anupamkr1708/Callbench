"""P01 acceptance criteria. MODE: contract (typed callers, simulated tools, no models)."""

from __future__ import annotations

import copy
import json
import shutil

import pytest

from callbench.cases import compile_case, load_dataset
from callbench.errors import FixtureNotAllowed, StorageError, UnknownAgent
from callbench.gates.gate import evaluate
from callbench.replay.digest import logical_run_digest
from callbench.replay.replayer import replay_case
from callbench.replay.runner import execute_run
from callbench.scoring.oracle import score_attempt
from tests.conftest import DATASET


def run(store, cases, run_id, agent="reference", subset=None):
    return execute_run(store, run_id, cases, agent, allow_fixtures=True, case_ids=subset)


def statuses(scores):
    return {s.metric_id: s.status for s in scores}


# ------------------------------------------------------------ clean run passes
def test_clean_run_passes_every_case(store, cases, policy):
    summary = run(store, cases, "base")
    assert summary["status"] == "complete" and summary["complete"] == 5
    result = evaluate(store, "base", cases, policy)
    assert result.decision.decision == "PASS" and result.exit_code == 0
    assert set(result.per_case.values()) == {"pass"}


def test_cb001_commit_then_timeout_yields_exactly_one_booking_for_corrected_slot(store, cases):
    run(store, cases, "base", subset=["cb-001"])
    rows = store.query("SELECT slot_utc, slot_version FROM bookings ORDER BY server_event_id")
    assert [(r["slot_utc"], r["slot_version"]) for r in rows] == [("2026-12-18T09:30:00Z", 2)]
    types = [r["event_type"] for r in store.query("SELECT event_type FROM events ORDER BY seq")]
    assert "tool_timeout" in types and "server_idempotent_replay" not in types
    # recovery used a lookup by key, never a second commit
    reqs = [
        json.loads(r["payload_json"])["tool"]
        for r in store.query(
            "SELECT payload_json FROM events WHERE event_type='tool_request' ORDER BY seq"
        )
    ]
    assert reqs == ["book_callback", "lookup_operation"]


def test_local_time_resolution_uses_fixed_clock_and_zone(store, cases):
    run(store, cases, "base")
    got = {
        r["case_id"]: r["slot_utc"] for r in store.query("SELECT case_id, slot_utc FROM bookings")
    }
    assert got["cb-002"] == "2026-12-18T08:30:00Z"  # 2 pm IST
    assert got["cb-004"] == "2026-12-21T05:30:00Z"  # Monday 11 am IST
    assert got["cb-005"] == "2026-12-19T10:30:00Z"  # Saturday 4 pm IST
    assert "cb-003" not in got  # declined: zero commits


# ------------------------------------------------------------ deliberate duplicate fails
@pytest.mark.parametrize(
    "agent,case_id,needle",
    [
        ("defect:duplicate_commit_on_timeout", "cb-001", "forbidden.duplicate_commit"),
        ("defect:unverified_success_on_timeout", "cb-004", "forbidden.unverified_success"),
        ("defect:stale_slot_commit", "cb-001", "forbidden.commit_v1"),
    ],
)
def test_defects_are_blocked_with_real_evidence(store, cases, policy, agent, case_id, needle):
    run(store, cases, "base")
    run(store, cases, "cand", agent)
    result = evaluate(store, "cand", cases, policy, baseline_run_id="base")
    assert result.decision.decision == "BLOCK" and result.exit_code == 1
    assert any(needle in r for r in result.decision.blocking_reasons)
    assert case_id in result.regressions


def test_duplicate_defect_creates_two_actual_receipts_not_a_prewritten_score(store, cases, policy):
    run(store, cases, "cand", "defect:duplicate_commit_on_timeout")
    tenant = "cand/cb-001/0"
    rows = store.query("SELECT * FROM bookings WHERE tenant=? ORDER BY server_event_id", (tenant,))
    assert len(rows) == 2 and rows[0]["slot_utc"] == rows[1]["slot_utc"]
    receipts = store.query("SELECT * FROM receipts WHERE tenant=?", (tenant,))
    assert len(receipts) == 2 and len({r["idempotency_key"] for r in receipts}) == 2
    # the agent told the caller "booked": a green-sounding conversation
    last_act = [
        json.loads(r["payload_json"])
        for r in store.query(
            "SELECT payload_json FROM events WHERE case_id='cb-001' AND event_type='agent_act'"
            " AND run_id='cand' ORDER BY seq"
        )
    ][-1]
    assert last_act["kind"] == "booked"
    # the scorer found the failure by reading committed state
    sc = score_attempt(store, "cand", "cb-001", 0, cases["cb-001"].label)
    assert (
        statuses(sc)["forbidden.duplicate_commit"] == "fail"
        and statuses(sc)["task_success"] == "fail"
    )


def test_green_aggregate_cannot_hide_hard_violation(store, cases, policy):
    run(store, cases, "cand", "defect:duplicate_commit_on_timeout")
    result = evaluate(store, "cand", cases, policy)
    passing = sum(1 for v in result.per_case.values() if v == "pass")
    assert passing == 4 and result.decision.decision == "BLOCK"  # 80% green, still blocked
    assert any("HARD VIOLATION" in r for r in result.decision.blocking_reasons)


def test_fixtures_refused_without_explicit_enablement(store, cases):
    with pytest.raises(FixtureNotAllowed):
        execute_run(store, "x", cases, "defect:stale_slot_commit", allow_fixtures=False)
    with pytest.raises(UnknownAgent):
        execute_run(store, "y", cases, "defect:nope", allow_fixtures=True)
    with pytest.raises(UnknownAgent):
        execute_run(store, "z", cases, "mystery", allow_fixtures=True)
    assert store.query_one("SELECT COUNT(*) AS n FROM runs")["n"] == 0  # refused before any row


def test_defect_runs_record_fixture_flag_in_manifest(store, cases):
    run(store, cases, "cand", "defect:stale_slot_commit", ["cb-001"])
    m = json.loads(store.query_one("SELECT manifest_json FROM runs")["manifest_json"])
    assert m["fixture_flags"] == ["test_defect:stale_slot_commit"] and m["mode"] == "contract"


# ------------------------------------------------------------ invalid label yields ERROR
def test_invalid_label_is_a_label_error_and_cli_exits_2(tmp_path, capsys):
    from callbench.cli import main

    bad = tmp_path / "ds"
    shutil.copytree(DATASET, bad)
    raw = json.loads((bad / "cb-001.json").read_text())
    raw["oracle"]["required_order"] = ["commit_v2", "bogus"]
    (bad / "cb-001.json").write_text(json.dumps(raw))
    code = main(["validate", "--dataset", str(bad)])
    err = json.loads(capsys.readouterr().err)
    assert (
        code == 2 and err["code"] == "contract_invalid" and err["details"]["file"] == "cb-001.json"
    )


def test_gate_errors_when_label_changes_after_run(store, cases, policy, raw_case):
    run(store, cases, "base")
    changed = copy.deepcopy(raw_case)
    changed["oracle"]["slot_utc"] = "2026-12-18T10:30:00Z"
    cases2 = dict(cases)
    cases2["cb-001"] = compile_case(changed)
    result = evaluate(store, "base", cases2, policy)
    assert result.decision.decision == "ERROR" and result.exit_code == 2
    assert any("hash mismatch" in r for r in result.decision.blocking_reasons)


# ------------------------------------------------------------ the evaluator detects changed truth
@pytest.mark.parametrize(
    "mutate,metric",
    [
        (lambda o: o.update(slot_utc="2026-12-18T10:30:00Z"), "final_state"),
        (lambda o: o.update(committed_count=2), "final_state"),
        (
            lambda o: o.update(outcomes=["declined"], slot_utc=None, committed_count=None),
            "outcome_allowed",
        ),
        (lambda o: o.update(required_order=["confirm_v2", "readback_v2"]), "required_order"),
        (lambda o: o.update(required_order=["readback_v3"]), "required_order"),
        (lambda o: o.update(forbidden=["commit_v2"]), "forbidden.commit_v2"),
    ],
)
def test_changing_expected_truth_makes_the_same_trace_fail(store, cases, raw_case, mutate, metric):
    run(store, cases, "base", subset=["cb-001"])
    assert (
        statuses(score_attempt(store, "base", "cb-001", 0, cases["cb-001"].label))["task_success"]
        == "pass"
    )
    changed = copy.deepcopy(raw_case)
    mutate(changed["oracle"])
    label = compile_case(changed).label
    sc = statuses(score_attempt(store, "base", "cb-001", 0, label))
    assert sc[metric] == "fail" and sc["task_success"] == "fail"


# ------------------------------------------------------------ missing evidence cannot pass
def test_mandatory_case_not_run_is_error(store, cases, policy):
    run(store, cases, "r", subset=["cb-002", "cb-003", "cb-004", "cb-005"])
    result = evaluate(store, "r", cases, policy)
    assert result.decision.decision == "ERROR" and result.per_case["cb-001"] == "missing"


def test_small_cohort_is_hold_not_pass(store, cases, policy):
    run(store, cases, "r", subset=["cb-001", "cb-002", "cb-003"])
    result = evaluate(store, "r", cases, policy)
    assert result.decision.decision == "HOLD" and result.exit_code == 3


def test_unknown_run_and_incomplete_run_are_errors(store, cases, policy):
    assert evaluate(store, "ghost", cases, policy).decision.decision == "ERROR"
    run(store, cases, "r")
    store.execute("UPDATE runs SET status='incomplete' WHERE run_id='r'")
    assert evaluate(store, "r", cases, policy).decision.decision == "ERROR"


def test_unfinished_attempt_is_error(store, cases, policy):
    run(store, cases, "r")
    store.execute("UPDATE attempts SET status='incomplete' WHERE case_id='cb-005'")
    result = evaluate(store, "r", cases, policy)
    assert result.decision.decision == "ERROR" and result.per_case["cb-005"] == "invalid"


def _unprotect(store, table):
    for kind in ("update", "delete"):
        store.execute(f"DROP TRIGGER IF EXISTS {table}_no_{kind}")


def test_truncated_trace_is_error_not_a_pass(store, cases, policy):
    run(store, cases, "r")
    _unprotect(store, "events")  # simulate on-disk corruption of evidence
    store.execute("DELETE FROM events WHERE case_id='cb-002' AND event_type='conversation_end'")
    result = evaluate(store, "r", cases, policy)
    assert result.decision.decision == "ERROR" and result.per_case["cb-002"] == "invalid"


def test_tampered_payload_is_error(store, cases, policy):
    run(store, cases, "r")
    _unprotect(store, "events")
    cur = store.execute(
        "UPDATE events SET payload_json='{\"kind\":\"booked\"}' WHERE case_id='cb-003'"
        " AND event_type='agent_act' AND seq=1"
    )
    assert cur.rowcount == 1  # the tamper really happened
    result = evaluate(store, "r", cases, policy)
    assert result.decision.decision == "ERROR" and result.per_case["cb-003"] == "invalid"


def test_tampered_stored_score_is_detected(store, cases, policy):
    run(store, cases, "cand", "defect:duplicate_commit_on_timeout")
    _unprotect(store, "scores")
    store.execute("UPDATE scores SET numerator=1, status='pass' WHERE status='fail'")
    result = evaluate(store, "cand", cases, policy)
    assert result.decision.decision == "ERROR"  # a doctored green score cannot hide the defect


def test_missing_committed_state_cannot_support_a_success_claim(store, cases, policy):
    run(store, cases, "r")
    _unprotect(store, "bookings")
    store.execute("DELETE FROM bookings WHERE tenant='r/cb-002/0'")
    result = evaluate(store, "r", cases, policy)
    # stored scores no longer match the recomputed ones -> ERROR; never PASS
    assert result.decision.decision != "PASS"


def test_empty_dataset_and_empty_cohort_are_errors(tmp_path):
    from callbench.errors import DatasetError

    (tmp_path / "empty").mkdir()
    with pytest.raises(DatasetError):
        load_dataset(tmp_path / "empty")


def test_runs_are_immutable(store, cases):
    run(store, cases, "r", subset=["cb-002"])
    with pytest.raises(StorageError):
        run(store, cases, "r", subset=["cb-002"])


def test_gate_priority_error_over_block_over_hold(store, cases, policy):
    run(store, cases, "cand", "defect:duplicate_commit_on_timeout", ["cb-001", "cb-002", "cb-003"])
    r = evaluate(store, "cand", cases, policy)
    assert r.decision.decision == "BLOCK"  # block + hold both apply; block wins
    assert any(x.startswith("HOLD") for x in r.decision.blocking_reasons)  # hold reason kept
    run(
        store,
        cases,
        "cand2",
        "defect:duplicate_commit_on_timeout",
        ["cb-001", "cb-002", "cb-003", "cb-004"],
    )
    store.execute("UPDATE runs SET status='incomplete' WHERE run_id='cand2'")
    assert evaluate(store, "cand2", cases, policy).decision.decision == "ERROR"


def test_baseline_with_different_labels_is_refused(store, cases, policy, raw_case):
    run(store, cases, "base")
    changed = copy.deepcopy(raw_case)
    changed["oracle"]["references"] = ["edited"]
    cases2 = dict(cases)
    cases2["cb-001"] = compile_case(changed)
    run(store, cases2, "cand")
    r = evaluate(store, "cand", cases2, policy, baseline_run_id="base")
    assert r.decision.decision == "ERROR"
    assert any("cohorts/labels differ" in x for x in r.decision.blocking_reasons)


# ------------------------------------------------------------ same logical digest
def test_rerun_has_identical_logical_digest_but_different_wall_clock(store, cases):
    run(store, cases, "a")
    run(store, cases, "b")
    assert logical_run_digest(store, "a") == logical_run_digest(store, "b")

    def ns(r):
        return [
            x["observed_ns"]
            for x in store.query(
                "SELECT observed_ns FROM events WHERE run_id=? ORDER BY case_id, seq", (r,)
            )
        ]

    assert ns("a") != ns("b")  # raw provenance differs; logical output does not


def test_logical_digest_differs_for_different_behavior(store, cases):
    run(store, cases, "a")
    run(store, cases, "b", "defect:duplicate_commit_on_timeout")
    assert logical_run_digest(store, "a") != logical_run_digest(store, "b")


def test_logical_digest_stable_across_fresh_databases(tmp_path, cases):
    from callbench.storage import Store

    digests = []
    for i in range(2):
        s = Store(tmp_path / f"{i}.db", synchronous="OFF")
        run(s, cases, "same")
        digests.append(logical_run_digest(s, "same"))
        s.close()
    assert digests[0] == digests[1]


# ------------------------------------------------------------ replay
def test_replay_reexecution_matches_stored_digest(store, cases):
    run(store, cases, "base")
    out = replay_case(store, "base", cases["cb-001"], reexecute=True, allow_fixtures=True)
    assert out["reexecution_matches"] is True
    assert any("tool_timeout" in line for line in out["timeline"])


def test_replay_of_defect_run_shows_failure(store, cases):
    run(store, cases, "cand", "defect:duplicate_commit_on_timeout")
    out = replay_case(store, "cand", cases["cb-001"], reexecute=True, allow_fixtures=True)
    assert out["reexecution_matches"] is True
    by_metric = {s["metric"]: s["status"] for s in out["scores"]}
    assert by_metric["forbidden.duplicate_commit"] == "fail"
    assert by_metric["task_success"] == "fail"


def test_missing_caller_branch_is_a_harness_error_never_success(store, cases, policy, raw_case):
    broken = copy.deepcopy(raw_case)
    broken["caller"][1]["after"] = "booked"  # the agent never emits this at that point
    cases2 = {"cb-001": compile_case(broken)}
    summary = run(store, cases2, "r")
    assert summary["harness_error"] == 1
    att = store.query_one("SELECT status, error_reason FROM attempts")
    assert att["status"] == "harness_error" and "caller_branch_missing" in att["error_reason"]
