"""P01.1 regression tests: baseline comparison integrity.

Defect (P0, found after P01): the gate inferred "baseline failed" from the ABSENCE of a stored
passing `task_success` score, so damaged baseline evidence turned into a false IMPROVEMENT and a
PASS. A comparison must tell apart valid pass / valid fail / invalid / missing evidence, and an
invalid baseline must never be read as a valid failure.

Every corruption below is applied to a disposable per-test SQLite database (the `store` fixture
lives under pytest's tmp_path). The append-only triggers are dropped ONLY inside that disposable
database to simulate on-disk damage; production schema and triggers are untouched
(`test_corruption_fixtures_leave_fresh_databases_protected` proves a fresh store still has them).

Evidence is always real: runs are executed by the reference agent or by the TEST-ONLY defect
agents, and damage is done to the persisted rows afterwards. No score outcome is prewritten.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable

import pytest

from callbench.canonical import digest_of
from callbench.cases import compile_case
from callbench.gates.gate import evaluate
from callbench.replay.runner import persist_scores
from callbench.scoring.oracle import score_attempt
from callbench.storage import Store
from tests.conftest import DATASET, POLICY
from tests.contract.test_acceptance import _unprotect, run, statuses
from tests.integration.test_cli import cb

DEFECTS = [
    ("defect:duplicate_commit_on_timeout", "cb-001"),
    ("defect:unverified_success_on_timeout", "cb-004"),
    ("defect:stale_slot_commit", "cb-001"),
]


# ------------------------------------------------------------------ helpers
def compare(store, cases, policy, baseline="base", candidate="cand"):
    return evaluate(store, candidate, cases, policy, baseline_run_id=baseline)


def decision_rows(store):
    return [
        (r["run_id"], r["baseline_id"], r["decision"])
        for r in store.query(
            "SELECT run_id, baseline_id, decision FROM decisions ORDER BY decision_id"
        )
    ]


def reasons(result):
    return result.decision.blocking_reasons


def assert_refused(result, needle):
    """ERROR / exit 2, the reason names the baseline, and nothing was inferred from bad evidence."""
    assert result.decision.decision == "ERROR" and result.exit_code == 2
    assert any(needle in r for r in reasons(result)), reasons(result)
    assert result.improvements == [], "false improvement inferred from invalid evidence"
    assert result.regressions == [], "false regression inferred from invalid evidence"
    assert not any("REGRESSION" in r for r in reasons(result))
    assert result.persistent_failures == []


def delete_scores(store, run_id, case_id, metric=None):
    _unprotect(store, "scores")
    sql, args = "DELETE FROM scores WHERE run_id=? AND case_id=?", [run_id, case_id]
    if metric is not None:
        sql, args = sql + " AND metric_id=?", [*args, metric]
    cur = store.execute(sql, args)
    assert cur.rowcount >= 1  # the damage really happened
    return cur.rowcount


def truncate_trace(store, run_id, case_id):
    _unprotect(store, "events")
    cur = store.execute(
        "DELETE FROM events WHERE run_id=? AND case_id=? AND event_type='conversation_end'",
        (run_id, case_id),
    )
    assert cur.rowcount == 1


def set_attempt_status(store, run_id, case_id, status):
    cur = store.execute(
        "UPDATE attempts SET status=?, error_reason='simulated damage' WHERE run_id=? AND case_id=?",
        (status, run_id, case_id),
    )
    assert cur.rowcount == 1


def remove_attempt_row(store, run_id, case_id):
    store.execute("PRAGMA foreign_keys=OFF")  # disposable database only
    cur = store.execute("DELETE FROM attempts WHERE run_id=? AND case_id=?", (run_id, case_id))
    assert cur.rowcount == 1


def tamper_score(store, run_id, case_id, metric, **columns):
    _unprotect(store, "scores")
    sets = ", ".join(f"{k}=?" for k in columns)
    cur = store.execute(
        f"UPDATE scores SET {sets} WHERE run_id=? AND case_id=? AND metric_id=?",
        (*columns.values(), run_id, case_id, metric),
    )
    assert cur.rowcount == 1


def failing_cases(store, cases, run_id):
    """Ground truth straight from the oracle: cases whose task_success is 'fail'."""
    return sorted(
        cid
        for cid in cases
        if statuses(score_attempt(store, run_id, cid, 0, cases[cid].label))["task_success"]
        == "fail"
    )


@pytest.fixture()
def pair(store, cases):
    run(store, cases, "base")
    run(store, cases, "cand")
    return store


# ------------------------------------------------------------------ original P0 reproduction
def test_original_p0_missing_baseline_scores_is_not_a_false_improvement(pair, cases, policy):
    """The exact reproduction: damaged baseline alone is ERROR, and so must the comparison be."""
    delete_scores(pair, "base", "cb-001")
    standalone = evaluate(pair, "base", cases, policy)
    assert standalone.decision.decision == "ERROR"
    result = compare(pair, cases, policy)
    assert result.decision.decision == "ERROR" and result.exit_code == 2  # was: PASS / 0
    assert result.improvements == []  # was: ['cb-001']
    assert_refused(result, "baseline 'base': cb-001: stored scores differ from recomputation")


# ------------------------------------------------------------------ 1-3: missing baseline scores
def test_01_missing_baseline_scores_for_a_single_case(pair, cases, policy):
    delete_scores(pair, "base", "cb-001")
    assert_refused(compare(pair, cases, policy), "baseline 'base': cb-001")


def test_02_missing_only_baseline_task_success(pair, cases, policy):
    delete_scores(pair, "base", "cb-001", "task_success")
    assert_refused(compare(pair, cases, policy), "baseline 'base': cb-001")


def test_03_missing_baseline_non_task_metric_is_not_silently_unchanged(pair, cases, policy):
    # before the fix this was silently "unchanged" because task_success was still stored as pass
    delete_scores(pair, "base", "cb-002", "required_order")
    assert_refused(compare(pair, cases, policy), "baseline 'base': cb-002")


def test_03b_extra_baseline_score_row_is_inconsistent_evidence(pair, cases, policy):
    pair.execute(
        "INSERT INTO scores(run_id, case_id, attempt, metric_id, scope, numerator, denominator,"
        " unit, scorer_version, evidence_event_ids, status, reason)"
        " VALUES ('base','cb-002',0,'bogus_metric','case:cb-002',1,1,'count','x','[]','pass','x')"
    )
    assert_refused(compare(pair, cases, policy), "baseline 'base': cb-002")


# ------------------------------------------------------------------ 4: tampered baseline scores
def test_04_tampered_baseline_score_cannot_fake_an_improvement(pair, cases, policy):
    tamper_score(pair, "base", "cb-001", "task_success", numerator=0, status="fail")
    assert_refused(compare(pair, cases, policy), "baseline 'base': cb-001")


def test_04b_tampered_baseline_score_cannot_hide_a_failure(store, cases, policy):
    run(store, cases, "base", "defect:duplicate_commit_on_timeout")  # genuinely failing baseline
    run(store, cases, "cand")
    tamper_score(store, "base", "cb-001", "task_success", numerator=1, status="pass")
    tamper_score(store, "base", "cb-001", "forbidden.duplicate_commit", numerator=1, status="pass")
    assert_refused(compare(store, cases, policy), "baseline 'base': cb-001")


@pytest.mark.parametrize(
    "column,value",
    [("evidence_event_ids", "'not-json'"), ("numerator", "7")],
    ids=["unparseable-evidence-ids", "numerator-exceeds-denominator"],
)
def test_04c_unreadable_stored_baseline_scores_are_error_not_an_exception(
    pair, cases, policy, column, value
):
    _unprotect(pair, "scores")
    cur = pair.execute(
        f"UPDATE scores SET {column}={value} WHERE run_id='base' AND case_id='cb-003'"
        " AND metric_id='task_success'"
    )
    assert cur.rowcount == 1
    assert_refused(compare(pair, cases, policy), "baseline 'base': cb-003")


# ------------------------------------------------------------------ 5-7: baseline attempt / trace
def test_05_missing_baseline_attempt(pair, cases, policy):
    remove_attempt_row(pair, "base", "cb-001")
    # before the fix: uncaught KeyError('cb-001')
    assert_refused(compare(pair, cases, policy), "baseline 'base': cb-001: no attempt recorded")


@pytest.mark.parametrize("status", ["incomplete", "running", "harness_error"])
def test_06_invalid_baseline_attempt_status(pair, cases, policy, status):
    set_attempt_status(pair, "base", "cb-005", status)
    assert_refused(
        compare(pair, cases, policy), f"baseline 'base': cb-005: attempt status {status}"
    )


def test_07_truncated_baseline_trace(pair, cases, policy):
    truncate_trace(pair, "base", "cb-002")
    assert_refused(
        compare(pair, cases, policy),
        "baseline 'base': cb-002: stored scores differ from recomputation",
    )


# ------------------------------------------------------------------ 8-9: baseline hashes
def test_08_changed_baseline_label_hash(pair, cases, policy):
    cur = pair.execute(
        "UPDATE cases SET label_sha256=? WHERE run_id='base' AND case_id='cb-001'", ("0" * 64,)
    )
    assert cur.rowcount == 1
    assert_refused(compare(pair, cases, policy), "baseline and candidate cohorts/labels differ")


def test_09_changed_baseline_case_hash(pair, cases, policy):
    cur = pair.execute(
        "UPDATE cases SET case_sha256=? WHERE run_id='base' AND case_id='cb-001'", ("f" * 64,)
    )
    assert cur.rowcount == 1
    assert_refused(compare(pair, cases, policy), "baseline and candidate cohorts/labels differ")


def test_09b_baseline_and_candidate_both_stale_against_the_dataset(pair, cases, policy):
    """Equal to each other but not to the current dataset: the baseline is not trusted either."""
    for rid in ("base", "cand"):
        pair.execute(
            "UPDATE cases SET label_sha256=? WHERE run_id=? AND case_id='cb-001'", ("0" * 64, rid)
        )
    result = compare(pair, cases, policy)
    assert_refused(result, "cb-001: case or label changed since the run (hash mismatch)")
    assert any(
        r.startswith("ERROR: baseline 'base': cb-001") and "hash mismatch" in r
        for r in reasons(result)
    )


# ------------------------------------------------------------------ 10-11: baseline execution
def test_10_missing_baseline_execution(store, cases, policy):
    run(store, cases, "cand")
    assert_refused(compare(store, cases, policy, baseline="ghost"), "baseline run 'ghost'")


@pytest.mark.parametrize("status", ["incomplete", "running"])
def test_11_incomplete_baseline_execution(pair, cases, policy, status):
    pair.execute("UPDATE runs SET status=? WHERE run_id='base'", (status,))
    assert_refused(compare(pair, cases, policy), "baseline run 'base' is missing or not complete")


def test_11b_baseline_cohort_mismatch_is_refused(store, cases, policy):
    run(store, cases, "base", subset=["cb-001", "cb-002", "cb-003", "cb-004"])
    run(store, cases, "cand")
    assert_refused(compare(store, cases, policy), "baseline and candidate cohorts/labels differ")


# ------------------------------------------------------------------ 12: valid failing baseline
@pytest.mark.parametrize("agent,case_id", DEFECTS, ids=[d[0] for d in DEFECTS])
def test_12_valid_baseline_failure_corrected_by_candidate_is_an_improvement(
    store, cases, policy, agent, case_id
):
    run(store, cases, "base", agent)
    run(store, cases, "cand")
    expected = failing_cases(store, cases, "base")  # from the oracle, not from the gate
    assert case_id in expected
    result = compare(store, cases, policy)
    assert result.decision.decision == "PASS" and result.exit_code == 0
    assert result.improvements == expected
    assert result.regressions == [] and result.persistent_failures == []
    assert not any("ERROR" in r for r in reasons(result))
    assert decision_rows(store) == [("cand", "base", "PASS")]


def test_12b_failing_baseline_is_still_a_blocked_run_on_its_own(store, cases, policy):
    run(store, cases, "base", "defect:duplicate_commit_on_timeout")
    own = evaluate(store, "base", cases, policy)
    assert own.decision.decision == "BLOCK"  # valid failing evidence is BLOCK, never ERROR


# ------------------------------------------------------------------ 13: regression, persistence
@pytest.mark.parametrize("agent,case_id", DEFECTS, ids=[d[0] for d in DEFECTS])
def test_13_valid_candidate_regression_against_passing_baseline(
    store, cases, policy, agent, case_id
):
    run(store, cases, "base")
    run(store, cases, "cand", agent)
    expected = failing_cases(store, cases, "cand")
    assert case_id in expected
    result = compare(store, cases, policy)
    assert result.decision.decision == "BLOCK" and result.exit_code == 1
    assert result.regressions == expected
    assert result.improvements == [] and result.persistent_failures == []
    assert any("REGRESSION (passed in baseline, fails in candidate)" in r for r in reasons(result))
    assert decision_rows(store) == [("cand", "base", "BLOCK")]


def test_13b_persistent_failure_is_neither_regression_nor_improvement(store, cases, policy):
    run(store, cases, "base", "defect:duplicate_commit_on_timeout")
    run(store, cases, "cand", "defect:duplicate_commit_on_timeout")
    result = compare(store, cases, policy)
    assert result.decision.decision == "BLOCK" and result.exit_code == 1
    assert result.regressions == [] and result.improvements == []
    assert result.persistent_failures == ["cb-001"]
    assert any(
        "HARD VIOLATION" in r for r in reasons(result)
    )  # candidate's own failure still blocks


def test_13c_improvement_and_regression_in_one_comparison(store, cases, policy):
    run(store, cases, "base", "defect:duplicate_commit_on_timeout")  # fails cb-001
    run(store, cases, "cand", "defect:unverified_success_on_timeout")  # fails cb-004
    base_fail = failing_cases(store, cases, "base")
    cand_fail = failing_cases(store, cases, "cand")
    result = compare(store, cases, policy)
    assert result.decision.decision == "BLOCK"
    assert result.improvements == sorted(set(base_fail) - set(cand_fail))
    assert result.regressions == sorted(set(cand_fail) - set(base_fail))
    assert result.persistent_failures == sorted(set(base_fail) & set(cand_fail))
    assert "cb-001" in result.improvements and "cb-004" in result.regressions


# ------------------------------------------------------------------ 14: clean identical
def test_14_clean_identical_baseline_and_candidate_are_unchanged(pair, cases, policy):
    result = compare(pair, cases, policy)
    assert result.decision.decision == "PASS" and result.exit_code == 0
    assert result.improvements == [] and result.regressions == []
    assert result.persistent_failures == []
    assert set(result.per_case.values()) == {"pass"}
    assert result.decision.blocking_reasons == []


# ------------------------------------------------------------------ 15: invalid candidate
def _candidate_truncated(store):
    truncate_trace(store, "cand", "cb-002")


def _candidate_scores_missing(store):
    delete_scores(store, "cand", "cb-002")


def _candidate_attempt_incomplete(store):
    set_attempt_status(store, "cand", "cb-002", "incomplete")


@pytest.mark.parametrize(
    "damage",
    [_candidate_truncated, _candidate_scores_missing, _candidate_attempt_incomplete],
    ids=["truncated-trace", "missing-scores", "incomplete-attempt"],
)
def test_15_invalid_candidate_evidence_is_error_without_a_false_regression(
    pair, cases, policy, damage
):
    damage(pair)  # baseline cb-002 is valid and passing; candidate cb-002 is invalid, not failing
    result = compare(pair, cases, policy)
    assert result.per_case["cb-002"] == "invalid"
    assert_refused(result, "cb-002")  # before the fix: regressions == ['cb-002']


# ------------------------------------------------------------------ 16: invalid baseline
def test_16_invalid_baseline_failing_case_is_not_reported_as_an_improvement(store, cases, policy):
    run(store, cases, "base", "defect:duplicate_commit_on_timeout")
    run(store, cases, "cand")
    delete_scores(store, "base", "cb-001")  # the genuinely failing case loses its evidence
    assert_refused(compare(store, cases, policy), "baseline 'base': cb-001")


def test_16b_invalid_baseline_case_is_excluded_but_valid_cases_are_still_compared(
    store, cases, policy
):
    run(store, cases, "base")
    run(store, cases, "cand", "defect:duplicate_commit_on_timeout")  # real regression on cb-001
    delete_scores(store, "base", "cb-002")  # unrelated damage to the baseline
    result = compare(store, cases, policy)
    assert result.decision.decision == "ERROR" and result.exit_code == 2  # ERROR > BLOCK
    assert result.regressions == ["cb-001"]  # comparison of VALID evidence is still reported
    assert result.improvements == [] and "cb-002" not in result.regressions
    assert any("baseline 'base': cb-002" in r for r in reasons(result))


# ------------------------------------------------------------------ shared validation parity
DAMAGE: dict[str, Callable[[Store, str], None]] = {
    "scores-missing": lambda s, r: delete_scores(s, r, "cb-001"),
    "task-success-missing": lambda s, r: delete_scores(s, r, "cb-001", "task_success"),
    "non-task-metric-missing": lambda s, r: delete_scores(s, r, "cb-002", "required_order"),
    "score-tampered": lambda s, r: tamper_score(
        s, r, "cb-001", "task_success", status="fail", numerator=0
    ),
    "attempt-incomplete": lambda s, r: set_attempt_status(s, r, "cb-003", "incomplete"),
    "attempt-missing": lambda s, r: remove_attempt_row(s, r, "cb-004"),
    "trace-truncated": lambda s, r: truncate_trace(s, r, "cb-005"),
}


@pytest.mark.parametrize("name", sorted(DAMAGE))
def test_candidate_and_baseline_share_one_validation_path(store, cases, policy, name):
    """The same damage yields the same problem text whether the run is gated alone or is the baseline."""
    run(store, cases, "base")
    run(store, cases, "cand")
    DAMAGE[name](store, "base")
    alone = evaluate(store, "base", cases, policy)
    assert alone.decision.decision == "ERROR"
    problems = [r.removeprefix("ERROR: ") for r in reasons(alone)]
    compared = compare(store, cases, policy)
    assert compared.decision.decision == "ERROR"
    for problem in problems:  # "cb-001: <text>" standalone -> "baseline 'base': cb-001: <text>"
        assert f"ERROR: baseline 'base': {problem}" in reasons(compared)


# ------------------------------------------------------------------ decision-write accounting
def test_17_ordinary_comparison_writes_exactly_one_decision_and_none_for_the_baseline(
    pair, cases, policy
):
    assert decision_rows(pair) == []
    compare(pair, cases, policy)
    assert decision_rows(pair) == [("cand", "base", "PASS")]
    assert pair.query_one("SELECT COUNT(*) AS n FROM decisions WHERE run_id='base'")["n"] == 0


def test_17b_damaged_baseline_comparison_still_writes_exactly_one_decision(pair, cases, policy):
    delete_scores(pair, "base", "cb-001")
    compare(pair, cases, policy)
    assert decision_rows(pair) == [("cand", "base", "ERROR")]


def test_17c_comparison_does_not_mutate_evidence(pair, cases, policy):
    tables = ("events", "scores", "attempts", "cases", "runs", "bookings", "receipts")

    def snapshot():
        return {
            t: [tuple(r) for r in pair.query(f"SELECT * FROM {t} ORDER BY rowid")] for t in tables
        }

    before = snapshot()
    compare(pair, cases, policy)
    assert snapshot() == before


def test_digest_is_unchanged_by_p01_1(pair):
    """The reference logical digest recorded at P01 must not move."""
    from callbench.replay.digest import logical_run_digest

    assert (
        logical_run_digest(pair, "base")
        == "d67fcd538b371dfb74b52b94a20587afb32e6d5415fc1d393365b577bfb66809"
    )


# ------------------------------------------------------------------ production protections
def test_corruption_fixtures_leave_fresh_databases_protected(pair, tmp_path):
    _unprotect(pair, "scores")
    _unprotect(pair, "events")
    fresh = Store(tmp_path / "fresh.db", synchronous="OFF")
    try:
        triggers = {
            r["name"] for r in fresh.query("SELECT name FROM sqlite_master WHERE type='trigger'")
        }
    finally:
        fresh.close()
    expected = {
        f"{t}_no_{k}"
        for t in ("events", "tool_operations", "receipts", "bookings", "scores")
        for k in ("update", "delete")
    }
    # P02 (migration 0002) adds append-only protection to every new evidence table. The assertion
    # stays an EXACT equality over the full set, so a missing or an unexpected trigger still fails.
    expected |= {
        f"{t}_no_{k}"
        for t in (
            "case_meta",
            "workflow_operations",
            "operation_log",
            "effects",
            "workflow_receipts",
            "quote_book",
            "tool_snapshots",
            "artifact_index",
            "attempt_reconciliations",
        )
        for k in ("update", "delete")
    }
    # P03 (migration 0003): immutable audio/model assets, frozen items, predictions, cache and scores.
    expected |= {
        f"{t}_no_{k}"
        for t in (
            "audio_assets",
            "model_assets",
            "speech_items",
            "asr_predictions",
            "asr_cache",
            "speech_scores",
        )
        for k in ("update", "delete")
    }
    # P04 (migration 0004): model, ASR, TTS and sink evidence.
    expected |= {f"agent_events_no_{k}" for k in ("update", "delete")}
    assert triggers == expected


# ------------------------------------------------------------------ hardening paths
@pytest.mark.parametrize("who", ["base", "cand"])
def test_19_forged_consistent_evidence_that_breaks_the_scorer_is_error_not_a_crash(
    pair, cases, policy, who
):
    """payload_ref matches the forged payload, so only the scorer notices; it must not escape."""
    _unprotect(pair, "events")
    cur = pair.execute(
        "UPDATE events SET payload_json='[]', payload_ref=? WHERE run_id=? AND case_id='cb-002'"
        " AND event_type='caller_utterance'",
        (digest_of([]), who),
    )
    assert cur.rowcount >= 1
    result = compare(pair, cases, policy)
    needle = "baseline 'base': cb-002: scorer raised" if who == "base" else "cb-002: scorer raised"
    assert_refused(result, needle)


def test_20_baseline_evidence_recorded_as_invalid_is_error_not_a_valid_failure(pair, cases, policy):
    """Stored scores that faithfully record 'invalid evidence' are still invalid, not 'fail'."""
    truncate_trace(pair, "base", "cb-002")
    delete_scores(pair, "base", "cb-002")
    persist_scores(
        pair, "base", "cb-002", 0, score_attempt(pair, "base", "cb-002", 0, cases["cb-002"].label)
    )  # stored == recomputed (a single 'error' score)
    assert_refused(compare(pair, cases, policy), "baseline 'base': cb-002: invalid evidence:")


def test_21_case_outside_the_dataset_is_reported_and_never_compared(store, cases, policy, raw_case):
    extra = copy.deepcopy(raw_case)
    extra["case_id"] = "cb-999"
    wider = {**cases, "cb-999": compile_case(extra)}
    run(store, wider, "base")
    run(store, wider, "cand")
    result = compare(store, cases, policy)  # the gate's dataset does not enrol cb-999
    assert_refused(result, "run contains case cb-999 that is not in the dataset")
    assert "cb-999" not in result.per_case


@pytest.mark.parametrize("who", ["base", "cand"])
def test_22_orphaned_attempt_row_is_error_not_an_assertion_failure(pair, cases, policy, who):
    """An attempt with no case row used to reach an `assert` in the digest step (candidate)."""
    pair.execute("PRAGMA foreign_keys=OFF")  # disposable database only
    pair.execute(
        "INSERT INTO attempts(run_id, case_id, attempt, status, started_utc)"
        " VALUES (?, 'ghost-case', 0, 'complete', 'x')",
        (who,),
    )
    result = compare(pair, cases, policy)
    needle = "ghost-case: attempt recorded for a case that has no case row"
    assert_refused(result, needle if who == "cand" else f"baseline 'base': {needle}")


# ------------------------------------------------------------------ 18: CLI
def test_18_cli_damaged_baseline_comparison_is_structured_error_exit_2(capsys, tmp_path):
    home = tmp_path / "cbhome"
    for rid in ("base", "cand"):
        code, _, err = cb(capsys, home, "run", "--run-id", rid, "--dataset", str(DATASET))
        assert code == 0, err
    # damage the disposable CLI database (its triggers are dropped only inside this tmp file)
    db = Store(home / "runs" / "callbench.db", synchronous="OFF")
    try:
        delete_scores(db, "base", "cb-001")
    finally:
        db.close()
    code, out, err = cb(
        capsys, home, "gate", "--run", "cand", "--baseline", "base",
        "--dataset", str(DATASET), "--policy", str(POLICY),
    )  # fmt: skip
    body = json.loads(out)
    assert code == 2 and body["exit_code"] == 2
    assert body["decision"]["decision"] == "ERROR" and body["decision"]["baseline_id"] == "base"
    assert body["improvements"] == [] and body["regressions"] == []
    assert any("baseline 'base': cb-001" in r for r in body["decision"]["blocking_reasons"])
    assert err == ""  # structured result on stdout, nothing unexpected on stderr


def test_18b_cli_valid_failing_baseline_still_compares_successfully(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("CB_TEST_FIXTURES", "1")
    home = tmp_path / "cbhome"
    for rid, agent in (("bad", "defect:duplicate_commit_on_timeout"), ("fixed", "reference")):
        code, _, err = cb(
            capsys, home, "run", "--run-id", rid, "--agent", agent, "--dataset", str(DATASET)
        )
        assert code == 0, err
    code, out, _ = cb(
        capsys, home, "gate", "--run", "fixed", "--baseline", "bad",
        "--dataset", str(DATASET), "--policy", str(POLICY),
    )  # fmt: skip
    body = json.loads(out)
    assert code == 0 and body["decision"]["decision"] == "PASS"
    assert body["improvements"] == ["cb-001"] and body["regressions"] == []
