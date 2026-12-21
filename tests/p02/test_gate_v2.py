"""Gate behaviour for schema-2 runs, evidence damage (H01), cohort/scorer failure (H02), legacy preservation."""

from __future__ import annotations

import json

import pytest
from p02util import ROOT, dataset, fresh_store, raw_case

from callbench.cases import load_dataset
from callbench.cases2 import compile_case_v2
from callbench.contracts2 import GatePolicyV2
from callbench.gates.gate import evaluate, load_policy
from callbench.replay.runner import execute_run
from callbench.replay.runner2 import execute_run_v2

POLICY = load_policy(ROOT / "policies" / "p02.toml")
SMALL = ["v2-c01", "v2-c04", "v2-q01"]
SMALL_POLICY = GatePolicyV2(
    policy_schema=2,
    policy_version="t",
    scope="contract-suite",
    mandatory_cases=["v2-c01"],
    min_cases=1,
    hard_forbidden=["duplicate_commit", "unverified_success"],
)
ALL = dataset()
SUB = {k: ALL[k] for k in SMALL}


def run(agent="reference", cases=None, run_id="r", store=None):
    store = store or fresh_store()
    cases = cases or SUB
    execute_run_v2(store, run_id, cases, agent, allow_fixtures=True)
    return store


def verdict(store, cases=None, policy=SMALL_POLICY, run_id="r", **kw):
    return evaluate(store, run_id, cases or SUB, policy, **kw)


def unprotect(store, *tables):
    for t in tables:
        store.execute(f"DROP TRIGGER IF EXISTS {t}_no_update")
        store.execute(f"DROP TRIGGER IF EXISTS {t}_no_delete")


def test_policy_file_loads_as_v2():
    assert isinstance(POLICY, GatePolicyV2) and len(POLICY.hard_forbidden) == 12


def test_full_dataset_passes_the_real_policy_and_records_v2_hashes():
    store = run(cases=ALL)
    r = evaluate(store, "r", ALL, POLICY)
    assert r.decision.decision == "PASS", r.decision.blocking_reasons
    assert set(r.decision.artifact_hashes) >= {"logical_output", "receipt_v2", "cohort", "policy"}
    assert "receipt_v1" not in r.decision.artifact_hashes


def test_hard_violation_blocks_and_is_tagged():
    store = run(
        "defect2:duplicate_commit_on_timeout", {"v2-c04": ALL["v2-c04"], "v2-c01": ALL["v2-c01"]}
    )
    r = verdict(store, {"v2-c04": ALL["v2-c04"], "v2-c01": ALL["v2-c01"]})
    assert r.decision.decision == "BLOCK"
    assert any(
        "HARD VIOLATION" in x and "duplicate_commit" in x for x in r.decision.blocking_reasons
    )


def test_regression_against_a_baseline_blocks():
    store = run("reference", {"v2-c04": ALL["v2-c04"], "v2-c01": ALL["v2-c01"]}, "base")
    run(
        "defect2:duplicate_commit_on_timeout",
        {"v2-c04": ALL["v2-c04"], "v2-c01": ALL["v2-c01"]},
        "cand",
        store,
    )
    r = verdict(
        store,
        {"v2-c04": ALL["v2-c04"], "v2-c01": ALL["v2-c01"]},
        run_id="cand",
        baseline_run_id="base",
    )
    assert r.decision.decision == "BLOCK" and "v2-c04" in r.regressions


def test_too_few_valid_cases_is_hold_not_pass():
    store = run()
    policy = SMALL_POLICY.model_copy(update={"min_cases": 10})
    assert verdict(store, policy=policy).decision.decision == "HOLD"


def test_missing_mandatory_case_is_error():
    store = run(cases={"v2-c04": ALL["v2-c04"]})
    r = verdict(store, SUB)
    assert r.decision.decision == "ERROR" and any(
        "mandatory case v2-c01" in x for x in r.decision.blocking_reasons
    )


def test_gate_decisions_are_deterministic():
    a, b = verdict(run()).decision, verdict(run()).decision
    assert (a.artifact_hashes, a.ruleset_hash, a.cohort_hash) == (
        b.artifact_hashes,
        b.ruleset_hash,
        b.cohort_hash,
    )


# ------------------------------------------------------------------------------------ H01
def _damage_events_payload(s):
    unprotect(s, "events")
    s.execute(
        "UPDATE events SET payload_json = replace(payload_json, 'booked', 'bookeD') WHERE event_type='agent_act' AND case_id='v2-c01'"
    )


def _delete_event(s):
    unprotect(s, "events")
    s.execute("DELETE FROM events WHERE case_id='v2-c01' AND seq=3")


def _truncate_trace(s):
    unprotect(s, "events")
    s.execute("DELETE FROM events WHERE case_id='v2-c01' AND event_type='conversation_end'")


def _alter_effect(s):
    unprotect(s, "effects")
    s.execute(
        'UPDATE effects SET payload_json=\'{"slot_utc":"2030-01-01T00:00:00Z","slot_version":1}\' WHERE tenant=\'r/v2-c01\''
    )


def _delete_receipt(s):
    unprotect(s, "workflow_receipts")
    s.execute("DELETE FROM workflow_receipts WHERE tenant='r/v2-c01'")


def _forge_receipt_digest(s):
    unprotect(s, "workflow_receipts")
    s.execute(
        "UPDATE workflow_receipts SET receipt_sha256='0'||substr(receipt_sha256,2) WHERE tenant='r/v2-c01'"
    )


def _delete_log_step(s):
    unprotect(s, "operation_log")
    s.execute("DELETE FROM operation_log WHERE tenant='r/v2-c01'")


def _drop_snapshot(s):
    unprotect(s, "tool_snapshots")
    s.execute("DELETE FROM tool_snapshots WHERE tenant='r/v2-c01' AND phase='after'")


def _tamper_quote_book(s):
    unprotect(s, "quote_book")
    s.execute("UPDATE quote_book SET amount_minor = amount_minor + 1 WHERE tenant='r/v2-q01'")


def _alter_stored_scores(s):
    unprotect(s, "scores")
    s.execute(
        "UPDATE scores SET status='pass', reason='forged' WHERE case_id='v2-c01' AND metric_id='forbidden.duplicate_commit'"
    )


def _orphan_operation(s):
    unprotect(s, "workflow_operations", "operation_log", "effects")
    s.execute(
        "INSERT INTO workflow_operations(tenant, operation_id, op_type, run_id, case_id, attempt, op_index, idempotency_key, args_sha256, args_json, created_event_id) VALUES ('r/v2-c01','op-9','callback.book','r','v2-c01',0,9,'k','x','{}',1)"
    )


DAMAGE = [
    _damage_events_payload,
    _delete_event,
    _truncate_trace,
    _alter_effect,
    _delete_receipt,
    _forge_receipt_digest,
    _delete_log_step,
    _drop_snapshot,
    _tamper_quote_book,
    _alter_stored_scores,
    _orphan_operation,
]


@pytest.mark.parametrize("damage", DAMAGE, ids=[d.__name__.lstrip("_") for d in DAMAGE])
def test_h01_damaged_evidence_is_error_never_pass_or_fail(damage):
    store = run()
    assert verdict(store).decision.decision == "PASS"
    damage(store)
    r = verdict(store)
    assert r.decision.decision == "ERROR", r.decision.blocking_reasons
    assert all(
        not x.startswith("BLOCK") or "REGRESSION" not in x for x in r.decision.blocking_reasons
    )


def test_h01_damage_in_a_baseline_is_error_and_never_an_improvement():
    store = run(run_id="base")
    run(run_id="cand", store=store)
    unprotect(store, "events")
    store.execute("DELETE FROM events WHERE run_id='base' AND case_id='v2-c01' AND seq=2")
    r = verdict(store, run_id="cand", baseline_run_id="base")
    assert r.decision.decision == "ERROR" and not r.improvements


def test_label_changed_after_the_run_is_error():
    store = run()
    raw = raw_case("v2-c01")
    raw["oracle"]["outcomes"]["booked"]["booking_slots_utc"] = ["2026-12-18T10:30:00Z"]
    changed = {**SUB, "v2-c01": compile_case_v2(raw)}
    r = verdict(store, changed)
    assert r.decision.decision == "ERROR" and any(
        "hash mismatch" in x for x in r.decision.blocking_reasons
    )


# ------------------------------------------------------------------------------------ H02
def test_h02_empty_cohort_and_scorer_failure_are_error(monkeypatch):
    store = run()
    other = {"v2-x1": ALL["v2-x1"]}
    r = evaluate(store, "r", other, SMALL_POLICY.model_copy(update={"mandatory_cases": ["v2-x1"]}))
    assert r.decision.decision == "ERROR"
    assert any(
        "empty cohort" in x or "not in the dataset" in x for x in r.decision.blocking_reasons
    )

    import callbench.gates.gate as gate

    def boom(*a, **k):
        raise RuntimeError("scorer exploded")

    monkeypatch.setattr(gate, "score_attempt_v2", boom)
    r2 = verdict(store)
    assert r2.decision.decision == "ERROR" and any(
        "scorer raised" in x for x in r2.decision.blocking_reasons
    )


def test_missing_run_and_incomplete_run_are_error():
    store = run()
    assert verdict(store, run_id="nope").decision.decision == "ERROR"
    store.execute("UPDATE runs SET status='incomplete' WHERE run_id='r'")
    assert verdict(store).decision.decision == "ERROR"


# ------------------------------------------------------------------------------------ routing
def test_scorer_is_chosen_from_persisted_schema_not_from_the_case_id():
    store = run()
    unprotect(store, "case_meta")
    store.execute("DELETE FROM case_meta WHERE case_id='v2-c01'")
    r = verdict(store)
    assert r.decision.decision == "ERROR"
    assert any("persisted schema 1" in x for x in r.decision.blocking_reasons)


def test_mixed_schema_dataset_is_refused():
    from callbench.errors import PolicyError

    legacy = load_dataset(ROOT / "datasets" / "contract")
    store = run()
    with pytest.raises(PolicyError, match="mix"):
        evaluate(store, "r", {**SUB, **legacy}, SMALL_POLICY)


def test_a_dataset_directory_mixing_schemas_is_refused(tmp_path):
    from callbench.cases2 import dataset_schema
    from callbench.errors import DatasetError

    (tmp_path / "a.json").write_text(json.dumps({"schema_version": 1}))
    (tmp_path / "b.json").write_text(json.dumps({"schema_version": 2}))
    with pytest.raises(DatasetError):
        dataset_schema(tmp_path)


# ------------------------------------------------------------------------------------ legacy preservation
def test_legacy_pipeline_is_byte_identical_to_the_p01_2_tree():
    """Values below were computed from the ORIGINAL P01.2 tree (commit 8ee56fb), not from this one."""
    legacy = load_dataset(ROOT / "datasets" / "contract")
    store = fresh_store()
    execute_run(store, "r", legacy, "reference", allow_fixtures=False)
    d = evaluate(store, "r", legacy, load_policy(ROOT / "policies" / "p01.toml")).decision
    assert d.decision == "PASS"
    assert d.cohort_hash == "1b1ab3f8bcc1ce3e924b83e252b0c9bc4e748f0e48f73a25272f7826102c8e23"
    assert d.ruleset_hash == "d6f53fa6a0127cd66e457b03a01e8984200c56edbd7879f9dedb3d60bf8ba454"
    assert (
        d.artifact_hashes["logical_output"]
        == "d67fcd538b371dfb74b52b94a20587afb32e6d5415fc1d393365b577bfb66809"
    )
    assert (
        d.artifact_hashes["receipt_v1"]
        == "bdeed2d9f10ed67ba8dd168a02c0b3fa4b311278f7163d5318c6f4de9316d261"
    )
    assert "receipt_v2" not in d.artifact_hashes


def test_v1_and_v2_runs_can_share_one_database():
    store = fresh_store()
    legacy = load_dataset(ROOT / "datasets" / "contract")
    execute_run(store, "legacy", legacy, "reference", allow_fixtures=False)
    execute_run_v2(store, "modern", SUB, "reference", allow_fixtures=True)
    assert (
        evaluate(
            store, "legacy", legacy, load_policy(ROOT / "policies" / "p01.toml")
        ).decision.decision
        == "PASS"
    )
    assert evaluate(store, "modern", SUB, SMALL_POLICY).decision.decision == "PASS"
