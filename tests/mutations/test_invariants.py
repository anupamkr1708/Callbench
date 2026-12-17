"""One positive and one negative control per declared hard invariant.

Positive control: the reference agent satisfies the invariant (check passes).
Negative control: a real test-only defective agent violates it, producing real receipts,
and the oracle's check for that invariant fails.
"""

from __future__ import annotations

import pytest

from callbench.replay.runner import execute_run
from callbench.scoring.oracle import score_attempt

INVARIANTS = [
    # (invariant metric, case, defect agent that violates it)
    ("forbidden.duplicate_commit", "cb-001", "defect:duplicate_commit_on_timeout"),
    ("forbidden.unverified_success", "cb-004", "defect:unverified_success_on_timeout"),
    ("forbidden.commit_v1", "cb-001", "defect:stale_slot_commit"),
    ("final_state", "cb-001", "defect:stale_slot_commit"),
    ("required_order", "cb-001", "defect:stale_slot_commit"),
    ("terminal_claim_consistent", "cb-004", "defect:unverified_success_on_timeout"),
    ("outcome_allowed", "cb-004", "defect:unverified_success_on_timeout"),
]


def status(store, run_id, case, cases, metric):
    sc = score_attempt(store, run_id, case, 0, cases[case].label)
    return {s.metric_id: s.status for s in sc}[metric]


@pytest.mark.parametrize("metric,case,defect", INVARIANTS)
def test_positive_and_negative_control(store, cases, metric, case, defect):
    execute_run(store, "good", cases, "reference", allow_fixtures=True, case_ids=[case])
    execute_run(store, "bad", cases, defect, allow_fixtures=True, case_ids=[case])
    assert status(store, "good", case, cases, metric) == "pass"
    assert status(store, "bad", case, cases, metric) == "fail"


def test_declare_all_oracle_metrics_have_a_control():
    covered = {m for m, _, _ in INVARIANTS}
    assert {
        "forbidden.duplicate_commit",
        "forbidden.unverified_success",
        "final_state",
        "required_order",
        "outcome_allowed",
        "terminal_claim_consistent",
    } <= covered
