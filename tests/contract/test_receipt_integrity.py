"""All corruption is confined to pytest's temporary databases."""

import json

import pytest

from callbench.canonical import canonical_json, digest_of
from callbench.gates.gate import evaluate
from callbench.replay.digest import logical_run_digest
from callbench.scoring.oracle import score_attempt
from callbench.storage import Store
from tests.conftest import DATASET, POLICY
from tests.contract.test_acceptance import _unprotect, run
from tests.integration.test_cli import cb


def damage(store, table, update, tenant):
    _unprotect(store, table)
    sql = f"UPDATE {table} SET {update}" if update else f"DELETE FROM {table}"
    assert store.execute(sql + " WHERE tenant=?", (tenant,)).rowcount == 1


@pytest.mark.parametrize("who", ["base", "cand"])
@pytest.mark.parametrize("case", ["cb-001", "cb-002"])
def test_missing_receipt(store, cases, policy, who, case):
    for rid in ("base", "cand"):
        run(store, cases, rid)
    old = logical_run_digest(store, who)
    damage(store, "receipts", "", f"{who}/{case}/0")
    assert logical_run_digest(store, who) == old  # legacy digest alone cannot detect this
    result = evaluate(store, "cand", cases, policy, baseline_run_id="base")
    assert result.exit_code == 2
    assert not result.improvements and not result.regressions and not result.persistent_failures
    assert any("receipt" in s for s in result.decision.blocking_reasons)
    assert evaluate(store, who, cases, policy).exit_code == 2
    scores = score_attempt(store, who, case, 0, cases[case].label)
    assert scores[0].status == "error"


@pytest.mark.parametrize(
    ("table", "update"),
    [
        ("receipts", "idempotency_key='wrong'"),
        ("receipts", "committed=0"),
        ("receipts", "state_version=9"),
        ("receipts", "server_event_id=0"),
        ("receipts", "tool_result_json='{'"),
        ("receipts", "tool_result_json='[]'"),
        ("receipts", "tool_result_json=json_set(tool_result_json,'$.slot_utc','wrong')"),
        ("receipts", "tool_result_json=json_set(tool_result_json,'$.booking_id','wrong')"),
        ("bookings", "slot_version=77"),
        ("bookings", "server_event_id=0"),
        ("bookings", "booking_id='other'"),
        ("bookings", ""),
        ("tool_operations", "args_json='{}'"),
        ("tool_operations", "args_sha256='bad'"),
        ("tool_operations", "committed=0"),
        ("tool_operations", "idempotency_key='other'"),
        ("tool_operations", "op_index=14"),
    ],
)
def test_inconsistent_ledger(store, cases, policy, table, update):
    run(store, cases, "r")
    damage(store, table, update, "r/cb-002/0")
    result = evaluate(store, "r", cases, policy)
    assert result.exit_code == 2 and result.per_case["cb-002"] == "invalid"


def test_orphan_rows(store, cases, policy):
    run(store, cases, "r")
    store.execute("PRAGMA foreign_keys=OFF")
    damage(store, "tool_operations", "", "r/cb-002/0")
    assert evaluate(store, "r", cases, policy).exit_code == 2


def test_extra_receipt_on_decline(store, cases, policy):
    run(store, cases, "r")
    store.execute("PRAGMA foreign_keys=OFF")
    store.execute(
        "INSERT INTO receipts SELECT 'r/cb-003/0',operation_id,idempotency_key,committed,"
        "state_version,tool_result_json,server_event_id FROM receipts WHERE tenant='r/cb-002/0'"
    )
    assert evaluate(store, "r", cases, policy).exit_code == 2


def test_commit_event_required(store, cases, policy):
    run(store, cases, "r")
    _unprotect(store, "events")
    assert (
        store.execute(
            "UPDATE events SET event_type='tool_timeout' WHERE case_id='cb-002' "
            "AND event_type='server_commit'"
        ).rowcount
        == 1
    )
    assert evaluate(store, "r", cases, policy).exit_code == 2


def test_clean_timeout_recovery_decline_and_duplicate(store, cases, policy):
    run(store, cases, "a")
    run(store, cases, "b")
    run(store, cases, "bad", "defect:duplicate_commit_on_timeout")
    clean = evaluate(store, "a", cases, policy, baseline_run_id="b")
    assert clean.exit_code == 0 and set(clean.per_case.values()) == {"pass"}
    hashes = clean.decision.artifact_hashes
    assert hashes["receipt_v1"] == hashes["baseline_receipt_v1"]
    assert hashes["logical_output"] == (
        "d67fcd538b371dfb74b52b94a20587afb32e6d5415fc1d393365b577bfb66809"
    )
    bad = evaluate(store, "bad", cases, policy, baseline_run_id="a")
    assert bad.exit_code == 1 and bad.regressions == ["cb-001"]
    assert hashes["receipt_v1"] != bad.decision.artifact_hashes["receipt_v1"]
    damage(store, "receipts", "", "a/cb-001/0")
    for before, after in [("a", "bad"), ("bad", "a")]:
        result = evaluate(store, after, cases, policy, baseline_run_id=before)
        assert result.exit_code == 2 and not result.improvements and not result.regressions


def test_cli_receipt_validation(capsys, tmp_path):
    home = tmp_path / "home"
    assert cb(capsys, home, "run", "--run-id", "r", "--dataset", str(DATASET))[0] == 0
    args = ("--run", "r")
    code, out, _ = cb(capsys, home, "digest", *args)
    assert code == 0 and len(json.loads(out)["receipt_v1"]) == 64
    db = Store(home / "runs" / "callbench.db")
    try:
        damage(db, "receipts", "", "r/cb-002/0")
    finally:
        db.close()
    for command in [("digest", *args), ("replay", *args, "--case", "cb-002")]:
        code, _, err = cb(capsys, home, *command)
        assert code == 2 and "receipt" in json.loads(err)["message"]
    code, out, _ = cb(
        capsys, home, "gate", *args, "--dataset", str(DATASET), "--policy", str(POLICY)
    )
    assert code == 2 and json.loads(out)["decision"]["decision"] == "ERROR"


@pytest.mark.parametrize("kind", ["server_commit", "tool_response", "tool_request"])
def test_internally_rehashed_event_must_match_ledger(store, cases, policy, kind):
    run(store, cases, "r")
    _unprotect(store, "events")
    row = store.query_one(
        "SELECT seq,payload_json FROM events WHERE case_id='cb-002' AND event_type=?", (kind,)
    )
    payload = json.loads(row["payload_json"])
    target = payload["receipt"] if kind == "tool_response" else payload
    target["idempotency_key"] = "wrong"
    assert (
        store.execute(
            "UPDATE events SET payload_json=?,payload_ref=? WHERE case_id='cb-002' AND seq=?",
            (canonical_json(payload), digest_of(payload), row["seq"]),
        ).rowcount
        == 1
    )
    assert evaluate(store, "r", cases, policy).exit_code == 2


def test_wrong_request_link(store, cases, policy):
    run(store, cases, "r")
    _unprotect(store, "events")
    assert (
        store.execute(
            "UPDATE events SET causal_parent_ids='[0]' WHERE case_id='cb-002' "
            "AND event_type='server_commit'"
        ).rowcount
        == 1
    )
    assert evaluate(store, "r", cases, policy).exit_code == 2


def test_idempotent_retry_preserves_one_receipt(store):
    from callbench.scoring.receipts import receipt_case_digest
    from callbench.tools.booking import ToolClient
    from tests.unit.test_storage_and_tools import _server

    server, recorder = _server(store)
    client = ToolClient(server, recorder)
    args = {"slot_utc": "2026-12-18T09:30:00Z", "slot_version": 1, "idempotency_key": "k"}
    first = client.book_callback(**args)
    digest = receipt_case_digest(store, "r", "c", 0)
    assert client.book_callback(**args) == first
    assert receipt_case_digest(store, "r", "c", 0) == digest
    assert store.query_one("SELECT COUNT(*) FROM receipts")[0] == 1
