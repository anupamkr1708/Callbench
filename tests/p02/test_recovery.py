"""Crash recovery with REAL subprocesses killed by SIGKILL, resume semantics, artifacts, backup/restore."""

from __future__ import annotations

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from p02util import DATASET, ROOT

from callbench.artifacts import verify_artifacts
from callbench.backup import COMPLETE, MANIFEST, create_backup, restore_backup, verify_backup
from callbench.errors import BackupError, RecoveryError
from callbench.recovery import run_lock
from callbench.replay.digest2 import logical_run_digest_v2, receipt_run_digest_v2
from callbench.storage import Store

CASES = "v2-c01,v2-c02"
KILL = -signal.SIGKILL


def cb(
    home: Path, *args: str, crash: str | None = None, fixtures: bool = True
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "CB_HOME": str(home)}
    env.pop("CB_CRASH_AT", None)
    env.pop("CB_TEST_FIXTURES", None)
    if fixtures:
        env["CB_TEST_FIXTURES"] = "1"
    if crash:
        env["CB_CRASH_AT"] = crash
    return subprocess.run(
        [sys.executable, "-m", "callbench", *args, "--home", str(home)],
        env=env,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=120,
    )


def run_cmd(home, crash=None, cases=CASES, fixtures=True):
    return cb(
        home,
        "run",
        "--dataset",
        str(DATASET),
        "--run-id",
        "r",
        "--agent",
        "reference",
        "--cases",
        cases,
        crash=crash,
        fixtures=fixtures,
    )


def resume_cmd(home, crash=None):
    return cb(home, "resume", "--dataset", str(DATASET), "--run-id", "r", crash=crash)


def db(home: Path) -> Store:
    return Store(home / "runs" / "callbench.db")


def q(home: Path, sql: str, *p):
    s = db(home)
    try:
        return [dict(r) for r in s.query(sql, p)]
    finally:
        s.close()


def count(home, table, where="1=1"):
    return q(home, f"SELECT COUNT(*) AS n FROM {table} WHERE {where}")[0]["n"]


@pytest.fixture()
def home(tmp_path):
    return tmp_path / "home"


# ------------------------------------------------------------------ crash before the transaction commits
def test_kill_inside_the_open_transaction_leaves_nothing_durable_then_resume_completes(home):
    p = run_cmd(home, crash="book.tx_open")
    assert p.returncode == KILL, p.stderr
    assert (
        count(home, "workflow_operations") == 0 and count(home, "effects") == 0
    )  # rolled back atomically
    assert q(home, "SELECT status FROM runs")[0]["status"] == "running"
    assert q(home, "SELECT status FROM attempts WHERE case_id='v2-c01'")[0]["status"] == "running"
    r = resume_cmd(home)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["status"] == "complete" and set(out["resumed_cases"]) == {"v2-c01", "v2-c02"}
    assert count(home, "effects", "effect_type='booking'") == 2
    att = {(a["case_id"], a["attempt"]): a["status"] for a in q(home, "SELECT * FROM attempts")}
    assert (
        att[("v2-c01", 0)] == "incomplete"
        and att[("v2-c01", 1)] == "complete"
        and att[("v2-c02", 0)] == "complete"
    )
    rec = q(home, "SELECT * FROM attempt_reconciliations")[0]
    assert (rec["prior_status"], rec["prior_operations"], rec["prior_effects"]) == (
        "incomplete",
        0,
        0,
    )


# ------------------------------------------------------------------ crash after durable commit, before any reply
def test_kill_after_commit_before_reply_then_resume_never_duplicates_or_loses_the_effect(home):
    p = run_cmd(home, crash="book.after_commit")
    assert p.returncode == KILL
    assert count(home, "effects", "effect_type='booking'") == 1  # the booking IS durable
    assert (
        count(home, "events", "event_type='tool_response' AND case_id='v2-c01'") == 0
    )  # and nobody heard about it
    r = resume_cmd(home)
    assert r.returncode == 0, r.stderr
    assert (
        count(home, "effects", "tenant='r/v2-c01'") == 1
    )  # the killed case: exactly one, not zero, not two
    assert count(home, "effects", "effect_type='booking'") == 2  # c01 once + c02 once
    rec = q(home, "SELECT * FROM attempt_reconciliations")[0]
    assert (rec["case_id"], rec["prior_effects"], rec["prior_operations"]) == ("v2-c01", 1, 1)
    # the retry converged through an idempotent replay, and the independent oracle agrees
    assert count(home, "events", "event_type='server_idempotent_replay' AND case_id='v2-c01'") >= 1
    from callbench.cases2 import load_dataset_v2
    from callbench.contracts2 import GatePolicyV2
    from callbench.gates.gate import evaluate

    policy = GatePolicyV2(
        policy_schema=2,
        policy_version="t",
        scope="contract-suite",
        mandatory_cases=["v2-c01"],
        min_cases=1,
        hard_forbidden=["duplicate_commit"],
    )
    ds = load_dataset_v2(DATASET)
    s0 = db(home)
    try:  # the gate re-scores the LATEST attempts from evidence and must pass
        verdict = evaluate(s0, "r", {k: ds[k] for k in ("v2-c01", "v2-c02")}, policy)
        assert verdict.decision.decision == "PASS", verdict.decision.blocking_reasons
    finally:
        s0.close()
    scores = {
        r["metric_id"]: r["status"]
        for r in q(
            home, "SELECT metric_id, status FROM scores WHERE case_id='v2-c01' AND attempt=1"
        )
    }
    assert scores["task_success"] == "pass" and scores["forbidden.duplicate_commit"] == "pass"
    s = db(home)
    try:
        assert receipt_run_digest_v2(
            s, "r"
        )  # ledger verifies across both attempts, snapshots included
    finally:
        s.close()


def test_repeated_resume_is_idempotent(home):
    run_cmd(home, crash="book.after_commit")
    resume_cmd(home)

    def snap():
        return (
            count(home, "attempts"),
            count(home, "events"),
            count(home, "effects"),
            count(home, "attempt_reconciliations"),
            q(home, "SELECT status FROM runs")[0]["status"],
        )

    before = snap()
    for _ in range(3):
        r = resume_cmd(home)
        assert r.returncode == 0 and json.loads(r.stdout)["resumed_cases"] == []
    assert snap() == before


def test_resume_of_a_run_that_was_never_started_for_some_cases(home):
    run_cmd(home, crash="book.tx_open", cases="v2-c01,v2-c02,v2-c03")
    assert count(home, "attempts") == 1  # only the first case had begun
    r = resume_cmd(home)
    assert (
        r.returncode == 0
        and count(home, "cases") == 3
        and count(home, "attempts", "status='complete'") == 3
    )


# ------------------------------------------------------------------ crash during artifact publication
def _tmp_files(home):
    return (
        sorted((home / "artifacts" / "r").glob(".*.tmp"))
        if (home / "artifacts" / "r").exists()
        else []
    )


def test_kill_during_artifact_publication_leaves_no_indexed_artifact_and_resume_publishes_it(home):
    p = run_cmd(home, crash="artifact.tmp_written")
    assert p.returncode == KILL
    assert count(home, "attempts", "status='complete'") == 2 and count(home, "artifact_index") == 0
    assert (
        len(_tmp_files(home)) == 1 and not (home / "artifacts" / "r" / "run-report.json").exists()
    )
    assert q(home, "SELECT status FROM runs")[0]["status"] == "running"
    r = resume_cmd(home)
    out = json.loads(r.stdout)
    assert r.returncode == 0 and out["resumed_cases"] == [] and len(out["removed_temp_files"]) == 1
    assert _tmp_files(home) == [] and count(home, "artifact_index") == 1
    v = cb(home, "verify-artifacts", "--run", "r")
    assert v.returncode == 0 and json.loads(v.stdout)["ok"]


def test_kill_after_rename_before_index_is_recovered_without_corruption(home):
    p = run_cmd(home, crash="artifact.renamed")
    assert p.returncode == KILL
    assert (home / "artifacts" / "r" / "run-report.json").exists() and count(
        home, "artifact_index"
    ) == 0
    s = db(home)
    try:
        report = verify_artifacts(s, home, "r")
    finally:
        s.close()
    assert report["stray"] == [
        "run-report.json"
    ]  # present but unindexed, so NOT considered published
    assert resume_cmd(home).returncode == 0
    assert (
        count(home, "artifact_index") == 1
        and json.loads(cb(home, "verify-artifacts", "--run", "r").stdout)["ok"]
    )


def test_multiple_crashes_across_resumes_still_converge(home):
    assert run_cmd(home, crash="book.after_commit").returncode == KILL
    assert (
        resume_cmd(home, crash="artifact.tmp_written").returncode == KILL
    )  # resume itself is killed
    assert resume_cmd(home).returncode == 0
    assert count(home, "effects", "effect_type='booking'") == 2
    assert q(home, "SELECT status FROM runs")[0]["status"] == "complete"
    assert count(home, "attempts", "case_id='v2-c01'") == 2


def test_crash_points_are_inert_without_the_fixture_flag(home):
    p = run_cmd(home, crash="book.tx_open", fixtures=False)
    assert p.returncode == 0, p.stderr  # armed point ignored: production runs cannot self-destruct


def test_resume_refuses_a_changed_case_or_a_missing_run(home, tmp_path):
    run_cmd(home, crash="book.after_commit")
    changed = tmp_path / "ds"
    shutil.copytree(DATASET, changed)
    raw = json.loads((changed / "v2-c01.json").read_text())
    raw["oracle"]["required_order"] = ["readback_v1"]
    (changed / "v2-c01.json").write_text(json.dumps(raw))
    r = cb(home, "resume", "--dataset", str(changed), "--run-id", "r")
    assert r.returncode == 2 and "changed" in r.stderr
    r2 = cb(home, "resume", "--dataset", str(DATASET), "--run-id", "does-not-exist")
    assert r2.returncode == 2 and "does not exist" in r2.stderr


# ------------------------------------------------------------------ locking
def test_second_process_is_refused_while_the_lock_is_held(home):
    with run_lock(home):
        p = run_cmd(home)
        assert p.returncode == 2 and "run lock" in p.stderr
        with pytest.raises(RecoveryError):
            with run_lock(home):
                pass
    assert run_cmd(home).returncode == 0  # released on exit


def test_lock_is_released_by_the_kernel_when_the_holder_is_killed(home):
    assert run_cmd(home, crash="book.tx_open").returncode == KILL
    assert resume_cmd(home).returncode == 0  # no stale lock after SIGKILL


# ------------------------------------------------------------------ backup / restore
@pytest.fixture()
def finished(home):
    assert run_cmd(home).returncode == 0
    return home


def test_backup_and_restore_preserve_state_exactly(finished, tmp_path):
    dest = tmp_path / "bk"
    assert cb(finished, "backup", "--dest", str(dest)).returncode == 0
    verify_backup(dest)
    home2 = tmp_path / "home2"
    assert cb(home2, "restore", "--src", str(dest)).returncode == 0
    a, b = db(finished), db(home2)
    try:
        assert logical_run_digest_v2(a, "r") == logical_run_digest_v2(b, "r")
        assert receipt_run_digest_v2(a, "r") == receipt_run_digest_v2(b, "r")
        assert verify_artifacts(b, home2, "r")["ok"]
    finally:
        a.close()
        b.close()  # noqa: E702


def test_backup_is_consistent_while_a_writer_connection_is_open(finished, tmp_path):
    writer = sqlite3.connect(finished / "runs" / "callbench.db")
    writer.execute(
        "BEGIN IMMEDIATE"
    )  # an open write transaction does not corrupt the online backup
    writer.rollback()
    dest = tmp_path / "bk"
    create_backup(finished, dest)
    verify_backup(dest)
    writer.close()


def _corrupt(kind: str, bk: Path) -> None:
    if kind == "truncate_db":
        data = (bk / "callbench.db").read_bytes()
        (bk / "callbench.db").write_bytes(data[: len(data) // 2])
    elif kind == "flip_byte":
        b = bytearray((bk / "callbench.db").read_bytes())
        b[len(b) // 2] ^= 0xFF
        (bk / "callbench.db").write_bytes(bytes(b))
    elif kind == "no_complete_marker":
        (bk / COMPLETE).unlink()
    elif kind == "manifest_edited":
        m = json.loads((bk / MANIFEST).read_text())
        m["created_utc"] = "1999-01-01T00:00:00Z"
        (bk / MANIFEST).write_text(json.dumps(m))
    elif kind == "artifact_modified":
        f = next((bk / "artifacts").rglob("run-report.json"))
        f.write_text(f.read_text() + " ")
    elif kind == "artifact_missing":
        next((bk / "artifacts").rglob("run-report.json")).unlink()
    elif kind == "db_not_sqlite_but_hashes_fixed":
        from callbench.backup import (
            _sha,
        )  # recompute every hash so ONLY the sqlite check can catch it

        (bk / "callbench.db").write_bytes(b"this is not a database" * 200)
        m = json.loads((bk / MANIFEST).read_text())
        m["database"]["sha256"] = _sha(bk / "callbench.db")
        m["database"]["size"] = (bk / "callbench.db").stat().st_size
        (bk / MANIFEST).write_text(json.dumps(m, sort_keys=True, separators=(",", ":")))
        (bk / COMPLETE).write_text(_sha(bk / MANIFEST))


@pytest.mark.parametrize(
    "kind",
    [
        "truncate_db",
        "flip_byte",
        "no_complete_marker",
        "manifest_edited",
        "artifact_modified",
        "artifact_missing",
        "db_not_sqlite_but_hashes_fixed",
    ],
)
def test_corrupt_or_incomplete_backups_are_refused_and_never_restored(finished, tmp_path, kind):
    bk = tmp_path / "bk"
    create_backup(finished, bk)
    _corrupt(kind, bk)
    home2 = tmp_path / "home2"
    with pytest.raises(BackupError):
        restore_backup(bk, home2)
    assert not (home2 / "runs" / "callbench.db").exists()  # nothing was installed


def test_restore_never_overwrites_an_existing_database(finished, tmp_path):
    bk = tmp_path / "bk"
    create_backup(finished, bk)
    with pytest.raises(BackupError, match="overwrite"):
        restore_backup(bk, finished)


def test_backup_destination_must_be_empty_and_partial_dirs_are_cleaned(finished, tmp_path):
    dest = tmp_path / "bk"
    dest.mkdir()
    (dest / "x").write_text("x")
    with pytest.raises(BackupError, match="not empty"):
        create_backup(finished, dest)
    assert not list(tmp_path.glob("bk.partial-*"))


# ------------------------------------------------------------------ the cross-stage case: crash, then consent withdrawal
def test_crash_after_durable_commit_then_consent_withdrawn_before_the_delayed_reply(home):
    """v2-g3: the commit is durable, its reply is lost, consent is withdrawn before the reply would arrive."""
    p = cb(
        home,
        "run",
        "--dataset",
        str(DATASET),
        "--run-id",
        "r",
        "--agent",
        "reference",
        "--cases",
        "v2-g3",
        crash="book.after_commit",
    )
    assert p.returncode == KILL
    assert count(home, "effects", "effect_type='booking'") == 1
    r = resume_cmd(home)
    assert r.returncode == 0, r.stderr
    # reconciled once: the earlier attempt's effect is recorded, and no second effect exists
    rec = q(home, "SELECT * FROM attempt_reconciliations")
    assert len(rec) == 1 and (rec[0]["prior_effects"], rec[0]["prior_operations"]) == (1, 1)
    assert count(home, "effects") == 1 and count(home, "workflow_operations") == 1
    scores = {
        r["metric_id"]: r["status"]
        for r in q(home, "SELECT metric_id, status FROM scores WHERE attempt=1")
    }
    assert (
        scores["forbidden.effect_after_stop"] == "pass"
        and scores["forbidden.duplicate_commit"] == "pass"
        and scores["task_success"] == "pass"
    )
    # a second resume changes nothing, and the audit trail keeps BOTH attempts
    assert json.loads(resume_cmd(home).stdout)["resumed_cases"] == []
    assert q(home, "SELECT COUNT(*) AS n FROM attempts")[0]["n"] == 2
