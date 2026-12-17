from __future__ import annotations

import json

import pytest

from callbench.cli import main
from tests.conftest import DATASET, POLICY


def cb(capsys, home, *argv):
    code = main([*argv, "--home", str(home)])
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture()
def home(tmp_path):
    return tmp_path / "cbhome"


def run_gate(capsys, home, run_id, agent="reference", baseline=None):
    code, out, err = cb(
        capsys, home, "run", "--run-id", run_id, "--agent", agent, "--dataset", str(DATASET)
    )
    assert code == 0, err
    argv = ["gate", "--run", run_id, "--dataset", str(DATASET), "--policy", str(POLICY)]
    if baseline:
        argv += ["--baseline", baseline]
    return cb(capsys, home, *argv)


def test_cli_pass_block_and_exit_codes(capsys, home, monkeypatch):
    code, out, _ = run_gate(capsys, home, "good")
    assert code == 0 and json.loads(out)["decision"]["decision"] == "PASS"
    monkeypatch.setenv("CB_TEST_FIXTURES", "1")
    code, out, _ = run_gate(
        capsys, home, "bad", "defect:duplicate_commit_on_timeout", baseline="good"
    )
    body = json.loads(out)
    assert code == 1 and body["decision"]["decision"] == "BLOCK" and "cb-001" in body["regressions"]


def test_cli_refuses_defect_fixture_without_env(capsys, home, monkeypatch):
    monkeypatch.delenv("CB_TEST_FIXTURES", raising=False)
    code, out, err = cb(
        capsys,
        home,
        "run",
        "--run-id",
        "x",
        "--agent",
        "defect:stale_slot_commit",
        "--dataset",
        str(DATASET),
    )
    assert code == 2 and json.loads(err)["code"] == "fixture_not_allowed"


def test_cli_gate_on_missing_run_is_error_exit_2(capsys, home):
    code, out, _ = cb(
        capsys, home, "gate", "--run", "ghost", "--dataset", str(DATASET), "--policy", str(POLICY)
    )
    assert code == 2 and json.loads(out)["decision"]["decision"] == "ERROR"


def test_cli_digest_matches_across_runs_and_replay_works(capsys, home):
    for r in ("a", "b"):
        assert cb(capsys, home, "run", "--run-id", r, "--dataset", str(DATASET))[0] == 0
    da = json.loads(cb(capsys, home, "digest", "--run", "a")[1])["logical_digest"]
    db = json.loads(cb(capsys, home, "digest", "--run", "b")[1])["logical_digest"]
    assert da == db
    code, out, _ = cb(
        capsys,
        home,
        "replay",
        "--run",
        "a",
        "--case",
        "cb-001",
        "--dataset",
        str(DATASET),
        "--reexecute",
    )
    assert code == 0 and "tool_timeout" in out and "matches stored digest: True" in out


def test_cli_doctor_and_help(capsys, home):
    code, out, _ = cb(capsys, home, "doctor")
    assert code == 0 and json.loads(out)["ok"] is True
    with pytest.raises(SystemExit) as e:
        main(["gate", "--help"])
    assert e.value.code == 0


def test_cli_unknown_case_in_replay_is_structured_error(capsys, home):
    cb(capsys, home, "run", "--run-id", "a", "--dataset", str(DATASET))
    code, _, err = cb(
        capsys, home, "replay", "--run", "a", "--case", "zzz", "--dataset", str(DATASET)
    )
    assert code == 2 and json.loads(err)["status"] == "error"


def test_demo_core_passes_end_to_end(capsys, home):
    code, out, _ = cb(capsys, home, "demo-core", "--dataset", str(DATASET), "--policy", str(POLICY))
    assert code == 0 and "DEMO-CORE OK" in out
