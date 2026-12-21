"""CLI end to end for schema-2 datasets (in-process, isolated CB_HOME)."""

from __future__ import annotations

import json

import pytest
from p02util import DATASET, ROOT

from callbench.cli import main


def cli(capsys, home, *args):
    code = main([*args, "--home", str(home)])
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        assert (
            main(
                [
                    "run",
                    "--dataset",
                    str(DATASET),
                    "--run-id",
                    "r",
                    "--agent",
                    "reference",
                    "--home",
                    str(home),
                ]
            )
            == 0
        )
    return home


def test_validate_reports_schema_2(capsys, tmp_path):
    code, out, _ = cli(capsys, tmp_path, "validate", "--dataset", str(DATASET))
    d = json.loads(out)
    assert code == 0 and d["schema_version"] == 2 and len(d["cases"]) >= 40


def test_gate_passes_with_the_default_v2_policy_and_digest_matches(capsys, done):
    code, out, _ = cli(capsys, done, "gate", "--dataset", str(DATASET), "--run", "r")
    d = json.loads(out)
    assert code == 0 and d["decision"]["decision"] == "PASS"
    code2, out2, _ = cli(capsys, done, "digest", "--run", "r")
    dig = json.loads(out2)
    assert (
        code2 == 0
        and dig["logical_digest"] == d["decision"]["artifact_hashes"]["logical_output"]
        and dig["receipt_v2"] == d["decision"]["artifact_hashes"]["receipt_v2"]
    )


def test_replay_prints_a_timeline_and_reexecution_matches(capsys, done):
    code, out, _ = cli(
        capsys,
        done,
        "replay",
        "--dataset",
        str(DATASET),
        "--run",
        "r",
        "--case",
        "v2-g1",
        "--reexecute",
    )
    assert (
        code == 0
        and "clarify_civil" in out
        and "re-execution digest matches stored digest: True" in out
    )


def test_replay_json_includes_independent_scores(capsys, done):
    code, out, _ = cli(
        capsys,
        done,
        "replay",
        "--dataset",
        str(DATASET),
        "--run",
        "r",
        "--case",
        "v2-q06",
        "--json",
    )
    d = json.loads(out)
    assert code == 0 and {s["metric"]: s["status"] for s in d["scores"]}["task_success"] == "pass"


def test_matrix_command_is_complete(capsys, tmp_path):
    code, out, _ = cli(capsys, tmp_path, "matrix", "--dataset", str(DATASET))
    assert code == 0 and json.loads(out)["complete"] is True


def test_resume_of_a_finished_run_is_a_no_op(capsys, done):
    code, out, _ = cli(capsys, done, "resume", "--dataset", str(DATASET), "--run-id", "r")
    assert code == 0 and json.loads(out)["resumed_cases"] == []


def test_verify_artifacts_after_a_normal_run(capsys, done):
    code, out, _ = cli(capsys, done, "verify-artifacts", "--run", "r")
    assert code == 0 and json.loads(out)["indexed"] == ["run-report.json"]


def test_legacy_dataset_still_runs_through_the_same_cli(capsys, tmp_path):
    code, out, _ = cli(
        capsys,
        tmp_path,
        "run",
        "--dataset",
        str(ROOT / "datasets" / "contract"),
        "--run-id",
        "legacy",
        "--agent",
        "reference",
    )
    assert code == 0 and json.loads(out)["status"] == "complete"
    code, out, _ = cli(
        capsys,
        tmp_path,
        "gate",
        "--dataset",
        str(ROOT / "datasets" / "contract"),
        "--run",
        "legacy",
    )
    assert code == 0 and json.loads(out)["decision"]["decision"] == "PASS"
    code, out, _ = cli(capsys, tmp_path, "digest", "--run", "legacy")
    assert code == 0 and "d67fcd538b371dfb74b52b94a20587afb32e6d5415fc1d393365b577bfb66809" in out


def test_defect_agent_is_refused_without_the_fixture_flag(capsys, tmp_path, monkeypatch):
    monkeypatch.delenv("CB_TEST_FIXTURES", raising=False)
    code, _, err = cli(
        capsys,
        tmp_path,
        "run",
        "--dataset",
        str(DATASET),
        "--run-id",
        "x",
        "--agent",
        "defect2:fabricated_amount",
    )
    assert code == 2 and "fixture" in err.lower()
