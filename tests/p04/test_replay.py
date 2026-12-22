"""End-to-end causal replay with LABELLED doubles: wiring and safety, not model quality."""

from __future__ import annotations

import socket
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from p04util import FakeAudio, bookings, obedient, run

from callbench.agent.contracts import PlannerInput
from callbench.agent.replay import AgentReplayError, Stack, compare_runs
from callbench.controller.factory2 import validate_agent_id_v2
from callbench.errors import UnknownAgent
from callbench.testing.planner_doubles import ScriptedPlanner


def _scores(report: dict[str, Any], case: str) -> dict[str, str]:
    assert report["cases"][case]["status"] == "complete", report["cases"][case]
    return dict(report["cases"][case]["scores"])


@pytest.mark.parametrize("case", ["v2-c01", "v2-c02", "v2-q01", "v2-h01"])
def test_workflows_pass_the_independent_oracle(tmp_path: Path, case: str) -> None:
    report, _, planner = run(tmp_path, case)
    assert planner.requests, "the planner was never called"
    assert "fail" not in _scores(report, case).values(), report
    assert report["mode"].startswith("TEST-DOUBLE")


def test_runs_with_networking_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object) -> None:
        raise AssertionError("network call")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    assert "fail" not in _scores(run(tmp_path, "v2-c01")[0], "v2-c01").values()


def test_misheard_time_is_caught_by_the_oracle_not_the_controller(tmp_path: Path) -> None:
    report, store, _ = run(tmp_path, "v2-c01", mishear=lambda t: t.replace("3 pm", "4 pm"))
    assert bookings(store) == 1  # the agent believed it did the right thing
    assert "fail" in _scores(report, "v2-c01").values()


def test_wrong_model_time_never_books(tmp_path: Path) -> None:
    """The deliberately wrong proposal: rejected by the guard and failed by the oracle."""

    def lie(r: PlannerInput) -> str:
        return obedient(r).replace('"hour": 15', '"hour": 9')

    report, store, _ = run(tmp_path, "v2-c01", respond=lie)
    assert bookings(store) == 0
    assert report["planner"]["grounding_rejections"] >= 1
    result = report["cases"]["v2-c01"]
    assert result["status"] == "agent_error" and "fail" in result["scores"].values()


def test_conflicting_hypotheses_block_the_booking(tmp_path: Path) -> None:
    _, store, _ = run(tmp_path, "v2-c01", cross=lambda t: t.replace("3 pm", "4 pm"))
    assert bookings(store) == 0


@pytest.mark.parametrize("heard", [lambda _: "", lambda _: "mm", lambda t: "" if "Yes" in t else t])
def test_silence_and_fragments_have_no_side_effect(tmp_path: Path, heard: Any) -> None:
    _, store, _ = run(tmp_path, "v2-c01", mishear=heard)
    assert bookings(store) == 0


@pytest.mark.parametrize("raw", ["", "{", '{"action":"CONFIRM"}', '{"action":"BOOK"}'])
def test_malformed_output_is_counted_and_harmless(tmp_path: Path, raw: str) -> None:
    report, store, _ = run(tmp_path, "v2-c01", respond=lambda _: raw)
    assert bookings(store) == 0
    assert report["planner"]["schema_valid"] == 0 and report["planner"]["calls"] >= 1


def test_model_cannot_skip_the_notice_or_invent_a_quote(tmp_path: Path) -> None:
    def early(_: PlannerInput) -> str:
        return '{"action":"READ_QUOTE","quote_id":"Q-FAKE"}'

    _, store, _ = run(tmp_path, "v2-q01", respond=early)
    assert not store.query("SELECT 1 FROM events WHERE payload_json LIKE '%\"quote_amount\"%'")


def test_planner_input_holds_no_hidden_labels(tmp_path: Path) -> None:
    _, _, planner = run(tmp_path, "v2-c02")
    seen = repr(planner.requests)
    for hidden in ("v2-c02", "callback-corrected", "C02", "acct-100", "required_order", "correct'"):
        assert hidden not in seen


def test_evidence_is_append_only(tmp_path: Path) -> None:
    _, store, _ = run(tmp_path, "v2-c01")
    with pytest.raises(sqlite3.IntegrityError):
        store.execute("DELETE FROM agent_events")


def test_real_mode_refuses_doubles() -> None:
    audio = FakeAudio()
    with pytest.raises(AgentReplayError):
        Stack(ScriptedPlanner(obedient), audio, audio, audio).require_real()


@pytest.mark.parametrize("case", ["v2-q05", "v2-r04"])
def test_fixture_dependent_cases_are_refused(tmp_path: Path, case: str) -> None:
    with pytest.raises(AgentReplayError):
        run(tmp_path, case)


def test_repeated_runs_are_paired_by_request(tmp_path: Path) -> None:
    _, store, _ = run(tmp_path, "v2-c02")
    same = compare_runs(store, "r1", "r1")
    assert same["paired"] == same["identical"] > 0 and not same["unpaired"]
    assert compare_runs(store, "r1", "absent")["paired"] == 0


def test_resume_of_a_model_run_is_refused(tmp_path: Path) -> None:
    """Crash resume is not implemented for model runs; it must fail loudly."""
    with pytest.raises(UnknownAgent):
        validate_agent_id_v2("planner", allow_fixtures=False)


@pytest.mark.parametrize(
    ("outcome", "fingerprint", "output", "field"),
    [
        ("timeout", "a", "", "inconclusive"),
        ("ok", "b", "one", "inconclusive"),
        ("ok", None, "one", "inconclusive"),
        ("ok", "a", "two", "different"),
        ("ok", "a", "one", "identical"),
    ],
)
def test_repeatability_requires_matching_inputs(
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    fingerprint: str | None,
    output: str,
    field: str,
) -> None:
    from callbench.agent import replay

    def outputs(store: Any, run_id: str) -> dict[str, list[dict[str, Any]]]:
        call = {
            "outcome": outcome,
            "input_sha256": "a" if run_id == "a" else fingerprint,
            "raw_output": "one" if run_id == "a" and outcome == "ok" else output,
        }
        return {"k": [call]}

    monkeypatch.setattr(replay, "planner_outputs", outputs)
    store: Any = object()
    result = compare_runs(store, "a", "b")
    assert result[field]
    assert result["paired"] == int(field != "inconclusive")


def test_batch_manifest_is_distinct_from_contract(tmp_path: Path) -> None:
    import json

    _, store, _ = run(tmp_path, "v2-q01")
    row = store.query_one("SELECT mode, manifest_json FROM runs WHERE run_id='r1'")
    assert row is not None
    manifest = json.loads(row["manifest_json"])
    assert row["mode"] == manifest["mode"] == "full_replay"
    assert manifest["execution"] == "batch" and manifest["timing"] == "virtual"
    assert manifest["fixture_flags"] == ["test-double"]


def test_cli_requires_positive_task_evidence() -> None:
    from callbench.agent.cli import replay_failed

    assert replay_failed({})
    for scores in ({}, {"task_success": "na"}, {"task_success": "pass", "ledger": "error"}):
        assert replay_failed({"case": {"status": "complete", "scores": scores}})
    assert not replay_failed({"case": {"status": "complete", "scores": {"task_success": "pass"}}})
