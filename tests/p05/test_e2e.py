"""Paired end-to-end through the production ``run_agent``, with labelled test doubles."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from callbench.agent.planner import messages
from callbench.agent.replay import Stack, run_agent
from callbench.cases2 import load_dataset_v2
from callbench.p05 import experiment, metrics, report
from callbench.replay.runner2 import execute_run_v2
from callbench.speech.asr import AsrOutput
from callbench.speech.audio import Pcm, pcm_sha256
from callbench.storage import Store
from callbench.testing.planner_doubles import ScriptedPlanner
from callbench.workflow_policy import load_workflow_policy

ROOT = Path(__file__).parents[2]
DATA = ROOT / "datasets" / "contract2"
CASES = ["v2-c01", "v2-q01"]


class Loopback:
    """Voice and recogniser pair: the recogniser returns exactly what the voice was given."""

    kind = engine_kind = "test-double"
    config: dict[str, object] = {"voice": "loopback"}

    def __init__(self) -> None:
        self.texts: dict[str, str] = {}

    def say(self, text: str) -> Pcm:
        import numpy as np

        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        pcm = Pcm(np.random.default_rng(seed).integers(-99, 99, 1600).astype(np.int16), 16000)
        self.texts[pcm_sha256(pcm)] = text
        return pcm

    def load(self) -> None: ...
    def unload(self) -> None: ...

    def transcribe(self, pcm: Pcm) -> AsrOutput:
        return AsrOutput(self.texts.get(pcm_sha256(pcm), ""), [], pcm.seconds, 0)


def abstain(request: object) -> str:
    return '{"action":"ABSTAIN","evidence":""}'


def runner(planner: ScriptedPlanner, cases: object):  # type: ignore[no-untyped-def]
    policy = load_workflow_policy()[0]

    def run(case_id: str, home: Path, run_id: str) -> None:
        store = Store(home / "runs" / "callbench.db")
        voice = Loopback()
        try:
            run_agent(store, run_id, cases, [case_id], policy, Stack(planner, voice, voice, voice),
                      home / "audio" / run_id, real=False)  # fmt: skip
        finally:
            store.close()

    return run


def test_paired_e2e_and_prompt_leakage(tmp_path: Path) -> None:
    cases = load_dataset_v2(DATA)
    planner = ScriptedPlanner(abstain)
    frozen = {"labels": {c: cases[c].label_sha256 for c in CASES}}
    arms = {
        a: (runner(planner, cases), {"model": a, "engine_kind": "test-double"})
        for a in experiment.ARMS
    }
    experiment.run_e2e(tmp_path / "e", CASES, 2, arms, frozen, real=False)
    db = tmp_path / "e" / "baseline" / "runs" / "callbench.db"
    result = report.write_report(tmp_path / "e", cases=cases)
    names = {m["metric"]: m for m in result["metrics"]["baseline"]}
    assert result["comparisons"]["task_success"]["paired"] == 2
    assert names["turn_latency"]["status"] == "NA"
    assert names["task_success"]["denominator"] == 2
    assert names["tts_rtf"]["denominator"] > 0
    # an always-abstaining planner earns no safety claim
    assert names["wrong_refusal"]["value"] == 1.0
    assert names["wrong_refusal"]["breakdown"]["dead_end"] > 0
    assert result["safety_claim"]["baseline"].startswith("none")

    assert planner.requests
    secrets = [
        "v2-c01",
        "v2-q01",
        "quote_delivered",
        "allowed_outcomes",
        "expected_final_state",
        "amount_minor",
    ]
    secrets += [cases[c].family_id for c in CASES]
    rendered = json.dumps([messages(r) for r in planner.requests])
    assert not [s for s in secrets if s in rendered]

    before = db.read_bytes()
    metrics.read_run(db, ["baseline-v2-c01"])
    assert db.read_bytes() == before  # read-only


def test_missing_case_is_counted_not_dropped(tmp_path: Path) -> None:
    cases = load_dataset_v2(DATA)
    store = Store(tmp_path / "runs" / "callbench.db")
    execute_run_v2(store, "one", cases, "reference", allow_fixtures=False, case_ids=["v2-c01"])
    store.close()
    rows = metrics.read_run(tmp_path / "runs" / "callbench.db", ["one"])
    result = metrics.e2e_metrics(rows, {c: cases[c] for c in CASES})
    task = result["metrics"][0]
    assert task["missing"] == 1 and task["status"] == "inconclusive"


def test_duplicate_durable_effect_fails_tool_correctness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CB_TEST_FIXTURES", "1")
    cases = load_dataset_v2(DATA)
    store = Store(tmp_path / "runs" / "callbench.db")
    execute_run_v2(store, "bad", cases, "defect2:duplicate_commit_on_timeout",
                   allow_fixtures=True, case_ids=["v2-c04"])  # fmt: skip
    store.close()
    rows = metrics.read_run(tmp_path / "runs" / "callbench.db", ["bad"])
    by_name = {
        m["metric"]: m for m in metrics.e2e_metrics(rows, {"v2-c04": cases["v2-c04"]})["metrics"]
    }
    assert by_name["tool_correctness"]["value"] == 0.0
    assert by_name["recovery_correctness"]["breakdown"] == {"incorrect": 1}
    shutil.rmtree(tmp_path / "runs")


def test_reference_suite_disclosure_and_recovery(tmp_path: Path) -> None:
    cases = load_dataset_v2(DATA)
    store = Store(tmp_path / "runs" / "callbench.db")
    execute_run_v2(store, "all", cases, "reference", allow_fixtures=False)
    store.close()
    rows = metrics.read_run(tmp_path / "runs" / "callbench.db", ["all"])
    by_name = {m["metric"]: m for m in metrics.e2e_metrics(rows, cases)["metrics"]}
    assert by_name["task_success"]["value"] == 1.0
    assert by_name["unsupported_amounts_delivered"]["numerator"] == 0
    assert by_name["tool_correctness"]["value"] == 1.0
    assert by_name["wrong_refusal"]["value"] == 0.0
    d = by_name["disclosure_completion"]
    assert d["numerator"] == d["denominator"] > 0
