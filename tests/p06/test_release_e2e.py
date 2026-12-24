"""End-to-end track: the production ``run_agent``, real oracle, seals and independent rescoring.

The planner and audio are the scripted P04 doubles, relabelled to reach the release path. This
exercises the protocol; it is not evidence about any model.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from p06util import GIT_ENV, ROOT, codes, policy_toml, rechain

from callbench.agent.replay import Stack, policy_for_voice, run_agent
from callbench.cases2 import load_dataset_v2
from callbench.p05 import experiment
from callbench.p05.identities import e2e_identity
from callbench.release import binding
from callbench.release.binding import hardware_identity, seal_unit
from callbench.release.evaluate import Inputs, evaluate_comparison
from callbench.release.fingerprint import fingerprints, package_reader
from callbench.release.gitio import source_ref
from callbench.release.models import ExperimentCard, units_digest
from callbench.release.trust import TrustStore
from callbench.release.units import e2e_units
from callbench.replay.runner2 import execute_run_v2
from callbench.speech.asr import runtime_info
from callbench.storage import Store
from callbench.workflow_policy import load_workflow_policy

sys.path.insert(0, str(ROOT / "tests" / "p04"))
from p04util import FakeAudio, obedient

from callbench.testing.planner_doubles import ScriptedPlanner

CASES = ["v2-c01", "v2-c02", "v2-q01"]
PLANNER, SERVER, TTS = "c" * 64, "d" * 64, "e" * 64


class Audio(FakeAudio):
    kind = "stub-voice"
    engine_kind = "faster-whisper"


class Planner(ScriptedPlanner):
    kind = "stub-planner"


class E2E:
    def __init__(
        self,
        tmp: Path,
        monkeypatch: pytest.MonkeyPatch,
        dev: Path,
        *,
        mishear: Callable[[str], str] = lambda t: t,
        mandatory: list[str] | None = None,
        model_hash: str | None = None,
    ) -> None:
        for key, value in GIT_ENV.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setattr(binding, "clean_source", lambda _: (dev, source_ref(dev, "HEAD")))
        self.home, self.dev = tmp / "home", dev
        self.trust = TrustStore(tmp / "trust")
        self.trust.root.mkdir(parents=True)
        shutil.copytree(ROOT / "datasets" / "contract2", self.home / "dataset")
        self.cases = load_dataset_v2(self.home / "dataset")
        self.workflow, self.workflow_sha = load_workflow_policy()
        self.mishear, self.model_hash = mishear, model_hash
        self.arms = {
            "baseline": e2e_identity("base.en", "a" * 64, "faster-whisper", 1),
            "candidate": e2e_identity("tiny.en", "b" * 64, "faster-whisper", 1),
        }
        self.policy_path = tmp / "policy.toml"
        self.policy_path.write_text(
            policy_toml(
                subject="e2e",
                primary_metric="task_success",
                track="synthetic_pilot",
                mandatory_units=mandatory or [],
            ),
            encoding="utf-8",
        )
        units = e2e_units(self.cases, CASES, "en-us")
        card = {
            "format": "cb-card-1",
            "card_id": "e2e",
            "owner": "owner",
            "question": "q",
            "claim": "quality_upgrade",
            "subject": "e2e",
            "track": "synthetic_pilot",
            "changed_factor": "asr_model",
            "primary_metric": "task_success",
            "expected_failure_modes": ["misheard time"],
            "budget_rationale": "test",
            "stop_rule": "one run",
            "seed": 5,
            "repetitions": 1,
            "timing_mode": "batch_wall",
            "arms": self.arms,
            "units": [u.model_dump(mode="json") for u in units],
            "dataset_sha256": units_digest(units),
            "fingerprints": fingerprints(package_reader()).model_dump(mode="json"),
            "runtime": runtime_info(),
            "frozen": {
                "tts_sha256": TTS,
                "planner_sha256": PLANNER,
                "server_sha256": SERVER,
                "workflow_policy_sha256": self.workflow_sha,
                "voice": "en-us",
                "speed": "175",
                "context": "1536",
            },
            "hardware": hardware_identity(experiment.hardware()).model_dump(mode="json"),
            "reviewers": ["owner"],
            "adjudication": "authored",
            "prior_sealed_uses": 0,
        }
        self.card = ExperimentCard.model_validate_json(json.dumps(card))
        self.trust.append_baseline(
            subject="e2e",
            action="init",
            identity=self.card.arms.baseline,
            owner="owner",
            reason="first",
        )
        self.trust.approve(
            card=self.card,
            policy_path=self.policy_path,
            source=source_ref(dev, "HEAD"),
            approval_id="e2e-1",
            owner="owner",
            note="test",
        )

    def _runner(self, arm: str) -> experiment.CaseRunner:
        mishear = self.mishear if arm == "candidate" else lambda t: t
        digest = str(self.arms[arm]["digest"])

        def run(case_id: str, home: Path, run_id: str) -> None:
            audio = Audio(mishear)
            store = Store(home / "runs" / "callbench.db", synchronous="OFF")
            try:
                run_agent(
                    store,
                    run_id,
                    self.cases,
                    [case_id],
                    self.workflow,
                    Stack(Planner(obedient), audio, audio, audio),
                    home / "audio" / run_id,
                    real=True,
                    config={"model_hashes": {"asr": self.model_hash or digest, "planner": PLANNER}},
                )
            finally:
                store.close()

        return run

    def run(self) -> E2E:
        timed = policy_for_voice(self.workflow, Audio())
        prepared = binding.prepare(
            trust=self.trust,
            approval_id="e2e-1",
            repetition=0,
            experiment_id="exp",
            subject="e2e",
            arms=self.arms,
            unit_ids=CASES,
            split=None,
            seed=5,
            hardware=experiment.hardware(),
            frozen=self.card.frozen,
            notice_samples={
                f"{did}@{ver}": d.virtual_samples
                for did, versions in timed.disclosure.items()
                for ver, d in versions.items()
            },
        )
        frozen = {
            "labels": {c: self.cases[c].label_sha256 for c in CASES},
            "cases": {c: self.cases[c].case_sha256 for c in CASES},
            "planner_sha256": PLANNER,
            "server_sha256": SERVER,
            "workflow_policy_sha256": self.workflow_sha,
            "tts_sha256": TTS,
            "voice": ["en-us", 175],
            "context": 1536,
        }
        experiment.run_e2e(
            self.home / "p05" / "exp",
            CASES,
            5,
            {arm: (self._runner(arm), self.arms[arm]) for arm in experiment.ARMS},
            frozen,
            real=True,
            release=prepared.binding,
            seal=seal_unit,
        )
        prepared.finish(self.home / "p05/exp/journal.jsonl")
        (self.home / "cards").mkdir()
        (self.home / "cards/c.json").write_text(json.dumps(self.card.model_dump(mode="json")))
        (self.home / "comparisons").mkdir()
        (self.home / "comparisons/e2e.json").write_text(
            json.dumps(
                {
                    "format": "cb-comparison-1",
                    "comparison_id": "e2e",
                    "approval_id": "e2e-1",
                    "card": "cards/c.json",
                    "experiments": ["p05/exp"],
                    "dataset": "dataset",
                }
            )
        )
        return self

    def db(self, arm: str) -> Path:
        return self.home / "p05/exp" / arm / "runs/callbench.db"

    def evaluate(self) -> dict[str, Any]:
        return evaluate_comparison(
            Inputs(self.home, self.trust.root, "e2e", self.policy_path, repo=self.dev)
        )


Build = Callable[..., E2E]


@pytest.fixture()
def e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dev_repo: Path) -> Build:
    return lambda **kw: E2E(tmp_path, monkeypatch, dev_repo, **kw).run()


def sql(db: Path, *statements: str) -> None:
    conn = sqlite3.connect(db)
    with conn:
        for statement in statements:
            conn.execute(statement)
    conn.close()


def test_verified_pilot_holds_and_rescoring_matches(e2e: Build) -> None:
    s = e2e()
    before = s.db("candidate").read_bytes()
    record = s.evaluate()
    assert record["decision"] == "HOLD", record["findings"]
    assert codes(record) == {"TRACK_NOT_RELEASE_ELIGIBLE", "TOO_FEW_FAMILIES",
                             "COHORT_REQUIREMENT_UNMET"}  # fmt: skip
    assert record["statistics"]["pairs"] == 3
    assert record["statistics"]["arms"]["candidate"]["passes"] == 3
    assert s.db("candidate").read_bytes() == before  # evidence is read-only


def test_mandatory_regression_blocks_and_names_the_case(e2e: Build) -> None:
    s = e2e(mishear=lambda t: t.replace("three", "two"), mandatory=["v2-c01", "v2-c02"])
    record = s.evaluate()
    assert record["decision"] == "BLOCK", record["findings"]
    assert {"MANDATORY_CASE_FAILED", "MANDATORY_REGRESSION"} <= codes(record)
    hit = {f["subject"] for f in record["findings"] if f["code"] == "MANDATORY_REGRESSION"}
    assert hit and hit <= {"v2-c01", "v2-c02"}


def test_edited_score_is_detected(e2e: Build) -> None:
    s = e2e(mishear=lambda t: t.replace("three", "two"))
    sql(
        s.db("candidate"),
        "DROP TRIGGER IF EXISTS scores_no_update",
        "UPDATE scores SET status='pass' WHERE status='fail'",
    )
    record = s.evaluate()
    assert record["decision"] == "ERROR"
    assert codes(record) & {"EVIDENCE_ALTERED", "EVIDENCE_CORRUPT"}
    assert record["statistics"]["success_difference"] is None


def test_removed_append_only_trigger_is_detected(e2e: Build) -> None:
    s = e2e()
    sql(s.db("baseline"), "DROP TRIGGER agent_events_no_update")
    assert "EVIDENCE_CORRUPT" in codes(s.evaluate())


def test_stale_retry_attempt_is_detected(e2e: Build) -> None:
    s = e2e()
    sql(
        s.db("candidate"),
        "INSERT INTO attempts(run_id, case_id, attempt, status, started_utc)"
        " VALUES ('candidate-v2-c01','v2-c01',1,'complete','2026-01-01T00:00:00Z')",
    )
    assert "STALE_ATTEMPT" in codes(s.evaluate())


def test_extra_run_is_detected(e2e: Build) -> None:
    s = e2e()
    store = Store(s.db("candidate"))
    execute_run_v2(store, "side-run", s.cases, "reference", allow_fixtures=False,
                   case_ids=["v2-c01"])  # fmt: skip
    store.close()
    assert "UNIT_EXTRA" in codes(s.evaluate())


def test_oracle_agent_run_is_not_model_evidence(e2e: Build) -> None:
    """A correct scripted reference agent must never stand in for the model under test."""
    s = e2e()
    s.db("candidate").unlink()
    store = Store(s.db("candidate"))
    for case in CASES:
        execute_run_v2(store, f"candidate-{case}", s.cases, "reference", allow_fixtures=False,
                       case_ids=[case])  # fmt: skip
    store.close()
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "FIXTURE_EVIDENCE" in codes(record)


def test_wrong_model_behind_an_arm_is_detected(e2e: Build) -> None:
    record = e2e(model_hash="e" * 64).evaluate()
    assert record["decision"] == "ERROR" and "MODEL_MISMATCH" in codes(record)


def test_altered_notice_lengths_are_detected(e2e: Build) -> None:
    s = e2e()

    def shorten(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        samples = rows[0]["data"]["release"]["notice_samples"]
        for key in samples:
            samples[key] = 1
        return rows

    rechain(s.home / "p05/exp/journal.jsonl", shorten)
    assert "EVIDENCE_ALTERED" in codes(s.evaluate())


def test_dataset_label_drift_is_detected(e2e: Build) -> None:
    s = e2e()
    path = next((s.home / "dataset").glob("v2-c01.json"))
    raw = json.loads(path.read_text())
    raw["family_id"] = raw["family_id"] + "-edited"
    path.write_text(json.dumps(raw))
    record = s.evaluate()
    assert record["decision"] == "ERROR"
    assert codes(record) & {"DATASET_DRIFT", "LABEL_DRIFT"}


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
def test_corrupt_database_on_either_arm_is_an_error(e2e: Build, arm: str) -> None:
    s = e2e()
    path = s.db(arm)
    data = bytearray(path.read_bytes())
    data[100 : len(data) // 2] = b"\x5a" * (len(data) // 2 - 100)
    path.write_bytes(bytes(data))
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "EVIDENCE_CORRUPT" in codes(record)
    path.unlink()
    assert "EVIDENCE_MISSING" in codes(s.evaluate())
