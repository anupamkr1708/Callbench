"""Builders for P06 tests: a real git checkout, an external trust directory and real P05 runs.

Audio is synthetic noise and the recognisers are stubs, so nothing here is model evidence. The
stubs claim ``engine_kind="faster-whisper"`` to reach the release path: a trust-directory owner
can always do that, which is the documented boundary of local enforcement.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from callbench.p05 import enrollment, experiment
from callbench.release import binding
from callbench.release.binding import hardware_identity
from callbench.release.evaluate import Inputs, evaluate_comparison
from callbench.release.fingerprint import fingerprints, package_reader
from callbench.release.gitio import source_ref
from callbench.release.models import ExperimentCard, units_digest
from callbench.release.strictio import document_digest, dump_pretty
from callbench.release.trust import TrustStore
from callbench.release.units import asr_units
from callbench.speech.asr import AsrOutput, runtime_info
from callbench.speech.audio import Pcm, pcm_sha256, write_wav

ROOT = Path(__file__).resolve().parents[2]
GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.invalid",
}


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **GIT_ENV},
    )
    return done.stdout.strip()


def make_dev_repo(path: Path) -> Path:
    """A throwaway checkout holding exactly the code under test."""
    ignore = shutil.ignore_patterns("__pycache__", "*.egg-info")
    for name in ("src", "datasets", "policies"):
        shutil.copytree(ROOT / name, path / name, ignore=ignore)
    (path / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    git(path, "init", "-q", "-b", "main")
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "base")
    return path


DEFAULT_POLICY: dict[str, Any] = {
    "format": "cb-release-policy-1",
    "policy_version": "test-1",
    "owner": "owner",
    "claim": "quality_upgrade",
    "subject": "asr",
    "track": "sealed",
    "primary_metric": "asr_item_pass",
    "min_gain_ppm": 50_000,
    "noninferiority_margin_ppm": -100_000,
    "min_speedup_ppm": 100_000,
    "level_permille": 950,
    "replicates": 1000,
    "min_repetitions": 1,
    "timing_mode": "batch_wall",
    "mandatory_units": [],
    "budget_rationale": "test budget",
}
DEFAULT_PLAN = {"families": 10, "units": 10, "speakers": 1, "sessions": 1, "reviewers": 1}


def policy_toml(plan: dict[str, int] | None = None, **changes: Any) -> str:
    values = {**DEFAULT_POLICY, **changes}
    lines = [f"{k} = {json.dumps(v)}" for k, v in values.items() if v is not None]
    lines.append("[planned_minimums]")
    lines += [f"{k} = {v}" for k, v in {**DEFAULT_PLAN, **(plan or {})}.items()]
    return "\n".join(lines) + "\n"


class FakeClock:
    def __init__(self) -> None:
        self.ns = 0

    def __call__(self) -> int:
        return self.ns


class StubAsr:
    """Returns the scripted text for each clip and advances a fake clock."""

    engine_kind = "faster-whisper"

    def __init__(self, texts: dict[str, str], clock: FakeClock, latency_us: int) -> None:
        self.texts, self.clock, self.latency_us = texts, clock, latency_us

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def transcribe(self, pcm: Pcm) -> AsrOutput:
        self.clock.ns += self.latency_us * 1000
        return AsrOutput(self.texts[pcm_sha256(pcm)], [], pcm.seconds, 0)


def arm(model: str, digest_char: str) -> dict[str, Any]:
    return {
        "model": model,
        "digest": digest_char * 64,
        "beam_size": 1,
        "threads": 1,
        "engine_kind": "faster-whisper",
    }


class Scenario:
    """One preregistered ASR comparison built with the production runner and trust store."""

    def __init__(
        self,
        tmp: Path,
        monkeypatch: pytest.MonkeyPatch,
        dev: Path,
        *,
        units: int = 24,
        baseline_ok: Callable[[int], bool] = lambda i: i % 2 == 0,
        candidate_ok: Callable[[int], bool] = lambda i: True,
        family: Callable[[int], str] = lambda i: f"fam{i:03d}",
        latency_us: tuple[int, int] = (1000, 500),
        track: str = "sealed",
        split: str = "sealed",
        claim: str = "quality_upgrade",
        repetitions: int = 1,
        plan: dict[str, int] | None = None,
        trust: Path | None = None,
        home: Path | None = None,
        offset: int = 0,
        **policy: Any,
    ) -> None:
        for key, value in GIT_ENV.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setattr(
            binding, "clean_source", lambda _: (dev, source_ref(dev, "HEAD")), raising=True
        )
        self.tmp, self.dev = tmp, dev
        self.home = home or tmp / "home"
        self.data = self.home / "data"
        self.data.mkdir(parents=True, exist_ok=True)
        self.trust = TrustStore(trust or tmp / "trust", outside=[self.home])
        self.trust.root.mkdir(parents=True, exist_ok=True)
        self.claim, self.track, self.split = claim, track, split
        self.repetitions, self.latency_us, self.offset = repetitions, latency_us, offset
        self._enrol(units, baseline_ok, candidate_ok, family)
        self.policy_path = tmp / "policy.toml"
        self.write_policy(plan, claim=claim, track=track, **policy)
        self.experiments: list[str] = []

    def _enrol(
        self,
        count: int,
        baseline_ok: Callable[[int], bool],
        candidate_ok: Callable[[int], bool],
        family: Callable[[int], str],
    ) -> None:
        rows: list[dict[str, Any]] = []
        self.texts: dict[str, dict[str, str]] = {"baseline": {}, "candidate": {}}
        for i in range(count):
            rng = np.random.default_rng(i + 1 + self.offset)
            pcm = Pcm(rng.integers(-2000, 2000, 400).astype(np.int16), 16000)
            write_wav(self.data / f"u{i:03d}.wav", pcm)
            words = f"alpha{i + self.offset} bravo{i + self.offset}"
            sha = pcm_sha256(pcm)
            self.texts["baseline"][sha] = words if baseline_ok(i) else "wrong words"
            self.texts["candidate"][sha] = words if candidate_ok(i) else "wrong words"
            rows.append(
                {
                    "item_id": f"u{i:03d}",
                    "family_id": family(i),
                    "variant_id": "clean",
                    "source_id": f"src-{i}",
                    "speaker": "spk1",
                    "session": "s1",
                    "source_kind": "synthetic",
                    "audio": f"u{i:03d}.wav",
                    "audio_sha256": sha,
                    "reference": words,
                    "consent": {"granted": True, "basis": "test", "date": "n/a"},
                    "provenance": "test",
                }
            )
        self.enrollment_path = self.data / "enrollment.json"
        self.enrollment_path.write_text(
            json.dumps({"schema": enrollment.SCHEMA, "items": rows}), encoding="utf-8"
        )
        self.items = enrollment.load_items(self.enrollment_path)
        self.manifest = enrollment.build_manifest(self.items, 3, ratios={self.split: 1})
        (self.data / "split.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def write_policy(self, plan: dict[str, int] | None = None, **changes: Any) -> None:
        self.policy_path.write_text(policy_toml(plan, **changes), encoding="utf-8")

    def card_dict(self, **changes: Any) -> dict[str, Any]:
        units = asr_units(self.items, self.manifest, self.split)
        body: dict[str, Any] = {
            "format": "cb-card-1",
            "card_id": "card-1",
            "owner": "owner",
            "question": "is the candidate better",
            "claim": self.claim,
            "subject": "asr",
            "track": self.track,
            "changed_factor": "asr_model",
            "primary_metric": "asr_item_pass",
            "expected_failure_modes": ["names"],
            "budget_rationale": "test",
            "stop_rule": "one run",
            "seed": 11,
            "repetitions": self.repetitions,
            "timing_mode": "batch_wall",
            "arms": {"baseline": arm("base.en", "a"), "candidate": arm("tiny.en", "b")},
            "units": [u.model_dump(mode="json") for u in units],
            "dataset_sha256": units_digest(units),
            "split_manifest_sha256": self.manifest["digest"],
            "enrollment_sha256": experiment.digest_of(
                [i.model_dump(mode="json") for i in sorted(self.items, key=lambda i: i.item_id)]
            ),
            "fingerprints": fingerprints(package_reader()).model_dump(mode="json"),
            "frozen": {},
            "runtime": runtime_info(),
            "hardware": hardware_identity(experiment.hardware()).model_dump(mode="json"),
            "reviewers": ["owner"],
            "adjudication": "authored",
            "prior_sealed_uses": 0,
        }
        return {**body, **changes}

    def approve(self, approval_id: str = "appr-1", **kwargs: Any) -> None:
        self.approval_id = approval_id
        self.card = ExperimentCard.model_validate_json(json.dumps(self.card_dict()))
        if self.trust.baseline("asr") is None:
            self.trust.append_baseline(
                subject="asr",
                action="init",
                identity=self.card.arms.baseline,
                owner="owner",
                reason="first baseline",
            )
        self.trust.approve(
            card=self.card,
            policy_path=self.policy_path,
            source=source_ref(self.dev, "HEAD"),
            approval_id=approval_id,
            owner="owner",
            note="test approval",
            **kwargs,
        )

    def prepare(self, repetition: int, exp: str) -> binding.PreparedRun:
        return binding.prepare(
            trust=self.trust,
            approval_id=self.approval_id,
            repetition=repetition,
            experiment_id=exp,
            subject="asr",
            arms={"baseline": self.card.arms.baseline, "candidate": self.card.arms.candidate},
            unit_ids=[u.unit_id for u in self.card.units],
            split=self.split,
            frozen={},
            seed=self.card.seed + repetition,
            hardware=experiment.hardware(),
            notice_samples={},
        )

    def run(self, exp: str, repetition: int = 0, *, bound: bool = True) -> Path:
        prepared = self.prepare(repetition, exp) if bound else None
        clock = FakeClock()
        identities = {"baseline": self.card.arms.baseline, "candidate": self.card.arms.candidate}
        engines = {
            name: (StubAsr(self.texts[name], clock, latency), identities[name])
            for name, latency in zip(experiment.ARMS, self.latency_us, strict=True)
        }
        directory = self.home / "p05" / exp
        experiment.run_asr(
            directory,
            self.items,
            self.manifest,
            self.data,
            self.split,
            self.card.seed + repetition,
            engines,  # type: ignore[arg-type]
            clock_ns=clock,
            release=prepared.binding if prepared else None,
        )
        if prepared:
            prepared.finish(directory / "journal.jsonl")
        self.experiments.append(f"p05/{exp}")
        return directory / "journal.jsonl"

    def compare(self, comparison_id: str = "pilot-ab", **changes: Any) -> None:
        card_name = f"cards/{comparison_id}.json"
        (self.home / "cards").mkdir(exist_ok=True)
        (self.home / card_name).write_text(
            dump_pretty(self.card.model_dump(mode="json")), encoding="utf-8"
        )
        body = {
            "format": "cb-comparison-1",
            "comparison_id": comparison_id,
            "approval_id": self.approval_id,
            "card": card_name,
            "experiments": self.experiments,
            "enrollment": "data/enrollment.json",
            "split_manifest": "data/split.json",
            **changes,
        }
        (self.home / "comparisons").mkdir(exist_ok=True)
        (self.home / "comparisons" / f"{comparison_id}.json").write_text(
            dump_pretty(body), encoding="utf-8"
        )

    def complete(self) -> Scenario:
        """Approve, run every repetition and write the comparison."""
        self.approve()
        for rep in range(self.repetitions):
            self.run(f"exp-{rep}", rep)
        self.compare()
        return self

    def inputs(self, **changes: Any) -> Inputs:
        values: dict[str, Any] = {
            "home": self.home,
            "trust": self.trust.root,
            "comparison_id": "pilot-ab",
            "policy": self.policy_path,
            "repo": self.dev,
        }
        return Inputs(**{**values, **changes})

    def evaluate(self, **changes: Any) -> dict[str, Any]:
        return evaluate_comparison(self.inputs(**changes))


def codes(record: dict[str, Any], outcomes: Sequence[str] = ("ERROR", "BLOCK", "HOLD")) -> set[str]:
    return {f["code"] for f in record["findings"] if f["outcome"] in outcomes}


def rechain(path: Path, change: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]) -> None:
    """Forge a journal with a valid chain: what a determined editor of CB_HOME could do."""
    from callbench.canonical import digest_of, sha256_hex
    from callbench.p05.journal import _dump

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row.pop("sha256")
    rows = change(rows)
    frozen = {k: v for k, v in rows[0]["data"].items() if k != "config_digest"}
    rows[0]["data"] = {**frozen, "config_digest": digest_of(frozen)}
    previous, lines = "", []
    for number, row in enumerate(rows, 1):
        row["seq"], row["prev"] = number, previous
        previous = sha256_hex(_dump(row))
        lines.append(_dump({**row, "sha256": previous}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def digest(model: Any) -> str:
    return document_digest(model)
