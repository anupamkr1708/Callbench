"""Draft an experiment card from the real inputs, so digests are computed and never typed.

The judgement fields (owner, question, failure modes, budget rationale, reviewers) are left
empty on purpose: the card does not validate, and cannot be approved, until a person fills them.

Provenance: new in P06.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from callbench.agent import assets
from callbench.canonical import digest_of
from callbench.cases2 import load_dataset_v2
from callbench.p05 import enrollment, experiment
from callbench.p05.identities import ArmIdentity, asr_identity, e2e_identity
from callbench.release.binding import hardware_identity
from callbench.release.errors import ReleaseError
from callbench.release.fingerprint import fingerprints, package_reader
from callbench.release.models import PRIMARY_METRIC, Unit, units_digest
from callbench.release.units import asr_units, e2e_units
from callbench.speech.asr import runtime_info
from callbench.speech.assets import load_lock, verify_model
from callbench.speech.cli import _lock_entry
from callbench.speech.voice import EspeakVoice
from callbench.workflow_policy import load_workflow_policy

ENGINE = "faster-whisper"


def _common(
    subject: str, claim: str, track: str, seed: int, repetitions: int, factor: str
) -> dict[str, Any]:
    """Fields shared by both subjects, judgement fields empty. Provenance: new in P06."""
    return {
        "format": "cb-card-1",
        "card_id": "",
        "owner": "",
        "question": "",
        "claim": claim,
        "subject": subject,
        "track": track,
        "changed_factor": factor,
        "primary_metric": PRIMARY_METRIC[subject],
        "expected_failure_modes": [],
        "budget_rationale": "",
        "stop_rule": "One preregistered run per repetition. No retries: an interrupted or "
        "repeated run needs a new approval id.",
        "seed": seed,
        "repetitions": repetitions,
        "timing_mode": "batch_wall",
        "fingerprints": fingerprints(package_reader()).model_dump(mode="json"),
        "hardware": hardware_identity(experiment.hardware()).model_dump(mode="json"),
        "runtime": runtime_info(),
        "reviewed_near_duplicates": [],
        "reviewers": [],
        "adjudication": "authored",
        "prior_sealed_uses": 0,
    }


def _units(units: list[Unit]) -> dict[str, Any]:
    """Inventory plus its digest. Provenance: new in P06."""
    if not units:
        raise ReleaseError("no eligible units for this selection")
    return {
        "units": [u.model_dump(mode="json") for u in units],
        "dataset_sha256": units_digest(units),
    }


def _asr_arm(lock_path: Path, root: Path, name: str, beam: int, threads: int) -> ArmIdentity:
    """Verify a locked local model and describe it. Provenance: new in P06."""
    folder = root / name
    asset = verify_model(folder, _lock_entry(load_lock(lock_path), name))
    return asr_identity(name, asset.digest, ENGINE, beam, threads, folder)


def draft_asr(
    *,
    enrollment_path: Path,
    manifest_path: Path,
    split: str,
    asr_root: Path,
    asr_lock: Path,
    baseline: str,
    candidate: str,
    baseline_beam: int,
    candidate_beam: int,
    threads: int,
    claim: str,
    track: str,
    seed: int,
    repetitions: int,
) -> dict[str, Any]:
    """ASR component card from a validated enrollment. Provenance: new in P06."""
    items = enrollment.load_items(enrollment_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    enrollment.validate(items, manifest, enrollment_path.parent)
    factor = "asr_beam_size" if baseline == candidate else "asr_model"
    card = _common("asr", claim, track, seed, repetitions, factor)
    card |= _units(asr_units(items, manifest, split))
    card["split_manifest_sha256"] = manifest["digest"]
    card["enrollment_sha256"] = enrollment_digest(items)
    card["frozen"] = {}
    card["arms"] = {
        "baseline": _asr_arm(asr_lock, asr_root, baseline, baseline_beam, threads),
        "candidate": _asr_arm(asr_lock, asr_root, candidate, candidate_beam, threads),
    }
    return card


def enrollment_digest(items: list[enrollment.Item]) -> str:
    """Same digest ``p05`` records in the journal. Provenance: new in P06."""
    return digest_of([i.model_dump(mode="json") for i in sorted(items, key=lambda i: i.item_id)])


def draft_e2e(
    *,
    dataset: Path,
    case_ids: list[str],
    llama_server: Path,
    model_root: Path,
    asr_root: Path,
    asr_lock: Path,
    baseline: str,
    candidate: str,
    voice: str,
    speed: int,
    threads: int,
    claim: str,
    track: str,
    seed: int,
    repetitions: int,
) -> dict[str, Any]:
    """End-to-end card for authored cases and locked models. Provenance: new in P06."""
    cases = load_dataset_v2(dataset)
    unknown = sorted(set(case_ids) - set(cases))
    if unknown:
        raise ReleaseError(f"unknown case ids: {unknown}")
    planner = assets.verify_planner_model(model_root, model_root / "planner.lock.json")
    lock = load_lock(asr_lock)
    arms = {}
    for arm, name in (("baseline", baseline), ("candidate", candidate)):
        asset = verify_model(asr_root / name, _lock_entry(lock, name))
        arms[arm] = e2e_identity(name, asset.digest, ENGINE, threads)
    card = _common("e2e", claim, track, seed, repetitions, "asr_model")
    card |= _units(e2e_units(cases, case_ids, voice))
    card["frozen"] = {
        "tts_sha256": digest_of(EspeakVoice(voice, speed).config),
        "planner_sha256": planner["sha256"],
        "server_sha256": assets.file_sha256(llama_server),
        "workflow_policy_sha256": load_workflow_policy()[1],
        "voice": voice,
        "speed": str(speed),
        "context": "1536",
    }
    card["arms"] = arms
    return card
