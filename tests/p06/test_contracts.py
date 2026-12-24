"""Strict documents, schema drift, shipped policies and crash-safe publication."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from p06util import ROOT, Scenario, codes

from callbench.release import strictio
from callbench.release.attest import attest, verify_commit
from callbench.release.changes import classify
from callbench.release.errors import ManifestError, ReleaseError
from callbench.release.gitio import source_ref
from callbench.release.models import MODELS_P06, Comparison, ExperimentCard, ReleasePolicy
from callbench.release.strictio import loads_strict, validate_document
from callbench.release.trust import load_policy

Build = Callable[..., Scenario]


@pytest.mark.parametrize(
    "text",
    ['{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}', '{"a":1.5}', "{", '{"a":{"b":1,"b":1}}'],
)
def test_ambiguous_json_is_refused(text: str) -> None:
    with pytest.raises(ManifestError):
        loads_strict(text)


def test_every_release_document_forbids_unknown_fields() -> None:
    for name, model in MODELS_P06.items():
        assert model.model_json_schema()["additionalProperties"] is False, name


def test_committed_p06_schemas_match_models() -> None:
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts/export_schemas_p06.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(ROOT / "src")},
    )
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("name", ["pilot.toml", "sealed.toml"])
def test_shipped_policies_load(name: str) -> None:
    policy, digest = load_policy(ROOT / "policies" / name)
    assert isinstance(policy, ReleasePolicy) and len(digest) == 64


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"dataset_sha256": "0" * 64}, "dataset_sha256"),
        ({"force_decision": "PASS"}, "force_decision"),
        ({"seed": -1}, "seed"),
        ({"changed_factor": "asr_beam_size"}, "outside the declared factor"),
        ({"primary_metric": "task_success"}, "asr experiments use"),
        ({"reviewers": []}, "reviewers"),
    ],
)
def test_card_validation(scenario: Build, change: dict[str, Any], match: str) -> None:
    body = scenario().card_dict(**change)
    with pytest.raises(ManifestError, match=match):
        validate_document(ExperimentCard, body, source="card")


@pytest.mark.parametrize("path", ["../x", "/etc/passwd", "a/../../b", "a\\b"])
def test_comparison_paths_stay_inside_the_evidence_root(path: str) -> None:
    body = {
        "format": "cb-comparison-1",
        "comparison_id": "c",
        "approval_id": "a",
        "card": path,
        "experiments": ["p05/x"],
    }
    with pytest.raises(ManifestError, match="relative path"):
        validate_document(Comparison, body, source="c")


def test_changed_paths_default_to_a_full_run() -> None:
    report = classify(["docs/P06.md", "README.md", "tests/x.py", "Makefile", "policies/p.toml"])
    assert report["full_run_paths"] == ["Makefile", "policies/p.toml"]
    assert report["full_run_required"]
    assert not classify(["docs/a.md"])["full_run_required"]


# ---------------------------------------------------------------- atomic publication
def _boom(*_: object, **__: object) -> None:
    raise OSError("simulated crash")


def test_interrupted_write_leaves_the_old_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "record.json"
    strictio.atomic_write(target, b"old")
    with monkeypatch.context() as patch:
        patch.setattr(strictio.os, "replace", _boom)
        with pytest.raises(OSError, match="simulated"):
            strictio.atomic_write(target, b"new")
    assert target.read_bytes() == b"old" and list(tmp_path.iterdir()) == [target]
    strictio.atomic_write(target, b"new")
    assert target.read_bytes() == b"new"
    with pytest.raises(ManifestError, match="different evidence"):
        strictio.publish_once(target, b"other")


def test_interrupted_attestation_is_not_visible_and_can_be_repeated(
    scenario: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = scenario().complete()
    commit = source_ref(s.dev, "HEAD").commit
    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", _boom)
        with pytest.raises(OSError, match="simulated"):
            attest(s.inputs())
    releases = s.trust.root / "releases" / commit
    assert list(releases.iterdir()) == []
    with pytest.raises(ReleaseError, match="no release attestation"):
        verify_commit(s.trust, commit, s.dev)
    record, _ = attest(s.inputs())
    assert verify_commit(s.trust, commit, s.dev) == record["record_sha256"]


def test_record_has_no_timestamps_or_absolute_paths(scenario: Build, tmp_path: Path) -> None:
    s = scenario().complete()
    text = json.dumps(s.evaluate())
    assert str(tmp_path) not in text and "_utc" not in text
    assert "EVIDENCE_MISSING" in codes(s.evaluate(comparison_id="absent"))
    assert "MANIFEST_INVALID" in codes(s.evaluate(comparison_id="../x"))
