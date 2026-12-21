"""`cb speech ...` end to end (in-process, isolated CB_HOME). No network access is attempted."""

from __future__ import annotations

import hashlib
import json

import pytest

from callbench.cli import main
from callbench.speech.cli import KNOWN_MODELS, fetch_model

SPEC = {
    "version": 1,
    "engines": [{"tag": "espeak", "engine": "espeak-ng", "voice": "en-us", "speed": 175}],
    "conditions": [{"name": "clean"}, {"name": "telephone", "telephone": True}],
    "items": [{"item_id": "yes", "text": "Yes, that is correct.", "required_entities": []}],
}


def cli(capsys, home, *args):
    code = main([*args, "--home", str(home)])
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture()
def spec_file(tmp_path):
    p = tmp_path / "items.json"
    p.write_text(json.dumps(SPEC))
    return p


def test_doctor_reports_tools_licences_and_missing_models(capsys, tmp_path):
    code, out, _ = cli(
        capsys, tmp_path / "h", "speech", "doctor", "--lock", str(tmp_path / "none.json")
    )
    d = json.loads(out)
    assert code == 0 and d["tools"]["ffmpeg"]["available"] and d["tools"]["espeak-ng"]["available"]
    assert d["licenses"] == {"espeak-ng": "documented-package-level", "flite": "unverified"}
    assert d["models"]["verified"] is False and "fetch-models" in d["models"]["reason"]
    assert d["runtime"]["faster-whisper"] != "not-installed"


def test_build_score_and_report_flow_with_no_model_is_honest(capsys, tmp_path, spec_file):
    h = tmp_path / "h"
    code, out, _ = cli(capsys, h, "speech", "build", "--run-id", "s", "--spec", str(spec_file))
    assert (
        code == 0
        and json.loads(out)["all_tts_deterministic"] is True
        and json.loads(out)["items"] == 2
    )
    code, out, _ = cli(
        capsys, h, "speech", "report", "--run-id", "s", "--out-dir", str(tmp_path / "rep")
    )
    assert code == 0
    md = (tmp_path / "rep" / "s.md").read_text()
    assert "No ASR predictions exist for this run: no model was executed." in md


def test_flite_needs_the_licence_acknowledgement(capsys, tmp_path):
    spec = {**SPEC, "engines": [{"tag": "flite", "engine": "flite", "voice": "slt", "speed": 0}]}
    f = tmp_path / "f.json"
    f.write_text(json.dumps(spec))
    code, _, err = cli(capsys, tmp_path / "h", "speech", "build", "--run-id", "s", "--spec", str(f))
    assert code == 2 and "unverified" in err
    code, out, _ = cli(
        capsys,
        tmp_path / "h2",
        "speech",
        "build",
        "--run-id",
        "s",
        "--spec",
        str(f),
        "--accept-unverified-flite-license",
    )
    assert code == 0 and json.loads(out)["items"] == 2


def test_asr_fails_closed_without_a_lock_or_with_a_modified_model(capsys, tmp_path, spec_file):
    h = tmp_path / "h"
    cli(capsys, h, "speech", "build", "--run-id", "s", "--spec", str(spec_file))
    code, _, err = cli(
        capsys,
        h,
        "speech",
        "asr",
        "--run-id",
        "s",
        "--lock",
        str(tmp_path / "nolock.json"),
        "--model-root",
        str(tmp_path / "m"),
    )
    assert code == 2 and "model lock" in err
    d = tmp_path / "m" / "tiny.en"
    d.mkdir(parents=True)
    (d / "model.bin").write_bytes(b"weights v1")
    lock = {
        "version": 1,
        "models": {
            "tiny.en": {
                "name": "tiny.en",
                "revision": "r",
                "compute_type": "int8",
                "license": "mit",
                "files": {
                    "model.bin": {"sha256": hashlib.sha256(b"weights v1").hexdigest(), "size": 10}
                },
            }
        },
    }
    (tmp_path / "lock.json").write_text(json.dumps(lock))
    code, out, _ = cli(
        capsys,
        h,
        "speech",
        "verify-models",
        "--lock",
        str(tmp_path / "lock.json"),
        "--model-root",
        str(tmp_path / "m"),
        "--names",
        "tiny.en",
    )
    assert code == 0 and json.loads(out)["tiny.en"]["ok"] is True
    (d / "model.bin").write_bytes(b"weights v2")  # the model changes after it was locked
    code, _, err = cli(
        capsys,
        h,
        "speech",
        "asr",
        "--run-id",
        "s",
        "--models",
        "tiny.en",
        "--lock",
        str(tmp_path / "lock.json"),
        "--model-root",
        str(tmp_path / "m"),
    )
    assert code == 2 and "does not match its lock" in err
    code, _, err = cli(
        capsys,
        h,
        "speech",
        "asr",
        "--run-id",
        "s",
        "--models",
        "base.en",
        "--lock",
        str(tmp_path / "lock.json"),
        "--model-root",
        str(tmp_path / "m"),
    )
    assert code == 2 and "not in the lock" in err


def test_a_locked_but_invalid_model_cannot_run_and_leaves_no_predictions(
    capsys, tmp_path, spec_file
):
    h = tmp_path / "h"
    cli(capsys, h, "speech", "build", "--run-id", "s", "--spec", str(spec_file))
    d = tmp_path / "m" / "tiny.en"
    d.mkdir(parents=True)
    (d / "model.bin").write_bytes(b"not a real model")
    lock = {
        "version": 1,
        "models": {
            "tiny.en": {
                "name": "tiny.en",
                "revision": "r",
                "compute_type": "int8",
                "license": "mit",
                "files": {
                    "model.bin": {
                        "sha256": hashlib.sha256(b"not a real model").hexdigest(),
                        "size": 16,
                    }
                },
            }
        },
    }
    (tmp_path / "lock.json").write_text(json.dumps(lock))
    code, _, err = cli(
        capsys,
        h,
        "speech",
        "asr",
        "--run-id",
        "s",
        "--models",
        "tiny.en",
        "--lock",
        str(tmp_path / "lock.json"),
        "--model-root",
        str(tmp_path / "m"),
    )
    assert (
        code == 2 and "could not load" in err
    )  # the REAL faster-whisper refuses it; nothing is mocked
    from callbench.storage import Store

    store = Store(h / "runs" / "callbench.db")
    assert store.query_one("SELECT COUNT(*) AS n FROM asr_predictions")["n"] == 0
    store.close()


def test_only_approved_models_can_be_fetched(tmp_path):
    from callbench.errors import ModelAssetError

    assert set(KNOWN_MODELS) == {"tiny.en", "base.en"}
    with pytest.raises(ModelAssetError, match="not an approved model"):
        fetch_model("large-v3", tmp_path, None)


def test_the_authored_dataset_validates():
    from pathlib import Path

    from callbench.speech.pipeline import load_spec

    spec = load_spec(Path(__file__).resolve().parents[2] / "datasets" / "speech" / "items.json")
    assert {e.tag for e in spec.engines} == {"espeak", "flite"} and len(spec.items) >= 14
    assert any(i.label_status == "missing" for i in spec.items) and any(
        i.label_status == "reviewed_silent" for i in spec.items
    )
