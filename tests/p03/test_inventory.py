import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from callbench.errors import AssetError
from callbench.speech import inventory
from callbench.speech.assets import ModelAsset
from callbench.speech.audio import Pcm, write_wav
from callbench.speech.degrade import g711_decode, g711_encode
from callbench.speech.pipeline import (
    compute_scores,
    load_spec,
    persist_scores,
    render_report,
    run_asr,
)
from callbench.storage import Store
from callbench.testing.speech_doubles import ScriptedEngine


def test_codec_all_codes_and_endpoints():
    codes = np.arange(256, dtype=np.uint8)
    # Both zero codes expand to 0. Re-encoding chooses positive zero.
    expected = codes.copy()
    expected[127] = 255
    assert np.array_equal(g711_encode(g711_decode(codes)), expected)
    assert g711_decode(codes)[[0, 127, 128, 255]].tolist() == [-32124, 0, 32124, 0]


def test_single_engine_configurations():
    spec = load_spec(Path("datasets/speech/smoke.json"))
    assert {e.engine for e in spec.engines} == {"espeak-ng"}
    assert len({(e.voice, e.speed) for e in spec.engines}) == 2


def test_recording_evidence(tmp_path, monkeypatch):
    store = Store(tmp_path / "db.sqlite")
    try:
        path = tmp_path / "source.wav"
        write_wav(path, Pcm(np.arange(500, dtype=np.int16), 16000))
        text = tmp_path / "text.txt"
        text.write_text("Call Tuesday", encoding="utf-8")
        labels = tmp_path / "labels.json"
        labels.write_text(json.dumps([{"kind": "weekday", "value": "tuesday"}]))
        # Isolate evidence handling from the external converter.
        monkeypatch.setattr(inventory, "ffmpeg_normalize", shutil.copyfile)
        inventory.import_recording(store, tmp_path, "review", path, text, labels)
        assert inventory.verify_inputs(store, tmp_path, "review")["assets"] == 1
        with pytest.raises(AssetError):
            compute_scores(store, "review")
        asset = ModelAsset("fixture", "r", "int8", {}, "test")
        models = [("fixture", asset, ScriptedEngine({}, default="call Monday"))]
        run_asr(store, tmp_path, "review", models, allow_test_doubles=True)
        with pytest.raises(AssetError):
            run_asr(store, tmp_path, "review", models, allow_test_doubles=True)
        persist_scores(store, "review", compute_scores(store, "review"))
        data, md = render_report(store, "review", allow_synthetic=True)
        assert "Private recording" in md
        assert data["alignments"][0]["alignment"]["substitutions"] == 1
        store.execute("UPDATE speech_runs SET manifest_json='{}'")
        with pytest.raises(AssetError, match="manifest"):
            inventory.verify_inputs(store, tmp_path, "review")
    finally:
        store.close()
