"""Isolated SQLite fixtures for read-only speech review. No ASR runs in these tests."""

import json

import pytest

from callbench.canonical import canonical_json, digest_of
from callbench.speech.review import review
from callbench.storage import Store


@pytest.fixture
def evidence(tmp_path):
    db = tmp_path / "fixture.db"
    store = Store(db)
    aid = "a" * 64
    md = "b" * 64
    inputs = [
        dict(
            item_id="a.voice",
            condition="clean",
            asset_id=aid,
            name="a.voice.clean",
            label_status="labeled",
            reference="Friday",
            entities=[["weekday", "friday"]],
        ),
        dict(
            item_id="b",
            condition="clean",
            asset_id=aid,
            name="b.clean",
            label_status="reviewed_silent",
            reference="",
            entities=[],
        ),
    ]
    manifest = {
        "items": len(inputs),
        "inputs_sha256": digest_of(inputs),
        "tts": [{"item": "a", "tag": "voice"}],
    }
    store.execute("INSERT INTO audio_assets VALUES (?,16000,1,'dummy','{}','t')", (aid,))
    store.execute(
        "INSERT INTO model_assets VALUES (?,'fixture','r','int8','{}',1,'test','t')", (md,)
    )
    store.execute(
        "INSERT INTO speech_runs VALUES ('fixture','t',?,?,'complete')",
        (canonical_json(manifest), digest_of(manifest)),
    )
    for i, text in zip(inputs, ["Monday", "two words"], strict=True):
        store.execute(
            "INSERT INTO speech_items VALUES ('fixture',?,?,?,?,?,?,?)",
            (
                i["item_id"],
                i["condition"],
                aid,
                i["name"],
                i["label_status"],
                i["reference"],
                json.dumps(i["entities"]),
            ),
        )
        store.execute(
            "INSERT INTO asr_predictions VALUES ('fixture',?,'clean','fixture',?,'ok',NULL,?,'[]',0,'faster-whisper','key','{}')",
            (i["item_id"], md, text),
        )
    for metric, num, den in [
        ("wer", 1, 1),
        ("critical_entity_accuracy", 0, 1),
        ("failed_decodes", 0, 2),
    ]:
        store.execute(
            "INSERT INTO speech_scores VALUES ('fixture','model:fixture/all',?,?,?,'ok','{}')",
            (metric, num, den),
        )
    store.close()
    return db


def test_false_speech_uses_clips_and_preserves_word_denominator(evidence):
    before = evidence.read_bytes()
    data = review(evidence, "fixture", ["fixture"])
    assert evidence.read_bytes() == before
    assert data["overall"]["fixture"]["false_speech_rate"] == 1
    assert data["overall"]["fixture"]["wer"] == 1
    assert data["details"][0]["missing"] == [("weekday", "friday")]
    assert data["details"][0]["extra_in_required_kinds"] == [{"kind": "weekday", "value": "monday"}]
    assert data["details"][1]["word_errors"] is None
    assert all(
        group["false_speech_rate"] is None
        for group in data["groups"]
        if group["configuration"] == "voice"
    )


@pytest.mark.parametrize("names", [[], ["fixture", "fixture"], ["fixture", "missing"], ["unknown"]])
def test_incomplete_or_ambiguous_comparisons(evidence, names):
    with pytest.raises(ValueError):
        review(evidence, "fixture", names)


def test_missing_store_is_not_created(tmp_path):
    import sqlite3

    path = tmp_path / "absent.db"
    with pytest.raises(sqlite3.OperationalError):
        review(path, "fixture", ["fixture"])
    assert not path.exists()


def test_rejects_corrupt_manifest(evidence):
    store = Store(evidence)
    store.execute("UPDATE speech_runs SET manifest_json='{}'")
    store.close()
    with pytest.raises(ValueError, match="manifest"):
        review(evidence, "fixture", ["fixture"])
