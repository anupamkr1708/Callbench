"""Frozen inputs, asset identity, cache, sequential execution and scoring edge cases."""

from __future__ import annotations

import json
import os
import sqlite3
import stat

import numpy as np
import pytest

from callbench.errors import AssetError, ModelAssetError, SpeechToolError
from callbench.speech import assets
from callbench.speech.asr import AsrOutput, FasterWhisperEngine, params_digest, runtime_digest
from callbench.speech.audio import Pcm, pcm_sha256, read_wav
from callbench.speech.pipeline import (
    SpeechSpec,
    build_frozen_inputs,
    compute_scores,
    persist_scores,
    render_report,
    run_asr,
)
from callbench.storage import Store
from callbench.testing.speech_doubles import ScriptedEngine

SPEC = SpeechSpec.model_validate({
    "version": 1,
    "engines": [{"tag": "espeak", "engine": "espeak-ng", "voice": "en-us", "speed": 175}],
    "conditions": [{"name": "clean"}, {"name": "telephone", "telephone": True}, {"name": "noise20", "noise_snr_centi_db": 2000, "seed": 7}],
    "items": [
        {"item_id": "fri3", "text": "Please schedule my callback for Friday at three pm.", "required_entities": [{"kind": "weekday", "value": "friday"}, {"kind": "time", "value": "15:00"}]},
        {"item_id": "yes", "text": "Yes, that is correct.", "required_entities": []},
        {"item_id": "nolabel", "text": "Please call me back on Monday.", "label_status": "missing", "required_entities": [], "conditions": ["clean"]},
        {"item_id": "quiet", "kind": "silence", "silence_samples": 16000, "label_status": "reviewed_silent", "reference_text": "", "required_entities": [], "conditions": ["clean"], "engines": []},
    ],
})  # fmt: skip


def mk(tmp_path, run_id="r1", spec=SPEC):
    store = Store(tmp_path / "t.db", synchronous="OFF")
    home = tmp_path / "home"
    build_frozen_inputs(store, home, run_id, spec)
    return store, home


def model(name="tiny.en", rev="a" * 40, files=None, compute="int8"):
    files = files or {"model.bin": {"sha256": "1" * 64, "size": 10}}
    return assets.ModelAsset(name, rev, compute, files, "mit")


def item_ids(store, run_id="r1"):
    return {
        f"{r['item_id']}|{r['condition']}": r["asset_id"]
        for r in store.query(
            "SELECT item_id, condition, asset_id FROM speech_items WHERE run_id=?", (run_id,)
        )
    }


# ------------------------------------------------------------------ frozen inputs (real TTS/FFmpeg/degradation)
def test_build_freezes_content_addressed_read_only_assets(tmp_path):
    store, home = mk(tmp_path)
    rows = store.query("SELECT * FROM speech_items WHERE run_id='r1'")
    assert len(rows) == 3 * 2 + 1 + 1  # two tts items x 3 conditions + unlabeled + silence
    for r in rows:
        f = home / "audio" / f"{r['asset_id']}.wav"
        assert f.is_file() and pcm_sha256(read_wav(f)) == r["asset_id"]
        assert stat.S_IMODE(f.stat().st_mode) == 0o444


def test_identical_inputs_yield_identical_asset_ids_across_runs_and_homes(tmp_path):
    a, _ = mk(tmp_path / "a")
    b, _ = mk(tmp_path / "b", run_id="other")
    assert item_ids(a) == item_ids(b, "other")


def test_conditions_are_recorded_with_parent_and_parameters(tmp_path):
    store, _ = mk(tmp_path)
    aid = item_ids(store)["fri3.espeak|noise20"]
    origin = json.loads(
        store.query_one("SELECT origin_json FROM audio_assets WHERE asset_id=?", (aid,))[
            "origin_json"
        ]
    )
    assert (
        origin["condition"] == "noise20"
        and origin["steps"][0]["noise"]["seed"] == 7
        and origin["parent_asset"] != aid
    )
    assert origin["tts"]["engine"] == "espeak-ng" and origin["ffmpeg"].startswith("ffmpeg version")


def test_a_run_id_is_immutable(tmp_path):
    store, home = mk(tmp_path)
    with pytest.raises(AssetError, match="already exists"):
        build_frozen_inputs(store, home, "r1", SPEC)


def test_frozen_tables_are_append_only(tmp_path):
    store, _ = mk(tmp_path)
    for sql in (
        "UPDATE speech_items SET reference_text='x'",
        "DELETE FROM speech_items",
        "UPDATE audio_assets SET samples=1",
        "DELETE FROM audio_assets",
    ):
        with pytest.raises(sqlite3.IntegrityError):
            store.execute(sql)


# ------------------------------------------------------------------ asset identity (Case 5, part 1)
def test_same_filename_different_content_are_different_assets(tmp_path):
    store, home = mk(tmp_path)
    one, two = tmp_path / "x" / "call.wav", tmp_path / "y" / "call.wav"
    for f, v in ((one, 1), (two, 2)):
        f.parent.mkdir()
        from callbench.speech.audio import write_wav

        write_wav(f, Pcm(np.full(1600, v, dtype=np.int16), 16000))
    a = assets.register_audio(store, home, read_wav(one), {"src": str(one)})
    b = assets.register_audio(store, home, read_wav(two), {"src": str(two)})
    assert a != b and one.name == two.name
    assert (
        assets.register_audio(store, home, read_wav(one), {"src": "elsewhere/other-name.wav"}) == a
    )  # same content, one asset
    assert (
        store.query_one("SELECT COUNT(*) AS n FROM audio_assets WHERE asset_id IN (?,?)", (a, b))[
            "n"
        ]
        == 2
    )


def test_modifying_a_frozen_asset_is_detected_on_every_read(tmp_path):
    store, home = mk(tmp_path)
    aid = next(iter(item_ids(store).values()))
    assert assets.load_audio(store, home, aid).n > 0
    f = home / "audio" / f"{aid}.wav"
    os.chmod(f, 0o644)
    raw = bytearray(f.read_bytes())
    raw[-3] ^= 0x01
    f.write_bytes(bytes(raw))
    with pytest.raises(AssetError, match="modified"):
        assets.load_audio(store, home, aid)
    f.unlink()
    with pytest.raises(AssetError, match="missing"):
        assets.load_audio(store, home, aid)
    with pytest.raises(AssetError, match="unknown"):
        assets.load_audio(store, home, "0" * 64)


def test_run_asr_refuses_to_use_a_tampered_asset(tmp_path):
    store, home = mk(tmp_path)
    aid = sorted(item_ids(store).values())[0]
    f = home / "audio" / f"{aid}.wav"
    os.chmod(f, 0o644)
    raw = bytearray(f.read_bytes())
    raw[-3] ^= 0x01
    f.write_bytes(bytes(raw))
    with pytest.raises(AssetError):
        run_asr(store, home, "r1", [("m", model(), ScriptedEngine({}))], allow_test_doubles=True)


def test_two_items_cannot_share_a_logical_name_in_one_run(tmp_path):
    store, _ = mk(tmp_path)
    row = store.query_one("SELECT * FROM speech_items WHERE run_id='r1' LIMIT 1")
    with pytest.raises(sqlite3.IntegrityError):
        store.execute(
            "INSERT INTO speech_items(run_id, item_id, condition, asset_id, logical_name, label_status, reference_text, required_entities) VALUES ('r1','dup','clean',?,?, 'labeled','x','[]')",
            (row["asset_id"], row["logical_name"]),
        )


# ------------------------------------------------------------------ model assets
def test_model_digest_covers_name_revision_compute_and_every_file():
    base = model()
    assert base.digest == model().digest
    assert (
        len(
            {
                base.digest,
                model(rev="b" * 40).digest,
                model(name="base.en").digest,
                model(compute="float16").digest,
                model(files={"model.bin": {"sha256": "2" * 64, "size": 10}}).digest,
                model(files={**base.files, "extra.json": {"sha256": "3" * 64, "size": 1}}).digest,
            }
        )
        == 6
    )


def test_verify_model_detects_missing_extra_and_changed_files(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "model.bin").write_bytes(b"weights")
    (d / "config.json").write_text("{}")
    entry = {
        "name": "tiny.en",
        "revision": "r",
        "compute_type": "int8",
        "license": "mit",
        "files": assets.scan_model_dir(d),
    }
    assert assets.verify_model(d, entry).total_bytes == len(b"weights") + 2
    (d / "config.json").write_text('{"a":1}')
    with pytest.raises(ModelAssetError, match="changed config.json"):
        assets.verify_model(d, entry)
    (d / "config.json").write_text("{}")
    (d / "surprise.txt").write_text("x")
    with pytest.raises(ModelAssetError, match="unexpected surprise.txt"):
        assets.verify_model(d, entry)
    (d / "surprise.txt").unlink()
    (d / "model.bin").unlink()
    with pytest.raises(ModelAssetError, match="missing model.bin"):
        assets.verify_model(d, entry)
    with pytest.raises(ModelAssetError):
        assets.verify_model(tmp_path / "nope", entry)
    with pytest.raises(ModelAssetError, match="missing 'license'"):
        assets.verify_model(d, {k: v for k, v in entry.items() if k != "license"})


# ------------------------------------------------------------------ cache (Case 5, part 2)
class CachePlumbing:
    """TEST-ONLY engine that exercises the cache branch of run_asr. Its output is not evidence of anything."""

    engine_kind = "faster-whisper"

    def __init__(self, text="hello"):
        self.text, self.calls = text, 0

    def load(self): ...
    def unload(self): ...

    def transcribe(self, pcm):
        self.calls += 1
        return AsrOutput(
            self.text,
            [
                {
                    "start_ms": 0,
                    "end_ms": 1,
                    "text": self.text,
                    "no_speech_prob": "0.0",
                    "avg_logprob": "0.0",
                }
            ],
            pcm.seconds,
            1,
        )


def test_cache_hits_skip_the_engine_and_are_flagged(tmp_path):
    store, home = mk(tmp_path)
    eng1 = CachePlumbing()
    s1 = run_asr(store, home, "r1", [("m", model(), eng1)])
    assert (
        s1["models"]["m"]["fresh"] == 8 and s1["models"]["m"]["from_cache"] == 0 and eng1.calls == 8
    )
    build_frozen_inputs(store, home, "r2", SPEC)
    eng2 = CachePlumbing("must-not-be-used")
    s2 = run_asr(store, home, "r2", [("m", model(), eng2)])
    assert (
        eng2.calls == 0 and s2["models"]["m"]["from_cache"] == 8 and s2["models"]["m"]["fresh"] == 0
    )
    texts = {
        r["hypothesis_text"]
        for r in store.query("SELECT hypothesis_text FROM asr_predictions WHERE run_id='r2'")
    }
    assert texts == {"hello"} and all(
        r["from_cache"] == 1
        for r in store.query("SELECT from_cache FROM asr_predictions WHERE run_id='r2'")
    )


def test_a_changed_model_asset_never_reuses_an_older_cached_prediction(tmp_path):
    store, home = mk(tmp_path)
    run_asr(store, home, "r1", [("m", model(), CachePlumbing("old model said this"))])
    build_frozen_inputs(store, home, "r2", SPEC)
    changed = model(
        files={"model.bin": {"sha256": "9" * 64, "size": 10}}
    )  # same name, same revision label, different bytes
    eng = CachePlumbing("new model said this")
    s = run_asr(store, home, "r2", [("m", changed, eng)])
    assert eng.calls == 8 and s["models"]["m"]["from_cache"] == 0
    assert (
        s["models"]["m"]["stale_cache_entries_not_reused"] == 8
    )  # the old entries were seen and refused
    assert {
        r["hypothesis_text"]
        for r in store.query("SELECT hypothesis_text FROM asr_predictions WHERE run_id='r2'")
    } == {"new model said this"}


def test_changed_audio_params_or_runtime_are_cache_misses(tmp_path):
    store, _ = mk(tmp_path)
    aid = "a" * 64
    key = assets.cache_store(store, aid, "m" * 64, params_digest(), runtime_digest(), "x", [], {})
    assert (
        assets.cache_lookup(store, aid, "m" * 64, params_digest(), runtime_digest())["cache_key"]
        == key
    )
    for args in (
        ("b" * 64, "m" * 64, params_digest(), runtime_digest()),
        (aid, "n" * 64, params_digest(), runtime_digest()),
        (aid, "m" * 64, "p" * 64, runtime_digest()),
        (aid, "m" * 64, params_digest(), "r" * 64),
    ):
        assert assets.cache_lookup(store, *args) is None


def test_a_cache_row_whose_components_disagree_with_its_key_is_refused(tmp_path):
    store, _ = mk(tmp_path)
    aid, mdig = "a" * 64, "m" * 64
    key = assets.cache_key(aid, mdig, params_digest(), runtime_digest())
    store.execute(
        "INSERT INTO asr_cache VALUES (?,?,?,?,?,?,?,?,?)",
        (key, aid, "z" * 64, params_digest(), runtime_digest(), "forged", "[]", "{}", "t"),
    )
    with pytest.raises(AssetError, match="do not match"):
        assets.cache_lookup(store, aid, mdig, params_digest(), runtime_digest())


def test_test_doubles_are_refused_unless_explicitly_allowed_and_never_cached(tmp_path):
    store, home = mk(tmp_path)
    with pytest.raises(SpeechToolError, match="test double"):
        run_asr(store, home, "r1", [("m", model(), ScriptedEngine({}))])
    assert store.query_one("SELECT COUNT(*) AS n FROM asr_predictions")["n"] == 0
    run_asr(
        store,
        home,
        "r1",
        [("m", model(), ScriptedEngine({}, default="x"))],
        allow_test_doubles=True,
    )
    assert store.query_one("SELECT COUNT(*) AS n FROM asr_cache")["n"] == 0
    assert {r["engine_kind"] for r in store.query("SELECT engine_kind FROM asr_predictions")} == {
        "test-double"
    }


# ------------------------------------------------------------------ sequential execution
class Tracing(ScriptedEngine):
    log: list[str] = []

    def __init__(self, tag, **kw):
        super().__init__({}, **kw)
        self.tag = tag

    def load(self):
        assert not any(e.startswith("load") and not self._unloaded(e) for e in Tracing.log), (
            "two models resident at once"
        )
        Tracing.log.append(f"load {self.tag}")

    def _unloaded(self, entry):
        return f"unload {entry.split()[1]}" in Tracing.log

    def unload(self):
        Tracing.log.append(f"unload {self.tag}")


def test_models_run_strictly_one_after_another(tmp_path):
    store, home = mk(tmp_path)
    Tracing.log = []
    run_asr(
        store,
        home,
        "r1",
        [
            ("A", model("tiny.en"), Tracing("A", default="x")),
            ("B", model("base.en"), Tracing("B", default="y")),
        ],
        allow_test_doubles=True,
    )
    assert Tracing.log == ["load A", "unload A", "load B", "unload B"]


def test_a_model_is_unloaded_even_when_decoding_fails(tmp_path):
    store, home = mk(tmp_path)
    Tracing.log = []
    ids = sorted(item_ids(store).values())
    run_asr(
        store,
        home,
        "r1",
        [("A", model(), Tracing("A", default="x", fail_on=set(ids)))],
        allow_test_doubles=True,
    )
    assert Tracing.log == ["load A", "unload A"]
    assert {r["status"] for r in store.query("SELECT status FROM asr_predictions")} == {"failed"}


# ------------------------------------------------------------------ scoring edge cases (Case 4)
def scored(store, rows=None):
    rows = rows or compute_scores(store, "r1")
    return {(r["scope"], r["metric_id"]): r for r in rows}


def by_metric(sc, metric, scope="model:m/all"):
    r = sc[(scope, metric)]
    return r["numerator"], r["denominator"], r["status"]


def run_with(store, home, mapping, default="", **kw):
    ids = item_ids(store)
    script = {ids[k]: v for k, v in mapping.items()}
    run_asr(
        store,
        home,
        "r1",
        [("m", model(), ScriptedEngine(script, default=default, **kw))],
        allow_test_doubles=True,
    )


def test_silence_hallucination_missing_label_and_wer_above_100_each_use_their_own_denominator(
    tmp_path,
):
    store, home = mk(tmp_path)
    run_with(
        store,
        home,
        {
            "quiet|clean": "thank you for watching",
            "yes.espeak|clean": "uh the thing is that yes sir",
            "fri3.espeak|clean": "Please schedule my callback for Friday at two pm.",
            "nolabel.espeak|clean": "whatever the model heard",
        },
        default="",
    )
    sc = scored(store)
    assert by_metric(sc, "silence_hallucinated_words") == (4, 1, "ok")
    assert by_metric(sc, "silence_items_with_empty_output") == (0, 1, "ok")
    assert by_metric(sc, "unlabeled_items") == (1, 8, "ok")
    # Scored WER items: fri3 (clean, telephone, noise20) and yes (same three) = 6. The silent item (empty reference)
    # and the unlabeled item are in no WER denominator. Only the scripted clean 'yes' output exceeds 100%.
    assert by_metric(sc, "wer_items_over_100pct") == (1, 6, "ok")
    assert sc[("model:m/all", "wer")]["detail"]["items"] == 6
    # reference words by hand: 'Please schedule my callback for Friday at three pm' = 9 (x3), 'Yes, that is correct' = 4 (x3)
    assert by_metric(sc, "wer")[1] == 9 * 3 + 4 * 3


def test_prompt_example_low_wer_but_critical_entity_wrong(tmp_path):
    store, home = mk(tmp_path)
    run_with(
        store,
        home,
        {"fri3.espeak|clean": "Please schedule my callback for Friday at three pm."},
        default="",
    )
    sc = scored(store)
    assert by_metric(sc, "critical_entity_accuracy", "model:m/condition:clean")[:2] == (2, 2)
    store2, home2 = mk(tmp_path / "second")
    run_with(
        store2,
        home2,
        {"fri3.espeak|clean": "Please schedule my callback for Friday at two pm."},
        default="",
    )
    sc2 = scored(store2)
    assert by_metric(sc2, "critical_entity_accuracy", "model:m/condition:clean")[:2] == (
        1,
        2,
    )  # Friday right, time wrong
    num, den, _ = by_metric(sc2, "wer", "model:m/condition:clean")
    assert (
        num >= 1
        and sc2[("model:m/condition:clean", "critical_entity_accuracy")]["detail"][
            "spurious_entities"
        ]
        == 1
    )


def test_a_failed_decode_counts_as_missed_entities_not_as_skipped(tmp_path):
    store, home = mk(tmp_path)
    ids = item_ids(store)
    run_with(store, home, {}, default="x", fail_on={ids["fri3.espeak|clean"]})
    sc = scored(store)
    assert by_metric(sc, "failed_decodes", "model:m/condition:clean") == (1, 4, "ok")
    num, den, _ = by_metric(sc, "critical_entity_accuracy", "model:m/condition:clean")
    assert (num, den) == (0, 2)  # both required entities of the failed item are MISSING


def test_empty_cohorts_are_na_not_zero_or_one(tmp_path):
    store, home = mk(tmp_path)
    run_with(store, home, {}, default="")
    sc = scored(store)
    assert by_metric(sc, "silence_hallucinated_words", "model:m/condition:telephone")[2] == "na"
    assert by_metric(sc, "rtf_warm", "model:m/condition:telephone")[2] in {"ok", "na"}


def test_scores_persist_once_and_a_changed_recomputation_is_detected(tmp_path):
    store, home = mk(tmp_path)
    run_with(store, home, {}, default="hello")
    rows = compute_scores(store, "r1")
    assert persist_scores(store, "r1", rows) == "persisted"
    assert persist_scores(store, "r1", compute_scores(store, "r1")) == "unchanged"
    tampered = [dict(r) for r in rows]
    tampered[0]["numerator"] += 1
    with pytest.raises(AssetError, match="differ"):
        persist_scores(store, "r1", tampered)
    with pytest.raises(sqlite3.IntegrityError):
        store.execute("UPDATE speech_scores SET numerator=0")


def test_timing_metrics_exclude_cached_and_separate_first_inference(tmp_path):
    store, home = mk(tmp_path)
    run_asr(store, home, "r1", [("m", model(), CachePlumbing())])
    build_frozen_inputs(store, home, "r2", SPEC)
    run_asr(store, home, "r2", [("m", model(), CachePlumbing())])
    s2 = {(r["scope"], r["metric_id"]): r for r in compute_scores(store, "r2")}
    assert s2[("model:m/all", "predictions_from_cache")]["numerator"] == 8
    assert (
        s2[("model:m/all", "rtf_all_fresh")]["denominator"] == 0
    )  # no fresh execution: no timing is claimed
    s1 = {(r["scope"], r["metric_id"]): r for r in compute_scores(store, "r1")}
    assert (
        s1[("model:m/all", "rtf_all_fresh")]["detail"]["items"] == 8
        and s1[("model:m/all", "rtf_warm")]["detail"]["items"] == 7
    )
    assert "NOT interactive latency" in s1[("model:m/all", "rtf_warm")]["detail"]["note"]


def test_report_refuses_test_doubles_and_states_the_non_claims(tmp_path):
    store, home = mk(tmp_path)
    data, md = render_report(store, "r1")
    assert (
        "No ASR predictions" in md
        and "SYNTHETIC" in md
        and "NOT interactive conversation latency" in md
    )
    run_with(store, home, {}, default="x")
    persist_scores(store, "r1", compute_scores(store, "r1"))
    with pytest.raises(SpeechToolError, match="test-double"):
        render_report(store, "r1")
    _, md2 = render_report(store, "r1", allow_synthetic=True)
    assert "SYNTHETIC PREDICTIONS (test doubles)" in md2


# ------------------------------------------------------------------ real faster-whisper library surface
def test_decode_parameters_are_accepted_by_the_installed_library():
    import inspect

    from faster_whisper import WhisperModel

    from callbench.speech.asr import DECODE_PARAMS

    accepted = set(inspect.signature(WhisperModel.transcribe).parameters)
    used = {k for k in DECODE_PARAMS if k not in {"compute_type", "device"}}
    assert used <= accepted, used - accepted
    assert {"device", "compute_type", "local_files_only", "cpu_threads", "num_workers"} <= set(
        inspect.signature(WhisperModel.__init__).parameters
    )


def test_engine_loads_locally_only_with_int8_on_cpu(monkeypatch, tmp_path):
    seen = {}

    def fake_init(self, path, **kw):
        seen.update(path=path, **kw)
        raise RuntimeError("stop here: we only inspect the arguments")

    import faster_whisper

    monkeypatch.setattr(faster_whisper.WhisperModel, "__init__", fake_init)
    eng = FasterWhisperEngine(model(), tmp_path, cpu_threads=2)
    with pytest.raises(ModelAssetError, match="could not load"):
        eng.load()
    assert (
        seen["device"],
        seen["compute_type"],
        seen["local_files_only"],
        seen["num_workers"],
        seen["cpu_threads"],
    ) == ("cpu", "int8", True, 1, 2)


def test_engine_rejects_an_invalid_model_directory_with_the_real_library(tmp_path):
    (tmp_path / "model.bin").write_bytes(b"not a model")
    with pytest.raises(ModelAssetError, match="could not load"):
        FasterWhisperEngine(model(), tmp_path).load()


def test_engine_requires_load_and_the_locked_compute_type(tmp_path):
    with pytest.raises(SpeechToolError, match="not loaded"):
        FasterWhisperEngine(model(), tmp_path).transcribe(Pcm(np.zeros(10, dtype=np.int16), 16000))
    with pytest.raises(ModelAssetError, match="locked for float16"):
        FasterWhisperEngine(model(compute="float16"), tmp_path)


def test_base_cli_does_not_import_audio_libraries():
    import subprocess
    import sys

    code = "import sys, callbench.cli; bad=[m for m in ('numpy','scipy','faster_whisper','ctranslate2') if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
