"""Import manually labelled recordings and check the binding between audio and labels."""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

from callbench.canonical import canonical_json, digest_of
from callbench.errors import AssetError, ContractError
from callbench.speech.assets import load_audio, register_audio
from callbench.speech.audio import ffmpeg_normalize, read_wav, stats
from callbench.speech.pipeline import EntityLabel
from callbench.storage import Store
from callbench.timeutil import utc_now_iso


def import_recording(
    store: Store, home: Path, run_id: str, audio: Path, transcript: Path, labels: Path | None
) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ContractError("invalid run id")
    if not audio.is_file():
        raise ContractError("provide a local, authorized recording")
    try:
        ref = transcript.read_text(encoding="utf-8-sig").strip()
        raw = json.loads(labels.read_text(encoding="utf-8-sig")) if labels else []
        if not isinstance(raw, list) or not ref:
            raise ValueError("a nonempty transcript and an array of labels are required")
        entities = [EntityLabel.model_validate(x) for x in raw]
    except (ValueError, OSError) as exc:
        raise ContractError("invalid transcript or entity file") from exc
    if store.query_one("SELECT 1 FROM speech_runs WHERE run_id=?", (run_id,)):
        raise AssetError("run already exists")
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "normalized.wav"
        ffmpeg_normalize(audio.resolve(), dst)
        pcm = read_wav(dst)
    if not pcm.n:
        raise ContractError("empty audio")
    now = utc_now_iso()
    pairs = [[e.kind, e.value] for e in entities]
    with store.transaction():
        aid = register_audio(store, home, pcm, {"kind": "recording", "manual_reference": True})
        item = {
            "item_id": "recording",
            "condition": "clean",
            "asset_id": aid,
            "name": "recording.clean",
            "label_status": "labeled",
            "reference": ref,
            "entities": pairs,
        }
        manifest = {
            "created_utc": now,
            "source": "recording",
            "tts": [],
            "items": 1,
            "assets": 1,
            "inputs_sha256": digest_of([item]),
        }
        store.execute(
            "INSERT INTO speech_runs(run_id,created_utc,manifest_json,manifest_sha,status) "
            "VALUES (?,?,?,?, 'running')",
            (run_id, now, canonical_json(manifest), digest_of(manifest)),
        )
        store.execute(
            "INSERT INTO speech_items(run_id,item_id,condition,asset_id,logical_name,"
            "label_status,reference_text,required_entities) VALUES (?,?,?,?,?,?,?,?)",
            (
                run_id,
                item["item_id"],
                item["condition"],
                aid,
                item["name"],
                "labeled",
                ref,
                canonical_json(pairs),
            ),
        )
    return {"run_id": run_id, "asset": aid, "audio": stats(pcm)}


def verify_inputs(store: Store, home: Path, run_id: str) -> dict[str, Any]:
    run = store.query_one("SELECT * FROM speech_runs WHERE run_id=?", (run_id,))
    if run is None:
        raise AssetError("unknown speech run")
    manifest = json.loads(run["manifest_json"])
    if digest_of(manifest) != run["manifest_sha"]:
        raise AssetError("speech manifest changed")
    rows = store.query(
        "SELECT * FROM speech_items WHERE run_id=? ORDER BY item_id,condition", (run_id,)
    )
    inputs = []
    seen: set[str] = set()
    for row in rows:
        aid = row["asset_id"]
        if aid not in seen:
            pcm = load_audio(store, home, aid)
            if pcm.rate != 16000 or not pcm.n:
                raise AssetError("invalid speech waveform")
            seen.add(aid)
        inputs.append(
            {
                "item_id": row["item_id"],
                "condition": row["condition"],
                "asset_id": aid,
                "name": row["logical_name"],
                "label_status": row["label_status"],
                "reference": row["reference_text"],
                "entities": json.loads(row["required_entities"]),
            }
        )
    if (
        not inputs
        or len(inputs) != manifest["items"]
        or len(seen) != manifest["assets"]
        or digest_of(inputs) != manifest.get("inputs_sha256")
    ):
        raise AssetError("missing or mismatched frozen inputs; rebuild with a new run id")
    return {"run_id": run_id, "items": len(inputs), "assets": len(seen), "verified": True}
