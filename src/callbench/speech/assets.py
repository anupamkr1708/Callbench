"""Immutable audio assets, verified model assets and the content-addressed prediction cache.

IDENTITY IS CONTENT. An audio asset id is the SHA-256 of its PCM content and format; a file name never
identifies anything. Two files with the same name and different samples are different assets; two files with
different names and identical samples are one asset. Asset files are written atomically, made read-only,
and re-hashed on EVERY read.

A model asset id covers the model name, revision, compute type and the SHA-256 of every file in the model
directory. A prediction cache key covers audio content, model asset, decode parameters and runtime versions,
so ANY change to the model files, the audio, the parameters or the libraries is a cache miss. Cached
predictions are additionally re-verified component by component on lookup.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from callbench.canonical import canonical_json, digest_of
from callbench.errors import AssetError, ModelAssetError
from callbench.speech.audio import Pcm, pcm_sha256, read_wav, write_wav
from callbench.storage import Store
from callbench.timeutil import utc_now_iso


def audio_dir(home: Path) -> Path:
    return home / "audio"


def register_audio(store: Store, home: Path, pcm: Pcm, origin: dict[str, Any]) -> str:
    asset_id = pcm_sha256(pcm)
    d = audio_dir(home)
    d.mkdir(parents=True, exist_ok=True)
    final = d / f"{asset_id}.wav"
    if final.exists():
        if pcm_sha256(read_wav(final)) != asset_id:
            raise AssetError(f"existing asset file {final.name} does not match its content hash")
    else:
        tmp = d / f".{asset_id}.{uuid.uuid4().hex}.tmp"
        write_wav(tmp, pcm)
        with open(tmp, "r+b") as fh:
            os.fsync(fh.fileno())
        if pcm_sha256(read_wav(tmp)) != asset_id:
            tmp.unlink(missing_ok=True)
            raise AssetError("asset did not verify after writing")
        os.chmod(tmp, 0o444)
        os.replace(tmp, final)
    store.execute(
        "INSERT OR IGNORE INTO audio_assets(asset_id, sample_rate, samples, relpath, origin_json, created_utc)"
        " VALUES (?,?,?,?,?,?)",
        (asset_id, pcm.rate, pcm.n, f"audio/{asset_id}.wav", canonical_json(origin), utc_now_iso()),
    )
    return asset_id


def load_audio(store: Store, home: Path, asset_id: str) -> Pcm:
    row = store.query_one(
        "SELECT sample_rate, samples, relpath FROM audio_assets WHERE asset_id=?", (asset_id,)
    )
    if row is None:
        raise AssetError(f"unknown audio asset {asset_id[:12]}")
    path = home / str(row["relpath"])
    if not path.is_file():
        raise AssetError(f"audio asset file {path.name} is missing")
    pcm = read_wav(path)
    if pcm_sha256(pcm) != asset_id or pcm.n != row["samples"] or pcm.rate != row["sample_rate"]:
        raise AssetError(f"audio asset {asset_id[:12]} was modified after it was frozen")
    return pcm


# ------------------------------------------------------------------ models
@dataclass(frozen=True)
class ModelAsset:
    name: str
    revision: str
    compute_type: str
    files: dict[str, dict[str, Any]]
    license: str

    @property
    def total_bytes(self) -> int:
        return sum(int(f["size"]) for f in self.files.values())

    @property
    def digest(self) -> str:
        return digest_of(
            {
                "name": self.name,
                "revision": self.revision,
                "compute_type": self.compute_type,
                "files": {k: v["sha256"] for k, v in sorted(self.files.items())},
            }
        )


def scan_model_dir(directory: Path) -> dict[str, dict[str, Any]]:
    if not directory.is_dir():
        raise ModelAssetError(f"model directory {directory} does not exist")
    files: dict[str, dict[str, Any]] = {}
    for f in sorted(p for p in directory.rglob("*") if p.is_file() and ".cache" not in p.parts):
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        files[f.relative_to(directory).as_posix()] = {
            "sha256": h.hexdigest(),
            "size": f.stat().st_size,
        }
    if not files:
        raise ModelAssetError(f"model directory {directory} is empty")
    return files


def verify_model(directory: Path, lock_entry: dict[str, Any]) -> ModelAsset:
    """Re-hash every file against the lock. Missing, extra or altered files are errors."""
    for key in ("name", "revision", "compute_type", "files", "license"):
        if key not in lock_entry:
            raise ModelAssetError(f"lock entry is missing {key!r}")
    found = scan_model_dir(directory)
    want = lock_entry["files"]
    problems = (
        [f"missing {k}" for k in sorted(set(want) - set(found))]
        + [f"unexpected {k}" for k in sorted(set(found) - set(want))]
        + [
            f"changed {k}"
            for k in sorted(set(want) & set(found))
            if want[k]["sha256"] != found[k]["sha256"] or want[k].get("size") != found[k]["size"]
        ]
    )
    if problems:
        raise ModelAssetError(f"model {lock_entry['name']} does not match its lock: {problems[:5]}")
    return ModelAsset(
        lock_entry["name"],
        lock_entry["revision"],
        lock_entry["compute_type"],
        found,
        lock_entry["license"],
    )


def register_model(store: Store, m: ModelAsset) -> str:
    store.execute(
        "INSERT OR IGNORE INTO model_assets(model_asset_digest, name, revision, compute_type, files_json, total_bytes,"
        " license, registered_utc) VALUES (?,?,?,?,?,?,?,?)",
        (
            m.digest,
            m.name,
            m.revision,
            m.compute_type,
            canonical_json(m.files),
            m.total_bytes,
            m.license,
            utc_now_iso(),
        ),
    )
    return m.digest


def load_lock(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelAssetError(f"cannot read model lock {path}: {exc}") from exc
    if (
        not isinstance(data, dict)
        or data.get("version") != 1
        or not isinstance(data.get("models"), dict)
        or not all(isinstance(entry, dict) for entry in data["models"].values())
    ):
        raise ModelAssetError("model lock has an unsupported format")
    return data


# ------------------------------------------------------------------ prediction cache
def cache_key(audio_id: str, model_digest: str, params_digest: str, runtime_digest: str) -> str:
    return digest_of(
        {
            "audio": audio_id,
            "model": model_digest,
            "params": params_digest,
            "runtime": runtime_digest,
        }
    )


def cache_lookup(
    store: Store, audio_id: str, model_digest: str, params_digest: str, runtime_digest: str
) -> dict[str, Any] | None:
    key = cache_key(audio_id, model_digest, params_digest, runtime_digest)
    row = store.query_one("SELECT * FROM asr_cache WHERE cache_key=?", (key,))
    if row is None:
        return None
    # defence in depth: every component stored with the entry must equal the CURRENT component
    if (
        row["audio_asset_id"],
        row["model_asset_digest"],
        row["params_digest"],
        row["runtime_digest"],
    ) != (audio_id, model_digest, params_digest, runtime_digest):
        raise AssetError("cache entry components do not match its key; refusing to reuse it")
    return dict(row)


def cache_store(
    store: Store,
    audio_id: str,
    model_digest: str,
    params_digest: str,
    runtime_digest: str,
    hypothesis: str,
    segments: list[dict[str, Any]],
    timing: dict[str, Any],
) -> str:
    key = cache_key(audio_id, model_digest, params_digest, runtime_digest)
    store.execute(
        "INSERT OR IGNORE INTO asr_cache(cache_key, audio_asset_id, model_asset_digest, params_digest, runtime_digest,"
        " hypothesis_text, segments_json, timing_json, created_utc) VALUES (?,?,?,?,?,?,?,?,?)",
        (
            key,
            audio_id,
            model_digest,
            params_digest,
            runtime_digest,
            hypothesis,
            canonical_json(segments),
            canonical_json(timing),
            utc_now_iso(),
        ),
    )
    return key


def stale_entries(
    store: Store, audio_id: str, params_digest: str, runtime_digest: str, current_model_digest: str
) -> int:
    """Cached predictions for the SAME audio, params and runtime but a DIFFERENT model asset: reuse prevented."""
    row = store.query_one(
        "SELECT COUNT(*) AS n FROM asr_cache WHERE audio_asset_id=? AND params_digest=? AND runtime_digest=?"
        " AND model_asset_digest<>?",
        (audio_id, params_digest, runtime_digest, current_model_digest),
    )
    assert row is not None
    return int(row["n"])
