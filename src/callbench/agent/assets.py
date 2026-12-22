"""Explicit planner-model fetch and offline verification against a lock file.

The revision, size, SHA-256 and licence come from the Hub's metadata at fetch time; nothing is
hard-coded that has not been observed. Once locked, any drift is an error.

Provenance: new in P04; the lock discipline follows ``speech.assets.verify_model``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from callbench.errors import ModelAssetError
from callbench.timeutil import utc_now_iso

REPO = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
FILE = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
LICENSE = "apache-2.0"
HUB = "https://huggingface.co"
Opener = Callable[[str], IO[bytes]]


def _open(url: str) -> IO[bytes]:
    """Network access used only by the explicit fetch command. Provenance: new in P04."""
    response: IO[bytes] = urllib.request.urlopen(url, timeout=60)
    return response


def file_sha256(path: Path) -> str:
    """Streaming SHA-256. Provenance: new in P04."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_metadata(revision: str, opener: Opener = _open) -> dict[str, Any]:
    """Read authoritative pin data for one revision. Provenance: new in P04."""
    with opener(f"{HUB}/api/models/{REPO}/revision/{revision}?blobs=true") as response:
        info = json.loads(response.read())
    commit = str(info.get("sha", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ModelAssetError("hub did not return a commit revision")
    license_id = str(info.get("cardData", {}).get("license", "")).lower()
    if license_id != LICENSE:
        raise ModelAssetError(f"expected licence {LICENSE}, hub reports {license_id!r}")
    for entry in info.get("siblings", []):
        if entry.get("rfilename") == FILE and entry.get("lfs", {}).get("sha256"):
            return {
                "repo": REPO,
                "file": FILE,
                "revision": commit,
                "license": license_id,
                "size": int(entry["size"]),
                "sha256": str(entry["lfs"]["sha256"]),
                "url": f"{HUB}/{REPO}/resolve/{commit}/{FILE}",
            }
    raise ModelAssetError(f"{FILE} with an LFS checksum not found at {commit}")


def verify_planner_model(root: Path, lock: Path) -> dict[str, Any]:
    """Offline check of the locked file; returns the lock entry and path. Provenance: P04."""
    try:
        entry = dict(json.loads(lock.read_text(encoding="utf-8")))
        if entry["repo"] != REPO or entry["file"] != FILE:
            raise ModelAssetError("lock names a different model or quantisation")
        revision = entry["revision"]
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ModelAssetError("invalid planner revision")
        if entry["license"] != LICENSE or entry["url"] != f"{HUB}/{REPO}/resolve/{revision}/{FILE}":
            raise ModelAssetError("invalid planner licence or source URL")
        size, sha = entry["size"], entry["sha256"]
        if type(size) is not int or size <= 0:
            raise ModelAssetError("invalid planner size")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ModelAssetError("invalid planner checksum")
    except FileNotFoundError as exc:
        raise ModelAssetError(f"planner lock not found: {lock} (run cb agent fetch-model)") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise ModelAssetError(f"invalid planner lock: {exc}") from exc
    path = root / FILE
    if not path.is_file():
        raise ModelAssetError(f"planner model missing: {path}")
    if path.stat().st_size != size or file_sha256(path) != sha:
        raise ModelAssetError("planner model size or checksum differs from the lock")
    return {**entry, "path": str(path)}


def fetch_planner_model(
    root: Path, lock: Path, revision: str, opener: Opener = _open
) -> dict[str, Any]:
    """Download, verify, then publish file and lock atomically. Provenance: new in P04."""
    meta = resolve_metadata(revision, opener)
    if lock.exists():
        old = json.loads(lock.read_text(encoding="utf-8"))
        drift = [k for k in ("revision", "sha256", "size") if old.get(k) != meta[k]]
        if drift:
            raise ModelAssetError(f"revision drift from the existing lock: {drift}")
    root.mkdir(parents=True, exist_ok=True)
    final = root / FILE
    if not (final.is_file() and file_sha256(final) == meta["sha256"]):
        if shutil.disk_usage(root).free < 2 * meta["size"]:
            raise ModelAssetError(f"need {2 * meta['size']} free bytes in {root}")
        part = final.with_suffix(".part")
        try:
            with opener(meta["url"]) as source, open(part, "wb") as target:
                shutil.copyfileobj(source, target, 1 << 20)
            if part.stat().st_size != meta["size"] or file_sha256(part) != meta["sha256"]:
                raise ModelAssetError("incomplete download or checksum mismatch")
            os.replace(part, final)
        finally:
            part.unlink(missing_ok=True)
    lock.parent.mkdir(parents=True, exist_ok=True)
    tmp = lock.with_suffix(".tmp")
    tmp.write_text(json.dumps({**meta, "fetched_utc": utc_now_iso()}, indent=2), encoding="utf-8")
    os.replace(tmp, lock)
    return meta
