"""Atomic, verified artifact publication.

Publication order: write a temp file in the destination directory -> flush + fsync -> re-read and verify
the SHA-256 -> atomic rename into place -> fsync the directory -> only then insert the index row. A crash
at any point leaves either nothing, or an unindexed temp/final file that `verify_artifacts` and `resume`
classify. An artifact that is not in the index and verified does not exist.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path
from typing import Any

from callbench import crashpoints
from callbench.errors import RecoveryError
from callbench.storage import Store
from callbench.timeutil import utc_now_iso


def artifact_dir(home: Path, run_id: str) -> Path:
    return home / "artifacts" / run_id


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_artifact(store: Store, home: Path, run_id: str, name: str, data: bytes) -> str:
    if "/" in name or name.startswith(".") or not name:
        raise RecoveryError(f"invalid artifact name {name!r}")
    target_dir = artifact_dir(home, run_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    tmp = target_dir / f".{name}.{uuid.uuid4().hex}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
        tmp.unlink(missing_ok=True)
        raise RecoveryError(f"artifact {name!r} did not verify after writing")
    crashpoints.hit("artifact.tmp_written")
    final = target_dir / name
    os.replace(tmp, final)
    _fsync_dir(target_dir)
    crashpoints.hit("artifact.renamed")
    store.execute(
        "INSERT OR IGNORE INTO artifact_index(run_id, name, sha256, size_bytes, relpath, published_utc)"
        " VALUES (?,?,?,?,?,?)",
        (run_id, name, digest, len(data), f"artifacts/{run_id}/{name}", utc_now_iso()),
    )
    row = store.query_one(
        "SELECT sha256 FROM artifact_index WHERE run_id=? AND name=?", (run_id, name)
    )
    if row is None or row["sha256"] != digest:
        raise RecoveryError(f"artifact {name!r} is already indexed with different content")
    return digest


def clean_stale_temp_files(home: Path, run_id: str) -> list[str]:
    """Remove interrupted-publication leftovers. Returns the names removed."""
    d = artifact_dir(home, run_id)
    removed: list[str] = []
    if d.is_dir():
        for f in sorted(d.glob(".*.tmp")):
            f.unlink()
            removed.append(f.name)
    return removed


def verify_artifacts(store: Store, home: Path, run_id: str) -> dict[str, Any]:
    problems: list[str] = []
    rows = store.query("SELECT * FROM artifact_index WHERE run_id=? ORDER BY name", (run_id,))
    indexed = set()
    for r in rows:
        indexed.add(str(r["name"]))
        path = home / str(r["relpath"])
        if not path.is_file():
            problems.append(f"{r['name']}: indexed file is missing")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            problems.append(f"{r['name']}: content does not match the indexed SHA-256")
    d = artifact_dir(home, run_id)
    stray = (
        sorted(f.name for f in d.iterdir() if f.is_file() and f.name not in indexed)
        if d.is_dir()
        else []
    )
    return {"ok": not problems, "problems": problems, "indexed": sorted(indexed), "stray": stray}
