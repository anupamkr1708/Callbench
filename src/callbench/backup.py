"""SQLite + artifact backup and restore with end-to-end verification.

A backup directory is valid only if it contains `COMPLETE`, which is written LAST and atomically. The
manifest records the SHA-256 and size of the database snapshot and of every artifact. Restore re-verifies
everything, refuses to overwrite an existing database, and installs the files atomically.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from callbench.canonical import canonical_json
from callbench.errors import BackupError
from callbench.timeutil import utc_now_iso

MANIFEST = "manifest.json"
COMPLETE = "COMPLETE"
DB_NAME = "callbench.db"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_db(path: Path) -> None:
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            ok = conn.execute("PRAGMA integrity_check").fetchall()
            fk = conn.execute("PRAGMA foreign_key_check").fetchall()
        finally:
            conn.close()
    except sqlite3.DatabaseError as exc:
        raise BackupError(f"database is not a valid SQLite file: {exc}") from exc
    if ok != [("ok",)]:
        raise BackupError(f"integrity_check failed: {ok[:3]}")
    if fk:
        raise BackupError(f"foreign_key_check reported {len(fk)} violation(s)")


def create_backup(home: Path, dest: Path) -> dict[str, Any]:
    src = home / "runs" / DB_NAME
    if not src.is_file():
        raise BackupError(f"no database at {src}")
    if dest.exists() and any(dest.iterdir()):
        raise BackupError(f"backup destination {dest} is not empty")
    work = dest.with_name(dest.name + f".partial-{uuid.uuid4().hex[:8]}")
    work.mkdir(parents=True)
    try:
        snap = work / DB_NAME
        source = sqlite3.connect(src)
        target = sqlite3.connect(snap)
        try:
            with target:
                source.backup(target)  # consistent online snapshot, safe while WAL is active
        finally:
            target.close()
            source.close()
        _check_db(snap)
        files: dict[str, dict[str, Any]] = {}
        art_src = home / "artifacts"
        if art_src.is_dir():
            for f in sorted(
                p for p in art_src.rglob("*") if p.is_file() and not p.name.endswith(".tmp")
            ):
                rel = f.relative_to(home).as_posix()
                (work / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, work / rel)
                files[rel] = {"sha256": _sha(work / rel), "size": (work / rel).stat().st_size}
        manifest = {
            "format": "callbench-backup-1",
            "created_utc": utc_now_iso(),
            "database": {"name": DB_NAME, "sha256": _sha(snap), "size": snap.stat().st_size},
            "artifacts": files,
        }
        (work / MANIFEST).write_text(canonical_json(manifest), encoding="utf-8")
        marker = work / (COMPLETE + ".tmp")
        marker.write_text(_sha(work / MANIFEST), encoding="utf-8")
        os.replace(
            marker, work / COMPLETE
        )  # written last: its presence means "everything above is whole"
        if dest.exists():
            dest.rmdir()
        os.replace(work, dest)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return manifest


def verify_backup(src: Path) -> dict[str, Any]:
    marker = src / COMPLETE
    if not marker.is_file():
        raise BackupError("backup is incomplete: the COMPLETE marker is missing")
    mpath = src / MANIFEST
    if not mpath.is_file() or _sha(mpath) != marker.read_text(encoding="utf-8").strip():
        raise BackupError("backup manifest is missing or does not match the COMPLETE marker")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    db = src / manifest["database"]["name"]
    if (
        not db.is_file()
        or _sha(db) != manifest["database"]["sha256"]
        or db.stat().st_size != manifest["database"]["size"]
    ):
        raise BackupError("database snapshot is corrupt (size or SHA-256 mismatch)")
    _check_db(db)
    for rel, meta in manifest["artifacts"].items():
        f = src / rel
        if not f.is_file() or _sha(f) != meta["sha256"]:
            raise BackupError(f"artifact {rel} is missing or corrupt")
    return manifest  # type: ignore[no-any-return]


def restore_backup(src: Path, home: Path) -> dict[str, Any]:
    manifest = verify_backup(src)
    target_db = home / "runs" / DB_NAME
    if target_db.exists():
        raise BackupError(f"refusing to overwrite the existing database at {target_db}")
    (home / "runs").mkdir(parents=True, exist_ok=True)
    tmp = target_db.with_name(DB_NAME + f".restore-{uuid.uuid4().hex[:8]}")
    shutil.copy2(src / DB_NAME, tmp)
    for rel in manifest["artifacts"]:
        dst = home / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, dst)
    _check_db(tmp)
    os.replace(tmp, target_db)
    return manifest
