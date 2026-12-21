"""Run manifest (provenance). Provenance is preserved but excluded from logical digests."""

from __future__ import annotations

import platform
import sqlite3
import subprocess
import sys
from pathlib import Path

import pydantic

import callbench
from callbench.canonical import digest_of, sha256_hex
from callbench.contracts import RunManifest
from callbench.controller.callback import POLICY_VERSION
from callbench.controller.slots import GRAMMAR_VERSION

PACKAGE_DIR = Path(callbench.__file__).resolve().parent


def source_digest() -> str:
    files = sorted(p for p in PACKAGE_DIR.rglob("*") if p.is_file() and p.suffix in {".py", ".sql"})
    return digest_of({str(p.relative_to(PACKAGE_DIR)): sha256_hex(p.read_bytes()) for p in files})


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=PACKAGE_DIR, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _lock_hash() -> str | None:
    tag = f"{sys.version_info.major}{sys.version_info.minor}"
    for parent in PACKAGE_DIR.parents:
        candidate = parent / "locks" / f"constraints-py{tag}.txt"
        if candidate.is_file():
            return sha256_hex(candidate.read_bytes())
    return None


def _mem_total_kb() -> str:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return line.split()[1]
    except OSError:
        pass
    return "unknown"


def build_manifest(*, agent_id: str, corpus_hash: str) -> RunManifest:
    sha = _git("rev-parse", "HEAD")
    diff = _git("diff", "HEAD") if sha else None
    fixture = (
        [f"test_defect:{agent_id.split(':', 1)[1]}"]
        if agent_id.startswith(("defect:", "defect2:"))
        else []
    )
    return RunManifest(
        source_digest=source_digest(),
        git_sha_if_present=sha,
        dirty_patch_hash=sha256_hex(diff) if diff else None,
        lock_hash=_lock_hash(),
        config_hash=digest_of({"agent_id": agent_id, "version": callbench.__version__}),
        model_hashes={},  # P01 uses no models
        corpus_hash=corpus_hash,
        policy_hash=digest_of({"callback_policy": POLICY_VERSION, "grammar": GRAMMAR_VERSION}),
        seeds={},  # P01 has no randomness
        runtime={
            "python": sys.version.split()[0],
            "sqlite": sqlite3.sqlite_version,
            "pydantic": pydantic.VERSION,
            "callbench": callbench.__version__,
        },
        hardware={
            "machine": platform.machine(),
            "platform": platform.platform(),
            "mem_total_kb": _mem_total_kb(),
        },
        mode="contract",
        agent_id=agent_id,
        fixture_flags=fixture,
    )
