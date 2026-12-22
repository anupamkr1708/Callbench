"""Append-only, hash-chained JSONL evidence (schema ``p05-evidence-1``).

One record per line, fsynced. Each record names its time ``domain`` so that virtual, batch,
paced and test-fixture evidence cannot be confused:

  virtual  logical contract milliseconds          (ordering only, never latency)
  batch    component wall time on real execution  (RTF, never turn latency)
  paced    monotonic ns around a paced output     (application writes, not speaker output)
  human    typed annotation responses
  fixture  test doubles or simulated clocks       (protocol evidence only)

A (kind, key) pair is written at most once: a duplicate attempt raises. A torn or edited line
makes the journal invalid; nothing is repaired or skipped.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from callbench.canonical import sha256_hex
from callbench.errors import CallBenchError

SCHEMA = "p05-evidence-1"
DOMAINS = ("virtual", "batch", "paced", "human", "fixture")


class P05Error(CallBenchError):
    code = "p05"


class EvidenceError(P05Error):
    code = "p05_invalid_evidence"


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_journal(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise EvidenceError(f"missing journal: {path}")
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        raise EvidenceError("journal has a torn final record (interrupted write)")
    rows: list[dict[str, Any]] = []
    prev = ""
    for number, line in enumerate(text.splitlines(), 1):
        try:
            row = json.loads(line)
            digest = row.pop("sha256")
        except (ValueError, KeyError, AttributeError) as exc:
            raise EvidenceError(f"journal line {number} is unreadable") from exc
        if row.get("schema") != SCHEMA or row.get("seq") != number or row.get("prev") != prev:
            raise EvidenceError(f"journal line {number} breaks the chain")
        if sha256_hex(_dump(row)) != digest:
            raise EvidenceError(f"journal line {number} was modified")
        prev = digest
        rows.append(row)
    return rows


class Journal:
    def __init__(self, path: Path) -> None:
        """Create a new journal, or continue a valid existing one."""
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_journal(path) if path.exists() else []
        self._seq = len(rows)
        self._prev = sha256_hex(_dump(rows[-1])) if rows else ""
        self._keys = {(r["kind"], r["key"]) for r in rows}

    def append(self, kind: str, key: str, domain: str, data: dict[str, Any]) -> None:
        if domain not in DOMAINS:
            raise EvidenceError(f"unknown time domain {domain!r}")
        if (kind, key) in self._keys:
            raise EvidenceError(f"duplicate record {kind}/{key}")
        row = {
            "schema": SCHEMA,
            "seq": self._seq + 1,
            "prev": self._prev,
            "kind": kind,
            "key": key,
            "domain": domain,
            "data": data,
        }
        digest = sha256_hex(_dump(row))
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(_dump({**row, "sha256": digest}) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._seq, self._prev = self._seq + 1, digest
        self._keys.add((kind, key))
