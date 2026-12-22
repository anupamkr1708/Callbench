"""Shared builders for P05 tests. Audio here is synthetic noise; engines are test doubles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from callbench.p05 import enrollment
from callbench.p05.clocks import FakeClock
from callbench.p05.journal import Journal
from callbench.p05.paced import NullOutput, Output, PacedPlayer
from callbench.speech.audio import Pcm, pcm_sha256, write_wav

SHA = "a" * 64


def tone(n: int, rate: int = 16000, seed: int = 1) -> Pcm:
    rng = np.random.default_rng(seed)
    return Pcm(rng.integers(-2000, 2000, n).astype(np.int16), rate)


def player(
    tmp: Path, output: Output | None = None, clock: Any = None, **kw: Any
) -> tuple[PacedPlayer, Any]:
    clock = clock or FakeClock()
    journal = Journal(tmp / "journal.jsonl")
    return PacedPlayer("s1", {"d@1": SHA}, clock, output or NullOutput(), journal, **kw), clock


def make_items(
    root: Path, specs: list[tuple[str, str, str | None, list[tuple[str, str]]]], **extra: Any
) -> list[enrollment.Item]:
    """``specs``: (item_id, family, reference or None for silence, slots)."""
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, (item_id, family, reference, slots) in enumerate(specs):
        pcm = tone(800 + n, seed=n + 1)
        write_wav(root / f"{item_id}.wav", pcm)
        rows.append(
            {
                "item_id": item_id,
                "family_id": family,
                "variant_id": "clean",
                "source_id": f"src-{item_id}",
                "speaker": "spk1",
                "session": "s1",
                "source_kind": "synthetic",
                "audio": f"{item_id}.wav",
                "audio_sha256": pcm_sha256(pcm),
                "reference": reference,
                "silent": reference is None,
                "slots": [list(s) for s in slots],
                "consent": {"granted": True, "basis": "test", "date": "n/a"},
                "provenance": "test",
                **extra,
            }
        )
    path = root / "enrollment.json"
    path.write_text(json.dumps({"schema": enrollment.SCHEMA, "items": rows}), encoding="utf-8")
    return enrollment.load_items(path)
