"""Arm identities, built one way for benchmarking and for preregistration cards.

Provenance: moved from ``p05.cli`` in P06 so a drafted card and a run cannot disagree.
"""

from __future__ import annotations

from pathlib import Path

from callbench.speech.asr import decode_params

ArmIdentity = dict[str, str | int | dict[str, str]]


def asr_identity(
    model: str, digest: str, engine_kind: str, beam_size: int, threads: int, folder: Path
) -> ArmIdentity:
    """ASR-only experiment identity. Provenance: moved from ``p05.cli.bench_asr`` in P06."""
    return {
        "model": model,
        "digest": digest,
        "beam_size": beam_size,
        "threads": threads,
        "engine_kind": engine_kind,
        "decode": {k: str(v) for k, v in decode_params(beam_size).items()},
        "model_bytes": sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()),
    }


def e2e_identity(model: str, digest: str, engine_kind: str, threads: int) -> ArmIdentity:
    """End-to-end experiment identity. Provenance: moved from ``p05.cli.bench_e2e`` in P06."""
    return {
        "model": model,
        "digest": digest,
        "beam_size": 1,
        "threads": threads,
        "engine_kind": engine_kind,
    }
