"""Audio primitives: strict WAV I/O, content hashing, ffprobe inspection and FFmpeg normalisation.

Everything is integer PCM16 mono. A sample rate, a channel count or a bit depth that differs from what a
function declares is an error, never a silent conversion. External programs run with an argument LIST (no
shell), a timeout and captured output. FFmpeg normalisation uses bit-exact flags so identical input always
yields identical bytes for a given FFmpeg build.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from callbench.errors import AudioError, SpeechToolError

TARGET_RATE = 16_000
SUBPROCESS_TIMEOUT_S = 120


@dataclass(frozen=True)
class Pcm:
    samples: NDArray[np.int16]  # int16, shape (n,)
    rate: int

    def __post_init__(self) -> None:
        if self.samples.dtype != np.int16 or self.samples.ndim != 1:
            raise AudioError("PCM must be a 1-D int16 array")
        if self.rate <= 0:
            raise AudioError("sample rate must be positive")

    @property
    def n(self) -> int:
        return int(self.samples.shape[0])

    @property
    def seconds(self) -> float:
        return self.n / self.rate


def pcm_sha256(pcm: Pcm) -> str:
    """Content identity: sample rate, 1 channel, 16 bit and the little-endian PCM bytes."""
    h = hashlib.sha256()
    h.update(f"pcm16le;rate={pcm.rate};channels=1;".encode())
    h.update(pcm.samples.astype("<i2").tobytes())
    return h.hexdigest()


def read_wav(path: str | Path) -> Pcm:
    try:
        with wave.open(str(path), "rb") as w:
            ch, width, rate, frames = (
                w.getnchannels(),
                w.getsampwidth(),
                w.getframerate(),
                w.getnframes(),
            )
            if ch != 1 or width != 2:
                raise AudioError(f"{path}: expected mono 16-bit PCM, got {ch} ch / {8 * width}-bit")
            raw = w.readframes(frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioError(f"{path}: not a readable PCM WAV file: {exc}") from exc
    if len(raw) != 2 * frames:
        raise AudioError(f"{path}: truncated data chunk ({len(raw)} of {2 * frames} bytes)")
    return Pcm(np.frombuffer(raw, dtype="<i2").astype(np.int16), rate)


def write_wav(path: str | Path, pcm: Pcm) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(pcm.rate)
        w.writeframes(pcm.samples.astype("<i2").tobytes())


def stats(pcm: Pcm) -> dict[str, Any]:
    """Plain measurements; no classification thresholds."""
    x = pcm.samples.astype(np.int64)
    n = pcm.n
    energy = int(np.sum(x * x))
    return {
        "samples": n,
        "rate": pcm.rate,
        "duration_s": n / pcm.rate,
        "peak": int(np.max(np.abs(x))) if n else 0,
        "sum_squares": energy,
        "rms": float(np.sqrt(energy / n)) if n else 0.0,
        "clipped_samples": int(np.sum(np.abs(x) >= 32767)),
        "zero_samples": int(np.sum(x == 0)),
    }


def _run(argv: list[str], *, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            argv,
            input=stdin,
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SpeechToolError(f"required program not found: {argv[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise SpeechToolError(f"{argv[0]} exceeded {SUBPROCESS_TIMEOUT_S}s") from exc


def tool_version(argv: list[str]) -> str:
    out = _run(argv)
    return (
        (out.stdout or out.stderr).strip().splitlines()[0]
        if (out.stdout or out.stderr).strip()
        else "unknown"
    )


def ffprobe(path: str | Path) -> dict[str, Any]:
    p = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    )
    if p.returncode != 0:
        raise AudioError(f"ffprobe could not read {path}: {p.stderr.strip()[:200]}")
    try:
        data = json.loads(p.stdout)
    except ValueError as exc:
        raise AudioError(f"ffprobe returned invalid JSON for {path}") from exc
    if not data.get("streams"):
        raise AudioError(f"{path} has no audio stream")
    return dict(data)


def ffmpeg_normalize(src: str | Path, dst: str | Path, *, rate: int = TARGET_RATE) -> None:
    """Decode anything FFmpeg can read to 16 kHz mono PCM16 WAV, bit-exact and metadata-free."""
    p = _run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src), "-map_metadata", "-1", "-vn",
         "-ac", "1", "-ar", str(rate), "-sample_fmt", "s16", "-fflags", "+bitexact",
         "-flags:a", "+bitexact", "-f", "wav", str(dst)]
    )  # fmt: skip
    if p.returncode != 0 or not Path(dst).is_file():
        raise AudioError(f"ffmpeg could not decode {src}: {p.stderr.strip()[:300]}")
    out = read_wav(dst)
    if out.rate != rate:
        raise AudioError(f"normalised audio has rate {out.rate}, expected {rate}")
