"""ASR engines. The REAL engine is Faster-Whisper (CTranslate2) on CPU with INT8 weights.

* Models load from a LOCAL directory only (`local_files_only=True`); the directory is verified against the
  lock file before use, so a changed model can never be used silently.
* Decoding is pinned and recorded: language `en`, explicit beam width (legacy default 5), temperature 0.0 (a single value, so no stochastic
  fallback), `condition_on_previous_text=False`, no VAD filter, no initial prompt.
* The segment generator is consumed FULLY inside the timed region: lazy decoding cannot hide cost.
* Models run one at a time. `unload()` drops the model and collects garbage before the next load.

A test double lives in `callbench.testing.speech_doubles`; the pipeline refuses it unless explicitly allowed
and marks every output synthetic. It can never appear in a real evaluation.
"""

from __future__ import annotations

import gc
import importlib.metadata as md
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from callbench.canonical import digest_of
from callbench.errors import ModelAssetError, SpeechToolError
from callbench.speech.assets import ModelAsset
from callbench.speech.audio import Pcm

COMPUTE_TYPE = "int8"
DECODE_PARAMS: dict[str, Any] = {
    "language": "en",
    "task": "transcribe",
    "beam_size": 5,
    "temperature": 0.0,
    "condition_on_previous_text": False,
    "vad_filter": False,
    "without_timestamps": False,
    "word_timestamps": False,
    "initial_prompt": None,
    "compute_type": COMPUTE_TYPE,
    "device": "cpu",
}


def decode_params(beam_size: int) -> dict[str, Any]:
    if type(beam_size) is not int or beam_size < 1:
        raise SpeechToolError("beam size must be a positive integer")
    return {**DECODE_PARAMS, "beam_size": beam_size}


def params_digest(beam_size: int = 5) -> str:
    """Digest of the decode parameters. Floats are rendered as their exact repr: canonical JSON has no floats."""
    return digest_of(
        {k: (repr(v) if isinstance(v, float) else v) for k, v in decode_params(beam_size).items()}
    )


def runtime_info() -> dict[str, str]:
    def v(name: str) -> str:
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return "not-installed"

    return {
        "faster-whisper": v("faster-whisper"),
        "ctranslate2": v("ctranslate2"),
        "numpy": v("numpy"),
        "python": platform.python_version(),
        "machine": platform.machine(),
    }


def runtime_digest() -> str:
    return digest_of(runtime_info())


@dataclass
class AsrOutput:
    text: str
    segments: list[dict[str, Any]]
    audio_duration_s: float
    consumed_segments: int


@dataclass
class LoadInfo:
    cold_load_wall_s: float = 0.0
    cold_load_cpu_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


class AsrEngine(Protocol):
    engine_kind: str

    def load(self) -> None: ...
    def transcribe(self, pcm: Pcm) -> AsrOutput: ...
    def unload(self) -> None: ...


class FasterWhisperEngine:
    engine_kind = "faster-whisper"

    def __init__(
        self, asset: ModelAsset, model_dir: Path, *, cpu_threads: int = 0, beam_size: int = 5
    ) -> None:
        if asset.compute_type != COMPUTE_TYPE:
            raise ModelAssetError(
                f"model {asset.name} is locked for {asset.compute_type}, expected {COMPUTE_TYPE}"
            )
        self.asset, self.model_dir, self.cpu_threads = asset, model_dir, cpu_threads
        decode_params(beam_size)
        self.beam_size = beam_size
        self._model: Any = None

    def load(self) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise SpeechToolError(
                "faster-whisper is not installed (pip install '.[speech]')"
            ) from exc
        try:
            self._model = WhisperModel(
                str(self.model_dir),
                device="cpu",
                compute_type=COMPUTE_TYPE,
                cpu_threads=self.cpu_threads,
                num_workers=1,
                local_files_only=True,
            )
        except Exception as exc:  # the library raises several types for a bad model directory
            raise ModelAssetError(
                f"faster-whisper could not load {self.asset.name}: {type(exc).__name__}: {str(exc)[:200]}"
            ) from exc

    def transcribe(self, pcm: Pcm) -> AsrOutput:
        if self._model is None:
            raise SpeechToolError("model is not loaded")
        if pcm.rate != 16000:
            raise SpeechToolError("Whisper input must be 16 kHz")
        audio = pcm.samples.astype(np.float32) / 32768.0
        kwargs = {
            k: v
            for k, v in decode_params(self.beam_size).items()
            if k not in {"compute_type", "device"}
        }
        segments, info = self._model.transcribe(audio, **kwargs)
        segs = [
            {
                "start_ms": int(round(float(s.start) * 1000)),
                "end_ms": int(round(float(s.end) * 1000)),
                "text": s.text,
                "no_speech_prob": f"{float(s.no_speech_prob):.6f}",
                "avg_logprob": f"{float(s.avg_logprob):.6f}",
            }
            for s in segments
        ]  # fully consumed here; stored without floats
        text = "".join(s["text"] for s in segs).strip()
        return AsrOutput(text, segs, float(info.duration), len(segs))

    def unload(self) -> None:
        self._model = None
        gc.collect()
