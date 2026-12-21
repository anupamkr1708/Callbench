"""TEST-ONLY ASR doubles. Never used by real execution paths.

The speech pipeline refuses an engine whose `engine_kind` is `test-double` unless the caller passes
`allow_test_doubles=True`, tags every stored prediction `test-double`, and the report generator refuses to
render a REAL report from such a run. Doubles exist only to exercise scoring edge cases that a real model
cannot be forced to produce on demand (silence hallucination, WER above 100%, decode failure).
"""

from __future__ import annotations

from callbench.speech.asr import AsrOutput
from callbench.speech.audio import Pcm, pcm_sha256


class ScriptedEngine:
    engine_kind = "test-double"

    def __init__(
        self, by_audio_id: dict[str, str], *, fail_on: set[str] | None = None, default: str = ""
    ) -> None:
        self.by_audio_id, self.fail_on, self.default = by_audio_id, fail_on or set(), default
        self.loaded = False
        self.calls = 0

    def load(self) -> None:
        self.loaded = True

    def transcribe(self, pcm: Pcm) -> AsrOutput:
        self.calls += 1
        aid = pcm_sha256(pcm)
        if aid in self.fail_on:
            raise RuntimeError("scripted decode failure")
        text = self.by_audio_id.get(aid, self.default)
        return AsrOutput(
            text,
            [
                {
                    "start_ms": 0,
                    "end_ms": pcm.n * 1000 // pcm.rate,
                    "text": text,
                    "no_speech_prob": "0.000000",
                    "avg_logprob": "0.000000",
                }
            ]
            if text
            else [],
            pcm.seconds,
            1 if text else 0,
        )

    def unload(self) -> None:
        self.loaded = False
