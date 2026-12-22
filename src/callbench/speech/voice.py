"""Explicit, installed eSpeak NG voice at a fixed rate, gain and 16 kHz mono PCM16.

All eSpeak variants are ONE engine family; comparing them is not a two-engine comparison.

Provenance: new in P04; wraps ``speech.tts.synthesize`` and ``speech.audio.ffmpeg_normalize``.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from callbench.errors import SpeechToolError
from callbench.speech import tts
from callbench.speech.audio import SUBPROCESS_TIMEOUT_S, Pcm, ffmpeg_normalize, read_wav


def installed_voices() -> set[str]:
    """Language codes listed by the installed engine, excluding MBROLA. Provenance: P04."""
    try:
        listing = subprocess.run(
            [tts.ESPEAK, "--voices"],
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_S,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise SpeechToolError("espeak-ng is not installed or cannot list voices") from exc
    rows = (line.split() for line in listing.splitlines()[1:])
    # MBROLA entries are listed even when their separately licensed data is absent.
    return {r[1] for r in rows if len(r) > 4 and not r[4].startswith("mb/")}


class EspeakVoice:
    """One pinned voice configuration. Provenance: new in P04."""

    kind = "espeak-ng"

    def __init__(self, voice: str, speed_wpm: int) -> None:
        """Refuse voices that are not installed. Provenance: new in P04."""
        available = installed_voices()
        if voice not in available:
            english = sorted(v for v in available if v.startswith("en"))
            raise SpeechToolError(f"voice {voice!r} is not installed; English: {english}")
        if not 80 <= speed_wpm <= 450:
            raise SpeechToolError("speed must be 80..450 words per minute")
        self.voice, self.speed = voice, speed_wpm
        self.config: dict[str, object] = {
            "engine": tts.ESPEAK,
            "version": tts.espeak_info().version,
            "voice": voice,
            "speed_wpm": speed_wpm,
            "output": "16000 Hz mono pcm16, no gain change",
        }

    def say(self, text: str) -> Pcm:
        """Synthesise and resample deterministically. Provenance: new in P04."""
        with tempfile.TemporaryDirectory() as tmp:
            raw, norm = Path(tmp) / "raw.wav", Path(tmp) / "norm.wav"
            tts.synthesize(tts.ESPEAK, text, raw, voice=self.voice, speed=self.speed)
            ffmpeg_normalize(raw, norm)
            return read_wav(norm)
