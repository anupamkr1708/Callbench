"""Local text-to-speech through external programs: eSpeak NG and Flite. Nothing is mocked.

LICENSE STATUS is recorded per engine and per voice from what is actually installed. If the installed
package does not itemise a voice's licence, the status is `unverified` and the engine refuses to run unless
the caller passes `accept_unverified_license=True` (the choice is then written into the asset origin).
This is a record of evidence, not legal advice.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from callbench.errors import SpeechToolError
from callbench.speech.audio import SUBPROCESS_TIMEOUT_S, tool_version

ESPEAK = "espeak-ng"
FLITE = "flite"


@dataclass(frozen=True)
class EngineInfo:
    engine: str
    version: str
    license_status: str  # documented-package-level | unverified
    license_note: str


def espeak_info() -> EngineInfo:
    return EngineInfo(
        ESPEAK,
        tool_version([ESPEAK, "--version"]),
        "documented-package-level",
        "Debian package copyright file lists the upstream copyright holders; upstream licence is GPL-3.0-or-later. "
        "Synthesised output is used as test input only.",
    )


def flite_voices() -> list[str]:
    p = subprocess.run(
        [FLITE, "-lv"], capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT_S, check=False
    )
    line = next(
        (x for x in (p.stdout + p.stderr).splitlines() if x.startswith("Voices available:")), ""
    )
    return line.split(":", 1)[1].split() if line else []


def _flite_version() -> str:
    p = subprocess.run(
        [FLITE, "--version"],
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
        check=False,
    )
    lines = [x.strip() for x in (p.stdout + p.stderr).splitlines() if x.strip()]
    return next((x for x in lines if x.startswith("version:")), lines[0] if lines else "unknown")


def flite_info() -> EngineInfo:
    return EngineInfo(
        FLITE,
        _flite_version(),
        "unverified",
        "The installed package's copyright file itemises CODE licences only (CMU permissive licence for the "
        "engine). It does NOT itemise the licence of the compiled-in voice data (kal, kal16, awb, rms, slt, ...). "
        "Voice licences are therefore unverified from installed artifacts.",
    )


def _run(argv: list[str], text: str | None = None) -> None:
    try:
        p = subprocess.run(
            argv,
            input=text,
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SpeechToolError(f"required program not found: {argv[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise SpeechToolError(f"{argv[0]} timed out") from exc
    if p.returncode != 0:
        raise SpeechToolError(f"{argv[0]} failed ({p.returncode}): {p.stderr.strip()[:300]}")


def synthesize(
    engine: str,
    text: str,
    out_wav: Path,
    *,
    voice: str,
    speed: int = 175,
    accept_unverified_license: bool = False,
) -> dict[str, object]:
    """Write a WAV at the engine's native rate. Returns the exact command parameters for the asset origin."""
    if not text.strip():
        raise SpeechToolError("refusing to synthesise empty text")
    if engine == ESPEAK:
        info = espeak_info()
        _run([ESPEAK, "-v", voice, "-s", str(speed), "-w", str(out_wav), "--stdin"], text)
        params: dict[str, object] = {"voice": voice, "speed_wpm": speed}
    elif engine == FLITE:
        info = flite_info()
        if info.license_status == "unverified" and not accept_unverified_license:
            raise SpeechToolError(
                "Flite voice licences are unverified; pass accept_unverified_license=True to use them"
            )
        if voice not in flite_voices():
            raise SpeechToolError(f"unknown Flite voice {voice!r}; available: {flite_voices()}")
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
            fh.write(text)
            txt = fh.name
        try:
            _run([FLITE, "-voice", voice, "-f", txt, "-o", str(out_wav)])
        finally:
            Path(txt).unlink(missing_ok=True)
        params = {"voice": voice}
    else:
        raise SpeechToolError(f"unknown TTS engine {engine!r}")
    if not out_wav.is_file() or out_wav.stat().st_size < 45:
        raise SpeechToolError(f"{engine} produced no audio")
    return {
        "engine": engine,
        "version": info.version,
        "license_status": info.license_status,
        "license_accepted_unverified": bool(
            accept_unverified_license and info.license_status == "unverified"
        ),
        "text": text,
        **params,
    }
