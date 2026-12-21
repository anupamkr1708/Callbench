"""Deterministic channel degradations. Every constant states its authority; every output is reproducible.

TELEPHONE BAND. ITU-T G.712 specifies the nominal telephone passband as roughly 300-3400 Hz; ITU-T G.711
specifies mu-law companding (mu = 255) at 8 kHz. `telephone_band` applies a 4th-order Butterworth band-pass
(zero-phase), decimates to 8 kHz, applies G.711 mu-law encode/decode (8-bit companded), and interpolates back.
This SIMULATES a narrow-band codec path. It is not a measurement of any real network.

NOISE. White noise from a SHA-256 counter-mode integer stream (identical on every platform and NumPy
version) scaled so the signal-to-noise ratio of the result equals the requested value. Noise power and
signal power are exact integer sums; the one floating-point scale factor is recorded with the result.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy import signal

from callbench.errors import AudioError
from callbench.speech.audio import Pcm

BAND_HZ = (300.0, 3400.0)  # ITU-T G.712 nominal telephone band
MU = 255  # ITU-T G.711 mu-law
NARROW_RATE = 8000


def _clip16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), -32768, 32767).astype(np.int16)


def mulaw_roundtrip(x: np.ndarray) -> np.ndarray:
    """Continuous mu-law companding to 8-bit and back, x in [-1, 1]."""
    x = np.clip(x, -1.0, 1.0)
    comp = np.sign(x) * np.log1p(MU * np.abs(x)) / math.log1p(MU)
    q = np.rint((comp + 1.0) * 127.5)  # 256 levels
    comp = q / 127.5 - 1.0
    return np.sign(comp) * ((1.0 + MU) ** np.abs(comp) - 1.0) / MU  # type: ignore[no-any-return]


def telephone_band(pcm: Pcm) -> Pcm:
    if pcm.rate != 16000:
        raise AudioError("telephone_band expects 16 kHz input")
    x = pcm.samples.astype(np.float64) / 32768.0
    sos = signal.butter(4, BAND_HZ, btype="bandpass", fs=pcm.rate, output="sos")
    if pcm.n > 30:  # sosfiltfilt needs a minimum length; shorter inputs are filtered causally
        x = signal.sosfiltfilt(sos, x)
    else:
        x = signal.sosfilt(sos, x)
    x = signal.resample_poly(x, 1, 2)
    x = mulaw_roundtrip(x)
    x = signal.resample_poly(x, 2, 1)
    x = x[: pcm.n] if x.shape[0] >= pcm.n else np.pad(x, (0, pcm.n - x.shape[0]))
    return Pcm(_clip16(x * 32768.0), pcm.rate)


def _counter_noise(seed: int, n: int) -> np.ndarray:
    """n int16 samples from SHA-256(seed || counter): platform- and version-independent."""
    need = 2 * n
    blocks = (need + 31) // 32
    raw = b"".join(
        hashlib.sha256(f"cb-noise-v1:{seed}:{i}".encode()).digest() for i in range(blocks)
    )
    return np.frombuffer(raw[:need], dtype="<i2").astype(np.int64)


def add_noise(pcm: Pcm, snr_db: float, seed: int) -> tuple[Pcm, dict[str, int | str]]:
    n = pcm.n
    sig = int(np.sum(pcm.samples.astype(np.int64) ** 2))
    if n == 0 or sig == 0:
        raise AudioError("cannot set a signal-to-noise ratio on silent or empty audio")
    noise = _counter_noise(seed, n)
    npow = int(np.sum(noise * noise))
    scale = math.sqrt(sig / (npow * 10.0 ** (snr_db / 10.0)))
    out = _clip16(pcm.samples.astype(np.float64) + noise * scale)
    achieved = 10.0 * math.log10(
        sig / (float(np.sum((out.astype(np.int64) - pcm.samples) ** 2)) or 1.0)
    )
    meta: dict[str, int | str] = {
        "snr_centi_db_requested": int(round(snr_db * 100)),
        "snr_db_achieved": f"{achieved:.6f}",
        "seed": seed,
        "noise_scale": repr(scale),
    }  # persisted evidence never contains floats
    return Pcm(out, pcm.rate), meta


def digital_silence(seconds_n: int, rate: int = 16000) -> Pcm:
    return Pcm(np.zeros(seconds_n, dtype=np.int16), rate)
