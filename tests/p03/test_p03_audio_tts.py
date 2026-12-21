"""REAL external tools: FFmpeg/ffprobe, eSpeak NG, Flite. Nothing is mocked."""

from __future__ import annotations

import math
import shutil
import subprocess
import wave

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from callbench.errors import AudioError, SpeechToolError
from callbench.speech import tts
from callbench.speech.audio import (
    Pcm,
    ffmpeg_normalize,
    ffprobe,
    pcm_sha256,
    read_wav,
    stats,
    write_wav,
)
from callbench.speech.degrade import add_noise, digital_silence, mulaw_roundtrip, telephone_band

need_tools = pytest.mark.skipif(
    not all(shutil.which(t) for t in ("ffmpeg", "ffprobe", "espeak-ng", "flite")),
    reason="needs ffmpeg, espeak-ng, flite",
)


def sine(freq, seconds=1.0, rate=16000, amp=10000):
    t = np.arange(int(seconds * rate)) / rate
    return Pcm((amp * np.sin(2 * math.pi * freq * t)).astype(np.int16), rate)


def band_power(pcm: Pcm, lo: float, hi: float) -> float:
    spec = np.abs(np.fft.rfft(pcm.samples.astype(np.float64))) ** 2
    f = np.fft.rfftfreq(pcm.n, 1 / pcm.rate)
    return float(spec[(f >= lo) & (f < hi)].sum())


# ------------------------------------------------------------------ WAV + hashing
def test_wav_roundtrip_and_content_identity_ignore_file_names(tmp_path):
    p = sine(440)
    write_wav(tmp_path / "a.wav", p)
    write_wav(tmp_path / "totally-different-name.wav", p)
    assert (
        pcm_sha256(read_wav(tmp_path / "a.wav"))
        == pcm_sha256(read_wav(tmp_path / "totally-different-name.wav"))
        == pcm_sha256(p)
    )


def test_one_changed_sample_changes_the_identity():
    p = sine(440)
    q = Pcm(p.samples.copy(), p.rate)
    q.samples[100] += 1
    assert pcm_sha256(p) != pcm_sha256(q)
    assert pcm_sha256(p) != pcm_sha256(Pcm(p.samples, 8000))  # rate is part of identity


@pytest.mark.parametrize("make", ["garbage", "empty", "truncated", "stereo", "eight_bit"])
def test_invalid_audio_is_a_typed_error(tmp_path, make):
    f = tmp_path / "x.wav"
    if make == "garbage":
        f.write_bytes(b"this is not audio" * 50)
    elif make == "empty":
        f.write_bytes(b"")
    elif make == "truncated":
        write_wav(f, sine(440))
        f.write_bytes(f.read_bytes()[:-5000])
    elif make == "stereo":
        with wave.open(str(f), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\x00\x00" * 200)  # noqa: E702
    else:
        with wave.open(str(f), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(1)
            w.setframerate(16000)
            w.writeframes(b"\x80" * 200)  # noqa: E702
    with pytest.raises(AudioError):
        read_wav(f)


@need_tools
def test_ffprobe_and_ffmpeg_reject_garbage(tmp_path):
    f = tmp_path / "bad.wav"
    f.write_bytes(b"\x00" * 100)
    with pytest.raises(AudioError):
        ffprobe(f)
    with pytest.raises(AudioError):
        ffmpeg_normalize(f, tmp_path / "out.wav")


def test_ffmpeg_missing_is_a_typed_error(monkeypatch):
    from callbench.speech import audio

    with pytest.raises(SpeechToolError, match="not found"):
        audio._run(["definitely-not-a-program-xyz"])


# ------------------------------------------------------------------ FFmpeg normalisation (real)
@need_tools
@pytest.mark.parametrize(
    "rate,channels", [(8000, 1), (22050, 1), (44100, 2), (48000, 2), (16000, 1)]
)
def test_ffmpeg_normalises_any_rate_and_channels_to_16k_mono(tmp_path, rate, channels):
    src = tmp_path / "in.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration=1:sample_rate={rate}",
            "-ac",
            str(channels),
            str(src),
        ],
        check=True,
    )
    out = tmp_path / "out.wav"
    ffmpeg_normalize(src, out)
    info = ffprobe(out)["streams"][0]
    assert (info["sample_rate"], info["channels"], info["codec_name"]) == ("16000", 1, "pcm_s16le")
    pcm = read_wav(out)
    assert abs(pcm.seconds - 1.0) < 0.01
    # the 440 Hz tone survives resampling: its band holds nearly all the energy
    assert band_power(pcm, 400, 480) / band_power(pcm, 0, 8000) > 0.95


@need_tools
def test_ffmpeg_normalisation_is_bit_exact_across_runs_and_names(tmp_path):
    src = tmp_path / "in.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=700:duration=0.5:sample_rate=44100",
            str(src),
        ],
        check=True,
    )
    hashes = set()
    for name in ("a.wav", "b-other.wav"):
        ffmpeg_normalize(src, tmp_path / name)
        hashes.add((tmp_path / name).read_bytes())
    assert len(hashes) == 1  # even the container bytes are identical (bitexact, metadata-free)


# ------------------------------------------------------------------ degradations
def test_noise_hits_the_requested_snr_and_is_reproducible():
    p = sine(300, 2.0)
    for snr in (0.0, 10.0, 20.0, 30.0):
        noisy, meta = add_noise(p, snr, seed=3)
        assert abs(float(meta["snr_db_achieved"]) - snr) < 0.05
        again, _ = add_noise(p, snr, seed=3)
        assert pcm_sha256(noisy) == pcm_sha256(again)
    assert pcm_sha256(add_noise(p, 10.0, 1)[0]) != pcm_sha256(add_noise(p, 10.0, 2)[0])


@given(st.integers(1, 10**6), st.integers(0, 30))
@settings(max_examples=40, deadline=None)
def test_noise_stream_is_independent_of_numpy_rng_and_stable_per_seed(seed, snr):
    p = sine(500, 0.3)
    a, _ = add_noise(p, float(snr), seed)
    b, _ = add_noise(p, float(snr), seed)
    assert np.array_equal(a.samples, b.samples)


def test_noise_cannot_be_applied_to_silence_or_empty_audio():
    with pytest.raises(AudioError):
        add_noise(digital_silence(16000), 20.0, 1)
    with pytest.raises(AudioError):
        add_noise(Pcm(np.zeros(0, dtype=np.int16), 16000), 20.0, 1)


def test_noise_metadata_contains_no_floats_so_it_can_be_persisted():
    _, meta = add_noise(sine(300), 20.0, 5)
    assert all(isinstance(v, (int, str)) for v in meta.values())


def test_telephone_band_attenuates_outside_300_to_3400_hz_and_keeps_the_passband():
    inband = telephone_band(sine(1000, 1.0))
    low = telephone_band(sine(60, 1.0))
    high = telephone_band(sine(7000, 1.0))
    ref = band_power(sine(1000, 1.0), 900, 1100)
    assert (
        10 * math.log10(band_power(inband, 900, 1100) / ref) > -4.0
    )  # passband loss under 4 dB (companding included)
    assert 10 * math.log10(band_power(low, 40, 80) / band_power(sine(60, 1.0), 40, 80)) < -20.0
    assert (
        10 * math.log10(band_power(high, 6900, 7100) / band_power(sine(7000, 1.0), 6900, 7100))
        < -20.0
    )


def test_telephone_band_preserves_length_and_rate_and_is_deterministic():
    p = sine(800, 0.77)
    a, b = telephone_band(p), telephone_band(p)
    assert (a.n, a.rate) == (p.n, p.rate) and np.array_equal(a.samples, b.samples)
    with pytest.raises(AudioError):
        telephone_band(Pcm(p.samples, 8000))


@given(st.floats(-1.0, 1.0, allow_nan=False))
@settings(max_examples=200, deadline=None)
def test_mulaw_roundtrip_error_is_bounded_by_the_8_bit_quantiser(x):
    y = float(mulaw_roundtrip(np.array([x]))[0])
    step = 1.0 / 127.5  # companded-domain quantiser step (256 levels over [-1, 1])
    # worst-case linear error = half a step pushed through the steepest part of the expander:
    # d/dy [((1+mu)^|y| - 1)/mu] = ln(1+mu) (1+mu)^|y| / mu <= ln(1+mu) (1+mu) / mu at |y| = 1
    bound = (step / 2) * math.log(256) * 256 / 255
    assert abs(y) <= 1.0 and abs(y - x) <= bound + 1e-9


def test_stats_are_plain_measurements():
    p = Pcm(np.array([0, 0, 32767, -32768, 100], dtype=np.int16), 16000)
    s = stats(p)
    assert (s["samples"], s["peak"], s["clipped_samples"], s["zero_samples"]) == (5, 32768, 2, 2)


# ------------------------------------------------------------------ TTS (real engines)
@need_tools
@pytest.mark.parametrize(
    "engine,voice", [("espeak-ng", "en-us"), ("flite", "slt"), ("flite", "kal16")]
)
def test_real_tts_produces_speech_deterministically(tmp_path, engine, voice):
    outs = []
    for i in range(2):
        raw, norm = tmp_path / f"r{i}.wav", tmp_path / f"n{i}.wav"
        meta = tts.synthesize(
            engine,
            "Please schedule my callback for Friday at three pm.",
            raw,
            voice=voice,
            accept_unverified_license=True,
        )
        ffmpeg_normalize(raw, norm)
        outs.append(read_wav(norm))
    assert pcm_sha256(outs[0]) == pcm_sha256(outs[1])
    s = stats(outs[0])
    assert 1.5 < s["duration_s"] < 8 and s["rms"] > 100 and s["clipped_samples"] == 0
    assert meta["engine"] == engine and meta["version"]


@need_tools
def test_different_text_or_voice_gives_different_audio(tmp_path):
    def synth(text, voice):
        raw, n = tmp_path / "r.wav", tmp_path / "n.wav"
        tts.synthesize("espeak-ng", text, raw, voice=voice)
        ffmpeg_normalize(raw, n)
        return pcm_sha256(read_wav(n))

    base = synth("hello there", "en-us")
    assert base != synth("hello there again", "en-us") and base != synth("hello there", "en-gb")


@need_tools
def test_flite_voice_licence_gate_and_unknown_voice(tmp_path):
    with pytest.raises(SpeechToolError, match="unverified"):
        tts.synthesize("flite", "hello", tmp_path / "x.wav", voice="slt")
    with pytest.raises(SpeechToolError, match="unknown Flite voice"):
        tts.synthesize(
            "flite",
            "hello",
            tmp_path / "x.wav",
            voice="nonexistent",
            accept_unverified_license=True,
        )
    assert (
        tts.flite_info().license_status == "unverified"
        and tts.espeak_info().license_status == "documented-package-level"
    )


@need_tools
@pytest.mark.parametrize("engine,voice", [("espeak-ng", "en-us"), ("flite", "slt")])
def test_text_is_never_interpreted_by_a_shell(tmp_path, engine, voice):
    marker = tmp_path / "pwned"
    nasty = f"hello $(touch {marker}) `touch {marker}` ; touch {marker} \"quoted\" 'single' -v xx --version"
    tts.synthesize(engine, nasty, tmp_path / "o.wav", voice=voice, accept_unverified_license=True)
    assert not marker.exists() and (tmp_path / "o.wav").stat().st_size > 100


def test_empty_text_and_unknown_engine_are_refused(tmp_path):
    with pytest.raises(SpeechToolError, match="empty"):
        tts.synthesize("espeak-ng", "   ", tmp_path / "x.wav", voice="en-us")
    with pytest.raises(SpeechToolError, match="unknown TTS engine"):
        tts.synthesize("festival", "hi", tmp_path / "x.wav", voice="x")
