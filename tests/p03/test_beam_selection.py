from types import SimpleNamespace

import numpy as np
import pytest

from callbench.errors import SpeechToolError
from callbench.speech.asr import DECODE_PARAMS, FasterWhisperEngine, params_digest
from callbench.speech.assets import ModelAsset, cache_key
from callbench.speech.audio import Pcm


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_beams_are_rejected(size):
    with pytest.raises(SpeechToolError):
        params_digest(size)


def test_cache_keys_separate_beams_and_keep_legacy_default():
    assert params_digest() == params_digest(5)
    assert len({cache_key("audio", "model", params_digest(b), "rt") for b in (1, 3, 5)}) == 3


def test_decoder_receives_each_engines_own_beam(tmp_path):
    seen = []

    class Recorder:
        def transcribe(self, audio, **kwargs):
            seen.append(kwargs["beam_size"])
            return iter(()), SimpleNamespace(duration=0.1)

    asset = ModelAsset("test", "test", "int8", {}, "fixture")
    engines = [FasterWhisperEngine(asset, tmp_path, beam_size=b) for b in [1, 5]]
    for engine in engines:
        engine._model = Recorder()
        engine.transcribe(Pcm(np.zeros(1600, dtype=np.int16), 16000))
    assert seen == [1, 5]
    assert DECODE_PARAMS["beam_size"] == 5
