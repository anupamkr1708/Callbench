"""Real eSpeak NG and FFmpeg audio through replay; ASR and planner are LABELLED doubles."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p04"))

from p04util import FakeAudio, obedient  # noqa: E402

from callbench.agent.replay import Stack, run_agent  # noqa: E402
from callbench.cases2 import load_dataset_v2  # noqa: E402
from callbench.speech.audio import Pcm, pcm_sha256  # noqa: E402
from callbench.speech.voice import EspeakVoice  # noqa: E402
from callbench.storage import Store  # noqa: E402
from callbench.testing.planner_doubles import ScriptedPlanner  # noqa: E402
from callbench.workflow_policy import load_workflow_policy  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (shutil.which("espeak-ng") and shutil.which("ffmpeg")), reason="needs espeak-ng and ffmpeg"
)


class _RealCaller(FakeAudio):
    """Real synthesis; transcription is looked up by audio hash (not recognition)."""

    def __init__(self) -> None:
        super().__init__()
        self.real = EspeakVoice("en-us", 175)

    def say(self, text: str) -> Pcm:
        pcm = self.real.say(text)
        self.texts[pcm_sha256(pcm)] = text
        return pcm


def test_real_audio_reaches_the_sink_and_passes_the_oracle(tmp_path: Path) -> None:
    caller, voice = _RealCaller(), EspeakVoice("en-us", 175)
    stack = Stack(ScriptedPlanner(obedient), caller, voice, caller)
    store = Store(tmp_path / "db.sqlite3")
    report = run_agent(
        store,
        "real-tts",
        load_dataset_v2("datasets/contract2"),
        ["v2-c02", "v2-q01", "v2-h01"],
        load_workflow_policy()[0],
        stack,
        tmp_path / "audio",
        real=False,
    )
    for case, result in report["cases"].items():
        assert result["status"] == "complete", (case, result)
        assert "fail" not in result["scores"].values(), (case, result)
    assert store.query_one("SELECT COUNT(*) n FROM agent_events WHERE kind='sink'")["n"] == 1
    print("harness_peak_rss_kb", report["harness_peak_rss_kb"])
