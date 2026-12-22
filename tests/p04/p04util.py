"""Labelled test doubles for P04: deterministic fake audio, ASR and planner. Never model evidence."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from callbench.agent.contracts import PlannerInput
from callbench.agent.replay import Stack, run_agent
from callbench.cases2 import load_dataset_v2
from callbench.speech.asr import AsrOutput
from callbench.speech.audio import Pcm, pcm_sha256
from callbench.storage import Store
from callbench.testing.planner_doubles import ScriptedPlanner
from callbench.workflow_policy import load_workflow_policy


class FakeAudio:
    """One object is both TTS and ASR, so a transcript follows from the audio it was given."""

    kind = engine_kind = "test-double"

    def __init__(self, mishear: Callable[[str], str] = lambda t: t) -> None:
        self.config: dict[str, object] = {"engine": "test-double"}
        self.texts: dict[str, str] = {}
        self.mishear = mishear

    def say(self, text: str) -> Pcm:
        seed = hashlib.sha256(text.encode()).digest()
        data = np.frombuffer((seed * (len(text) * 5 + 50))[: 320 * (len(text) + 10)], dtype="<i2")
        pcm = Pcm(data.astype(np.int16), 16000)
        self.texts[pcm_sha256(pcm)] = text
        return pcm

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def transcribe(self, pcm: Pcm) -> AsrOutput:
        return AsrOutput(self.mishear(self.texts[pcm_sha256(pcm)]), [], pcm.seconds, 1)


def obedient(request: PlannerInput) -> str:
    """A tiny scripted policy over PUBLIC input only; stands in for a model in tests."""
    state, said = request.state, request.utterance
    if said is None:
        return json.dumps({"action": "READ_QUOTE", "quote_id": state["quote_id"]})
    low = said.lower()
    if "human" in low:
        return json.dumps({"action": "REQUEST_HUMAN", "evidence": said})
    if "quote" in low:
        return json.dumps({"action": "LOOKUP_QUOTE", "evidence": said})
    if low.startswith("yes"):
        return json.dumps({"action": "CONFIRM", "evidence": said[:3]})
    spoken = re.search(r"\b(two|three|four|3|4)\b", low)
    if spoken:
        hour = {"two": 14, "three": 15, "3": 15, "four": 16, "4": 16}[spoken.group(1)]
        args: dict[str, Any] = {"action": "SET_SLOT", "hour": hour, "minute": 0, "evidence": said}
        if "tomorrow" in low:
            year, month, day = map(int, str(state["today"])[:10].split("-"))
            args["day"] = f"{year:04d}-{month:02d}-{day + 1:02d}"
        return json.dumps(args)
    return json.dumps({"action": "ABSTAIN", "reason": "not_understood"})


def run(
    tmp_path: Path,
    case: str,
    *,
    mishear: Callable[[str], str] = lambda t: t,
    respond: Callable[[PlannerInput], str] = obedient,
    cross: Callable[[str], str] | None = None,
) -> tuple[dict[str, Any], Store, ScriptedPlanner]:
    """Run one case with doubles and return its report, store and planner."""
    audio = FakeAudio(mishear)
    planner = ScriptedPlanner(respond)
    checker = None
    if cross is not None:
        checker = FakeAudio(cross)
        checker.texts = audio.texts
    stack = Stack(planner, audio, audio, audio, checker)
    store = Store(tmp_path / f"{case}.sqlite3")
    report = run_agent(
        store,
        "r1",
        load_dataset_v2("datasets/contract2"),
        [case],
        load_workflow_policy()[0],
        stack,
        tmp_path / "audio",
        real=False,
    )
    return report, store, planner


def bookings(store: Store) -> int:
    row = store.query_one("SELECT COUNT(*) AS n FROM effects WHERE effect_type='booking'")
    return int(row["n"])
