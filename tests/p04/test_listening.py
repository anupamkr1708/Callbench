"""Blinding, one-factor control and response capture. Scripted answers are NOT human ratings."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from callbench.speech import listening
from callbench.workflow_policy import load_workflow_policy

pytestmark = pytest.mark.skipif(
    not (shutil.which("espeak-ng") and shutil.which("ffmpeg")), reason="needs espeak-ng and ffmpeg"
)
POLICY = load_workflow_policy()[0]
ITEMS = Path("datasets/listening/heldout-v1.json")
CONTROL = listening.Arm("display", "en-us", 175)


@pytest.mark.parametrize(
    "other", [CONTROL, listening.Arm("spoken", "en-us", 150), listening.Arm("spoken", "en-gb", 175)]
)
def test_exactly_one_factor(tmp_path: Path, other: listening.Arm) -> None:
    with pytest.raises(listening.ListeningError):
        listening.build(ITEMS, tmp_path / "c", CONTROL, other, 1, POLICY)


def test_campaign_is_blind_and_counts_only_typed_answers(tmp_path: Path) -> None:
    out = tmp_path / "c"
    listening.build(ITEMS, out, CONTROL, listening.Arm("spoken", "en-us", 175), 7, POLICY)
    sheet = (out / "sheet" / "sheet.json").read_text()
    for secret in ("reference", "spoken", "display", "h-price", "quote"):
        assert secret not in sheet
    assert listening.summarize(out)["status"] == "no human data"
    shown: list[str] = []

    def ask(prompt: str) -> str:
        if "replay" in prompt:
            return "n"
        if "[" in prompt:
            return prompt.split("[")[1].split("/")[0].rstrip("]: ")
        return "unsure"

    listening.run_session(out, "r1", "s1", None, ask, shown.append)
    first_reference = next(i for i, m in enumerate(shown) if m.startswith("Reference"))
    assert any("Stage 2" in m for m in shown[:first_reference])
    summary = listening.summarize(out)
    trials = len(json.loads(sheet)["trials"])
    assert summary["status"] == "exploratory"
    assert sum(a["first_pass"] for a in summary["arms"].values()) == trials
    assert sum(summary["preference"].values()) == trials
    with pytest.raises(listening.ListeningError):
        listening.run_session(out, "r1", "s1", None, ask, shown.append)
