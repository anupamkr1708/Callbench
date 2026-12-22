from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from p05util import make_items, tone

from callbench.cli import main
from callbench.p05 import enrollment, trace
from callbench.p05.clocks import FakeClock
from callbench.p05.journal import P05Error
from callbench.p05.paced import NullOutput

ROOT = Path(__file__).parents[2]
NEEDS_VOICE = pytest.mark.skipif(
    not (shutil.which("espeak-ng") and shutil.which("ffmpeg")), reason="needs espeak-ng and ffmpeg"
)


def test_trace_withholds_amount_until_the_replay_completes(tmp_path: Path) -> None:
    r = trace.run_trace(
        tmp_path / "t", ROOT / "datasets" / "contract2", FakeClock(), NullOutput(), tone(48000)
    )
    assert r["evidence"] == "SIMULATED clock"
    assert r["contract_replay"]["scores"]["task_success"] == "pass"
    assert r["contract_replay"]["amount_acts_by_generation"] == ["gen-2"]
    assert r["stale_frames"] == 3 and set(r["hostile_reports"].values()) == {"stale_after_ack"}
    with pytest.raises(P05Error):
        trace.run_trace(tmp_path / "t", ROOT / "datasets" / "contract2", FakeClock(), NullOutput())


def test_cli_templates_cannot_be_scored_unfilled(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["p05", "templates", "--out", str(tmp_path / "t")]) == 0
    template = tmp_path / "t" / "enrollment.template.json"
    assert (
        main(
            [
                "p05",
                "split",
                "--enrollment",
                str(template),
                "--seed",
                "1",
                "--out",
                str(tmp_path / "m"),
            ]
        )
        == 0
    )
    assert json.loads((tmp_path / "m").read_text())["excluded"][0]["reason"] == "no_consent"
    capsys.readouterr()
    assert main(["p05", "status", "--home", str(tmp_path), "--exp-id", "../x"]) == 2


@NEEDS_VOICE
def test_pilot_build_split_validate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("scipy")
    root = tmp_path / "pilot"
    spec = ROOT / "datasets" / "p05" / "pilot-v1.json"
    assert main(["p05", "pilot-build", "--spec", str(spec), "--root", str(root)]) == 0
    e, m = str(root / "enrollment.json"), str(tmp_path / "split.json")
    assert main(["p05", "split", "--enrollment", e, "--seed", "1", "--out", m]) == 0
    assert main(["p05", "validate", "--enrollment", e, "--manifest", m]) == 0
    capsys.readouterr()


def test_label_command_never_prints_item_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    items = make_items(tmp_path / "d", [("callback-secret", "f", "call me on friday please", [])])
    split = tmp_path / "split.json"
    split.write_text(json.dumps(enrollment.build_manifest(items, 1)))
    prompts: list[str] = []
    script = iter(["", "hello", "y", "3"])

    def ask(prompt: str = "") -> str:
        prompts.append(prompt)
        return next(script)

    monkeypatch.setattr("builtins.input", ask)
    args = ["p05", "label", "--enrollment", str(tmp_path / "d" / "enrollment.json"),
            "--manifest", str(split), "--reviewer", "r1", "--session", "s1"]  # fmt: skip
    assert main(args) == 0
    assert prompts and "callback-secret" not in "".join(prompts)
    capsys.readouterr()
