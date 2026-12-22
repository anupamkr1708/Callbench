"""Wiring of the two bench commands. Model loading is replaced; nothing here is model evidence."""

from __future__ import annotations

import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from p05util import make_items

from callbench.cli import main
from callbench.p05 import enrollment
from callbench.speech.asr import AsrOutput

ROOT = Path(__file__).parents[2]


def fake_models(monkeypatch: pytest.MonkeyPatch, engine: type) -> None:
    import callbench.speech.asr as asr
    import callbench.speech.assets as speech_assets
    import callbench.speech.cli as speech_cli

    monkeypatch.setattr(asr, "FasterWhisperEngine", engine)
    monkeypatch.setattr(speech_assets, "load_lock", lambda path: {})
    monkeypatch.setattr(speech_cli, "_lock_entry", lambda lock, name: name)
    monkeypatch.setattr(
        speech_assets, "verify_model", lambda folder, entry: SimpleNamespace(digest=f"d-{entry}")
    )


class Silent:
    engine_kind = "test-double"

    def __init__(self, *a: Any, **k: Any) -> None: ...
    def load(self) -> None: ...
    def unload(self) -> None: ...
    def transcribe(self, pcm: Any) -> AsrOutput:
        return AsrOutput("", [], pcm.seconds, 0)


def test_bench_asr_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_models(monkeypatch, Silent)
    items = make_items(tmp_path / "d", [("a", "f", "hello there", [])], track="pilot")
    split = tmp_path / "split.json"
    split.write_text(json.dumps(enrollment.build_manifest(items, 1)))
    args = ["p05", "bench-asr", "--home", str(tmp_path), "--exp-id", "x", "--seed", "1",
            "--split", "pilot", "--enrollment", str(tmp_path / "d" / "enrollment.json"),
            "--manifest", str(split), "--asr-root", str(tmp_path), "--asr-lock", "unused"]  # fmt: skip
    assert main(args) == 0
    assert (tmp_path / "p05" / "x" / "report.md").is_file()
    assert main(["p05", "status", "--home", str(tmp_path), "--exp-id", "x"]) == 0
    assert main(args) == 2
    capsys.readouterr()


@pytest.mark.skipif(
    not (shutil.which("espeak-ng") and shutil.which("ffmpeg")), reason="needs espeak-ng and ffmpeg"
)
def test_bench_e2e_command_and_server_log_is_not_truncated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import callbench.agent.assets as assets
    import callbench.agent.planner as planner
    from callbench.testing.planner_doubles import ScriptedPlanner

    fake_models(monkeypatch, Silent)
    monkeypatch.setattr(
        assets, "verify_planner_model", lambda root, lock: {"sha256": "m", "path": "m"}
    )
    monkeypatch.setattr(assets, "file_sha256", lambda path: "s")

    @contextmanager
    def server(binary: Path, model: Path, log: Path, **kw: Any) -> Any:
        log.write_bytes(b"server log")
        yield "http://127.0.0.1:1", 1

    class Planner(ScriptedPlanner):
        def __init__(self, *a: Any, **k: Any) -> None:
            super().__init__(lambda r: '{"action":"ABSTAIN","evidence":""}')
            self.kind = "stub"

    class Recogniser(Silent):
        engine_kind = "stub"

    monkeypatch.setattr(planner, "llama_server", server)
    monkeypatch.setattr(planner, "LlamaServerPlanner", Planner)
    fake_models(monkeypatch, Recogniser)
    args = ["p05", "bench-e2e", "--home", str(tmp_path), "--exp-id", "y", "--seed", "1",
            "--cases", "v2-c01", "--dataset", str(ROOT / "datasets" / "contract2"),
            "--llama-server", "x", "--model-root", str(tmp_path), "--asr-root", str(tmp_path),
            "--asr-lock", "unused"]  # fmt: skip
    assert main(args) == 0
    report = json.loads((tmp_path / "p05" / "y" / "report.json").read_text())
    assert report["reconciliation"]["observed"] == 2
    assert report["comparisons"]["task_success"]["paired"] == 1
    log = tmp_path / "p05" / "y" / "llama-server.log"
    log.write_bytes(b"original")
    assert main(args) == 2 and log.read_bytes() == b"original"
    capsys.readouterr()
