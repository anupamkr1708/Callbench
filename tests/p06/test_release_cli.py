"""The documented commands, in order: draft, approve, preregistered bench, gate, attest, promote.

Only model loading is replaced. ``--approval`` is also shown to refuse before anything runs.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from p06util import GIT_ENV, ROOT, Scenario, policy_toml

from callbench.cli import main
from callbench.release import binding, gitio
from callbench.release.gitio import source_ref
from callbench.speech.asr import AsrOutput
from callbench.speech.audio import pcm_sha256


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def install_fake_models(monkeypatch: pytest.MonkeyPatch, texts: dict[str, dict[str, str]]) -> None:
    import callbench.release.draft as draft
    import callbench.speech.asr as asr
    import callbench.speech.assets as speech_assets
    import callbench.speech.cli as speech_cli

    class Engine:
        engine_kind = "faster-whisper"

        def __init__(self, asset: Any, *a: Any, **k: Any) -> None:
            self.arm = "baseline" if asset.digest == sha("base.en") else "candidate"

        def load(self) -> None: ...
        def unload(self) -> None: ...
        def transcribe(self, pcm: Any) -> AsrOutput:
            return AsrOutput(texts[self.arm][pcm_sha256(pcm)], [], pcm.seconds, 0)

    def verify(folder: Path, entry: str) -> Any:
        return SimpleNamespace(digest=sha(entry))

    monkeypatch.setattr(asr, "FasterWhisperEngine", Engine)
    for module in (speech_assets, draft):
        monkeypatch.setattr(module, "load_lock", lambda path: {})
        monkeypatch.setattr(module, "verify_model", verify)
    for module in (speech_cli, draft):
        monkeypatch.setattr(module, "_lock_entry", lambda lock, name: name)


def test_full_owner_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    dev_repo: Path,
) -> None:
    s = Scenario(tmp_path, monkeypatch, dev_repo)
    for key, value in GIT_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(gitio, "clean_source", lambda _: (dev_repo, source_ref(dev_repo, "HEAD")))
    monkeypatch.setattr(binding, "clean_source", gitio.clean_source)
    install_fake_models(monkeypatch, s.texts)
    home, trust = str(s.home), str(s.trust.root)
    common = ["--home", home, "--trust", trust]
    card_path, policy = tmp_path / "card.json", tmp_path / "pilot.toml"
    policy.write_text(policy_toml(), encoding="utf-8")

    def cb(*args: str, expect: int = 0) -> dict[str, Any]:
        assert main(list(args)) == expect, capsys.readouterr()
        out = capsys.readouterr().out
        return json.loads(out) if out.strip() else {}

    models = ["--asr-root", str(tmp_path), "--asr-lock", "lock", "--baseline", "base.en",
              "--candidate", "tiny.en", "--threads", "1"]  # fmt: skip
    data = ["--enrollment", str(s.enrollment_path), "--manifest", str(s.data / "split.json"),
            "--split", "sealed"]  # fmt: skip
    drafted = cb(
        "release",
        "draft-card",
        *common,
        "--kind",
        "asr",
        "--claim",
        "quality_upgrade",
        "--track",
        "sealed",
        "--seed",
        "11",
        "--out",
        str(card_path),
        *models,
        *data,
    )
    assert {"owner", "question", "reviewers"} <= set(drafted["fill_in"])
    # An unfilled draft cannot be approved.
    assert main(["release", "baseline-init", *common, "--card", str(card_path),
                 "--owner", "me", "--reason", "r"]) == 2  # fmt: skip
    capsys.readouterr()
    card = json.loads(card_path.read_text())
    card |= {"card_id": "pilot", "owner": "me", "question": "better?", "reviewers": ["me"],
             "expected_failure_modes": ["names"], "budget_rationale": "mine"}  # fmt: skip
    card_path.write_text(json.dumps(card))

    bench = ["p05", "bench-asr", *common, "--seed", "11", "--approval", "appr-1", *models, *data]
    assert main([*bench, "--exp-id", "early"]) == 2  # not approved yet
    cb("release", "baseline-init", *common, "--card", str(card_path), "--owner", "me",
       "--reason", "current production model")  # fmt: skip
    cb("release", "approve", *common, "--card", str(card_path), "--policy", str(policy),
       "--approval-id", "appr-1", "--owner", "me", "--note", "preregistered")  # fmt: skip
    wrong_seed = [a if a != "11" else "12" for a in bench]
    assert main([*wrong_seed, "--exp-id", "bad-seed"]) == 2
    assert "seed" in capsys.readouterr().err
    assert not (s.home / "p05/bad-seed/journal.jsonl").exists() and not s.trust.ledger()

    cb(*bench, "--exp-id", "run-1")
    assert main([*bench, "--exp-id", "run-2"]) == 2  # no retries under one approval
    assert "stale_retry" in capsys.readouterr().err
    cb("release", "compare", *common, "--id", "pilot-ab", "--approval-id", "appr-1",
       "--card", str(card_path), "--experiments", "p05/run-1",
       "--enrollment", "data/enrollment.json", "--manifest", "data/split.json")  # fmt: skip
    gate = ["gate", "--comparison", "pilot-ab", "--policy", str(policy), *common]
    record = cb(*gate, "--repo", str(dev_repo))
    assert record["decision"] == "PASS", record["findings"]

    release = [*common, "--comparison", "pilot-ab", "--policy", str(policy), "--repo",
               str(dev_repo)]  # fmt: skip
    assert cb("release", "attest", *release)["attested"]
    head = source_ref(dev_repo, "HEAD").commit
    cb("release", "verify", *common, "--commit", head, "--repo", str(dev_repo))
    cb("release", "promote", *common, "--commit", "HEAD", "--repo", str(dev_repo),
       "--owner", "me", "--reason", "shipped")  # fmt: skip
    assert cb(*gate, expect=2)["decision"] == "ERROR"  # the approval is now stale
    cb("release", "rollback", *common, "--subject", "asr", "--to-seq", "1", "--owner", "me",
       "--reason", "revert")  # fmt: skip
    actions = [e["action"] for e in cb("release", "history", *common)["entries"]]
    assert actions == ["init", "promote", "rollback"]
    report = cb("release", "changed", *common, "--repo", str(dev_repo), "--base", head,
                "--head", head)  # fmt: skip
    assert report == {"full_run_required": False, "full_run_paths": [], "fast_only_paths": []}


@pytest.mark.skipif(
    not (shutil.which("espeak-ng") and shutil.which("ffmpeg")), reason="needs espeak-ng and ffmpeg"
)
def test_e2e_owner_workflow_through_the_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    dev_repo: Path,
) -> None:
    """draft-card -> approve -> bench-e2e --approval -> gate, with real eSpeak audio."""
    import callbench.agent.assets as assets
    import callbench.agent.planner as planner
    from callbench.testing.planner_doubles import ScriptedPlanner

    for key, value in GIT_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(gitio, "clean_source", lambda _: (dev_repo, source_ref(dev_repo, "HEAD")))
    monkeypatch.setattr(binding, "clean_source", gitio.clean_source)
    install_fake_models(monkeypatch, {"baseline": {}, "candidate": {}})
    import callbench.speech.asr as asr

    class Deaf(asr.FasterWhisperEngine):  # type: ignore[name-defined,misc]
        def transcribe(self, pcm: Any) -> AsrOutput:
            return AsrOutput("", [], pcm.seconds, 0)

    monkeypatch.setattr(asr, "FasterWhisperEngine", Deaf)
    monkeypatch.setattr(
        assets, "verify_planner_model", lambda root, lock: {"sha256": "c" * 64, "path": "m"}
    )
    monkeypatch.setattr(assets, "file_sha256", lambda path: "d" * 64)

    @contextmanager
    def server(binary: Path, model: Path, log: Path, **kw: Any) -> Any:
        log.write_bytes(b"server log")
        yield "http://127.0.0.1:1", 1

    class Planner(ScriptedPlanner):
        def __init__(self, *a: Any, **k: Any) -> None:
            super().__init__(lambda r: '{"action":"ABSTAIN","evidence":""}')
            self.kind = "stub"

    monkeypatch.setattr(planner, "llama_server", server)
    monkeypatch.setattr(planner, "LlamaServerPlanner", Planner)
    home, trust = str(tmp_path / "home"), str(tmp_path / "trust")
    common = ["--home", home, "--trust", trust]
    card_path, policy = tmp_path / "card.json", tmp_path / "policy.toml"
    policy.write_text(
        policy_toml(subject="e2e", primary_metric="task_success", track="synthetic_pilot"),
        encoding="utf-8",
    )
    dataset = tmp_path / "home" / "dataset"
    shutil.copytree(ROOT / "datasets/contract2", dataset)
    shared = ["--dataset", str(dataset), "--cases", "v2-c01", "--llama-server", "x",
              "--model-root", str(tmp_path), "--asr-root", str(tmp_path), "--asr-lock", "l",
              "--threads", "1"]  # fmt: skip
    models = ["--baseline", "base.en", "--candidate", "tiny.en"]

    def cb(*args: str, expect: int = 0) -> dict[str, Any]:
        status = main(list(args))
        captured = capsys.readouterr()
        assert status == expect, captured.err + captured.out
        return json.loads(captured.out) if captured.out.strip().startswith("{") else {}

    cb("release", "draft-card", *common, "--kind", "e2e", "--claim", "quality_upgrade",
       "--track", "synthetic_pilot", "--seed", "3", "--out", str(card_path), *shared, *models)  # fmt: skip
    card = json.loads(card_path.read_text())
    assert len(card["frozen"]["tts_sha256"]) == 64 and card["runtime"]["python"]
    card |= {"card_id": "e2e", "owner": "me", "question": "q", "reviewers": ["me"],
             "expected_failure_modes": ["x"], "budget_rationale": "mine"}  # fmt: skip
    card_path.write_text(json.dumps(card))
    cb("release", "baseline-init", *common, "--card", str(card_path), "--owner", "me",
       "--reason", "r")  # fmt: skip
    cb("release", "approve", *common, "--card", str(card_path), "--policy", str(policy),
       "--approval-id", "e2e-cli", "--owner", "me", "--note", "n")  # fmt: skip
    main(["p05", "bench-e2e", *common, "--exp-id", "run", "--seed", "3", "--approval", "e2e-cli",
          *shared, *models])  # fmt: skip
    out = capsys.readouterr()
    assert (tmp_path / "home/p05/run/report.json").is_file(), out.err
    cb("release", "compare", *common, "--id", "e2e", "--approval-id", "e2e-cli",
       "--card", str(card_path), "--experiments", "p05/run", "--dataset", "dataset")  # fmt: skip
    record = cb("gate", "--comparison", "e2e", "--policy", str(policy), "--repo", str(dev_repo),
                *common, expect=3)  # fmt: skip
    assert record["decision"] == "HOLD", record["findings"]
    assert not [f for f in record["findings"] if f["outcome"] == "ERROR"]
    assert record["statistics"]["pairs"] == 1
