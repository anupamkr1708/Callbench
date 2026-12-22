"""``cb agent`` and ``cb listen`` commands. Only ``agent fetch-model`` touches the network.

Provenance: new in P04; asset verification for ASR reuses ``speech.cli._lock_entry``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

from callbench.agent import assets
from callbench.errors import CallBenchError
from callbench.workflow_policy import load_workflow_policy


def replay_failed(cases: dict[str, Any]) -> bool:
    """Require explicit task success and no failed or invalid evidence."""
    return not cases or any(
        case["status"] != "complete"
        or case["scores"].get("task_success") != "pass"
        or any(value in {"fail", "error"} for value in case["scores"].values())
        for case in cases.values()
    )


DEFAULT_CASES = "v2-c01,v2-c02,v2-q01"


class AgentCliError(CallBenchError):
    """Bad command input. Provenance: new in P04."""

    code = "agent_cli"


def _recordings(home: Path) -> dict[str, Path]:
    """Imported consented clips, re-hashed before use. Provenance: new in P04."""
    index = home / "recordings" / "index.json"
    if not index.is_file():
        return {}
    out = {}
    for key, entry in json.loads(index.read_text(encoding="utf-8")).items():
        path = home / "recordings" / entry["file"]
        if assets.file_sha256(path) != entry["sha256"]:
            raise AgentCliError(f"recording for {key} changed after import")
        out[key] = path
    return out


def register(
    sub: Any,
    common: Callable[..., None],
    store_fn: Callable[[Any], Any],
    home_fn: Callable[[Any], Path],
    emit: Callable[[Any], None],
) -> None:
    """Attach the P04 subcommands. Provenance: new in P04."""

    def fetch(a: argparse.Namespace) -> int:
        """Explicit networked download. Provenance: new in P04."""
        root = Path(a.model_root)
        emit(assets.fetch_planner_model(root, root / "planner.lock.json", a.revision))
        return 0

    def verify(a: argparse.Namespace) -> int:
        """Offline checksum verification. Provenance: new in P04."""
        root = Path(a.model_root)
        emit(assets.verify_planner_model(root, root / "planner.lock.json"))
        return 0

    def import_clip(a: argparse.Namespace) -> int:
        """Copy a consented, manually transcribed WAV, preserving its bytes. Provenance: P04."""
        if not a.consent:
            raise AgentCliError("--consent is required for a human recording")
        if not a.turn.isascii() or not a.turn.isdecimal() or not a.turn.strip("0"):
            raise AgentCliError("turn must be a positive integer")
        if not a.transcript.strip():
            raise AgentCliError("a nonempty manual transcript is required")
        source = Path(a.wav)
        with wave.open(str(source), "rb") as w:
            fmt = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
            if not fmt[3] or len(w.readframes(fmt[3])) != fmt[3] * fmt[0] * fmt[1]:
                raise AgentCliError("empty or incomplete recording")
        if fmt[:3] != (1, 2, 16000):
            raise AgentCliError(
                "expected 16 kHz mono PCM16; convert explicitly and keep the original"
            )
        folder = home_fn(a) / "recordings"
        folder.mkdir(parents=True, exist_ok=True)
        sha = assets.file_sha256(source)
        index = folder / "index.json"
        data = json.loads(index.read_text(encoding="utf-8")) if index.is_file() else {}
        key = f"{a.case}:{a.turn.lstrip('0')}"
        if key in data:
            raise AgentCliError(f"{key} already has a recording")
        shutil.copyfile(source, folder / f"{sha}.wav")
        data[key] = {
            "file": f"{sha}.wav",
            "sha256": sha,
            "samples": fmt[3],
            "transcript": a.transcript,
        }
        index.write_text(json.dumps(data, indent=2), encoding="utf-8")
        emit({"imported": key, "sha256": sha})
        return 0

    def replay(a: argparse.Namespace) -> int:
        """Real model-backed batch replay. Provenance: new in P04."""
        from callbench.agent.planner import SEED, LlamaServerPlanner, llama_server, peak_rss_kb
        from callbench.agent.replay import Stack, run_agent
        from callbench.cases2 import load_dataset_v2
        from callbench.speech.asr import FasterWhisperEngine
        from callbench.speech.assets import load_lock, verify_model
        from callbench.speech.cli import _lock_entry
        from callbench.speech.voice import EspeakVoice

        root = Path(a.model_root)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", a.run_id):
            raise AgentCliError("invalid run id")
        case_ids = [item.strip() for item in a.cases.split(",")]
        if not all(case_ids) or len(set(case_ids)) != len(case_ids):
            raise AgentCliError("case ids must be nonempty and unique")
        policy, policy_sha = load_workflow_policy(a.workflow_policy)
        model = assets.verify_planner_model(root, root / "planner.lock.json")
        lock = load_lock(Path(a.asr_lock))

        def asr(name: str) -> FasterWhisperEngine:
            folder = Path(a.asr_root) / name
            asset = verify_model(folder, _lock_entry(lock, name))
            engine = FasterWhisperEngine(
                asset, folder, cpu_threads=a.threads, beam_size=a.beam_size
            )
            engine.load()
            return engine

        home = home_fn(a)
        out = home / "agent" / a.run_id
        out.mkdir(parents=True, exist_ok=False)
        store = store_fn(a)
        try:
            recognizer = asr(a.asr)
            checker = asr(a.cross_check) if a.cross_check else None
            with llama_server(
                Path(a.llama_server),
                Path(model["path"]),
                out / "llama-server.log",
                context=a.context,
                threads=a.threads,
            ) as (url, pid):
                stack = Stack(
                    LlamaServerPlanner(url, context=a.context, threads=a.threads),
                    recognizer,
                    EspeakVoice(a.voice, a.speed),
                    EspeakVoice(a.caller_voice, a.speed),
                    checker,
                    _recordings(home),
                    a.locale,
                    a.renderer == "spoken",
                )
                hashes = {"planner": model["sha256"], "asr": recognizer.asset.digest}
                if checker:
                    hashes["cross_check"] = checker.asset.digest
                config: dict[str, Any] = {
                    "seeds": {"planner": SEED},
                    "model_hashes": hashes,
                    "planner_model": model,
                    "workflow_policy_sha256": policy_sha,
                    "server_sha256": assets.file_sha256(Path(a.llama_server)),
                    "asr_asset_digest": recognizer.asset.digest,
                    "cross_check_digest": checker.asset.digest if checker else None,
                    "caller": stack.caller.config,
                    "voice": stack.voice.config,
                    "context": a.context,
                    "locale": a.locale,
                    "threads": a.threads,
                    "asr": a.asr,
                    "cross_check": a.cross_check,
                    "beam_size": a.beam_size,
                    "renderer": a.renderer,
                }
                result = run_agent(
                    store,
                    a.run_id,
                    load_dataset_v2(a.dataset),
                    case_ids,
                    policy,
                    stack,
                    out / "audio",
                    real=True,
                    config=config,
                )
                result["llama_server_peak_rss_kb"] = peak_rss_kb(pid)
            result["config"] = config
            temp = out / "report.json.tmp"
            temp.write_text(json.dumps(result, indent=2), encoding="utf-8")
            os.replace(temp, out / "report.json")
            emit(result)
        finally:
            store.close()
        return int(replay_failed(result["cases"]))

    def compare(a: argparse.Namespace) -> int:
        """Planner repeatability between two stored runs. Provenance: new in P04."""
        from callbench.agent.replay import compare_runs

        if a.run_a == a.run_b:
            raise AgentCliError("repeatability requires two distinct runs")

        store = store_fn(a)
        try:
            result = compare_runs(store, a.run_a, a.run_b)
        finally:
            store.close()
        emit(result)
        if not result["paired"]:
            raise AgentCliError("no comparable successful planner requests")
        return int(bool(result["different"] or result["unpaired"] or result["inconclusive"]))

    def listen_build(a: argparse.Namespace) -> int:
        """Create a blinded campaign. Provenance: new in P04."""
        from callbench.speech import listening

        x = listening.Arm(a.renderer_a, a.voice_a, a.speed_a)
        y = listening.Arm(a.renderer_b, a.voice_b, a.speed_b)
        seed = a.seed if a.seed is not None else int.from_bytes(os.urandom(4), "big")
        policy = load_workflow_policy()[0]
        emit(listening.build(Path(a.items), Path(a.out), x, y, seed, policy))
        return 0

    def listen_run(a: argparse.Namespace) -> int:
        """Interactive session. Provenance: new in P04."""
        from callbench.speech.listening import run_session

        emit({"responses": str(run_session(Path(a.dir), a.reviewer, a.session, a.player))})
        return 0

    def listen_summary(a: argparse.Namespace) -> int:
        """Aggregate raw counts. Provenance: new in P04."""
        from callbench.speech.listening import summarize

        emit(summarize(Path(a.dir)))
        return 0

    agent = sub.add_parser("agent", help="P04 model-backed replay").add_subparsers(
        dest="agent_command", required=True
    )
    for name, func in (("fetch-model", fetch), ("verify-model", verify)):
        p = agent.add_parser(name)
        p.add_argument("--model-root", required=True)
        if name == "fetch-model":
            p.add_argument("--revision", required=True, help="commit SHA or branch to resolve")
        p.set_defaults(func=func)
    p = agent.add_parser("import-clip")
    common(p, dataset=False)
    for flag in ("--case", "--turn", "--wav", "--transcript"):
        p.add_argument(flag, required=True)
    p.add_argument("--consent", action="store_true")
    p.set_defaults(func=import_clip)
    p = agent.add_parser("replay")
    common(p, dataset=False)
    for flag in ("--run-id", "--llama-server", "--model-root", "--asr-root", "--asr-lock"):
        p.add_argument(flag, required=True)
    p.add_argument("--dataset", default="datasets/contract2")
    p.add_argument("--cases", default=DEFAULT_CASES)
    p.add_argument("--asr", default="base.en", choices=["base.en", "tiny.en"])
    p.add_argument("--cross-check", choices=["base.en", "tiny.en"])
    p.add_argument("--beam-size", type=int, default=1)
    p.add_argument("--voice", required=True)
    p.add_argument("--caller-voice", default="en-us")
    p.add_argument("--speed", type=int, required=True)
    p.add_argument("--renderer", choices=["spoken", "display"], default="spoken")
    p.add_argument("--locale", default="en-US")
    p.add_argument("--context", type=int, default=1536)
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(func=replay)

    p = agent.add_parser("compare")
    common(p, dataset=False)
    p.add_argument("--run-a", required=True)
    p.add_argument("--run-b", required=True)
    p.set_defaults(func=compare)

    listen = sub.add_parser("listen", help="blinded listening evaluation").add_subparsers(
        dest="listen_command", required=True
    )
    p = listen.add_parser("build")
    p.add_argument("--items", default="datasets/listening/heldout-v1.json")
    p.add_argument("--out", required=True)
    for arm in ("a", "b"):
        p.add_argument(f"--renderer-{arm}", choices=["display", "spoken"], required=True)
        p.add_argument(f"--voice-{arm}", required=True)
        p.add_argument(f"--speed-{arm}", type=int, required=True)
    p.add_argument("--seed", type=int)
    p.set_defaults(func=listen_build)
    p = listen.add_parser("run")
    p.add_argument("--dir", required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--player", help="command; {path} is replaced, else appended")
    p.set_defaults(func=listen_run)
    p = listen.add_parser("summary")
    p.add_argument("--dir", required=True)
    p.set_defaults(func=listen_summary)
