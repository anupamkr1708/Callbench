"""``cb p05`` commands. Nothing here uses the network."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from callbench.canonical import digest_of
from callbench.p05 import annotate, enrollment, experiment, pilot, report, trace
from callbench.p05.clocks import RealClock
from callbench.p05.identities import asr_identity, e2e_identity
from callbench.p05.journal import P05Error
from callbench.p05.paced import NullOutput, PipeOutput

if TYPE_CHECKING:
    from callbench.release.binding import PreparedRun


def register(sub: Any, home_fn: Callable[[Any], Path], emit: Callable[[Any], None]) -> None:
    root = sub.add_parser("p05", help="paced playback, datasets and paired comparisons")
    commands = root.add_subparsers(dest="p05_command", required=True)

    def command(
        name: str, func: Callable[[argparse.Namespace], int], help_text: str, *flags: str
    ) -> Any:
        p = commands.add_parser(name, help=help_text)
        p.add_argument("--home", help="CB_HOME override")
        for flag in flags:
            p.add_argument(flag, required=True)
        p.set_defaults(func=func)
        return p

    def exp_dir(a: argparse.Namespace) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", a.exp_id):
            raise P05Error("invalid experiment id")
        return home_fn(a) / "p05" / str(a.exp_id)

    def templates(a: argparse.Namespace) -> int:
        emit({"written": pilot.templates(Path(a.out)), "dir": a.out})
        return 0

    def pilot_build(a: argparse.Namespace) -> int:
        emit({"enrollment": str(pilot.build(Path(a.spec), Path(a.root)))})
        return 0

    def split(a: argparse.Namespace) -> int:
        items = enrollment.load_items(Path(a.enrollment))
        manifest = enrollment.build_manifest(items, a.seed, speaker_disjoint=a.speaker_disjoint)
        with open(a.out, "x", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=1)
        emit({"digest": manifest["digest"], "counts": manifest["counts"]})
        return 0

    def check(a: argparse.Namespace) -> int:
        items = enrollment.load_items(Path(a.enrollment))
        manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
        emit(enrollment.validate(items, manifest, Path(a.enrollment).parent))
        return 0

    def second_review(a: argparse.Namespace) -> int:
        result = enrollment.disagreements(
            enrollment.load_items(Path(a.first)), enrollment.load_items(Path(a.second))
        )
        emit(result)
        return int(bool(result["disagree"] or result["only_first"] or result["only_second"]))

    def paced_trace(a: argparse.Namespace) -> int:
        output = PipeOutput(a.player) if a.player else NullOutput()
        result = trace.run_trace(exp_dir(a), Path(a.dataset), RealClock(), output)
        emit(
            {
                "dir": str(exp_dir(a)),
                "evidence": result["evidence"],
                "output": result["output"],
                "heard_before_cancel": result["interrupted"]["credited"],
                "hostile_reports": result["hostile_reports"],
                "timing_ns": result["timing_ns"],
                "contract_task_success": result["contract_replay"]["scores"].get("task_success"),
            }
        )
        return int(result["contract_replay"]["scores"].get("task_success") != "pass")

    def preregister(
        a: argparse.Namespace,
        *,
        subject: str,
        arms: dict[str, Any],
        unit_ids: list[str],
        split: str | None,
        frozen: dict[str, str],
        notice_samples: dict[str, int],
    ) -> PreparedRun:
        """Verify a run against its external approval before anything executes (P06)."""
        from callbench.release.binding import prepare
        from callbench.release.trust import TrustStore, trust_dir

        return prepare(
            trust=TrustStore(trust_dir(a), outside=[home_fn(a)]),
            approval_id=a.approval,
            repetition=a.repetition,
            experiment_id=a.exp_id,
            subject=subject,
            arms=arms,
            unit_ids=unit_ids,
            split=split,
            seed=a.seed,
            hardware=experiment.hardware(),
            frozen=frozen,
            notice_samples=notice_samples,
        )

    def bench_asr(a: argparse.Namespace) -> int:
        from callbench.speech.asr import FasterWhisperEngine
        from callbench.speech.assets import load_lock, verify_model
        from callbench.speech.cli import _lock_entry

        data = Path(a.enrollment)
        items = enrollment.load_items(data)
        manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
        lock = load_lock(Path(a.asr_lock))
        engines = {}
        for arm, name in (("baseline", a.baseline), ("candidate", a.candidate)):
            folder = Path(a.asr_root) / name
            asset = verify_model(folder, _lock_entry(lock, name))
            engine = FasterWhisperEngine(
                asset, folder, cpu_threads=a.threads, beam_size=a.beam_size
            )
            identity = asr_identity(
                name, asset.digest, engine.engine_kind, a.beam_size, a.threads, folder
            )
            engines[arm] = (engine, identity)
        directory = exp_dir(a)
        prepared = None
        if a.approval:
            enrollment.validate(items, manifest, data.parent)  # fail before claiming the slot
            prepared = preregister(
                a,
                subject="asr",
                arms={arm: identity for arm, (_, identity) in engines.items()},
                unit_ids=[r["item_id"] for r in manifest["items"] if r["split"] == a.split],
                split=a.split,
                frozen={},
                notice_samples={},
            )
        experiment.run_asr(
            directory,
            items,
            manifest,
            data.parent,
            a.split,
            a.seed,
            engines,
            release=prepared.binding if prepared else None,
        )
        if prepared:
            prepared.finish(directory / "journal.jsonl")
        result = report.write_report(directory, items=items)
        emit({"dir": str(directory), "comparisons": result["comparisons"]})
        return 0 if result["state"] == "complete" else 3

    def bench_e2e(a: argparse.Namespace) -> int:
        from callbench.agent import assets
        from callbench.agent.planner import LlamaServerPlanner, llama_server, peak_rss_kb
        from callbench.agent.replay import Stack, policy_for_voice, run_agent
        from callbench.cases2 import load_dataset_v2
        from callbench.release.binding import seal_unit
        from callbench.speech.asr import FasterWhisperEngine
        from callbench.speech.assets import load_lock, verify_model
        from callbench.speech.cli import _lock_entry
        from callbench.speech.voice import EspeakVoice
        from callbench.storage import Store
        from callbench.workflow_policy import load_workflow_policy

        cases = load_dataset_v2(a.dataset)
        ids = [c.strip() for c in a.cases.split(",") if c.strip()]
        unknown = sorted(set(ids) - set(cases))
        if unknown:
            raise P05Error(f"unknown case ids: {unknown}")
        policy, policy_sha = load_workflow_policy()
        model = assets.verify_planner_model(
            Path(a.model_root), Path(a.model_root) / "planner.lock.json"
        )
        lock = load_lock(Path(a.asr_lock))
        directory = exp_dir(a)
        if (directory / "journal.jsonl").exists():
            # Refuse BEFORE the server starts: it would truncate the earlier server log.
            state = experiment.status(directory)["state"]
            raise P05Error(f"experiment already {state}; choose a new experiment id")
        directory.mkdir(parents=True, exist_ok=True)
        engines, identities = {}, {}
        for arm, name in (("baseline", a.baseline), ("candidate", a.candidate)):
            folder = Path(a.asr_root) / name
            asset = verify_model(folder, _lock_entry(lock, name))
            engines[arm] = FasterWhisperEngine(asset, folder, cpu_threads=a.threads, beam_size=1)
            identities[arm] = e2e_identity(name, asset.digest, engines[arm].engine_kind, a.threads)
        frozen = {
            "labels": {c: cases[c].label_sha256 for c in ids},
            "cases": {c: cases[c].case_sha256 for c in ids},
            "planner_sha256": model["sha256"],
            "server_sha256": assets.file_sha256(Path(a.llama_server)),
            "workflow_policy_sha256": policy_sha,
            "voice": [a.voice, a.speed],
            "context": 1536,
        }
        voice = EspeakVoice(a.voice, a.speed)
        frozen["tts_sha256"] = digest_of(voice.config)
        prepared, seal = None, None
        if a.approval:
            timed = policy_for_voice(policy, voice)
            prepared = preregister(
                a,
                subject="e2e",
                arms=identities,
                unit_ids=ids,
                split=None,
                frozen={
                    "planner_sha256": model["sha256"],
                    "server_sha256": str(frozen["server_sha256"]),
                    "workflow_policy_sha256": policy_sha,
                    "tts_sha256": str(frozen["tts_sha256"]),
                    "voice": a.voice,
                    "speed": str(a.speed),
                    "context": "1536",
                },
                notice_samples={
                    f"{did}@{ver}": d.virtual_samples
                    for did, versions in timed.disclosure.items()
                    for ver, d in versions.items()
                },
            )
            seal = seal_unit
        with llama_server(
            Path(a.llama_server), Path(model["path"]), directory / "llama-server.log",
            context=1536, threads=a.threads,
        ) as (url, pid):  # fmt: skip
            planner = LlamaServerPlanner(url, context=1536, threads=a.threads)
            for engine in engines.values():
                engine.load()

            def runner(arm: str) -> experiment.CaseRunner:
                def run(case_id: str, home: Path, run_id: str) -> None:
                    store = Store(home / "runs" / "callbench.db")
                    try:
                        stack = Stack(planner, engines[arm], voice, voice)
                        result = run_agent(
                            store, run_id, cases, [case_id], policy, stack,
                            home / "audio" / run_id, real=True,
                            config={"model_hashes": {"asr": identities[arm]["digest"],
                                                     "planner": model["sha256"]}},
                        )  # fmt: skip
                        case_result = result["cases"][case_id]
                        scores = case_result["scores"]
                        if (
                            case_result["status"] == "harness_error"
                            or "error" in scores.values()
                            or scores.get("task_success") not in ("pass", "fail")
                        ):
                            raise P05Error(f"invalid replay evidence for {case_id}")
                    finally:
                        store.close()

                return run

            experiment.run_e2e(
                directory, ids, a.seed,
                {arm: (runner(arm), identities[arm]) for arm in engines}, frozen, real=True,
                resources=lambda: {"llama_server_peak_rss_kb": peak_rss_kb(pid)},
                release=prepared.binding if prepared else None, seal=seal,
            )  # fmt: skip
        if prepared:
            prepared.finish(directory / "journal.jsonl")
        result = report.write_report(directory, cases=cases)
        emit({"dir": str(directory), "comparisons": result["comparisons"]})
        return 0 if result["state"] == "complete" else 3

    def make_report(a: argparse.Namespace) -> int:
        from callbench.cases2 import load_dataset_v2

        directory = exp_dir(a)
        items = enrollment.load_items(Path(a.enrollment)) if a.enrollment else None
        cases = None if items else load_dataset_v2(a.dataset)
        result = report.write_report(directory, items=items, cases=cases)
        emit(
            {
                "dir": str(directory),
                "state": result["state"],
                "report": str(directory / "report.md"),
            }
        )
        return 0 if result["state"] == "complete" else 3

    def show_status(a: argparse.Namespace) -> int:
        state = experiment.status(exp_dir(a))
        emit(state)
        return 0 if state["state"] == "complete" else 3

    def label(a: argparse.Namespace) -> int:
        data = Path(a.enrollment)
        items = {i.item_id: i for i in enrollment.load_items(data)}
        manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
        enrollment.validate(list(items.values()), manifest, data.parent)
        rows = sorted(manifest["items"], key=lambda r: r["blind_id"])
        # Play copies named by blind id: a printed path must not reveal the item.
        blind = data.parent / "blind"
        blind.mkdir(exist_ok=True)
        trials = []
        for row in rows:
            clip = blind / f"{row['blind_id']}.wav"
            shutil.copyfile(data.parent / items[row["item_id"]].audio, clip)
            trials.append((row["blind_id"], clip))
        out = annotate.label_session(
            trials, data.parent, a.reviewer, a.session, input, annotate.player(a.player, input)
        )
        emit({"responses": str(out)})
        return 0

    def review(a: argparse.Namespace) -> int:
        out = annotate.review_session(
            Path(a.dir), a.reviewer, a.session, input, annotate.player(a.player, input)
        )
        emit({"responses": str(out)})
        return 0

    def review_summary(a: argparse.Namespace) -> int:
        emit(annotate.summarize_reviews(Path(a.dir)))
        return 0

    command("templates", templates, "write blank enrollment and exclusion forms", "--out")
    command("pilot-build", pilot_build, "synthesise the authored pilot set", "--spec", "--root")
    p = command("split", split, "build a deterministic split manifest", "--enrollment", "--out")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--speaker-disjoint", action="store_true")
    command("validate", check, "check checksums, labels and leakage", "--enrollment", "--manifest")
    command("second-review", second_review, "list label disagreements", "--first", "--second")
    p = command("paced-trace", paced_trace, "timed interrupt-and-replay trace", "--exp-id")
    p.add_argument("--dataset", default="datasets/contract2")
    p.add_argument("--player", help="raw PCM16 16 kHz mono player reading stdin")
    for name, func, help_text, extra in (
        ("bench-asr", bench_asr, "paired ASR-only experiment", ("--enrollment", "--manifest")),
        (
            "bench-e2e",
            bench_e2e,
            "paired end-to-end experiment",
            ("--llama-server", "--model-root"),
        ),
    ):
        p = command(name, func, help_text, "--exp-id", "--asr-root", "--asr-lock", *extra)
        p.add_argument("--baseline", default="base.en", choices=["base.en", "tiny.en"])
        p.add_argument("--candidate", default="tiny.en", choices=["base.en", "tiny.en"])
        p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--approval", help="preregistered release run: external approval id")
        p.add_argument("--repetition", type=int, default=0)
        p.add_argument("--trust", help="external trust directory (default: CB_TRUST)")
        if name == "bench-asr":
            p.add_argument("--split", required=True)
            p.add_argument("--beam-size", type=int, default=1)
        else:
            p.add_argument("--dataset", default="datasets/contract2")
            p.add_argument("--cases", default="v2-c01,v2-c02,v2-q01")
            p.add_argument("--voice", default="en-us")
            p.add_argument("--speed", type=int, default=175)
    p = command("report", make_report, "rebuild a report from recorded evidence", "--exp-id")
    p.add_argument("--enrollment", help="for ASR experiments")
    p.add_argument("--dataset", default="datasets/contract2")
    command("status", show_status, "reconcile expected and observed pairs", "--exp-id")
    p = command("label", label, "blind reference transcription", "--enrollment", "--manifest", "--reviewer", "--session")  # fmt: skip
    p.add_argument("--player")
    p = command("review", review, "confirmed listening review of a campaign", "--dir", "--reviewer", "--session")  # fmt: skip
    p.add_argument("--player")
    command("review-summary", review_summary, "raw counts with exclusions", "--dir")
