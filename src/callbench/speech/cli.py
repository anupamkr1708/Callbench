"""`cb speech ...` commands. Imported lazily so the base install needs no audio dependencies."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from callbench.errors import CallBenchError, ModelAssetError, SpeechToolError

DEFAULT_SPEC = "datasets/speech/smoke.json"
DEFAULT_LOCK = "models/models.lock.json"
DEFAULT_ROOT = "models"
KNOWN_MODELS = {
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "base.en": "Systran/faster-whisper-base.en",
}


def fetch_model(name: str, root: Path, revision: str | None) -> dict[str, Any]:
    """Download an approved Faster-Whisper model at a PINNED commit and describe every file it contains."""
    from callbench.speech.assets import scan_model_dir
    from callbench.timeutil import utc_now_iso

    if name not in KNOWN_MODELS:
        raise ModelAssetError(
            f"{name!r} is not an approved model; approved: {sorted(KNOWN_MODELS)}"
        )
    try:
        from huggingface_hub import HfApi, snapshot_download

        repo = KNOWN_MODELS[name]
        info: Any = HfApi().model_info(repo, revision=revision, files_metadata=True)
        sha = str(info.sha)
        dest = root / name
        card = getattr(info, "card_data", None)
        licence = str(getattr(card, "license", None) or "unknown").lower()
        if licence != "mit" or not re.fullmatch("[a-f0-9]{40}", sha):
            raise ModelAssetError(
                f"{repo}: expected MIT metadata and immutable revision, got {licence}, {sha}"
            )
        required = {"model.bin", "tokenizer.json", "config.json"}
        files: dict[str, Any] = {
            f.rfilename: f.size
            for f in (info.siblings or [])
            if f.rfilename in required | {"preprocessor_config.json"}
            or f.rfilename.startswith("vocabulary.")
        }
        if not required <= files.keys() or not any(k.startswith("vocabulary.") for k in files):
            raise ModelAssetError(f"{repo}: incomplete model inventory")
        if any(not isinstance(size, int) or size <= 0 for size in files.values()):
            raise ModelAssetError("missing model file sizes")
        if dest.exists() and any(dest.iterdir()):
            raise ModelAssetError(
                "model directory occupied; verify existing lock or use a fresh root"
            )
        print(
            f"{repo}@{sha} {licence} {sum(int(n) for n in files.values() if n is not None)} bytes -> {dest}",
            file=sys.stderr,
            flush=True,
        )
        snapshot_download(
            repo_id=repo,
            revision=sha,
            local_dir=str(dest),
            allow_patterns=[
                "config.json",
                "model.bin",
                "tokenizer.json",
                "vocabulary.*",
                "preprocessor_config.json",
            ],
        )
        found = scan_model_dir(dest)
        if {key: meta["size"] for key, meta in found.items()} != files:
            raise ModelAssetError("downloaded inventory does not match the pinned revision")
    except ModelAssetError:
        raise
    except Exception as exc:
        raise SpeechToolError(
            f"could not download {name}: {type(exc).__name__}: {str(exc)[:200]}. This needs network access to huggingface.co."
        ) from exc
    return {
        "name": name,
        "repo": repo,
        "revision": sha,
        "compute_type": "int8",
        "license": licence,
        "files": found,
        "source": f"https://huggingface.co/{repo}/tree/{sha}",
        "runtime": "faster-whisper CPU int8",
        "fetched_utc": utc_now_iso(),
    }


def _lock_entry(lock: dict[str, Any], name: str) -> dict[str, Any]:
    entry = lock["models"].get(name)
    if entry is None:
        raise ModelAssetError(f"model {name!r} is not in the lock file")
    if name not in KNOWN_MODELS or entry.get("name") != name:
        raise ModelAssetError("model name does not match its lock")
    if str(entry.get("license", "")).lower() != "mit":
        raise ModelAssetError("model license must be MIT for this inventory")
    return dict(entry)


def register(
    sub: Any,
    common: Callable[..., None],
    store_fn: Callable[[Any], Any],
    home_fn: Callable[[Any], Path],
    emit: Callable[[Any], None],
) -> None:
    sp = sub.add_parser(
        "speech",
        help="P03 speech pipeline (needs: pip install '.[speech]', ffmpeg, espeak-ng, flite)",
    )
    ss = sp.add_subparsers(dest="speech_command", required=True)

    def doctor(a: argparse.Namespace) -> int:
        from callbench.speech import tts
        from callbench.speech.asr import runtime_info
        from callbench.speech.audio import tool_version

        report: dict[str, Any] = {"runtime": runtime_info(), "tools": {}, "models": {}}
        for name, argv in (
            ("ffmpeg", ["ffmpeg", "-version"]),
            ("ffprobe", ["ffprobe", "-version"]),
            ("espeak-ng", ["espeak-ng", "--version"]),
            ("flite", ["flite", "--version"]),
        ):
            try:
                report["tools"][name] = {
                    "available": shutil.which(argv[0]) is not None,
                    "version": tool_version(argv) if shutil.which(argv[0]) else None,
                }
            except CallBenchError as exc:
                report["tools"][name] = {"available": False, "error": exc.message}
        report["licenses"] = {
            "espeak-ng": tts.espeak_info().license_status,
            "flite": tts.flite_info().license_status,
        }
        lock_path = Path(a.lock)
        if lock_path.is_file():
            from callbench.speech.assets import load_lock, verify_model

            lock = load_lock(lock_path)
            for name in KNOWN_MODELS:
                try:
                    verify_model(Path(a.model_root) / name, _lock_entry(lock, name))
                    report["models"][name] = {
                        "verified": True,
                        "revision": lock["models"][name]["revision"],
                    }
                except CallBenchError as exc:
                    report["models"][name] = {"verified": False, "reason": exc.message}
        else:
            report["models"] = {
                "verified": False,
                "reason": f"no lock file at {lock_path}; run `cb speech fetch-models`",
            }
        emit(report)
        return 0

    def recording(a: argparse.Namespace) -> int:
        from callbench.speech.inventory import import_recording

        store = store_fn(a)
        try:
            emit(import_recording(store, home_fn(a), a.run_id, a.audio, a.transcript, a.entities))
            return 0
        finally:
            store.close()

    def verify_audio(a: argparse.Namespace) -> int:
        from callbench.speech.inventory import verify_inputs

        store = store_fn(a)
        try:
            emit(verify_inputs(store, home_fn(a), a.run_id))
            return 0
        finally:
            store.close()

    def build(a: argparse.Namespace) -> int:
        from callbench.speech.pipeline import build_frozen_inputs, load_spec

        store = store_fn(a)
        try:
            m = build_frozen_inputs(
                store,
                home_fn(a),
                a.run_id,
                load_spec(Path(a.spec)),
                accept_unverified_license=a.accept_unverified_flite_license,
            )
            emit(
                {
                    "run_id": a.run_id,
                    "items": m["items"],
                    "assets": m["assets"],
                    "tools": m["tools"],
                    "all_tts_deterministic": all(t["deterministic"] for t in m["tts"]),
                }
            )
            return 0
        finally:
            store.close()

    def asr(a: argparse.Namespace) -> int:
        from callbench.speech.asr import FasterWhisperEngine
        from callbench.speech.assets import load_lock, verify_model
        from callbench.speech.inventory import verify_inputs
        from callbench.speech.pipeline import run_asr

        lock = load_lock(Path(a.lock))
        models = []
        for name in a.models.split(","):
            d = Path(a.model_root) / name
            entry = _lock_entry(lock, name)
            asset = verify_model(d, entry)
            if "repo" in entry and (
                entry["repo"] != KNOWN_MODELS[name]
                or not re.fullmatch("[a-f0-9]{40}", asset.revision)
                or not {"model.bin", "config.json", "tokenizer.json"} <= asset.files.keys()
            ):
                raise ModelAssetError("invalid pinned model provenance or incomplete inventory")
            models.append(
                (
                    name,
                    asset,
                    FasterWhisperEngine(asset, d, cpu_threads=a.cpu_threads, beam_size=a.beam_size),
                )
            )
        store = store_fn(a)
        try:
            verify_inputs(store, home_fn(a), a.run_id)
            emit(run_asr(store, home_fn(a), a.run_id, models, use_cache=not a.no_cache))
            return 0
        finally:
            store.close()

    def score(a: argparse.Namespace) -> int:
        from callbench.speech.inventory import verify_inputs
        from callbench.speech.pipeline import compute_scores, persist_scores

        store = store_fn(a)
        try:
            verify_inputs(store, home_fn(a), a.run_id)
            rows = compute_scores(store, a.run_id)
            emit(
                {
                    "run_id": a.run_id,
                    "scores": persist_scores(store, a.run_id, rows),
                    "rows": len(rows),
                }
            )
            return 0
        finally:
            store.close()

    def report(a: argparse.Namespace) -> int:
        from callbench.speech.inventory import verify_inputs
        from callbench.speech.pipeline import render_report

        store = store_fn(a)
        try:
            verify_inputs(store, home_fn(a), a.run_id)
            data, md = render_report(store, a.run_id)
            out = Path(a.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{a.run_id}.json").write_text(
                json.dumps(data, indent=2, sort_keys=True), encoding="utf-8"
            )
            (out / f"{a.run_id}.md").write_text(md, encoding="utf-8")
            emit({"written": [str(out / f"{a.run_id}.json"), str(out / f"{a.run_id}.md")]})
            return 0
        finally:
            store.close()

    def fetch(a: argparse.Namespace) -> int:
        from callbench.speech.assets import load_lock, verify_model

        root, lock_path = Path(a.model_root), Path(a.lock)
        lock: dict[str, Any] = (
            load_lock(lock_path) if lock_path.is_file() else {"version": 1, "models": {}}
        )
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        for name in a.names.split(","):
            if name in lock["models"]:
                entry = _lock_entry(lock, name)
                if a.revision and entry["revision"] != a.revision:
                    raise ModelAssetError("revision changed; use a new model root and lock")
                verify_model(root / name, entry)
                continue
            lock["models"][name] = fetch_model(name, root, a.revision)
            temp = lock_path.with_suffix(".tmp")
            temp.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            temp.replace(lock_path)
        emit(
            {
                "lock": str(lock_path),
                "models": {
                    k: {
                        "revision": v["revision"],
                        "files": len(v["files"]),
                        "license": v["license"],
                    }
                    for k, v in lock["models"].items()
                },
            }
        )
        return 0

    def verify(a: argparse.Namespace) -> int:
        from callbench.speech.assets import load_lock, verify_model

        lock = load_lock(Path(a.lock))
        out = {}
        for name in a.names.split(","):
            asset = verify_model(Path(a.model_root) / name, _lock_entry(lock, name))
            out[name] = {
                "ok": True,
                "digest": asset.digest,
                "bytes": asset.total_bytes,
                "revision": asset.revision,
            }
        emit(out)
        return 0

    def add(
        name: str, fn: Callable[[argparse.Namespace], int], helptext: str
    ) -> argparse.ArgumentParser:
        p: argparse.ArgumentParser = ss.add_parser(name, help=helptext)
        common(p, dataset=False)
        p.add_argument("--lock", default=DEFAULT_LOCK)
        p.add_argument("--model-root", default=DEFAULT_ROOT)
        p.set_defaults(func=fn)
        return p

    p = add("import-recording", recording, "import an authorized local recording and human labels")
    p.add_argument("--run-id", required=True)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--transcript", type=Path, required=True)
    p.add_argument("--entities", type=Path)
    p = add("verify-assets", verify_audio, "verify frozen audio and reference bindings")
    p.add_argument("--run-id", required=True)
    add("doctor", doctor, "check tools, libraries, licences and verified models")
    p = add("build", build, "synthesise, normalise, degrade and FREEZE evaluation audio")
    p.add_argument("--run-id", required=True)
    p.add_argument("--spec", default=DEFAULT_SPEC)
    p.add_argument(
        "--accept-unverified-flite-license",
        action="store_true",
        help="required to use Flite voices",
    )
    p = add("asr", asr, "run verified Faster-Whisper models one after another (INT8, CPU)")
    p.add_argument("--run-id", required=True)
    p.add_argument("--models", default="tiny.en,base.en")
    p.add_argument("--cpu-threads", type=int, default=0)
    p.add_argument(
        "--beam-size", type=int, default=5, help="explicit beam width (roadmap 1, legacy 5)"
    )
    p.add_argument("--no-cache", action="store_true")
    p = add("score", score, "compute exact WER / entity / timing metrics")
    p.add_argument("--run-id", required=True)
    p = add("report", report, "write JSON + Markdown report")
    p.add_argument("--run-id", required=True)
    p.add_argument("--out-dir", default="reports")
    p = add("fetch-models", fetch, "download approved models at a pinned commit and write the lock")
    p.add_argument("--names", default="tiny.en,base.en")
    p.add_argument(
        "--revision",
        default=None,
        help="pin a specific commit; default resolves the current main and records it",
    )
    p = add("verify-models", verify, "re-hash model files against the lock")
    p.add_argument("--names", default="tiny.en,base.en")
