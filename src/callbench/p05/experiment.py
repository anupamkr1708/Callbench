"""Paired experiments on identical enrolled inputs. Sequential, one decode at a time.

Order: for each item both arms run back to back; which arm goes first is balanced (half AB, half
BA) and shuffled with a recorded seed, as is item order. The first decode of each arm is marked
cold. Nothing is cached or reused: every timing comes from a fresh execution.

Crash rule: an experiment directory is used ONCE. A journal without a ``complete`` record is an
interrupted run and is refused, not resumed. That is safe refusal, not recovery.

Labels never reach an engine: it receives PCM samples only.
"""

from __future__ import annotations

import os
import platform
import random
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from callbench import crashpoints
from callbench.canonical import digest_of
from callbench.p05.enrollment import Item, validate
from callbench.p05.journal import Journal, P05Error, read_journal
from callbench.speech.asr import AsrEngine, runtime_info
from callbench.speech.audio import pcm_sha256, read_wav

ARMS = ("baseline", "candidate")


def hardware() -> dict[str, Any]:
    def proc(path: str, key: str) -> str:
        try:
            for line in Path(path).read_text().splitlines():
                if line.startswith(key):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
        return "unavailable"

    return {
        "machine": platform.machine(),
        "kernel": platform.release(),
        "cpu": proc("/proc/cpuinfo", "model name"),
        "cpus": os.cpu_count(),
        "affinity": len(os.sched_getaffinity(0)),
        "mem_total": proc("/proc/meminfo", "MemTotal"),
        "swap_total": proc("/proc/meminfo", "SwapTotal"),
        "temperature": "not measured",
    }


def schedule(units: list[str], seed: int) -> list[tuple[str, tuple[str, str]]]:
    """Seeded item order with balanced AB/BA arm order."""
    rng = random.Random(seed)
    order = sorted(units)
    rng.shuffle(order)
    firsts = [ARMS[i % 2] for i in range(len(order))]
    rng.shuffle(firsts)
    return [
        (u, ARMS if f == ARMS[0] else (ARMS[1], ARMS[0]))
        for u, f in zip(order, firsts, strict=True)
    ]


def open_experiment(directory: Path, config: dict[str, Any], domain: str) -> Journal:
    path = directory / "journal.jsonl"
    if path.exists():
        state = status(directory)
        if state["config_digest"] != digest_of(config):
            raise P05Error("stale_config: this directory holds a different configuration")
        if state["state"] == "complete":
            raise P05Error("experiment already complete; results are immutable")
        raise P05Error(
            "interrupted_run: refusing to resume. Evidence is preserved; use a new experiment id"
        )
    journal = Journal(path)
    journal.append("config", "config", domain, {**config, "config_digest": digest_of(config)})
    return journal


def status(directory: Path) -> dict[str, Any]:
    rows = read_journal(directory / "journal.jsonl")
    if not rows or rows[0]["kind"] != "config":
        raise P05Error("journal has no configuration record")
    config = rows[0]["data"]
    observed = {r["key"] for r in rows if r["kind"] == "obs"}
    expected = {f"{arm}/{u}" for u in config["units"] for arm in ARMS}
    frozen = {k: v for k, v in config.items() if k != "config_digest"}
    if config["config_digest"] != digest_of(frozen):
        raise P05Error("configuration digest mismatch")
    if sum(row["kind"] == "obs" for row in rows) != len(observed):
        raise P05Error("duplicate observation")
    if len(expected) != 2 * len(config["units"]) or not expected:
        raise P05Error("invalid experiment enrollment")
    for row in rows:
        if row["domain"] != rows[0]["domain"]:
            raise P05Error("mixed evidence domains")
        if row["kind"] == "obs":
            data = row["data"]
            if data["status"] not in {"completed", "failed", "invalid"}:
                raise P05Error("unknown observation status")
            if row["key"] != f"{data['arm']}/{data['item_id']}" or row["key"] not in expected:
                raise P05Error("observation outside assigned cohort")
    complete = rows[-1]["kind"] == "complete"
    if any(r["kind"] == "complete" for r in rows[:-1]):
        raise P05Error("records after completion")
    if complete and observed != expected:
        raise P05Error("completion without all assigned observations")
    invalid = [r["key"] for r in rows if r["kind"] == "obs" and r["data"]["status"] == "invalid"]
    state = "invalid" if invalid else "complete"
    return {
        "state": state if complete else "interrupted",
        "invalid": invalid,
        "config_digest": config["config_digest"],
        "expected": len(expected),
        "observed": len(observed & expected),
        "missing": sorted(expected - observed),
    }


def run_asr(
    directory: Path,
    items: list[Item],
    manifest: dict[str, Any],
    root: Path,
    split: str,
    seed: int,
    engines: Mapping[str, tuple[AsrEngine, dict[str, Any]]],
    clock_ns: Callable[[], int] = time.monotonic_ns,
    release: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """``engines``: arm -> (unloaded engine, identity). Both are loaded, decodes are serial.

    ``release`` is a verified preregistration block (P06); it is refused for test doubles.
    """
    if set(engines) != set(ARMS):
        raise P05Error("need exactly a baseline and a candidate arm")
    validate(items, manifest, root)
    by_id = {i.item_id: i for i in items}
    units = [r["item_id"] for r in manifest["items"] if r["split"] == split]
    if not units:
        raise P05Error(f"no items in split {split!r}")
    kinds = {engine.engine_kind for engine, _ in engines.values()}
    domain = "fixture" if "test-double" in kinds else "batch"
    identities = {arm: identity for arm, (_, identity) in engines.items()}
    config = {
        "experiment": "asr",
        "manifest_digest": manifest["digest"],
        "clusters": {r["item_id"]: r["component"] for r in manifest["items"]},
        "enrollment_digest": digest_of(
            [item.model_dump(mode="json") for item in sorted(items, key=lambda i: i.item_id)]
        ),
        "split": split,
        "units": sorted(units),
        "labels": {u: by_id[u].label_sha256() for u in units},
        "audio": {u: by_id[u].audio_sha256 for u in units},
        "arms": identities,
        "seed": seed,
        "order": "interleaved, balanced AB/BA per item",
        "concurrency": 1,
        "cache": "none",
        "runtime": runtime_info(),
        "hardware": hardware(),
        "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
    }
    _bind(config, release, domain)
    journal = open_experiment(directory, config, domain)
    for arm in ARMS:
        engine = engines[arm][0]
        started = clock_ns()
        engine.load()
        journal.append("load", arm, domain, {"cold_load_us": (clock_ns() - started) // 1000})
    used: set[str] = set()
    position = 0
    for unit, order in schedule(units, seed):
        pcm = read_wav(root / by_id[unit].audio)
        if pcm_sha256(pcm) != config["audio"][unit]:
            raise P05Error("audio changed between enrollment and decode")
        for place, arm in enumerate(order, 1):
            position += 1
            started, cpu = clock_ns(), time.process_time_ns()
            text, state, error = "", "completed", None
            try:
                text = engines[arm][0].transcribe(pcm).text
            except Exception as exc:  # an agent failure stays in the denominator
                state, error = "failed", type(exc).__name__
            journal.append(
                "obs",
                f"{arm}/{unit}",
                domain,
                {
                    "arm": arm,
                    "item_id": unit,
                    "status": state,
                    "error": error,
                    "hypothesis": text,
                    "proc_us": (clock_ns() - started) // 1000,
                    "cpu_us": (time.process_time_ns() - cpu) // 1000,
                    "audio_us": pcm.n * 1_000_000 // pcm.rate,
                    "sequence": position,
                    "place": place,
                    "warm": arm in used,
                },
            )
            used.add(arm)
            crashpoints.hit("p05.after_obs")
    for arm in ARMS:
        engines[arm][0].unload()
    journal.append("complete", "complete", domain, {"peak_rss_kb": _peak_rss()})
    return status(directory)


def _bind(config: dict[str, Any], release: Mapping[str, Any] | None, domain: str) -> None:
    """Attach a preregistration block; fixture runs can never carry one. Provenance: new in P06."""
    if release is None:
        return
    if domain != "batch":
        raise P05Error("fixture evidence cannot be preregistered for release")
    config["release"] = dict(release)


def _peak_rss() -> int | None:
    from callbench.speech.metrics import hwm_kb

    return hwm_kb()


CaseRunner = Callable[[str, Path, str], None]  # (case_id, arm CB_HOME, run_id)
Sealer = Callable[[Path, str], dict[str, Any]]  # (arm database, run_id) -> seal record


def run_e2e(
    directory: Path,
    case_ids: list[str],
    seed: int,
    arms: Mapping[str, tuple[CaseRunner, dict[str, Any]]],
    frozen: dict[str, Any],
    *,
    real: bool,
    resources: Callable[[], dict[str, Any]] = dict,
    release: Mapping[str, Any] | None = None,
    seal: Sealer | None = None,
) -> dict[str, Any]:
    """Run each case once per arm, in isolated per-arm databases, alternating arm order."""
    if set(arms) != set(ARMS) or not case_ids or len(set(case_ids)) != len(case_ids):
        raise P05Error("need two arms and distinct case ids")
    domain = "batch" if real else "fixture"
    config = {
        "experiment": "e2e",
        "units": sorted(case_ids),
        "arms": {arm: identity for arm, (_, identity) in arms.items()},
        "frozen": frozen,
        "seed": seed,
        "concurrency": 1,
        "cache": "none",
        "timing": "virtual dialogue clock; component wall times only",
        "runtime": runtime_info(),
        "hardware": hardware(),
    }
    if (release is None) != (seal is None):
        raise P05Error("a preregistered run needs both its binding and a sealer")
    _bind(config, release, domain)
    journal = open_experiment(directory, config, domain)
    used: set[str] = set()
    position = 0
    for case_id, order in schedule(case_ids, seed):
        for place, arm in enumerate(order, 1):
            position += 1
            run_id = f"{arm}-{case_id}"
            started, state, error = time.monotonic_ns(), "completed", None
            cpu = time.process_time_ns()
            try:
                arms[arm][0](case_id, directory / arm, run_id)
            except Exception as exc:  # the harness broke: invalid evidence, not an agent failure
                state, error = "invalid", f"{type(exc).__name__}: {str(exc)[:200]}"
            journal.append(
                "obs",
                f"{arm}/{case_id}",
                domain,
                {
                    "arm": arm,
                    "item_id": case_id,
                    "run_id": run_id,
                    "status": state,
                    "error": error,
                    "wall_us": (time.monotonic_ns() - started) // 1000,
                    "cpu_us": (time.process_time_ns() - cpu) // 1000,
                    "sequence": position,
                    "place": place,
                    "warm": arm in used,
                },
            )
            used.add(arm)
            if seal is not None and state == "completed":
                sealed = seal(directory / arm / "runs" / "callbench.db", run_id)
                journal.append("seal", f"{arm}/{case_id}", domain, sealed)
            crashpoints.hit("p05.after_obs")
    journal.append("complete", "complete", domain, {"peak_rss_kb": _peak_rss(), **resources()})
    return status(directory)
