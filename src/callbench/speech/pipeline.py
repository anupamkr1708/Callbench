"""Speech evaluation pipeline: frozen inputs -> sequential ASR -> exact scoring -> honest report.

CLAIMS THIS PIPELINE MAKES: component-level measurements of local ASR/TTS programs on SYNTHETIC speech, on
the machine that ran them. CLAIMS IT DOES NOT MAKE: recognition accuracy on real callers, interactive
latency, or end-to-end agent quality. Component RTF is not conversation latency.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from callbench.canonical import canonical_json, digest_of
from callbench.contracts import StrictModel
from callbench.errors import AssetError, ContractError, SpeechToolError
from callbench.speech import assets, entities, tts, wer
from callbench.speech.asr import (
    AsrEngine,
    params_digest,
    runtime_digest,
    runtime_info,
)
from callbench.speech.audio import (
    Pcm,
    ffmpeg_normalize,
    ffprobe,
    pcm_sha256,
    read_wav,
    stats,
    tool_version,
)
from callbench.speech.degrade import add_noise, digital_silence, telephone_band
from callbench.speech.metrics import Span, aggregate_rtf, hwm_kb, reset_hwm, rss_kb, us
from callbench.storage import Store
from callbench.timeutil import utc_now_iso


class EngineSpec(StrictModel):
    tag: str = Field(pattern=r"^[a-z0-9-]+$")
    engine: Literal["espeak-ng", "flite"]
    voice: str
    speed: int = Field(ge=0, le=450)


class ConditionSpec(StrictModel):
    name: str = Field(pattern=r"^[a-z0-9_]+$")
    telephone: bool = False
    noise_snr_centi_db: int | None = Field(
        default=None, ge=-2000, le=6000
    )  # 2000 = 20.00 dB; ints only
    seed: int | None = None


class EntityLabel(StrictModel):
    kind: Literal["weekday", "relative_day", "time", "money"]
    value: str


class ItemSpec(StrictModel):
    item_id: str = Field(pattern=r"^[a-z0-9-]+$")
    kind: Literal["tts", "silence"] = "tts"
    text: str | None = None
    silence_samples: int | None = Field(default=None, ge=1)
    label_status: Literal["labeled", "missing", "reviewed_silent"] = "labeled"
    reference_text: str | None = None
    required_entities: list[EntityLabel]
    conditions: list[str] | None = None
    engines: list[str] | None = None


class SpeechSpec(StrictModel):
    version: Literal[1]
    note: str = ""
    engines: list[EngineSpec]
    conditions: list[ConditionSpec]
    items: list[ItemSpec]


def load_spec(path: Path) -> SpeechSpec:
    try:
        return SpeechSpec.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise ContractError(f"invalid speech dataset {path}: {exc}") from exc


def _reference(it: ItemSpec) -> str | None:
    if it.label_status == "missing":
        return None
    if it.label_status == "reviewed_silent":
        return ""
    return it.reference_text if it.reference_text is not None else it.text


# ------------------------------------------------------------------ build frozen inputs
def build_frozen_inputs(
    store: Store,
    home: Path,
    run_id: str,
    spec: SpeechSpec,
    *,
    accept_unverified_license: bool = False,
) -> dict[str, Any]:
    if store.query_one("SELECT 1 FROM speech_runs WHERE run_id=?", (run_id,)) is not None:
        raise AssetError(f"speech run {run_id!r} already exists; runs are immutable")
    tools = {
        "ffmpeg": tool_version(["ffmpeg", "-version"]),
        "ffprobe": tool_version(["ffprobe", "-version"]),
        "espeak-ng": tts.espeak_info().version,
        "flite": tts._flite_version(),
    }
    conds = {c.name: c for c in spec.conditions}
    engines = {e.tag: e for e in spec.engines}
    rows: list[dict[str, Any]] = []
    tts_report: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for it in spec.items:
            ref = _reference(it)
            names = it.conditions or list(conds)
            unknown = [n for n in names if n not in conds]
            if unknown:
                raise ContractError(f"item {it.item_id}: unknown conditions {unknown}")
            if it.kind == "silence":
                variants: list[tuple[str, Pcm, dict[str, Any]]] = [
                    (
                        "none",
                        digital_silence(it.silence_samples or 16000),
                        {"kind": "digital_silence", "samples": it.silence_samples},
                    )
                ]
            else:
                if not it.text:
                    raise ContractError(f"item {it.item_id}: tts items need text")
                variants = []
                for tag in it.engines if it.engines is not None else list(engines):
                    e = engines[tag]
                    raw, norm = (
                        Path(tmp) / f"{it.item_id}.{tag}.raw.wav",
                        Path(tmp) / f"{it.item_id}.{tag}.wav",
                    )
                    with Span() as sp:
                        meta = tts.synthesize(
                            e.engine,
                            it.text,
                            raw,
                            voice=e.voice,
                            speed=e.speed or 175,
                            accept_unverified_license=accept_unverified_license,
                        )
                    native = ffprobe(raw)["streams"][0]
                    ffmpeg_normalize(raw, norm)
                    pcm = read_wav(norm)
                    again = Path(tmp) / f"{it.item_id}.{tag}.again.wav"
                    tts.synthesize(
                        e.engine,
                        it.text,
                        again,
                        voice=e.voice,
                        speed=e.speed or 175,
                        accept_unverified_license=accept_unverified_license,
                    )
                    ffmpeg_normalize(again, Path(tmp) / f"{it.item_id}.{tag}.again.n.wav")
                    deterministic = pcm_sha256(
                        read_wav(Path(tmp) / f"{it.item_id}.{tag}.again.n.wav")
                    ) == pcm_sha256(pcm)
                    st = stats(pcm)
                    tts_report.append(
                        {
                            "item": it.item_id,
                            "tag": tag,
                            "engine": e.engine,
                            "native_rate": int(native["sample_rate"]),
                            "synth_wall_us": us(sp.wall_s),
                            "audio_samples": st["samples"],
                            "deterministic": deterministic,
                            "peak": st["peak"],
                            "clipped_samples": st["clipped_samples"],
                            "license_status": meta["license_status"],
                        }
                    )
                    variants.append(
                        (
                            tag,
                            pcm,
                            {
                                "tts": meta,
                                "ffmpeg": tools["ffmpeg"],
                                "native_rate": int(native["sample_rate"]),
                                "normalised_rate": 16000,
                            },
                        )
                    )
            for tag, clean, origin in variants:
                clean_id = assets.register_audio(
                    store, home, clean, {**origin, "condition": "clean-source"}
                )
                for cname in names:
                    c = conds[cname]
                    pcm = clean
                    steps: list[dict[str, Any]] = []
                    if c.telephone:
                        pcm = telephone_band(pcm)
                        steps.append({"telephone_band": {"band_hz": [300, 3400], "mu": 255}})
                    if c.noise_snr_centi_db is not None:
                        pcm, nmeta = add_noise(
                            pcm,
                            c.noise_snr_centi_db / 100.0,
                            int(c.seed if c.seed is not None else 0),
                        )
                        steps.append({"noise": nmeta})
                    aid = assets.register_audio(
                        store,
                        home,
                        pcm,
                        {**origin, "condition": cname, "steps": steps, "parent_asset": clean_id},
                    )
                    item_id = it.item_id if tag == "none" else f"{it.item_id}.{tag}"
                    rows.append(
                        {
                            "item_id": item_id,
                            "condition": cname,
                            "asset_id": aid,
                            "name": f"{item_id}.{cname}",
                            "label_status": it.label_status,
                            "reference": ref,
                            "entities": [[x.kind, x.value] for x in it.required_entities],
                        }
                    )
    manifest = {
        "created_utc": utc_now_iso(),
        "dataset_digest": digest_of(spec.model_dump(mode="json")),
        "tools": tools,
        "tts": tts_report,
        "items": len(rows),
        "assets": len({r["asset_id"] for r in rows}),
        "environment": _environment(),
    }
    with store.transaction():
        store.execute(
            "INSERT INTO speech_runs(run_id, created_utc, manifest_json, manifest_sha, status) VALUES (?,?,?,?, 'running')",
            (run_id, utc_now_iso(), canonical_json(manifest), digest_of(manifest)),
        )
        for r in rows:
            store.execute(
                "INSERT INTO speech_items(run_id, item_id, condition, asset_id, logical_name, label_status, reference_text, required_entities) VALUES (?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    r["item_id"],
                    r["condition"],
                    r["asset_id"],
                    r["name"],
                    r["label_status"],
                    r["reference"],
                    canonical_json(r["entities"]),
                ),
            )
    return manifest


def _environment() -> dict[str, Any]:
    mem = None
    try:
        mem = int(
            next(
                x
                for x in Path("/proc/meminfo").read_text().splitlines()
                if x.startswith("MemTotal")
            ).split()[1]
        )
    except (OSError, StopIteration, ValueError):
        pass
    return {"cpu_count": os.cpu_count(), "mem_total_kb": mem, "runtime": runtime_info()}


# ------------------------------------------------------------------ run ASR
def run_asr(
    store: Store,
    home: Path,
    run_id: str,
    models: Sequence[tuple[str, assets.ModelAsset, AsrEngine]],
    *,
    allow_test_doubles: bool = False,
    use_cache: bool = True,
) -> dict[str, Any]:
    run = store.query_one("SELECT status FROM speech_runs WHERE run_id=?", (run_id,))
    if run is None:
        raise AssetError(f"unknown speech run {run_id!r}")
    items = store.query(
        "SELECT * FROM speech_items WHERE run_id=? ORDER BY item_id, condition", (run_id,)
    )
    summary: dict[str, Any] = {"models": {}}
    pdig, rdig = params_digest(), runtime_digest()
    for name, asset, engine in models:  # strictly sequential: one model in memory at a time
        if engine.engine_kind == "test-double" and not allow_test_doubles:
            raise SpeechToolError(f"engine for {name} is a test double; real evaluation refuses it")
        mdig = assets.register_model(store, asset)
        reset_ok = reset_hwm()
        rss0 = rss_kb()
        with Span() as load_span:
            engine.load()
        load = {
            "cold_load_wall_s": load_span.wall_s,
            "cold_load_cpu_s": load_span.cpu_s,
            "rss_before_kb": rss0,
            "rss_after_load_kb": rss_kb(),
            "hwm_after_load_kb": hwm_kb(),
            "hwm_was_reset": reset_ok,
            "model_bytes": asset.total_bytes,
        }
        fresh = failed = cached = stale = 0
        try:
            for idx, it in enumerate(items):
                pcm = assets.load_audio(store, home, str(it["asset_id"]))  # re-hashed on every read
                use = use_cache and engine.engine_kind != "test-double"
                hit = (
                    assets.cache_lookup(store, str(it["asset_id"]), mdig, pdig, rdig)
                    if use
                    else None
                )
                if use:
                    stale += assets.stale_entries(store, str(it["asset_id"]), pdig, rdig, mdig)
                if hit is not None:
                    cached += 1
                    store.execute(
                        "INSERT INTO asr_predictions(run_id, item_id, condition, model_name, model_asset_digest, status, error_code, hypothesis_text, segments_json, from_cache, engine_kind, cache_key, timing_json) VALUES (?,?,?,?,?, 'ok', NULL, ?,?,1,?,?,?)",
                        (
                            run_id,
                            it["item_id"],
                            it["condition"],
                            name,
                            mdig,
                            hit["hypothesis_text"],
                            hit["segments_json"],
                            engine.engine_kind,
                            hit["cache_key"],
                            hit["timing_json"],
                        ),
                    )
                    continue
                key = assets.cache_key(str(it["asset_id"]), mdig, pdig, rdig)
                try:
                    with Span() as sp:
                        out = engine.transcribe(pcm)
                    timing = {
                        "wall_us": us(sp.wall_s),
                        "cpu_us": us(sp.cpu_s),
                        "samples": pcm.n,
                        "rate": pcm.rate,
                        "first_inference": idx == 0,
                        "consumed_segments": out.consumed_segments,
                        "audio_duration_reported_ms": int(round(out.audio_duration_s * 1000)),
                    }
                    fresh += 1
                    store.execute(
                        "INSERT INTO asr_predictions(run_id, item_id, condition, model_name, model_asset_digest, status, error_code, hypothesis_text, segments_json, from_cache, engine_kind, cache_key, timing_json) VALUES (?,?,?,?,?, 'ok', NULL, ?,?,0,?,?,?)",
                        (
                            run_id,
                            it["item_id"],
                            it["condition"],
                            name,
                            mdig,
                            out.text,
                            canonical_json(out.segments),
                            engine.engine_kind,
                            key,
                            canonical_json(timing),
                        ),
                    )
                    if use:
                        assets.cache_store(
                            store,
                            str(it["asset_id"]),
                            mdig,
                            pdig,
                            rdig,
                            out.text,
                            out.segments,
                            timing,
                        )
                except (
                    Exception
                ) as exc:  # a failed decode is recorded, never dropped and never a zero score
                    failed += 1
                    store.execute(
                        "INSERT INTO asr_predictions(run_id, item_id, condition, model_name, model_asset_digest, status, error_code, hypothesis_text, segments_json, from_cache, engine_kind, cache_key, timing_json) VALUES (?,?,?,?,?, 'failed', ?, NULL, NULL, 0, ?,?,?)",
                        (
                            run_id,
                            it["item_id"],
                            it["condition"],
                            name,
                            mdig,
                            type(exc).__name__,
                            engine.engine_kind,
                            key,
                            canonical_json(
                                {"wall_us": 0, "cpu_us": 0, "samples": pcm.n, "rate": pcm.rate}
                            ),
                        ),
                    )
        finally:
            engine.unload()
        summary["models"][name] = {
            "load": load,
            "fresh": fresh,
            "failed": failed,
            "from_cache": cached,
            "stale_cache_entries_not_reused": stale,
            "model_asset_digest": mdig,
        }
    store.execute("UPDATE speech_runs SET status='complete' WHERE run_id=?", (run_id,))
    return summary


# ------------------------------------------------------------------ scoring
def _row(
    scope: str, metric: str, num: int, den: int, status: str = "ok", **detail: Any
) -> dict[str, Any]:
    return {
        "scope": scope,
        "metric_id": metric,
        "numerator": num,
        "denominator": den,
        "status": status,
        "detail": detail,
    }


def compute_scores(store: Store, run_id: str) -> list[dict[str, Any]]:
    preds = store.query(
        "SELECT p.*, i.label_status, i.reference_text, i.required_entities FROM asr_predictions p JOIN speech_items i ON i.run_id=p.run_id AND i.item_id=p.item_id AND i.condition=p.condition WHERE p.run_id=? ORDER BY p.model_name, p.condition, p.item_id",
        (run_id,),
    )
    groups: dict[str, list[Any]] = {}
    for p in preds:
        for scope in (
            f"model:{p['model_name']}/condition:{p['condition']}",
            f"model:{p['model_name']}/all",
        ):
            groups.setdefault(scope, []).append(p)
    out: list[dict[str, Any]] = []
    for scope, ps in sorted(groups.items()):
        ok = [p for p in ps if p["status"] == "ok"]
        res = [(p, wer.score(p["reference_text"], p["hypothesis_text"] or "")) for p in ok]
        counted = [(p, r) for p, r in res if r.status == "ok"]
        errs = sum(r.errors for _, r in counted)
        refw = sum(r.reference_words for _, r in counted)
        out.append(
            _row(
                scope,
                "wer",
                errs,
                refw,
                "ok" if refw else "na",
                items=len(counted),
                substitutions=sum(r.substitutions for _, r in counted),
                deletions=sum(r.deletions for _, r in counted),
                insertions=sum(r.insertions for _, r in counted),
            )
        )
        out.append(
            _row(
                scope,
                "wer_items_over_100pct",
                sum(1 for _, r in counted if r.exceeds_100pct),
                len(counted),
            )
        )
        out.append(
            _row(
                scope,
                "unlabeled_items",
                sum(1 for p in ps if p["label_status"] == "missing"),
                len(ps),
            )
        )
        out.append(
            _row(
                scope,
                "multiple_optimal_alignments",
                sum(1 for _, r in counted if r.optimal_alignments > 1),
                len(counted),
            )
        )
        silent = [(p, r) for p, r in res if p["label_status"] == "reviewed_silent"]
        out.append(
            _row(
                scope,
                "silence_hallucinated_words",
                sum(r.hallucinated_words for _, r in silent),
                len(silent),
                "ok" if silent else "na",
            )
        )
        out.append(
            _row(
                scope,
                "silence_items_with_empty_output",
                sum(1 for _, r in silent if r.insertions == 0),
                len(silent),
                "ok" if silent else "na",
            )
        )
        exp = cor = spur = 0
        for p, _ in res:
            req = [tuple(x) for x in json.loads(p["required_entities"])]
            if not req:
                continue
            c, _, s = entities.match_required(req, p["hypothesis_text"] or "")
            exp, cor, spur = exp + len(req), cor + c, spur + len(s)
        failed_pred = [p for p in ps if p["status"] == "failed"]
        for p in (
            failed_pred
        ):  # a failed decode makes every required entity of that item MISSING, not skipped
            exp += len(json.loads(p["required_entities"]))
        out.append(
            _row(
                scope,
                "critical_entity_accuracy",
                cor,
                exp,
                "ok" if exp else "na",
                spurious_entities=spur,
            )
        )
        out.append(_row(scope, "failed_decodes", len(failed_pred), len(ps)))
        fresh = [json.loads(p["timing_json"]) for p in ok if not p["from_cache"]]
        warm = [t for t in fresh if not t.get("first_inference")]
        for label, group in (("rtf_all_fresh", fresh), ("rtf_warm", warm)):
            agg = aggregate_rtf(group)
            wall_us, audio_us = agg["wall_us"], agg["audio_us"]
            thr = f"{audio_us / wall_us:.4f}" if wall_us else "n/a"
            out.append(
                _row(
                    scope,
                    label,
                    wall_us,
                    audio_us,
                    "ok" if audio_us else "na",
                    unit="processing_us / audio_us",
                    cpu_us=agg["cpu_us"],
                    throughput_x_realtime=thr,
                    items=agg["items"],
                    note="component RTF; NOT interactive latency",
                )
            )
        out.append(
            _row(
                scope,
                "predictions_from_cache",
                sum(1 for p in ps if p["from_cache"]),
                len(ps),
                note="excluded from every timing metric",
            )
        )
    return out


def persist_scores(store: Store, run_id: str, rows: list[dict[str, Any]]) -> str:
    existing = store.query(
        "SELECT scope, metric_id, numerator, denominator, status FROM speech_scores WHERE run_id=? ORDER BY scope, metric_id",
        (run_id,),
    )
    if existing:
        # timings are measured values stored at first scoring; a rescoring must reproduce every exact count
        want = {
            (r["scope"], r["metric_id"]): (r["numerator"], r["denominator"], r["status"])
            for r in rows
        }
        have = {
            (r["scope"], r["metric_id"]): (r["numerator"], r["denominator"], r["status"])
            for r in existing
        }
        if want != have:
            raise AssetError(
                "scores for this run were already persisted and differ from a recomputation"
            )
        return "unchanged"
    with store.transaction():
        for r in rows:
            store.execute(
                "INSERT INTO speech_scores(run_id, scope, metric_id, numerator, denominator, status, detail_json) VALUES (?,?,?,?,?,?,?)",
                (
                    run_id,
                    r["scope"],
                    r["metric_id"],
                    r["numerator"],
                    r["denominator"],
                    r["status"],
                    canonical_json(r["detail"]),
                ),
            )
    return "persisted"


# ------------------------------------------------------------------ report
NON_CLAIMS = [
    "Audio is SYNTHETIC (eSpeak NG / Flite) plus simulated channel effects. It is not real caller speech, so these numbers are not recognition accuracy on real callers.",
    "RTF values are per-component measurements on this machine. They are NOT interactive conversation latency.",
    "Telephone-band and noise conditions are simulations of a narrow-band codec path and additive white noise, not measurements of a real network.",
    "Flite voice licences are unverified from installed artifacts; eSpeak NG output is used as test input only. This is a record of evidence, not legal advice.",
]


def render_report(
    store: Store, run_id: str, *, allow_synthetic: bool = False
) -> tuple[dict[str, Any], str]:
    run = store.query_one("SELECT manifest_json FROM speech_runs WHERE run_id=?", (run_id,))
    if run is None:
        raise AssetError(f"unknown speech run {run_id!r}")
    kinds = {
        str(r["engine_kind"])
        for r in store.query(
            "SELECT DISTINCT engine_kind FROM asr_predictions WHERE run_id=?", (run_id,)
        )
    }
    if "test-double" in kinds and not allow_synthetic:
        raise SpeechToolError(
            "this run contains test-double predictions; refusing to render a real report"
        )
    manifest = json.loads(run["manifest_json"])
    scores = store.query(
        "SELECT * FROM speech_scores WHERE run_id=? ORDER BY scope, metric_id", (run_id,)
    )
    data: dict[str, Any] = {
        "run_id": run_id,
        "non_claims": NON_CLAIMS,
        "manifest": manifest,
        "engine_kinds": sorted(kinds),
        "scores": [
            {k: r[k] for k in ("scope", "metric_id", "numerator", "denominator", "status")}
            | {"detail": json.loads(r["detail_json"])}
            for r in scores
        ],
    }
    md = [f"# Speech evaluation `{run_id}`", ""]
    if "test-double" in kinds:
        md += ["> **SYNTHETIC PREDICTIONS (test doubles). Not a real evaluation.**", ""]
    if not kinds:
        md += ["> **No ASR predictions exist for this run: no model was executed.**", ""]
    md += [
        "## What this does and does not show",
        *[f"- {c}" for c in NON_CLAIMS],
        "",
        "## TTS component checks (measured)",
        "",
        "| item | engine | native Hz | synth RTF | deterministic | clipped samples |",
        "|---|---|---|---|---|---|",
    ]
    for t in manifest["tts"]:
        md.append(
            f"| {t['item']} | {t['engine']} | {t['native_rate']} | {float(Fraction(t['synth_wall_us'] * 16000, t['audio_samples'] * 1_000_000)):.4f} | {t['deterministic']} | {t['clipped_samples']} |"
        )
    scopes = sorted({r["scope"] for r in scores})
    for sc in scopes:
        md += [
            "",
            f"## {sc}",
            "",
            "| metric | value | numerator/denominator | status |",
            "|---|---|---|---|",
        ]
        for r in (x for x in scores if x["scope"] == sc):
            d = r["denominator"]
            value = f"{float(Fraction(r['numerator'], d)):.4f}" if d else "n/a"
            md.append(f"| {r['metric_id']} | {value} | {r['numerator']}/{d} | {r['status']} |")
    return data, "\n".join(md) + "\n"
