"""Turn one experiment journal into metrics, paired tables and a redacted public export.

Only recorded observations are reported. There are no targets, defaults or placeholders: a value
that was not measured appears as NA or unavailable.

Outputs in the experiment directory:
  report.json, report.md, paired.csv, failures.jsonl      PRIVATE (may contain transcripts)
  public/report.json, public/paired.csv                   ids blinded; no text, paths or speakers
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from callbench.canonical import digest_of, sha256_hex
from callbench.cases2 import CompiledCaseV2
from callbench.p05 import metrics, stats
from callbench.p05.enrollment import Item
from callbench.p05.experiment import ARMS, status
from callbench.p05.journal import P05Error, read_journal
from callbench.speech import wer


def _asr(rows: list[dict[str, Any]], config: dict[str, Any], items: list[Item]) -> dict[str, Any]:
    by_id = {i.item_id: i for i in items}
    for unit, digest in config["labels"].items():
        if unit not in by_id or by_id[unit].label_sha256() != digest:
            raise P05Error(f"labels changed after the run for {unit}; rebuild BOTH arms")
    enrollment = [item.model_dump(mode="json") for item in sorted(items, key=lambda i: i.item_id)]
    if digest_of(enrollment) != config.get("enrollment_digest"):
        raise P05Error("enrollment changed or not frozen; rebuild BOTH arms")
    seen = {r["key"]: r["data"] for r in rows if r["kind"] == "obs"}
    arms: dict[str, list[metrics.AsrObs]] = {}
    for arm in ARMS:
        arms[arm] = []
        for unit in config["units"]:
            item, data = by_id[unit], seen.get(f"{arm}/{unit}")
            arms[arm].append(
                metrics.AsrObs(
                    unit,
                    config["clusters"][unit],
                    data["status"] if data else "missing",
                    item.reference,
                    data["hypothesis"] if data else "",
                    item.silent,
                    tuple(item.slots),
                    data["audio_us"] if data else 0,
                    data["proc_us"] if data else None,
                )
            )
    outcome, word_errors = {}, {}
    for base, cand in zip(arms["baseline"], arms["candidate"], strict=True):
        outcome[base.item_id] = (base.family_id, metrics.item_pass(base), metrics.item_pass(cand))
        if not base.silent:
            values = []
            for o in (base, cand):
                score = wer.score(o.reference, o.hypothesis if o.status == "completed" else "")
                values.append(
                    float(score.wer or 0) if o.status in ("completed", "failed") else None
                )
            word_errors[base.item_id] = (base.family_id, values[0], values[1])
    timing = {
        arm: {
            "cold": stats.distribution(
                [d["proc_us"] for d in seen.values() if d["arm"] == arm and not d["warm"]]
            ),
            "warm": stats.distribution(
                [d["proc_us"] for d in seen.values() if d["arm"] == arm and d["warm"]]
            ),
            "load_us": [r["data"]["cold_load_us"] for r in rows if r["kind"] == "load" and r["key"] == arm],
            "cpu_us_total": sum(d["cpu_us"] for d in seen.values() if d["arm"] == arm),
        }
        for arm in ARMS
    }  # fmt: skip
    failures = []
    for arm in ARMS:
        for o in arms[arm]:
            if metrics.item_pass(o) != 1.0:
                failures.append(
                    {"arm": arm, "id": o.item_id, "status": o.status,
                     "reference": o.reference, "hypothesis": o.hypothesis}
                )  # fmt: skip
    seed = config["seed"]
    return {
        "metrics": {arm: metrics.asr_metrics(arms[arm]) for arm in ARMS},
        "comparisons": {
            "asr_item_pass": stats.paired_summary(outcome, seed),
            "item_wer_difference_lower_is_better": stats.paired_summary(
                word_errors, seed, lower_is_better=True
            ),
        },
        "timing_us": timing,
        "failures": failures,
    }


def _e2e(
    directory: Path, config: dict[str, Any], cases: dict[str, CompiledCaseV2]
) -> dict[str, Any]:
    chosen = {c: cases[c] for c in config["units"]}
    for case_id, case in chosen.items():
        frozen_cases = config["frozen"].get("cases")
        if frozen_cases is not None and frozen_cases.get(case_id) != case.case_sha256:
            raise P05Error(f"case changed after the run: {case_id}")
        if config["frozen"]["labels"].get(case_id) != case.label_sha256:
            raise P05Error(f"labels changed after the run for {case_id}; rebuild BOTH arms")
    arms: dict[str, dict[str, Any]] = {}
    observed = {
        r["key"]: r["data"] for r in read_journal(directory / "journal.jsonl") if r["kind"] == "obs"
    }
    for arm in ARMS:
        db = directory / arm / "runs" / "callbench.db"
        rows = []
        if db.is_file():
            import sqlite3
            from contextlib import closing

            with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
                present = {r[0] for r in conn.execute("SELECT run_id FROM runs")}
            wanted = [
                f"{arm}-{c}"
                for c in chosen
                if f"{arm}-{c}" in present
                and observed.get(f"{arm}/{c}", {}).get("status") == "completed"
            ]
            rows = metrics.read_run(db, wanted)
        arms[arm] = metrics.e2e_metrics(rows, chosen)
        arms[arm]["metrics"] += [*metrics.component_metrics(rows), metrics.turn_latency([])]
    ids = {
        c: (chosen[c].family_id, arms["baseline"]["cases"][c]["success"],
            arms["candidate"]["cases"][c]["success"])
        for c in chosen
    }  # fmt: skip
    failures = [
        {"arm": arm, "id": c, **info}
        for arm in ARMS
        for c, info in arms[arm]["cases"].items()
        if info["success"] != 1.0
    ]
    return {
        "metrics": {arm: arms[arm]["metrics"] for arm in ARMS},
        "by_workflow": {arm: arms[arm]["by_workflow"] for arm in ARMS},
        "safety_claim": {arm: arms[arm]["safety_claim"] for arm in ARMS},
        "comparisons": {"task_success": stats.paired_summary(ids, config["seed"])},
        "timing_us": {
            arm: {
                temperature: stats.distribution(
                    [
                        d["wall_us"]
                        for d in observed.values()
                        if d["arm"] == arm and d["warm"] is (temperature == "warm")
                    ]
                )
                for temperature in ("cold", "warm")
            }
            for arm in ARMS
        },
        "failures": failures,
    }


def _pairs(report: dict[str, Any]) -> list[dict[str, Any]]:
    name, comparison = next(iter(report["comparisons"].items()))
    rows = [
        {"id": i, "comparison": name, "change": "regression"} for i in comparison["regression_ids"]
    ]
    rows += [
        {"id": i, "comparison": name, "change": "improvement"}
        for i in comparison["improvement_ids"]
    ]
    rows += [
        {"id": i, "comparison": name, "change": "missing_arm"} for i in comparison["unpaired_ids"]
    ]
    return sorted(rows, key=lambda r: r["id"])


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, ["id", "comparison", "change"])
        writer.writeheader()
        writer.writerows(rows)


def markdown(report: dict[str, Any]) -> str:
    def show(value: Any) -> str:
        return "NA" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)

    lines = [f"# P05 experiment report ({report['evidence']})", ""]
    lines += [f"State: {report['state']}. Config digest `{report['config_digest'][:16]}`.", ""]
    for arm in ARMS:
        identity = json.dumps(report["arms"][arm], sort_keys=True)
        lines += [f"## {arm}: `{identity}`", "", "| metric | num / den | value | status | failed / invalid / missing |", "|---|---|---|---|---|"]  # fmt: skip
        for m in report["metrics"][arm]:
            lines.append(
                f"| {m['metric']} | {show(m['numerator'])} / {m['denominator']} | {show(m['value'])}"
                f" | {m['status']} | {m['failed']} / {m['invalid']} / {m['missing']} |"
            )
        lines.append("")
    for name, c in report["comparisons"].items():
        iv = c["interval"]
        lines += [
            f"## Paired: {name} (candidate - baseline)",
            "",
            f"Paired {c['paired']} of {c['assigned']}; status {c['status']}.",
            f"Family-weighted difference {show(c['family_weighted_difference'])}, case-weighted"
            f" {show(c['case_weighted_difference'])}, largest family share {show(c['largest_family_share'])}.",
            f"Interval ({iv['families']} families, seed {iv['seed']}): {show(iv['low'])} to {show(iv['high'])}"
            + (f" ({iv['reason']})" if iv["reason"] else ""),
            f"Regressions: {c['regression_ids'] or 'none'}. Improvements: {c['improvement_ids'] or 'none'}."
            f" Missing arm: {c['unpaired_ids'] or 'none'}.",
            "",
        ]
    if report["timing_us"]:
        lines += ["## Wall time per unit (microseconds, nearest-rank)", "", "```", json.dumps(report["timing_us"], indent=1), "```", ""]  # fmt: skip
    if "by_workflow" in report:
        lines += [
            "## Per workflow",
            "",
            "```",
            json.dumps(report["by_workflow"], indent=1),
            "```",
            "",
        ]
    lines += [
        "## Limits",
        "",
        "Batch component timings are not turn latency. No physical speaker or handset was observed.",
        "Intervals cover variation over these families only, not speakers, devices or deployments.",
        "",
    ]
    return "\n".join(lines)


def write_report(
    directory: Path,
    *,
    items: list[Item] | None = None,
    cases: dict[str, CompiledCaseV2] | None = None,
) -> dict[str, Any]:
    rows = read_journal(directory / "journal.jsonl")
    config, state = rows[0]["data"], status(directory)
    if config["experiment"] == "asr":
        if items is None:
            raise P05Error("an ASR report needs the enrollment file")
        body = _asr(rows, config, items)
    else:
        if cases is None:
            raise P05Error("an end-to-end report needs the dataset")
        body = _e2e(directory, config, cases)
    if state["state"] == "complete" and any(
        comparison["unpaired_ids"] for comparison in body["comparisons"].values()
    ):
        state["state"] = "invalid"
    complete: dict[str, Any] = next((r["data"] for r in rows if r["kind"] == "complete"), {})
    report = {
        "evidence": {"fixture": "TEST DOUBLES, not model evidence", "batch": "batch execution"}[
            rows[0]["domain"]
        ],
        "state": state["state"],
        "config_digest": state["config_digest"],
        "arms": config["arms"],
        "reproducibility": {k: v for k, v in config.items() if k not in ("labels", "audio")},
        "reconciliation": state,
        "resources": {
            "harness_peak_rss_kb": complete.get("peak_rss_kb"),
            "llama_server_peak_rss_kb": complete.get("llama_server_peak_rss_kb"),
            "cpu_us_harness": sum(r["data"].get("cpu_us", 0) for r in rows if r["kind"] == "obs"),
            "disk_bytes": sum(f.stat().st_size for f in directory.rglob("*") if f.is_file()),
        },
        **body,
    }
    failures = report.pop("failures")
    (directory / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    (directory / "report.md").write_text(markdown(report), encoding="utf-8")
    (directory / "failures.jsonl").write_text(
        "".join(json.dumps(f, sort_keys=True) + "\n" for f in failures), encoding="utf-8"
    )
    pairs = _pairs(report)
    _write_csv(directory / "paired.csv", pairs)
    _public(directory, report, pairs, config)
    return report


def _public(
    directory: Path, report: dict[str, Any], pairs: list[dict[str, Any]], config: dict[str, Any]
) -> None:
    """Allow-list export: aggregates and blinded ids only."""
    salt = report["config_digest"]

    def blind(x: str) -> str:
        return sha256_hex(f"{salt}:{x}")[:12]

    comparisons = {}
    for name, c in report["comparisons"].items():
        comparisons[name] = {
            **c,
            **{
                k: [blind(i) for i in c[k]]
                for k in ("regression_ids", "improvement_ids", "unpaired_ids")
            },
        }
    public = {
        "evidence": report["evidence"],
        "state": report["state"],
        "config_digest": salt,
        "arms": {
            arm: {k: v for k, v in config["arms"][arm].items() if k in ("model", "digest", "beam_size", "threads", "engine_kind")}
            for arm in ARMS
        },
        "metrics": report["metrics"],
        "comparisons": comparisons,
        "timing_us": report["timing_us"],
    }  # fmt: skip
    out = directory / "public"
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(json.dumps(public, indent=2, sort_keys=True), encoding="utf-8")
    _write_csv(out / "paired.csv", [{**r, "id": blind(r["id"])} for r in pairs])
