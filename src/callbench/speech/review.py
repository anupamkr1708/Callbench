"""Reconcile a completed speech run against its evidence, without opening a writable Store."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from callbench.canonical import digest_of
from callbench.speech import entities, wer


@dataclass
class Counts:
    items: int = 0
    failed: int = 0
    words: int = 0
    errors: int = 0
    expected: int = 0
    correct: int = 0
    silent: int = 0
    false_speech: int = 0

    def report(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "wer": self.errors / self.words if self.words else None,
            "entity_accuracy": self.correct / self.expected if self.expected else None,
            "false_speech_rate": self.false_speech / self.silent if self.silent else None,
        }


def review(db: Path, run: str, models: list[str]) -> dict[str, Any]:
    if not models or len(set(models)) != len(models):
        raise ValueError("supply distinct expected models")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        meta = conn.execute("SELECT * FROM speech_runs WHERE run_id=?", (run,)).fetchone()
        if meta is None or meta["status"] != "complete":
            raise ValueError("missing or unfinished run")
        manifest = json.loads(meta["manifest_json"])
        if digest_of(manifest) != meta["manifest_sha"]:
            raise ValueError("manifest mismatch")
        items = conn.execute(
            "SELECT * FROM speech_items WHERE run_id=? ORDER BY item_id,condition", (run,)
        ).fetchall()
        predictions = conn.execute(
            "SELECT * FROM asr_predictions WHERE run_id=? ORDER BY item_id,condition,model_name",
            (run,),
        ).fetchall()
        scores = {
            (row["scope"], row["metric_id"]): (row["numerator"], row["denominator"])
            for row in conn.execute("SELECT * FROM speech_scores WHERE run_id=?", (run,))
        }
    inputs = [
        {
            "item_id": i["item_id"],
            "condition": i["condition"],
            "asset_id": i["asset_id"],
            "name": i["logical_name"],
            "label_status": i["label_status"],
            "reference": i["reference_text"],
            "entities": json.loads(i["required_entities"]),
        }
        for i in items
    ]
    if (
        not inputs
        or len(inputs) != manifest["items"]
        or digest_of(inputs) != manifest["inputs_sha256"]
    ):
        raise ValueError("frozen inputs differ from the manifest")
    by_key = {(p["item_id"], p["condition"], p["model_name"]): p for p in predictions}
    expected = {(i["item_id"], i["condition"], model) for i in items for model in models}
    if set(by_key) != expected or len(by_key) != len(predictions):
        raise ValueError("prediction matrix mismatch")
    tags = {t["item"] + "." + t["tag"]: t["tag"] for t in manifest["tts"]}
    totals = {name: Counts() for name in models}
    groups: dict[tuple[str, str, str], Counts] = {}
    details = []
    for i in items:
        item, condition = i["item_id"], i["condition"]
        tag = tags.get(item, "no-tts")
        ref = i["reference_text"]
        required = [(k, v) for k, v in json.loads(i["required_entities"])]
        for model in models:
            p = by_key[item, condition, model]
            if p["engine_kind"] != "faster-whisper":
                raise ValueError("non-Whisper predictions cannot enter this review")
            failed = p["status"] == "failed"
            hyp = p["hypothesis_text"]
            if not failed and not isinstance(hyp, str):
                raise ValueError("missing successful transcript")
            alignment = None if failed else wer.score(ref, hyp)
            correct, missing, extra = entities.match_required(required, "" if failed else hyp)
            text_scored = alignment is not None and alignment.status == "ok"
            silent = i["label_status"] == "reviewed_silent"
            generated = bool(silent and alignment and alignment.insertions)
            group = groups.setdefault((model, tag, condition), Counts())
            for target in (totals[model], group):
                target.items += 1
                target.failed += int(failed)
                target.correct += correct
                target.expected += len(required)
                target.silent += int(silent and not failed)
                target.false_speech += int(generated)
                if text_scored and alignment:
                    target.words += alignment.reference_words
                    target.errors += alignment.errors
            details.append(
                {
                    "item": item,
                    "condition": condition,
                    "configuration": tag,
                    "asset": i["asset_id"],
                    "model": model,
                    "status": p["status"],
                    "reference": ref,
                    "hypothesis": hyp,
                    "required_entities": required,
                    "missing": missing,
                    "extra_in_required_kinds": [asdict(e) for e in extra],
                    "false_speech": generated,
                    "word_errors": alignment.errors if text_scored and alignment else None,
                }
            )
    for model, total in totals.items():
        for metric, pair in {
            "wer": (total.errors, total.words),
            "critical_entity_accuracy": (total.correct, total.expected),
            "failed_decodes": (total.failed, total.items),
        }.items():
            if scores.get((f"model:{model}/all", metric)) != pair:
                raise ValueError(f"{model} {metric} disagrees with saved scores")
    return {
        "run": run,
        "inputs_sha256": manifest["inputs_sha256"],
        "overall": {m: t.report() for m, t in totals.items()},
        "groups": [
            {"model": m, "configuration": tag, "condition": c, **v.report()}
            for (m, tag, c), v in sorted(groups.items())
        ],
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args()
    try:
        result = review(args.db, args.run, args.models)
    except (ValueError, sqlite3.Error, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
