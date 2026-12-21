"""Offline comparison of entity notation rules. No writes or runtime action authority."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import unicodedata
from dataclasses import asdict
from pathlib import Path
from typing import Any

from callbench.speech import entities
from callbench.speech.review import review

VERSION = "entity-grammar-2-notation"
# Explicit daypart is mandatory. Never infer one from a reference, clock or locale.
_TIME = re.compile(
    r"(?<![\w$\u00a3\u20ac\u00a5\u20b9:+\-])(?<!\d[.,])"
    r"(?P<h>0?[1-9]|1[0-2])(?:(?P<sep>[.:]?)(?P<m>[0-5][0-9]))?"
    r"[ \t]*(?:(?P<mer>[ap])\.?[ \t]*m\b(?!\.\w)|"
    r"(?P<day>in[ \t]+the[ \t]+(?:morning|afternoon|evening))\b)",
    re.IGNORECASE | re.ASCII,
)
# Exact uppercase ISO codes separated uniformly by periods or hyphens.
_CODE = re.compile(r"(?<![\w.-])([A-Z])([.-])([A-Z])\2([A-Z])\b(?![.-]\w)")


def _clock(match: re.Match[str]) -> str:
    h, m, mer = match.group("h", "m", "mer")
    if not mer and m and not match["sep"]:
        return match[0]  # Compact digits require an explicit AM or PM marker.
    suffix = mer.lower() + "m" if mer else " ".join(match["day"].lower().split())
    return h + (":" + m if m else "") + " " + suffix


def _currency(match: re.Match[str]) -> str:
    code = match[1] + match[3] + match[4]
    return code if code in entities.EXPONENT else match[0]


def notation(text: str) -> str:
    """Only normalize exact supported spellings. WER keeps its original tokens."""
    return _CODE.sub(_currency, _TIME.sub(_clock, unicodedata.normalize("NFKC", text)))


def compare(data: dict[str, Any]) -> dict[str, Any]:
    totals = {model: {"original": 0, "candidate": 0, "required": 0} for model in data["overall"]}
    changes = []
    for row in data["details"]:
        model = row["model"]
        required = [(k, v) for k, v in row["required_entities"]]
        raw = row["hypothesis"] if row["status"] == "ok" else ""
        normalized = notation(raw)
        before = entities.match_required(required, raw)
        after = entities.match_required(required, normalized)
        group = totals[model]
        group["original"] += before[0]
        group["candidate"] += after[0]
        group["required"] += len(required)
        if before != after:
            changes.append(
                {
                    "model": model,
                    "item": row["item"],
                    "condition": row["condition"],
                    "asset": row["asset"],
                    "reference": row["reference"],
                    "hypothesis": raw,
                    "notation": normalized,
                    "delta": after[0] - before[0],
                    "missing_before": before[1],
                    "missing_after": after[1],
                    "extra_before": [asdict(e) for e in before[2]],
                    "extra_after": [asdict(e) for e in after[2]],
                }
            )
    for model, counts in totals.items():
        prior = data["overall"][model]
        if (counts["original"], counts["required"]) != (prior["correct"], prior["expected"]):
            raise ValueError("original entity counts did not reconcile")
    return {
        "run": data["run"],
        "inputs_sha256": data["inputs_sha256"],
        "original_version": "entity-grammar-1",
        "candidate_version": VERSION,
        "scope": "post-hoc scoring comparison only",
        "totals": totals,
        "changes": changes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args()
    try:
        data = review(args.db, args.run, args.models)
        result = compare(data)
    except (ValueError, sqlite3.Error, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
