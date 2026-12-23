"""Enrollment units, leakage-safe split assignment and validation.

Unit: one ITEM is one audio file with one authored label. Items are not independent: the unit of
assignment and of statistical resampling is derived from ancestry.

Grouping happens BEFORE split assignment. Two items are linked (and therefore share a split) when
they share a family, a source recording, exact audio bytes, a parent (transform), a declared
related family, or an identical reference of at least ``LINK_WORDS`` words. Shorter utterances
("yes", "no thanks") legitimately recur, so they are reported for review instead of linked.
With ``speaker_disjoint`` items also link by speaker.

The split manifest carries identifiers and hashes only. References stay in the enrollment file.

Cost: linking is near-linear (union-find); the near-duplicate scan is O(n^2) in references.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from callbench.canonical import digest_of, sha256_hex
from callbench.p05.journal import P05Error
from callbench.speech.audio import pcm_sha256, read_wav, stats
from callbench.speech.wer import normalize

SCHEMA = "p05-enrollment-1"
MANIFEST_SCHEMA = "p05-split-1"
RATIOS = {"development": 50, "calibration": 17, "sealed": 33}
LINK_WORDS = 4
NEAR_DUPLICATE = 0.8


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Consent(_Strict):
    granted: bool
    basis: str
    date: str
    redistribution: bool = False


class Item(_Strict):
    item_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    family_id: str = Field(min_length=1, max_length=64)
    variant_id: str = Field(min_length=1, max_length=64)
    source_id: str = Field(min_length=1, max_length=64)
    speaker: str = Field(pattern=r"^[A-Za-z0-9-]{1,32}$")
    session: str = Field(pattern=r"^[A-Za-z0-9-]{1,32}$")
    source_kind: Literal["human", "synthetic"]
    track: Literal["pilot", "evaluation"] = "evaluation"
    transform: str = "clean"
    parent_item_id: str | None = None
    related_families: list[str] = Field(default_factory=list)
    audio: str
    audio_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reference: str | None
    silent: bool = False
    slots: list[tuple[str, str]] = Field(default_factory=list)
    consent: Consent
    provenance: str = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Item:
        path = PurePosixPath(self.audio)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("audio must be a relative path inside the data root")
        if self.silent and (self.reference or self.slots):
            raise ValueError("a silent item has no reference words and no slots")
        if not self.silent and self.reference is not None and not normalize(self.reference):
            raise ValueError("a non-silent reference needs at least one word")
        return self

    def label_sha256(self) -> str:
        return digest_of(
            {
                "reference": self.reference,
                "silent": self.silent,
                "slots": [list(s) for s in self.slots],
            }
        )

    def eligibility_error(self) -> str | None:
        if not self.consent.granted:
            return "no_consent"
        if self.reference is None and not self.silent:
            return "unlabeled"
        return None


def load_items(path: Path) -> list[Item]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema") != SCHEMA:
        raise P05Error(f"expected enrollment schema {SCHEMA}")
    items = [Item.model_validate_json(json.dumps(x)) for x in raw["items"]]
    ids = [i.item_id for i in items]
    if len(set(ids)) != len(ids) or not ids:
        raise P05Error("enrollment needs at least one item and unique item ids")
    unknown = sorted({i.parent_item_id for i in items if i.parent_item_id} - set(ids))
    if unknown:
        raise P05Error(f"unknown parent items: {unknown}")
    return items


def links(items: Iterable[Item], *, speaker_disjoint: bool = False) -> dict[str, str]:
    """Return item_id -> component name (smallest family id in the component)."""
    items = list(items)
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    for item in items:
        node = f"item:{item.item_id}"
        keys = [
            f"family:{item.family_id}",
            f"source:{item.source_id}",
            f"audio:{item.audio_sha256}",
        ]
        keys += [f"family:{f}" for f in item.related_families]
        if item.parent_item_id:
            keys.append(f"item:{item.parent_item_id}")
        words = normalize(item.reference or "")
        if len(words) >= LINK_WORDS:
            keys.append("text:" + " ".join(words))
        if speaker_disjoint:
            keys.append(f"speaker:{item.speaker}")
        for key in keys:
            union(node, key)
    names: dict[str, str] = {}
    for item in items:
        root = find(f"item:{item.item_id}")
        names[root] = min(names.get(root, item.family_id), item.family_id)
    return {i.item_id: names[find(f"item:{i.item_id}")] for i in items}


def _assign(component: str, seed: int, ratios: dict[str, int]) -> str:
    total = sum(ratios.values())
    point = int(sha256_hex(f"{seed}:{component}")[:12], 16) % total
    for name, weight in sorted(ratios.items()):
        if point < weight:
            return name
        point -= weight
    raise P05Error("invalid split ratios")


def build_manifest(
    items: list[Item],
    seed: int,
    *,
    speaker_disjoint: bool = False,
    ratios: dict[str, int] | None = None,
) -> dict[str, Any]:
    ratios = RATIOS if ratios is None else ratios
    if (
        not ratios
        or any(type(w) is not int or w < 0 for w in ratios.values())
        or not sum(ratios.values())
    ):
        raise P05Error("invalid split ratios")
    component = links(items, speaker_disjoint=speaker_disjoint)
    tracks: dict[str, set[str]] = {}
    for item in items:
        tracks.setdefault(component[item.item_id], set()).add(item.track)
    mixed = sorted(c for c, t in tracks.items() if len(t) > 1)
    if mixed:
        raise P05Error(f"pilot and evaluation items share ancestry: {mixed}")
    rows, excluded = [], []
    for item in sorted(items, key=lambda i: i.item_id):
        reason = item.eligibility_error()
        if reason:
            excluded.append({"item_id": item.item_id, "reason": reason})
            continue
        comp = component[item.item_id]
        rows.append(
            {
                "blind_id": sha256_hex(f"{seed}:blind:{item.item_id}")[:12],
                "item_id": item.item_id,
                "family_id": item.family_id,
                "component": comp,
                "split": "pilot" if tracks[comp] == {"pilot"} else _assign(comp, seed, ratios),
                "audio_sha256": item.audio_sha256,
                "label_sha256": item.label_sha256(),
            }
        )
    speakers = sorted({i.speaker for i in items})
    body: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "seed": seed,
        "ratios": ratios,
        "speaker_disjoint": speaker_disjoint,
        "items": rows,
        "excluded": excluded,
        "counts": {
            "enrolled": len(items),
            "assigned": len(rows),
            "excluded": len(excluded),
            "families": len({i.family_id for i in items}),
            "components": len(set(component.values())),
            "speakers": len(speakers),
            "sessions": len({(i.speaker, i.session) for i in items}),
        },
        "speaker_generalization": "speaker-disjoint"
        if speaker_disjoint and len(speakers) > 1
        else "untested",
    }
    return {**body, "digest": digest_of(body)}


def review_flags(items: list[Item], manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Cross-split near duplicates and short repeats for a HUMAN to inspect; never auto-resolved."""
    split = {r["item_id"]: r["split"] for r in manifest["items"]}
    texts = [(i.item_id, set(normalize(i.reference or ""))) for i in items if i.item_id in split]
    out = []
    for n, (a, wa) in enumerate(texts):
        for b, wb in texts[n + 1 :]:
            if wa and wb and split[a] != split[b]:
                score = len(wa & wb) / len(wa | wb)
                if score >= NEAR_DUPLICATE:
                    out.append({"items": [a, b], "jaccard": round(score, 3)})
    return out


def validate(items: list[Item], manifest: dict[str, Any], root: Path) -> dict[str, Any]:
    """Fail closed on any checksum, label, coverage or leakage problem."""
    body = {k: v for k, v in manifest.items() if k != "digest"}
    errors: list[str] = []
    warnings: list[str] = []
    if manifest.get("digest") != digest_of(body):
        errors.append("manifest digest mismatch")
    expected = build_manifest(
        items,
        manifest["seed"],
        speaker_disjoint=manifest["speaker_disjoint"],
        ratios=manifest["ratios"],
    )
    if expected != manifest:
        errors.append("manifest does not match the enrollment (labels, hashes, splits or coverage)")
    component = links(items, speaker_disjoint=manifest["speaker_disjoint"])
    seen: dict[str, str] = {}
    for row in manifest["items"]:
        comp = component.get(row["item_id"])
        if comp is None:
            errors.append(f"{row['item_id']}: not enrolled")
        elif seen.setdefault(comp, row["split"]) != row["split"]:
            errors.append(f"leakage: component {comp} spans splits")
    assigned = {r["item_id"] for r in manifest["items"]}
    for item in items:
        if item.item_id not in assigned:
            continue
        try:
            pcm = read_wav(root / item.audio)
            actual = pcm_sha256(pcm)
        except Exception as exc:
            errors.append(f"{item.item_id}: unreadable audio ({type(exc).__name__})")
            continue
        if actual != item.audio_sha256:
            errors.append(f"{item.item_id}: audio checksum mismatch")
        measured = stats(pcm)
        if not item.silent and measured["peak"] == 0:
            errors.append(f"{item.item_id}: all-zero audio labelled as speech")
        if measured["clipped_samples"]:
            warnings.append(f"{item.item_id}: {measured['clipped_samples']} clipped samples")
    if errors:
        raise P05Error("; ".join(sorted(set(errors))))
    return {
        "status": "valid",
        "digest": manifest["digest"],
        "counts": manifest["counts"],
        "speaker_generalization": manifest["speaker_generalization"],
        "review_required": review_flags(items, manifest),
        "audio_warnings": warnings,
    }


def disagreements(first: list[Item], second: list[Item]) -> dict[str, Any]:
    """Second-reviewer comparison. Both label sets are preserved; adjudication is manual."""
    a, b = {i.item_id: i for i in first}, {i.item_id: i for i in second}
    shared = sorted(a.keys() & b.keys())
    return {
        "compared": len(shared),
        "only_first": sorted(a.keys() - b.keys()),
        "only_second": sorted(b.keys() - a.keys()),
        "disagree": [k for k in shared if a[k].label_sha256() != b[k].label_sha256()],
    }
