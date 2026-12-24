"""Derive the unit inventory from the source data, identically when drafting and when verifying.

Provenance: new in P06.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from callbench.cases2 import CompiledCaseV2
from callbench.p05.enrollment import Item
from callbench.release.models import Unit


def asr_units(items: list[Item], manifest: Mapping[str, Any], split: str) -> list[Unit]:
    """Eligible units of one split of an enrollment manifest. Provenance: new in P06."""
    by_id = {i.item_id: i for i in items}
    out = []
    for row in manifest["items"]:
        if row["split"] != split:
            continue
        item = by_id[row["item_id"]]
        out.append(
            Unit(
                unit_id=item.item_id,
                family=row["family_id"],
                component=row["component"],
                split=row["split"],
                label_sha256=row["label_sha256"],
                audio_sha256=row["audio_sha256"],
                speaker=item.speaker,
                session=item.session,
                source_id=item.source_id,
                source_kind=item.source_kind,
                condition=item.transform,
            )
        )
    return sorted(out, key=lambda u: u.unit_id)


def e2e_units(cases: Mapping[str, CompiledCaseV2], case_ids: list[str], voice: str) -> list[Unit]:
    """Units for authored end-to-end cases spoken by one synthetic voice. Provenance: new in P06."""
    return [
        Unit(
            unit_id=c.case_id,
            family=c.family_id,
            component=c.family_id,
            split=c.split,
            case_sha256=c.case_sha256,
            label_sha256=c.label_sha256,
            speaker=f"synthetic:{voice}",
            session="synthetic",
            source_id=c.case_id,
            source_kind="synthetic",
            condition="clean",
        )
        for c in (cases[i] for i in sorted(case_ids))
    ]


def split_contamination(cases: Mapping[str, CompiledCaseV2]) -> list[str]:
    """Families that appear in more than one split of a dataset. Provenance: new in P06."""
    splits: dict[str, set[str]] = {}
    for case in cases.values():
        splits.setdefault(case.family_id, set()).add(case.split)
    return sorted(f for f, s in splits.items() if len(s) > 1)
