"""Machine-readable scenario coverage: which cases cover which family, and which controls prove it.

The matrix file is DATA about coverage. Nothing here decides a correct behaviour, and implementation code
never reads family ids to choose an answer. Executing the controls is done by the test suite; this module
checks that the map is complete and internally consistent in BOTH directions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from callbench.cases2 import CompiledCaseV2
from callbench.errors import DatasetError

MUTATIONS = {"shift_slot", "flip_outcome", "reverse_order"}


def load_matrix(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetError(f"cannot read coverage matrix {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("version") != 1:
        raise DatasetError("coverage matrix has an unsupported version")
    return data


def coverage_report(path: Path, cases: dict[str, CompiledCaseV2]) -> dict[str, Any]:
    from callbench.controller.factory2 import known_defects

    m = load_matrix(path)
    problems: list[str] = []
    families: dict[str, Any] = m["families"]
    controls: dict[str, Any] = m.get("evidence_controls", {})
    required = list(m["required_ids"])
    defects = known_defects()
    for fid in required:
        if fid not in families and fid not in controls:
            problems.append(f"{fid}: required family has no mapping")
    declared: dict[str, set[str]] = {}
    for c in cases.values():
        for mid in c.matrix_ids:
            declared.setdefault(mid, set()).add(c.case_id)
    for fid, fam in families.items():
        listed = set(fam["cases"])
        for cid in listed:
            if cid not in cases:
                problems.append(f"{fid}: case {cid} is not in the dataset")
            elif fid not in cases[cid].matrix_ids:
                problems.append(f"{fid}: case {cid} does not declare {fid} in its matrix_ids")
        extra = declared.get(fid, set()) - listed
        if extra:
            problems.append(
                f"{fid}: cases {sorted(extra)} declare it but the matrix does not list them"
            )
        if not fam.get("negatives"):
            problems.append(f"{fid}: no negative control")
        for neg in fam.get("negatives", []):
            if neg["case"] not in cases:
                problems.append(f"{fid}: negative control case {neg['case']} is not in the dataset")
            if neg["kind"] == "defect" and neg["agent"].removeprefix("defect2:") not in defects:
                problems.append(f"{fid}: unknown defect fixture {neg['agent']}")
            elif neg["kind"] == "label_mutation" and neg["mutation"] not in MUTATIONS:
                problems.append(f"{fid}: unknown label mutation {neg['mutation']}")
            elif neg["kind"] not in {"defect", "label_mutation"}:
                problems.append(f"{fid}: unknown control kind {neg['kind']}")
    for fid, ctl in controls.items():
        if not ctl.get("exercised_by"):
            problems.append(f"{fid}: evidence control names no exercising test")
    unmapped = sorted(
        c
        for c in cases
        if not any(c in f["cases"] for f in families.values())
        and c not in {x for f in families.values() for n in f["negatives"] for x in [n["case"]]}
    )
    return {
        "complete": not problems,
        "problems": problems,
        "required_ids": required,
        "families_covered": sorted(set(families) | set(controls)),
        "cases_unmapped": unmapped,
        "case_count": len(cases),
        "negative_controls": sum(len(f["negatives"]) for f in families.values()),
    }
