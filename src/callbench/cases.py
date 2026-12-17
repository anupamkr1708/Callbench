"""Case loading and compilation into isolated caller / tool / oracle packages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from callbench.canonical import digest_of
from callbench.contracts import (
    CallerPackage,
    CaseFile,
    OracleLabel,
    ScenarioInput,
    ToolPackage,
    label_from_authoring,
    validate_contract,
)
from callbench.errors import DatasetError


@dataclass(frozen=True)
class CompiledCase:
    case_id: str
    family_id: str
    split: str
    case_sha256: str
    label_sha256: str
    scenario: ScenarioInput
    caller: CallerPackage
    tools: ToolPackage
    label: OracleLabel


def compile_case(raw: object) -> CompiledCase:
    case = validate_contract(CaseFile, raw)
    label = label_from_authoring(case.case_id, case.oracle)  # raises LabelError
    caller = validate_contract(
        CallerPackage,
        {
            "turns": [t.model_dump(mode="json") for t in case.caller],
            "unexpected": None
            if case.caller_unexpected is None
            else case.caller_unexpected.model_dump(mode="json"),
        },
    )
    scenario = ScenarioInput(
        schema_version=1,
        opaque_case_id=case.case_id,
        locale=case.locale,
        virtual_now_utc=case.clock,
        timezone=case.timezone,
        initial_tool_state={"bookings": 0},
        caller_branch_ref=digest_of(caller.model_dump(mode="json")),
    )
    return CompiledCase(
        case_id=case.case_id,
        family_id=case.family_id,
        split=case.split,
        case_sha256=digest_of(case.model_dump(mode="json")),
        label_sha256=digest_of(label.model_dump(mode="json")),
        scenario=scenario,
        caller=caller,
        tools=case.tools,
        label=label,
    )


def load_dataset(directory: str | Path) -> dict[str, CompiledCase]:
    """Load every *.json case in `directory`. Any invalid case raises (no filtering)."""
    root = Path(directory)
    files = sorted(root.glob("*.json"))
    if not files:
        raise DatasetError(f"no case files found in {root}")
    cases: dict[str, CompiledCase] = {}
    for path in files:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DatasetError(f"cannot read case file {path.name}: {exc}") from exc
        try:
            compiled = compile_case(raw)
        except Exception as exc:
            if hasattr(exc, "details"):
                exc.details = {"file": path.name, "problems": exc.details}
            raise
        if compiled.case_id in cases:
            raise DatasetError(f"duplicate case_id {compiled.case_id} in {path.name}")
        cases[compiled.case_id] = compiled
    return cases


def cohort_hash(cases: dict[str, CompiledCase]) -> str:
    return digest_of(sorted((c.case_id, c.case_sha256, c.label_sha256) for c in cases.values()))
