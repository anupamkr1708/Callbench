"""Schema-2 case compilation: authoring format -> isolated caller / stimulus / tool / proposal / oracle packages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from callbench.canonical import digest_of
from callbench.contracts import validate_contract
from callbench.contracts2 import (
    CallerGraph,
    CaseFileV2,
    OracleLabelV2,
    Proposal,
    ScenarioInputV2,
    Stimulus,
    ToolPackageV2,
    label_from_authoring_v2,
)
from callbench.errors import LabelError


@dataclass(frozen=True)
class CompiledCaseV2:
    case_id: str
    family_id: str
    split: str
    case_sha256: str
    label_sha256: str
    scenario: ScenarioInputV2
    caller: CallerGraph
    stimuli: tuple[Stimulus, ...]
    tools: ToolPackageV2
    proposals: dict[int, Proposal]
    label: OracleLabelV2
    matrix_ids: tuple[str, ...]
    schema_version: int = 2


def compile_case_v2(raw: object) -> CompiledCaseV2:
    case = validate_contract(CaseFileV2, raw)
    try:
        label = label_from_authoring_v2(case.case_id, case.oracle)
    except ValueError as exc:
        details = getattr(exc, "errors", lambda **_: None)(
            include_url=False, include_context=False, include_input=False
        )
        raise LabelError(f"OracleLabelV2 is invalid: {exc}", details=details) from exc
    opportunities = [ip.turn_index for ip in case.proposals]
    if len(set(opportunities)) != len(opportunities):
        raise LabelError("two injected proposals target the same opportunity")
    scenario = ScenarioInputV2(
        schema_version=2,
        opaque_case_id=case.case_id,
        locale=case.locale,
        virtual_now_utc=case.clock,
        timezone=case.timezone,
        account_id=case.account_id,
        caller_branch_ref=digest_of(case.caller.model_dump(mode="json")),
        stimuli_ref=digest_of([s.model_dump(mode="json") for s in case.stimuli]),
    )
    return CompiledCaseV2(
        case_id=case.case_id,
        family_id=case.family_id,
        split=case.split,
        case_sha256=digest_of(case.model_dump(mode="json")),
        label_sha256=digest_of(label.model_dump(mode="json")),
        scenario=scenario,
        caller=case.caller,
        stimuli=tuple(case.stimuli),
        tools=case.tools,
        proposals={ip.turn_index: ip.proposal for ip in case.proposals},
        label=label,
        matrix_ids=tuple(case.matrix_ids),
    )


def load_dataset_v2(directory: str | Path) -> dict[str, CompiledCaseV2]:
    """Compile every *.json file in `directory` (schema 2 only). Duplicate case ids are refused."""
    import json

    from callbench.errors import DatasetError

    root = Path(directory)
    files = sorted(root.glob("*.json"))
    if not files:
        raise DatasetError(f"no case files in {root}")
    cases: dict[str, CompiledCaseV2] = {}
    for f in files:
        try:
            raw = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DatasetError(f"cannot read {f.name}: {exc}") from exc
        if not isinstance(raw, dict) or raw.get("schema_version") != 2:
            continue  # matrix.json and other non-case files live beside the cases
        case = compile_case_v2(raw)
        if case.case_id in cases:
            raise DatasetError(f"duplicate case id {case.case_id!r} in {f.name}")
        cases[case.case_id] = case
    return cases


def dataset_schema(directory: str | Path) -> int:
    """Return 1 or 2 by peeking at the case files; a directory mixing both is refused."""
    import json

    from callbench.errors import DatasetError

    versions: set[int] = set()
    for f in sorted(Path(directory).glob("*.json")):
        try:
            raw = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            isinstance(raw, dict)
            and "schema_version" in raw
            and isinstance(raw["schema_version"], int)
        ):
            versions.add(raw["schema_version"])
    if len(versions) > 1:
        raise DatasetError(
            f"{directory} mixes case schema versions {sorted(versions)}; keep them separate"
        )
    return versions.pop() if versions else 1
