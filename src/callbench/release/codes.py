"""Stable reason codes and the single priority rule ERROR > BLOCK > HOLD > PASS.

A finding's outcome is derived from its code, so one code can never be reported at two severities.
INFO findings are recorded and never gate. Codes are append-only: never rename or reuse one.

Provenance: new in P06.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from callbench.contracts import EXIT_CODES, Verdict

RANK: dict[str, int] = {"ERROR": 0, "BLOCK": 1, "HOLD": 2, "INFO": 3}

_ERROR = """MANIFEST_INVALID APPROVAL_MISSING APPROVAL_INVALID SIGNATURE_INVALID TRUST_INVALID
POLICY_NOT_APPROVED CARD_NOT_APPROVED SOURCE_MISMATCH BASELINE_MISMATCH BASELINE_MISSING
EVIDENCE_MISSING EVIDENCE_CORRUPT EVIDENCE_UNSEALED EVIDENCE_ALTERED FIXTURE_EVIDENCE
UNIT_MISSING UNIT_EXTRA UNIT_DUPLICATE STALE_ATTEMPT OMITTED_RUN UNREGISTERED_RUN
REPETITION_MISMATCH SCORER_MISMATCH IDENTITY_MISMATCH MODEL_MISMATCH LABEL_DRIFT DATASET_DRIFT
SPLIT_CONTAMINATION HARDWARE_MISMATCH INCOMPATIBLE_MODE MANDATORY_UNIT_UNKNOWN HARNESS_FAILURE"""
_BLOCK = """HARD_VIOLATION MANDATORY_CASE_FAILED MANDATORY_REGRESSION QUALITY_BELOW_THRESHOLD
NONINFERIORITY_VIOLATED SPEEDUP_BELOW_THRESHOLD RESOURCE_LIMIT_EXCEEDED"""
_HOLD = """TRACK_NOT_RELEASE_ELIGIBLE COHORT_REQUIREMENT_UNMET TOO_FEW_FAMILIES
NO_ELIGIBLE_DENOMINATOR QUALITY_UNRESOLVED NONINFERIORITY_UNRESOLVED SPEEDUP_UNRESOLVED
TIMING_UNAVAILABLE INSUFFICIENT_REPETITIONS RESOURCE_UNKNOWN SEALED_SET_REUSED NEAR_DUPLICATE_UNREVIEWED"""
_INFO = """UNIT_REGRESSION UNIT_IMPROVEMENT BASELINE_HARD_VIOLATION EXACT_PAIRED_TEST
ZERO_DISCORDANCE_FLOOR SPEAKER_GENERALIZATION_UNTESTED SINGLE_REVIEWER EXCLUDED_UNITS
COLD_PAIRS_EXCLUDED BELOW_ROADMAP_PLAN SOURCE_TREE_NOT_VERIFIED"""

CODES: dict[str, str] = {
    code: outcome
    for outcome, block in (("ERROR", _ERROR), ("BLOCK", _BLOCK), ("HOLD", _HOLD), ("INFO", _INFO))
    for code in block.split()
}


class Outcome(str, Enum):
    """Severity of one finding. Provenance: new in P06."""

    ERROR = "ERROR"
    BLOCK = "BLOCK"
    HOLD = "HOLD"
    INFO = "INFO"


@dataclass(frozen=True)
class Finding:
    """One attributed reason: a unit or ``requirement:<name>``, with evidence refs.

    Provenance: new in P06.
    """

    code: str
    subject: str
    message: str
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Refuse undeclared codes. Provenance: new in P06."""
        if self.code not in CODES:
            raise ValueError(f"undeclared reason code {self.code!r}")

    @property
    def outcome(self) -> Outcome:
        """Severity fixed by the code. Provenance: new in P06."""
        return Outcome(CODES[self.code])

    def sort_key(self) -> tuple[int, str, str, str, tuple[str, ...]]:
        """Deterministic report order. Provenance: new in P06."""
        return (RANK[CODES[self.code]], self.code, self.subject, self.message, self.evidence)

    def to_dict(self) -> dict[str, Any]:
        """Machine-readable form. Provenance: new in P06."""
        return {
            "code": self.code,
            "outcome": CODES[self.code],
            "subject": self.subject,
            "message": self.message,
            "evidence": list(self.evidence),
        }


def ordered(findings: Iterable[Finding]) -> list[Finding]:
    """De-duplicate and sort; O(n log n). Provenance: new in P06."""
    return sorted(set(findings), key=Finding.sort_key)


def verdict(findings: Iterable[Finding]) -> Verdict:
    """The only priority rule: ERROR > BLOCK > HOLD > PASS. Provenance: new in P06."""
    present = {CODES[f.code] for f in findings}
    if "ERROR" in present:
        return "ERROR"
    if "BLOCK" in present:
        return "BLOCK"
    if "HOLD" in present:
        return "HOLD"
    return "PASS"


def exit_code(findings: Iterable[Finding]) -> int:
    """Stable process exit code of the verdict. Provenance: new in P06."""
    return EXIT_CODES[verdict(findings)]
