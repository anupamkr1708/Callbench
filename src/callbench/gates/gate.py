"""Contract-suite gate. Priority ERROR > BLOCK > HOLD > PASS; every reason is preserved.

This is the CONTRACT-SUITE verdict for the harness, not a model release verdict.
The gate never trusts stored scores: it re-scores each attempt from the trace and the
committed state using the CURRENT labels, and treats any difference as ERROR.

The candidate AND the baseline go through the same evidence inspection
(`_inspect_case_evidence`), so a case is exactly one of: valid pass, valid fail, or invalid.
Invalid evidence (missing, truncated, tampered, unreadable, inconsistent) is ERROR and is never
read as a failure: a comparison is only made between two VALID cases.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from callbench.canonical import canonical_json, digest_of, sha256_hex
from callbench.cases import CompiledCase
from callbench.cases2 import CompiledCaseV2
from callbench.contracts import (
    EXIT_CODES,
    Decision,
    GatePolicy,
    Score,
    Verdict,
    validate_contract,
)
from callbench.contracts2 import GatePolicyV2
from callbench.errors import PolicyError, ScorerError
from callbench.replay.digest import latest_attempts, logical_run_digest, receipt_run_digest
from callbench.replay.digest2 import (
    RECEIPT_VERSION as RECEIPT_V2,
)
from callbench.replay.digest2 import (
    logical_run_digest_v2,
    receipt_run_digest_v2,
)
from callbench.scoring.oracle import SCORER_VERSION, score_attempt
from callbench.scoring.oracle2 import SCORER_VERSION as SCORER_V2
from callbench.scoring.oracle2 import score_attempt_v2
from callbench.scoring.receipts import VERSION
from callbench.storage import Store
from callbench.timeutil import utc_now_iso
from callbench.workflow_policy import WorkflowPolicy, load_workflow_policy

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


AnyCase = CompiledCase | CompiledCaseV2
AnyPolicy = GatePolicy | GatePolicyV2


def load_policy(path: str | Path) -> AnyPolicy:
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PolicyError(f"cannot read policy {path}: {exc}") from exc
    try:
        if raw.get("policy_schema") == 2:
            return validate_contract(GatePolicyV2, raw)
        return validate_contract(GatePolicy, raw)
    except Exception as exc:
        raise PolicyError(
            f"policy {path} is invalid: {exc}", details=getattr(exc, "details", None)
        ) from exc


@dataclass
class GateResult:
    decision: Decision
    per_case: dict[str, str] = field(default_factory=dict)  # case -> pass|fail|invalid|missing
    regressions: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    persistent_failures: list[str] = field(default_factory=list)  # valid fail in both runs

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.decision.decision]

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.model_dump(mode="json"),
            "exit_code": self.exit_code,
            "per_case": self.per_case,
            "regressions": self.regressions,
            "improvements": self.improvements,
            "persistent_failures": self.persistent_failures,
        }


def _stored_scores(store: Store, run_id: str, case_id: str, attempt: int) -> list[Score]:
    return [
        Score(
            metric_id=r["metric_id"],
            scope=r["scope"],
            numerator=r["numerator"],
            denominator=r["denominator"],
            unit=r["unit"],
            scorer_version=r["scorer_version"],
            evidence_event_ids=json.loads(r["evidence_event_ids"]),
            status=r["status"],
            reason=r["reason"],
        )
        for r in store.query(
            "SELECT * FROM scores WHERE run_id=? AND case_id=? AND attempt=? ORDER BY metric_id",
            (run_id, case_id, attempt),
        )
    ]


def _dump(scores: list[Score]) -> list[Any]:
    return [s.model_dump(mode="json") for s in sorted(scores, key=lambda s: s.metric_id)]


CaseState = Literal["pass", "fail", "invalid"]


@dataclass(frozen=True)
class _CaseEvidence:
    """What one case of one run proves. Produced by inspection only: it never writes."""

    state: CaseState
    problem: str | None = None  # set exactly when state == "invalid"
    scores: tuple[Score, ...] = ()  # the freshly recomputed scores of a valid case

    @property
    def failed(self) -> list[Score]:
        return [s for s in self.scores if s.status == "fail" and s.metric_id != "task_success"]


def _invalid(problem: str) -> _CaseEvidence:
    return _CaseEvidence("invalid", problem)


def _orphan_attempts(latest: dict[str, int], rows: dict[str, Any]) -> list[str]:
    """Cases that have an attempt but no case row: evidence that cannot be tied to the cohort."""
    return sorted(set(latest) - set(rows))


def _brief(exc: BaseException) -> str:
    lines = str(exc).splitlines()
    return f"{type(exc).__name__}: {lines[0] if lines else ''}"


def persisted_schema(store: Store, run_id: str, case_id: str) -> int:
    """Schema version the RUN persisted for a case. Stores without case_meta rows are legacy (1)."""
    row = store.query_one(
        "SELECT schema_version FROM case_meta WHERE run_id=? AND case_id=?", (run_id, case_id)
    )
    return 1 if row is None else int(row["schema_version"])


def _fresh_scores(
    store: Store,
    run_id: str,
    case_id: str,
    case: AnyCase,
    attempt: int,
    wpolicy: WorkflowPolicy,
) -> list[Score]:
    """Pick the scorer from PERSISTED evidence, never from the case id. A mismatch is invalid evidence."""
    persisted = persisted_schema(store, run_id, case_id)
    if isinstance(case, CompiledCaseV2):
        if persisted != 2:
            raise ScorerError("label is schema 2 but the run persisted schema 1 evidence")
        return score_attempt_v2(store, run_id, case_id, attempt, case.label, wpolicy)
    if persisted != 1:
        raise ScorerError("label is schema 1 but the run persisted schema 2 evidence")
    return score_attempt(store, run_id, case_id, attempt, case.label)


def _inspect_case_evidence(
    store: Store,
    run_id: str,
    case_id: str,
    case: AnyCase,
    recorded: sqlite3.Row,
    attempt: int | None,
    wpolicy: WorkflowPolicy,
) -> _CaseEvidence:
    """Decide whether (run, case) holds VALID evidence and, if so, whether it passed.

    Used for the candidate and for the baseline, so both are held to one standard. A task
    failure is valid evidence (state "fail"); anything that stops the evidence from being
    trusted is "invalid" and must never be interpreted as a pass OR as a failure.
    """
    if recorded["case_sha256"] != case.case_sha256 or recorded["label_sha256"] != case.label_sha256:
        return _invalid("case or label changed since the run (hash mismatch)")
    if attempt is None:
        return _invalid("no attempt recorded")
    att = store.query_one(
        "SELECT status, error_reason FROM attempts WHERE run_id=? AND case_id=? AND attempt=?",
        (run_id, case_id, attempt),
    )
    if att is None:
        return _invalid("no attempt recorded")
    if att["status"] not in {"complete", "agent_error"}:
        return _invalid(f"attempt status {att['status']} ({att['error_reason']})")
    try:
        fresh = _fresh_scores(store, run_id, case_id, case, attempt, wpolicy)
    except Exception as exc:  # fail closed on malformed persisted evidence; reason stays visible
        return _invalid(f"scorer raised {type(exc).__name__}: {exc}")
    try:
        stored = _stored_scores(store, run_id, case_id, attempt)
    except (ValueError, TypeError, KeyError) as exc:  # unparseable or contract-violating rows
        return _invalid(f"stored scores are unreadable ({_brief(exc)})")
    if _dump(fresh) != _dump(stored):
        detail = next((s.reason for s in fresh if s.status == "error"), "")
        message = "stored scores differ from recomputation"
        return _invalid(f"{message}: {detail}" if detail else message)
    bad_evidence = [s for s in fresh if s.status == "error"]
    if bad_evidence:
        return _invalid(f"invalid evidence: {bad_evidence[0].reason}")
    evidence = _CaseEvidence("pass", None, tuple(fresh))
    return evidence if not evidence.failed else _CaseEvidence("fail", None, tuple(fresh))


def evaluate(
    store: Store,
    run_id: str,
    dataset: dict[str, Any],
    policy: AnyPolicy,
    *,
    baseline_run_id: str | None = None,
    workflow_policy: WorkflowPolicy | None = None,
) -> GateResult:
    errors: list[str] = []
    blocks: list[str] = []
    holds: list[str] = []
    per_case: dict[str, str] = {}
    cohort = digest_of(sorted((c.case_id, c.case_sha256, c.label_sha256) for c in dataset.values()))
    wpolicy = workflow_policy if workflow_policy is not None else load_workflow_policy()[0]
    wpolicy_hash = digest_of(wpolicy.model_dump(mode="json"))
    any_v2 = any(isinstance(c, CompiledCaseV2) for c in dataset.values())
    if any_v2 and not all(isinstance(c, CompiledCaseV2) for c in dataset.values()):
        raise PolicyError("a dataset must not mix schema 1 and schema 2 cases")
    ruleset = digest_of(
        {"policy": policy.model_dump(mode="json"), "scorer": SCORER_VERSION, "receipts": VERSION}
        if not any_v2
        else {
            "policy": policy.model_dump(mode="json"),
            "scorer": SCORER_V2,
            "receipts": RECEIPT_V2,
            "workflow_policy": wpolicy_hash,
        }
    )
    hashes: dict[str, str] = {"cohort": cohort, "policy": ruleset}

    def finish(
        regressions: list[str] | None = None,
        improvements: list[str] | None = None,
        persistent_failures: list[str] | None = None,
    ) -> GateResult:
        verdict: Verdict
        status: Literal["complete", "insufficient", "invalid"]
        if errors:
            verdict, status = "ERROR", "invalid"
        elif blocks:
            verdict, status = "BLOCK", "complete"
        elif holds:
            verdict, status = "HOLD", "insufficient"
        else:
            verdict, status = "PASS", "complete"
        reasons = (
            [f"ERROR: {r}" for r in errors]
            + [f"BLOCK: {r}" for r in blocks]
            + [f"HOLD: {r}" for r in holds]
        )
        decision = Decision(
            baseline_id=baseline_run_id,
            candidate_id=run_id,
            cohort_hash=cohort,
            ruleset_hash=ruleset,
            evidence_status=status,
            decision=verdict,
            blocking_reasons=reasons,
            artifact_hashes=hashes,
        )
        body = canonical_json(decision.model_dump(mode="json"))
        if store.query_one("SELECT 1 FROM runs WHERE run_id=?", (run_id,)) is not None:
            store.execute(
                "INSERT INTO decisions(run_id, baseline_id, created_utc, decision, exit_code,"
                " decision_json, decision_sha256) VALUES (?,?,?,?,?,?,?)",
                (
                    run_id,
                    baseline_run_id,
                    utc_now_iso(),
                    verdict,
                    EXIT_CODES[verdict],
                    body,
                    sha256_hex(body),
                ),
            )
        return GateResult(
            decision, per_case, regressions or [], improvements or [], persistent_failures or []
        )

    run = store.query_one("SELECT status, cohort_hash FROM runs WHERE run_id=?", (run_id,))
    if run is None:
        errors.append(f"run {run_id!r} does not exist")
        return finish()
    if run["status"] != "complete":
        errors.append(f"run {run_id!r} is {run['status']!r}, not complete")
        return finish()

    if any_v2:
        for rid in (run_id, baseline_run_id):
            if rid is None:
                continue
            row = store.query_one(
                "SELECT manifest_json, manifest_sha256 FROM runs WHERE run_id=?", (rid,)
            )
            if row is None:
                continue  # missing baselines are handled below
            body = str(row["manifest_json"])
            try:
                valid = (
                    sha256_hex(body) == row["manifest_sha256"]
                    and json.loads(body).get("policy_hash") == wpolicy_hash
                )
            except (ValueError, AttributeError):
                valid = False
            if not valid:
                errors.append(f"run {rid!r} manifest or workflow policy mismatch")
                return finish()

    recorded = {
        str(r["case_id"]): r for r in store.query("SELECT * FROM cases WHERE run_id=?", (run_id,))
    }
    for case_id in sorted(set(recorded) - set(dataset)):
        errors.append(f"run contains case {case_id} that is not in the dataset")
    for case_id in policy.mandatory_cases:
        if case_id not in dataset:
            errors.append(f"mandatory case {case_id} is not in the dataset")
        elif case_id not in recorded:
            errors.append(f"mandatory case {case_id} was not run (missing evidence)")
            per_case[case_id] = "missing"
    for case_id in sorted(set(dataset) - set(recorded)):
        if case_id not in policy.mandatory_cases:
            holds.append(f"enrolled case {case_id} was not run")
            per_case[case_id] = "missing"
    if not [c for c in recorded if c in dataset]:
        errors.append("empty cohort: no run case matches the dataset")

    latest = latest_attempts(store, run_id)
    for case_id in _orphan_attempts(latest, recorded):
        errors.append(f"{case_id}: attempt recorded for a case that has no case row")
    valid_scored = 0
    evidence: dict[str, _CaseEvidence] = {}
    for case_id in sorted(recorded):
        case = dataset.get(case_id)
        if case is None:
            continue
        found = _inspect_case_evidence(
            store, run_id, case_id, case, recorded[case_id], latest.get(case_id), wpolicy
        )
        evidence[case_id] = found
        if found.state == "invalid":
            errors.append(f"{case_id}: {found.problem}")
            per_case[case_id] = "invalid"
            continue
        valid_scored += 1
        per_case[case_id] = found.state
        for s in found.failed:
            hard = s.metric_id.startswith("forbidden.") and (
                s.metric_id.removeprefix("forbidden.") in policy.hard_forbidden
            )
            tag = "HARD VIOLATION " if hard else ""
            blocks.append(f"{case_id}: {tag}{s.metric_id}: {s.reason}")

    if not errors and valid_scored < policy.min_cases:
        holds.append(f"only {valid_scored} valid scored cases; policy requires {policy.min_cases}")

    regressions: list[str] = []
    improvements: list[str] = []
    persistent_failures: list[str] = []
    if baseline_run_id is not None:
        base = store.query_one("SELECT status FROM runs WHERE run_id=?", (baseline_run_id,))
        if base is None or base["status"] != "complete":
            errors.append(f"baseline run {baseline_run_id!r} is missing or not complete")
        else:
            base_rows = {
                str(r["case_id"]): r
                for r in store.query("SELECT * FROM cases WHERE run_id=?", (baseline_run_id,))
            }
            base_cases = {c: (r["case_sha256"], r["label_sha256"]) for c, r in base_rows.items()}
            cand_cases = {c: (r["case_sha256"], r["label_sha256"]) for c, r in recorded.items()}
            if base_cases != cand_cases:
                errors.append("baseline and candidate cohorts/labels differ; comparison refused")
            else:
                base_latest = latest_attempts(store, baseline_run_id)
                for case_id in _orphan_attempts(base_latest, base_rows):
                    errors.append(
                        f"baseline {baseline_run_id!r}: {case_id}: "
                        "attempt recorded for a case that has no case row"
                    )
                for case_id in sorted(cand_cases):
                    case = dataset.get(case_id)
                    if case is None:
                        continue  # already reported: the run contains a case not in the dataset
                    before = _inspect_case_evidence(
                        store,
                        baseline_run_id,
                        case_id,
                        case,
                        base_rows[case_id],
                        base_latest.get(case_id),
                        wpolicy,
                    )
                    if before.state == "invalid":
                        # damaged baseline evidence is ERROR; it is never a failure to improve on
                        errors.append(f"baseline {baseline_run_id!r}: {case_id}: {before.problem}")
                        continue
                    after = evidence.get(case_id)
                    if after is None or after.state == "invalid":
                        continue  # candidate evidence is invalid and already reported as ERROR
                    if before.state == "pass" and after.state == "fail":
                        regressions.append(case_id)
                        blocks.append(
                            f"{case_id}: REGRESSION (passed in baseline, fails in candidate)"
                        )
                    elif before.state == "fail" and after.state == "pass":
                        improvements.append(case_id)
                    elif before.state == "fail" and after.state == "fail":
                        persistent_failures.append(case_id)

    if not errors and any_v2:
        try:
            hashes["logical_output"] = logical_run_digest_v2(store, run_id)
            hashes["receipt_v2"] = receipt_run_digest_v2(store, run_id)
            if baseline_run_id is not None:
                hashes["baseline_receipt_v2"] = receipt_run_digest_v2(store, baseline_run_id)
        except ScorerError as exc:
            errors.append(f"digest evidence is invalid: {exc.message}")
    elif not errors:
        hashes["logical_output"] = logical_run_digest(store, run_id)
        hashes["receipt_v1"] = receipt_run_digest(store, run_id)
        if baseline_run_id is not None:
            hashes["baseline_receipt_v1"] = receipt_run_digest(store, baseline_run_id)
    return finish(regressions, improvements, persistent_failures)


# Public names for the release gate, so both release arms are held to exactly this standard.
CaseEvidence = _CaseEvidence
inspect_case_evidence = _inspect_case_evidence
