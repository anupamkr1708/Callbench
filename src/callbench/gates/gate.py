"""Contract-suite gate. Priority ERROR > BLOCK > HOLD > PASS; every reason is preserved.

This is the CONTRACT-SUITE verdict for the harness, not a model release verdict.
The gate never trusts stored scores: it re-scores each attempt from the trace and the
committed state using the CURRENT labels, and treats any difference as ERROR.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from callbench.canonical import canonical_json, digest_of, sha256_hex
from callbench.cases import CompiledCase
from callbench.contracts import (
    EXIT_CODES,
    Decision,
    GatePolicy,
    Score,
    Verdict,
    validate_contract,
)
from callbench.errors import PolicyError
from callbench.replay.digest import latest_attempts, logical_run_digest
from callbench.scoring.oracle import SCORER_VERSION, score_attempt
from callbench.storage import Store
from callbench.timeutil import utc_now_iso

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


def load_policy(path: str | Path) -> GatePolicy:
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PolicyError(f"cannot read policy {path}: {exc}") from exc
    try:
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


def evaluate(
    store: Store,
    run_id: str,
    dataset: dict[str, CompiledCase],
    policy: GatePolicy,
    *,
    baseline_run_id: str | None = None,
) -> GateResult:
    errors: list[str] = []
    blocks: list[str] = []
    holds: list[str] = []
    per_case: dict[str, str] = {}
    cohort = digest_of(sorted((c.case_id, c.case_sha256, c.label_sha256) for c in dataset.values()))
    ruleset = digest_of({"policy": policy.model_dump(mode="json"), "scorer": SCORER_VERSION})
    hashes: dict[str, str] = {"cohort": cohort, "policy": ruleset}

    def finish(
        regressions: list[str] | None = None, improvements: list[str] | None = None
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
        return GateResult(decision, per_case, regressions or [], improvements or [])

    run = store.query_one("SELECT status, cohort_hash FROM runs WHERE run_id=?", (run_id,))
    if run is None:
        errors.append(f"run {run_id!r} does not exist")
        return finish()
    if run["status"] != "complete":
        errors.append(f"run {run_id!r} is {run['status']!r}, not complete")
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
    valid_scored = 0
    case_pass: dict[str, bool] = {}
    for case_id in sorted(recorded):
        case = dataset.get(case_id)
        if case is None:
            continue
        row = recorded[case_id]
        if row["case_sha256"] != case.case_sha256 or row["label_sha256"] != case.label_sha256:
            errors.append(f"{case_id}: case or label changed since the run (hash mismatch)")
            per_case[case_id] = "invalid"
            continue
        attempt = latest.get(case_id)
        if attempt is None:
            errors.append(f"{case_id}: no attempt recorded")
            per_case[case_id] = "invalid"
            continue
        att = store.query_one(
            "SELECT status, error_reason FROM attempts WHERE run_id=? AND case_id=? AND attempt=?",
            (run_id, case_id, attempt),
        )
        assert att is not None
        if att["status"] not in {"complete", "agent_error"}:
            errors.append(f"{case_id}: attempt status {att['status']} ({att['error_reason']})")
            per_case[case_id] = "invalid"
            continue
        try:
            fresh = score_attempt(store, run_id, case_id, attempt, case.label)
        except Exception as exc:
            errors.append(f"{case_id}: scorer raised {type(exc).__name__}: {exc}")
            per_case[case_id] = "invalid"
            continue
        if _dump(fresh) != _dump(_stored_scores(store, run_id, case_id, attempt)):
            errors.append(f"{case_id}: stored scores differ from recomputation")
            per_case[case_id] = "invalid"
            continue
        bad_evidence = [s for s in fresh if s.status == "error"]
        if bad_evidence:
            errors.append(f"{case_id}: invalid evidence: {bad_evidence[0].reason}")
            per_case[case_id] = "invalid"
            continue
        valid_scored += 1
        failed = [s for s in fresh if s.status == "fail" and s.metric_id != "task_success"]
        case_pass[case_id] = not failed
        per_case[case_id] = "pass" if not failed else "fail"
        for s in failed:
            hard = s.metric_id.startswith("forbidden.") and (
                s.metric_id.removeprefix("forbidden.") in policy.hard_forbidden
            )
            tag = "HARD VIOLATION " if hard else ""
            blocks.append(f"{case_id}: {tag}{s.metric_id}: {s.reason}")

    if not errors and valid_scored < policy.min_cases:
        holds.append(f"only {valid_scored} valid scored cases; policy requires {policy.min_cases}")

    regressions: list[str] = []
    improvements: list[str] = []
    if baseline_run_id is not None:
        base = store.query_one("SELECT status FROM runs WHERE run_id=?", (baseline_run_id,))
        if base is None or base["status"] != "complete":
            errors.append(f"baseline run {baseline_run_id!r} is missing or not complete")
        else:
            base_cases = {
                str(r["case_id"]): (r["case_sha256"], r["label_sha256"])
                for r in store.query("SELECT * FROM cases WHERE run_id=?", (baseline_run_id,))
            }
            cand_cases = {c: (r["case_sha256"], r["label_sha256"]) for c, r in recorded.items()}
            if base_cases != cand_cases:
                errors.append("baseline and candidate cohorts/labels differ; comparison refused")
            else:
                base_latest = latest_attempts(store, baseline_run_id)
                for case_id in sorted(cand_cases):
                    base_scores = _stored_scores(
                        store, baseline_run_id, case_id, base_latest[case_id]
                    )
                    b_ok = any(
                        s.metric_id == "task_success" and s.status == "pass" for s in base_scores
                    )
                    c_ok = case_pass.get(case_id, False)
                    if b_ok and not c_ok:
                        regressions.append(case_id)
                        blocks.append(
                            f"{case_id}: REGRESSION (passed in baseline, fails in candidate)"
                        )
                    elif c_ok and not b_ok:
                        improvements.append(case_id)

    if not errors:
        hashes["logical_output"] = logical_run_digest(store, run_id)
    return finish(regressions, improvements)
