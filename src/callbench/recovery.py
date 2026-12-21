"""Crash recovery for schema-2 runs: run lock, finalisation, and `resume`.

SEMANTICS. A run is a sequence of attempts per case. `resume`:
  1. marks every stranded `running` attempt `incomplete` (it was interrupted, never silently dropped);
  2. for every case whose latest attempt is not terminal, records a reconciliation row describing the
     durable effects the interrupted attempt had already made, then starts attempt n+1;
  3. attempt n+1 re-executes the case in the SAME tool tenant (run/case). Idempotency keys are pure
     functions of (call id, workflow, version), so a repeated commit returns the ORIGINAL receipt: the
     effect already made durable is never duplicated and never lost;
  4. terminal cases are not touched, so resuming a finished run changes nothing (idempotent);
  5. artifacts are re-published atomically and verified before the run is marked complete.
Scoring always uses the latest attempt; earlier attempts remain as audit evidence.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from callbench.artifacts import clean_stale_temp_files, publish_artifact, verify_artifacts
from callbench.canonical import canonical_json, digest_of, sha256_hex
from callbench.cases2 import CompiledCaseV2
from callbench.errors import RecoveryError
from callbench.replay.digest import latest_attempts
from callbench.replay.digest2 import logical_run_digest_v2, receipt_run_digest_v2
from callbench.replay.runner2 import run_case_v2
from callbench.scoring.oracle2 import score_attempt_v2
from callbench.storage import Store
from callbench.workflow_policy import WorkflowPolicy

TERMINAL = {"complete", "agent_error", "harness_error"}


@contextmanager
def run_lock(home: Path) -> Iterator[None]:
    """Exclusive advisory lock. The kernel drops it when the holder dies, even by SIGKILL."""
    import fcntl

    (home / "runs").mkdir(parents=True, exist_ok=True)
    fd = os.open(home / "runs" / ".lock", os.O_CREAT | os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RecoveryError("another CallBench process holds the run lock") from exc
        yield
    finally:
        os.close(fd)


def run_report(store: Store, run_id: str) -> bytes:
    """Deterministic report: no timestamps, no run-specific ids beyond the run id itself."""
    latest = latest_attempts(store, run_id)
    cases: dict[str, Any] = {}
    for cid, a in sorted(latest.items()):
        att = store.query_one(
            "SELECT status FROM attempts WHERE run_id=? AND case_id=? AND attempt=?",
            (run_id, cid, a),
        )
        scores = {
            str(r["metric_id"]): str(r["status"])
            for r in store.query(
                "SELECT metric_id, status FROM scores WHERE run_id=? AND case_id=? AND attempt=? ORDER BY metric_id",
                (run_id, cid, a),
            )
        }
        assert att is not None
        cases[cid] = {"attempt": a, "status": att["status"], "scores": scores}
    body: dict[str, Any] = {"run_id": run_id, "cases": cases}
    if all(v["status"] in {"complete", "agent_error"} for v in cases.values()):
        body["logical_digest"] = logical_run_digest_v2(store, run_id)
        body["receipt_v2"] = receipt_run_digest_v2(store, run_id)
    return canonical_json(body).encode("utf-8")


def finalize_run_v2(store: Store, run_id: str, home: Path | None) -> str:
    """Publish + verify artifacts (when a home exists) and set the run status."""
    # Only the LATEST attempt of each case decides completeness: an interrupted earlier attempt stays in the
    # trail as audit evidence once a later attempt has finished.
    open_attempts = store.query_one(
        "SELECT COUNT(*) AS n FROM attempts a WHERE a.run_id=? AND a.status IN ('running','incomplete')"
        " AND a.attempt = (SELECT MAX(b.attempt) FROM attempts b WHERE b.run_id=a.run_id AND b.case_id=a.case_id)",
        (run_id,),
    )
    assert open_attempts is not None
    final = "complete" if int(open_attempts["n"]) == 0 else "incomplete"
    if final == "complete" and home is not None:
        publish_artifact(store, home, run_id, "run-report.json", run_report(store, run_id))
        check = verify_artifacts(store, home, run_id)
        if not check["ok"]:
            final = "incomplete"
    store.execute("UPDATE runs SET status=? WHERE run_id=?", (final, run_id))
    return final


def resume_run_v2(
    store: Store,
    run_id: str,
    cases: dict[str, CompiledCaseV2],
    *,
    allow_fixtures: bool,
    policy: WorkflowPolicy,
    home: Path | None,
) -> dict[str, Any]:
    from callbench.replay.runner import persist_scores

    run = store.query_one(
        "SELECT agent_id, status, manifest_json, manifest_sha256 FROM runs WHERE run_id=?",
        (run_id,),
    )
    if run is None:
        raise RecoveryError(f"run {run_id!r} does not exist")
    body = str(run["manifest_json"])
    if sha256_hex(body) != run["manifest_sha256"] or json.loads(body).get(
        "policy_hash"
    ) != digest_of(policy.model_dump(mode="json")):
        raise RecoveryError("run manifest or workflow policy changed; refusing to resume")
    recorded = {
        str(r["case_id"]): r for r in store.query("SELECT * FROM cases WHERE run_id=?", (run_id,))
    }
    for cid, row in recorded.items():
        c = cases.get(cid)
        if (
            c is None
            or c.case_sha256 != row["case_sha256"]
            or c.label_sha256 != row["label_sha256"]
        ):
            raise RecoveryError(
                f"case {cid!r} changed or is missing from the dataset; refusing to resume"
            )
        meta = store.query_one(
            "SELECT schema_version FROM case_meta WHERE run_id=? AND case_id=?", (run_id, cid)
        )
        if meta is None or int(meta["schema_version"]) != 2:
            raise RecoveryError(f"case {cid!r} is not a schema-2 case")
    agent_id = str(run["agent_id"])
    with store.transaction():
        store.execute(
            "UPDATE attempts SET status='incomplete', error_reason='interrupted: process terminated before completion',"
            " finished_utc=? WHERE run_id=? AND status='running'",
            (_now(), run_id),
        )
    removed = clean_stale_temp_files(home, run_id) if home is not None else []
    resumed: list[str] = []
    latest = latest_attempts(store, run_id)
    for cid in sorted(recorded):
        prior = latest.get(cid)
        if prior is not None:
            st = store.query_one(
                "SELECT status FROM attempts WHERE run_id=? AND case_id=? AND attempt=?",
                (run_id, cid, prior),
            )
            assert st is not None
            if st["status"] in TERMINAL:
                continue
        n = 0 if prior is None else prior + 1
        status = run_case_v2(
            store,
            run_id,
            cases[cid],
            agent_id,
            allow_fixtures=allow_fixtures,
            policy=policy,
            attempt=n,
            prior_attempt=prior,
        )
        resumed.append(cid)
        if status in {"complete", "agent_error"}:
            persist_scores(
                store,
                run_id,
                cid,
                n,
                score_attempt_v2(store, run_id, cid, n, cases[cid].label, policy),
            )
    final = finalize_run_v2(store, run_id, home)
    return {
        "run_id": run_id,
        "status": final,
        "resumed_cases": resumed,
        "removed_temp_files": removed,
    }


def _now() -> str:
    from callbench.timeutil import utc_now_iso

    return utc_now_iso()
