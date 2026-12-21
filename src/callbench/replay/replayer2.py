"""Replay of a stored schema-2 trace: readable timeline, independent re-score, optional re-execution."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from callbench.canonical import digest_of
from callbench.cases2 import CompiledCaseV2
from callbench.errors import ScorerError
from callbench.replay.digest2 import logical_case_view_v2
from callbench.scoring.oracle2 import score_attempt_v2
from callbench.storage import Store
from callbench.workflow_policy import WorkflowPolicy


def _line(r: Any) -> str:
    p = json.loads(r["payload_json"])
    body = {
        "agent_act": lambda: f"{p['kind']}: {p['text'][:90]}",
        "caller_utterance": lambda: f"caller: {p['text']}",
    }.get(r["event_type"], lambda: json.dumps(p, sort_keys=True)[:120])()
    return f"[{r['seq']:>3}] t={r['logical_time_ms']:>6}ms {r['event_type']:<24} {body}"


def replay_case_v2(
    store: Store,
    run_id: str,
    case: CompiledCaseV2,
    policy: WorkflowPolicy,
    *,
    reexecute: bool,
    allow_fixtures: bool,
) -> dict[str, Any]:
    latest = store.query_one(
        "SELECT MAX(attempt) AS a FROM attempts WHERE run_id=? AND case_id=?",
        (run_id, case.case_id),
    )
    if latest is None or latest["a"] is None:
        raise ScorerError(f"no attempt recorded for {case.case_id}")
    attempt = int(latest["a"])
    rows = store.query(
        "SELECT * FROM events WHERE run_id=? AND case_id=? AND attempt=? ORDER BY seq",
        (run_id, case.case_id, attempt),
    )
    scores = score_attempt_v2(store, run_id, case.case_id, attempt, case.label, policy)
    out: dict[str, Any] = {
        "run_id": run_id,
        "case_id": case.case_id,
        "attempt": attempt,
        "timeline": [_line(r) for r in rows],
        "scores": [{"metric": s.metric_id, "status": s.status, "reason": s.reason} for s in scores],
    }
    if reexecute:
        from callbench.replay.runner2 import execute_run_v2

        agent = store.query_one("SELECT agent_id FROM runs WHERE run_id=?", (run_id,))
        assert agent is not None
        with tempfile.TemporaryDirectory() as tmp:
            fresh = Store(Path(tmp) / "replay.db", synchronous="OFF")
            try:
                execute_run_v2(
                    fresh, run_id, {case.case_id: case}, str(agent["agent_id"]),
                    allow_fixtures=allow_fixtures, policy=policy,
                )  # fmt: skip
                again = digest_of(logical_case_view_v2(fresh, run_id, case.case_id, 0))
            finally:
                fresh.close()
        stored = digest_of(logical_case_view_v2(store, run_id, case.case_id, attempt))
        out["reexecution_matches"] = attempt == 0 and again == stored
        out["note"] = (
            None if attempt == 0 else "attempt > 0 (a resumed run): re-execution is not comparable"
        )
    return out
