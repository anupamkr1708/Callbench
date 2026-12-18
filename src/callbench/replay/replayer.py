"""Replay: re-score a stored trace, print its timeline, optionally re-execute and compare."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from callbench.cases import CompiledCase
from callbench.errors import HarnessError
from callbench.replay.digest import latest_attempts, logical_case_digest
from callbench.replay.runner import execute_run
from callbench.scoring.oracle import score_attempt
from callbench.scoring.receipts import receipt_case_digest
from callbench.storage import Store


def timeline(store: Store, run_id: str, case_id: str, attempt: int) -> list[str]:
    lines = []
    for r in store.query(
        "SELECT seq, event_type, logical_time_ms, payload_json, causal_parent_ids FROM events"
        " WHERE run_id=? AND case_id=? AND attempt=? ORDER BY seq",
        (run_id, case_id, attempt),
    ):
        p: dict[str, Any] = json.loads(r["payload_json"])
        if r["event_type"] == "caller_utterance":
            detail = f"caller: {p['text']!r}"
        elif r["event_type"] == "agent_act":
            detail = f"agent[{p['kind']}]: {p['text']}"
        else:
            detail = ", ".join(f"{k}={v}" for k, v in p.items() if k != "public")
        lines.append(f"#{r['seq']:>3} t={r['logical_time_ms']:>6}ms {r['event_type']:<24} {detail}")
    return lines


def replay_case(
    store: Store, run_id: str, case: CompiledCase, *, reexecute: bool, allow_fixtures: bool
) -> dict[str, Any]:
    attempt = latest_attempts(store, run_id).get(case.case_id)
    if attempt is None:
        raise HarnessError(f"run {run_id!r} has no attempt for case {case.case_id!r}")
    receipt_hash = receipt_case_digest(store, run_id, case.case_id, attempt)
    scores = score_attempt(store, run_id, case.case_id, attempt, case.label)
    out: dict[str, Any] = {
        "run_id": run_id,
        "receipt_v1": receipt_hash,
        "case_id": case.case_id,
        "timeline": timeline(store, run_id, case.case_id, attempt),
        "scores": [{"metric": s.metric_id, "status": s.status, "reason": s.reason} for s in scores],
        "stored_digest": logical_case_digest(store, run_id, case.case_id, attempt),
    }
    if reexecute:
        agent = store.query_one("SELECT agent_id FROM runs WHERE run_id=?", (run_id,))
        assert agent is not None
        with tempfile.TemporaryDirectory(prefix="cb-replay-") as tmp:
            scratch = Store(Path(tmp) / "replay.db")
            try:
                execute_run(
                    scratch,
                    "replay",
                    {case.case_id: case},
                    str(agent["agent_id"]),
                    allow_fixtures=allow_fixtures,
                )
                out["reexecuted_receipt_v1"] = receipt_case_digest(
                    scratch, "replay", case.case_id, 0
                )
                out["reexecuted_digest"] = logical_case_digest(scratch, "replay", case.case_id, 0)
            finally:
                scratch.close()
        out["reexecution_matches"] = (
            out["reexecuted_digest"] == out["stored_digest"]
            and out["reexecuted_receipt_v1"] == receipt_hash
        )
    return out
