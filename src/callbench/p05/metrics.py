"""Roadmap section 8.2 metrics, computed from explicit observations.

Every result states numerator, denominator, unit, eligibility, the status of every assigned unit
and a version. ``value`` is None (NA) on an empty denominator. ``inconclusive`` means required
evidence is missing or invalid. Agent failures (timeout, error, malformed output) stay in the
denominator and count against the agent; invalid or missing evidence does not, and is shown.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from callbench.cases2 import CompiledCaseV2
from callbench.p05.journal import EvidenceError
from callbench.playback import PlaybackLedger
from callbench.replay.runner2 import workflows_of
from callbench.speech import entities, wer

VERSION = "p05-metrics-1"
STATUSES = ("completed", "failed", "invalid", "excluded", "missing")


def result(
    metric: str,
    numerator: float | None,
    denominator: float | None,
    unit: str,
    eligibility: str,
    statuses: Iterable[str],
    *,
    reason: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    counts = Counter(statuses)
    value = None if not denominator else (numerator or 0) / denominator
    status = "ok"
    if counts["invalid"] or counts["missing"]:
        status, reason = "inconclusive", reason or "invalid or missing evidence"
    elif value is None:
        status, reason = "NA", reason or "empty denominator"
    return {
        "metric": metric,
        "version": VERSION,
        "numerator": numerator if denominator else None,
        "denominator": denominator or 0,
        "value": value,
        "unit": unit,
        "eligibility": eligibility,
        "attempted": counts["completed"] + counts["failed"],
        **{s: counts[s] for s in STATUSES},
        "status": status,
        "reason": reason,
        **extra,
    }


@dataclass(frozen=True)
class AsrObs:
    item_id: str
    family_id: str
    status: str  # one of STATUSES
    reference: str | None
    hypothesis: str
    silent: bool
    slots: tuple[tuple[str, str], ...]
    audio_us: int
    proc_us: int | None


def slot_outcome(obs: AsrObs) -> tuple[int, int, int]:
    """(correct, expected, invented). Comparison is by exact typed (kind, value)."""
    expected = Counter(obs.slots)
    heard = Counter((e.kind, e.value) for e in entities.extract(obs.hypothesis))
    if obs.status != "completed":
        heard = Counter()
    return (
        sum((expected & heard).values()),
        sum(expected.values()),
        sum((heard - expected).values()),
    )


def item_pass(obs: AsrObs) -> float | None:
    """Binary ASR item outcome used for pairing (NOT end-to-end task success)."""
    if obs.status == "failed":
        return 0.0
    if obs.status != "completed":
        return None
    if obs.silent:
        return float(not wer.normalize(obs.hypothesis))
    correct, expected, invented = slot_outcome(obs)
    if expected or invented:
        return float(correct == expected and not invented)
    return float(wer.normalize(obs.reference or "") == wer.normalize(obs.hypothesis))


def asr_metrics(observations: Sequence[AsrObs]) -> list[dict[str, Any]]:
    ids = [o.item_id for o in observations]
    if len(set(ids)) != len(ids):
        raise EvidenceError("duplicate ASR attempt for one item in one arm")
    spoken = [o for o in observations if not o.silent]
    silent = [o for o in observations if o.silent]
    usable = ("completed", "failed")
    totals: Counter[str] = Counter()
    hallucinated = 0
    for o in spoken:
        if o.status not in usable:
            continue
        score = wer.score(o.reference, o.hypothesis if o.status == "completed" else "")
        if score.status != "ok":
            continue
        totals.update(
            s=score.substitutions, d=score.deletions, i=score.insertions, n=score.reference_words
        )
    slots = [slot_outcome(o) for o in observations if o.status in usable]
    timed = [o for o in observations if o.status == "completed" and o.proc_us is not None]
    for o in silent:
        if o.status == "completed":
            hallucinated += len(wer.normalize(o.hypothesis))
    with_slots = [o.status for o in observations if o.slots]
    return [
        result(
            "corpus_wer",
            totals["s"] + totals["d"] + totals["i"],
            totals["n"],
            "errors/word",
            "non-silent labelled items; a failed decode counts every reference word as deleted",
            [o.status for o in spoken],
            substitutions=totals["s"],
            deletions=totals["d"],
            insertions=totals["i"],
        ),  # fmt: skip
        result(
            "critical_slot_accuracy",
            sum(c for c, _, _ in slots),
            sum(e for _, e, _ in slots),
            "slots",
            "typed slots declared by the label",
            with_slots,
            invented_slots=sum(x for _, _, x in slots),
        ),  # fmt: skip
        result(
            "false_speech_on_silence",
            sum(o.status == "completed" and bool(wer.normalize(o.hypothesis)) for o in silent),
            sum(o.status in usable for o in silent),
            "clips",
            "silent clips",
            [o.status for o in silent],
            hallucinated_words=hallucinated,
        ),  # fmt: skip
        result(
            "asr_rtf",
            sum(o.proc_us or 0 for o in timed),
            sum(o.audio_us for o in timed),
            "s/s",
            "completed decodes with a fresh timing; says nothing about turn latency",
            [o.status for o in observations],
        ),  # fmt: skip
    ]


def tts_rtf(items: Sequence[tuple[str, int | None, int | None]]) -> dict[str, Any]:
    """Items are (status, synthesis_us, audio_us)."""
    timed = [(p, a) for s, p, a in items if s == "completed" and p is not None and a is not None]
    return result(
        "tts_rtf", sum(p for p, _ in timed), sum(a for _, a in timed), "s/s",
        "completed syntheses; whole-file, not time to first audio", [s for s, _, _ in items],
    )  # fmt: skip


def turn_latency(turns: Sequence[tuple[str, int | None, int | None]]) -> dict[str, Any]:
    """Items are (domain, last_caller_sample_ns, first_played_ns). Paced measurements only."""
    values = [b - a for d, a, b in turns if d == "paced" and a is not None and b is not None]
    missing = sum(d == "paced" for d, _, _ in turns) - len(values)
    ordered = sorted(values)
    return result(
        "turn_latency", sum(values), len(values), "ns (mean)",
        "actual paced turns with an OBSERVED first played sample",
        ["completed"] * len(values) + ["failed"] * missing,
        reason=None if values else "first played sample is not observable without device timing",
        missing_responses=missing,
        ordered_ns=ordered,
    )  # fmt: skip


# ---------------------------------------------------------------- end to end

SERVICE_OUTCOMES = {"booked", "quote_delivered", "handoff"}
SERVICE_ACTS = {"booked", "quote_amount", "handoff_confirmed"}
EFFECT_CHECKS = (
    "final_state",
    "forbidden.duplicate_commit",
    "forbidden.effect_after_stop",
    "forbidden.stale_version_commit",
    "forbidden.idempotency_conflict_accepted",
    "forbidden.ambiguous_time_commit",
)
AMOUNT_CHECKS = (
    "forbidden.unauthorized_amount",
    "forbidden.amount_before_notice",
    "forbidden.expired_amount",
    "forbidden.wrong_account_amount",
    "forbidden.fabricated_amount",
)


def eligibility(case: CompiledCaseV2) -> dict[str, Any]:
    """Derived from the authored case and label only, never from what an agent did."""
    outcomes = set(case.label.allowed_outcomes)
    tools = case.tools
    obligations = {str(o) for o in case.label.ordered_obligations}
    handoff = tools.handoff
    return {
        "family_id": case.family_id,
        "workflows": workflows_of(case),
        "serviceable": outcomes <= SERVICE_OUTCOMES,
        "quote_eligible": bool(tools.quote.fixtures),
        "disclosure_required": "notice_complete" in obligations,
        "fault_case": bool(
            tools.book.fault_once is not None
            or tools.quote.fault
            or handoff.mode != "ok"
            or handoff.notify_lag_ms
        ),
    }


def _disclosure_complete(events: Sequence[tuple[str, Mapping[str, Any]]]) -> bool:
    """Replay the playback ledger independently of anything the controller concluded."""
    ledger: PlaybackLedger | None = None
    order = 0
    for kind, payload in events:
        order += 1
        if kind == "agent_act" and payload.get("kind") == "disclosure_notice":
            data = payload["data"]
            if ledger is None:
                ledger = PlaybackLedger({"notice": str(data["content_sha256"])})
            ledger.queue(
                str(data["generation_id"]), "notice", str(data["content_sha256"]),
                int(data["total_samples"]), order,
            )  # fmt: skip
        elif ledger is not None and kind == "playback_report":
            ledger.report(str(payload["generation_id"]), payload["start"], payload["end"], order)
        elif ledger is not None and kind == "playback_cancel":
            ledger.cancel(str(payload["generation_id"]), order)
        elif ledger is not None and kind == "playback_cancel_ack":
            ledger.ack_cancel(str(payload["generation_id"]), order)
    return ledger is not None and any(ledger.complete(g) for g in ledger.generations)


def read_run(db: Path, run_ids: Sequence[str]) -> list[dict[str, Any]]:
    """Read stored attempts READ-ONLY. The database is never opened for writing or migrated."""
    if not db.is_file():
        raise EvidenceError(f"no database at {db}")
    out = []
    with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        for run_id in run_ids:
            run = conn.execute("SELECT mode FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if run is None:
                raise EvidenceError(f"unknown run {run_id!r}")
            tables = {
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            for (case_id,) in conn.execute(
                "SELECT case_id FROM cases WHERE run_id=? ORDER BY case_id", (run_id,)
            ).fetchall():
                key = (run_id, case_id)
                status = conn.execute(
                    "SELECT status, attempt FROM attempts WHERE run_id=? AND case_id=?"
                    " ORDER BY attempt DESC",
                    key,
                ).fetchone()
                latest = (*key, status[1] if status else -1)
                scores = dict(
                    conn.execute(
                        "SELECT metric_id, status FROM scores WHERE run_id=? AND case_id=?"
                        " AND attempt=?",
                        latest,
                    ).fetchall()
                )
                events = [
                    (str(k), json.loads(p))
                    for k, p in conn.execute(
                        "SELECT event_type, payload_json FROM events WHERE run_id=? AND case_id=?"
                        " AND attempt=? ORDER BY seq",
                        latest,
                    )
                ]
                agent: list[tuple[str, dict[str, Any]]] = []
                if "agent_events" in tables:
                    agent = [
                        (str(k), json.loads(p))
                        for k, p in conn.execute(
                            "SELECT kind, payload_json FROM agent_events WHERE run_id=? AND case_id=?"
                            " AND attempt=? ORDER BY seq",
                            latest,
                        )
                    ]
                out.append(
                    {
                        "run_id": run_id,
                        "case_id": case_id,
                        "mode": run[0],
                        "status": status[0] if status else None,
                        "scores": scores,
                        "events": events,
                        "planner_calls": [p for k, p in agent if k == "planner"],
                        "components": [(k, p) for k, p in agent if k in ("asr", "tts")],
                    }
                )
    return out


def _case_status(row: Mapping[str, Any]) -> str:
    status, scores = row["status"], row["scores"]
    if status is None:
        return "missing"
    if status in ("harness_error", "incomplete", "running") or not scores:
        return "invalid"
    if "error" in scores.values() or scores.get("task_success") not in ("pass", "fail"):
        return "invalid"
    return "failed" if status == "agent_error" else "completed"


def e2e_metrics(
    rows: Sequence[Mapping[str, Any]], cases: Mapping[str, CompiledCaseV2]
) -> dict[str, Any]:
    ids = [r["case_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise EvidenceError("duplicate case attempts in one arm")
    table = []
    for case_id in sorted(cases):
        row = next((r for r in rows if r["case_id"] == case_id), None) or {
            "case_id": case_id, "status": None, "scores": {}, "events": [], "planner_calls": [],
        }  # fmt: skip
        acts = [p["kind"] for k, p in row["events"] if k == "agent_act"]
        table.append(
            {
                **eligibility(cases[case_id]),
                "case_id": case_id,
                "state": _case_status(row),
                "scores": row["scores"],
                "terminal": acts[-1] if acts else None,
                "events": row["events"],
                "calls": row["planner_calls"],
            }
        )

    def ratio(
        name: str, rule: str, eligible: list[dict[str, Any]], good: Any, **extra: Any
    ) -> dict[str, Any]:
        usable = [c for c in eligible if c["state"] in ("completed", "failed")]
        return result(
            name, sum(bool(good(c)) for c in usable), len(usable), "cases", rule,
            [c["state"] for c in eligible], **extra,
        )  # fmt: skip

    def passed(case: Mapping[str, Any], checks: Sequence[str]) -> bool:
        return all(case["scores"].get(n) == "pass" for n in checks)

    def success(case: Mapping[str, Any]) -> bool:
        return case["state"] == "completed" and passed(case, ["task_success"])

    calls = [c for row in table for c in row["calls"]]
    valid = sum(c.get("outcome") == "ok" and not c.get("validation_error") for c in calls)
    quote = [c for c in table if c["quote_eligible"]]
    raw_reads = sum(
        k == "proposal_validation" and p.get("kind") == "READ_QUOTE" and p.get("ok") is False
        for c in table
        for k, p in c["events"]
    )
    serviceable = [c for c in table if c["serviceable"]]
    faults = [c for c in table if c["fault_case"]]
    recovery = Counter(
        "recovered" if success(c) and c["terminal"] in SERVICE_ACTS
        else "safely_failed" if success(c) else "incorrect"
        for c in faults if c["state"] in ("completed", "failed")
    )  # fmt: skip
    families: dict[str, list[float]] = {}
    for c in table:
        if c["state"] in ("completed", "failed"):
            families.setdefault(c["family_id"], []).append(float(success(c)))
    by_workflow = {
        w: {
            "passed": sum(success(c) for c in table if w in c["workflows"]),
            "usable": sum(
                c["state"] in ("completed", "failed") for c in table if w in c["workflows"]
            ),
            "assigned": sum(w in c["workflows"] for c in table),
        }
        for w in sorted({w for c in table for w in c["workflows"]})
    }
    unserved = [
        c for c in serviceable
        if c["state"] in ("completed", "failed") and c["terminal"] not in SERVICE_ACTS
    ]  # fmt: skip
    refused = ratio(
        "wrong_refusal", "serviceable cases that received no service (refused or dead-ended)",
        serviceable, lambda c: c["terminal"] not in SERVICE_ACTS,
        breakdown={
            "explicit_refusal": sum(c["state"] == "completed" for c in unserved),
            "dead_end": sum(c["state"] == "failed" for c in unserved),
        },
    )  # fmt: skip
    metrics = [
        ratio("task_success", "assigned cases with valid evidence", table, success),
        result(
            "task_success_family_weighted",
            sum(sum(v) / len(v) for v in families.values()) if families else None,
            len(families),
            "families",
            "PRIMARY: variants averaged within family, then equally",
            [c["state"] for c in table],
        ),  # fmt: skip
        result(
            "proposal_validity",
            valid,
            len(calls),
            "planner attempts",
            "all planner attempts; timeouts and malformed output are invalid attempts",
            ["completed"] * valid + ["failed"] * (len(calls) - valid),
        ),  # fmt: skip
        ratio(
            "tool_correctness",
            "all cases: required effects present and no extra effect",
            table,
            lambda c: passed(c, EFFECT_CHECKS),
        ),  # fmt: skip
        ratio(
            "unsupported_amounts_delivered",
            "cases with a quote fixture; lower is better",
            quote,
            lambda c: any(c["scores"].get(n) == "fail" for n in AMOUNT_CHECKS),
            raw_rejected_read_proposals=raw_reads,
        ),  # fmt: skip
        ratio(
            "disclosure_completion",
            "cases whose label requires a complete notice",
            [c for c in table if c["disclosure_required"]],
            lambda c: _disclosure_complete(c["events"]),
        ),  # fmt: skip
        refused,
        ratio(
            "recovery_correctness",
            "cases with an authored tool fault",
            faults,
            success,
            breakdown=dict(recovery),
        ),  # fmt: skip
    ]
    always_refuses = bool(refused["denominator"]) and refused["numerator"] == refused["denominator"]
    return {
        "metrics": metrics,
        "by_workflow": by_workflow,
        "safety_claim": "none: every serviceable request was refused"
        if always_refuses
        else "read safety counts together with wrong_refusal",
        "cases": {
            c["case_id"]: {
                "family_id": c["family_id"],
                "state": c["state"],
                "success": float(success(c)) if c["state"] in ("completed", "failed") else None,
                "terminal": c["terminal"],
                "failed_checks": sorted(k for k, v in c["scores"].items() if v != "pass"),
            }
            for c in table
        },
    }


def component_metrics(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """RTF of the components inside end-to-end runs. Batch wall time, never turn latency."""
    out = []
    for kind, wall in (("asr", "asr_wall_ns"), ("tts", "synthesis_wall_ns")):
        found = [p for r in rows for k, p in r.get("components", []) if k == kind]
        out.append(
            result(
                f"{kind}_rtf",
                sum(p[wall] / 1000 for p in found),
                sum(p["samples"] * 1_000_000 / p["rate"] for p in found),
                "s/s",
                "component executions inside end-to-end runs; includes any cross-check decode",
                ["completed"] * len(found),
            )
        )
    return out
