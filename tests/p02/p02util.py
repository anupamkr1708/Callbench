"""Shared helpers for the P02 tests."""

from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Any

from callbench.cases2 import CompiledCaseV2, compile_case_v2, load_dataset_v2
from callbench.replay.runner2 import execute_run_v2
from callbench.storage import Store

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "datasets" / "contract2"
POLICY = ROOT / "policies" / "p02.toml"
KOL = {"clock": "2026-12-17T04:30:00Z", "timezone": "Asia/Kolkata"}


def dataset() -> dict[str, CompiledCaseV2]:
    return load_dataset_v2(DATASET)


def raw_case(case_id: str) -> dict[str, Any]:
    return copy.deepcopy(json.loads((DATASET / f"{case_id}.json").read_text()))


def fresh_store() -> Store:
    return Store(Path(tempfile.mkdtemp()) / "t.db", synchronous="OFF")


def run_cases(
    cases: dict[str, CompiledCaseV2], agent: str = "reference", run_id: str = "r"
) -> tuple[Store, dict[str, Any]]:
    store = fresh_store()
    summary = execute_run_v2(store, run_id, cases, agent, allow_fixtures=True)
    return store, summary


def score_map(store: Store, case_id: str, run_id: str = "r") -> dict[str, tuple[str, str]]:
    return {
        str(r["metric_id"]): (str(r["status"]), str(r["reason"]))
        for r in store.query(
            "SELECT metric_id, status, reason FROM scores WHERE run_id=? AND case_id=?",
            (run_id, case_id),
        )
    }


def run_one(
    raw: dict[str, Any] | CompiledCaseV2, agent: str = "reference"
) -> tuple[Store, dict[str, tuple[str, str]], str]:
    case = raw if isinstance(raw, CompiledCaseV2) else compile_case_v2(raw)
    store, _ = run_cases({case.case_id: case}, agent)
    att = store.query_one("SELECT status FROM attempts WHERE case_id=?", (case.case_id,))
    assert att is not None
    return store, score_map(store, case.case_id), str(att["status"])


def passed(scores: dict[str, tuple[str, str]]) -> bool:
    return scores.get("task_success", ("missing", ""))[0] == "pass"


def build_callback(
    case_id: str,
    utterances: list[tuple[str, str]],
    oracle: dict[str, Any],
    *,
    ctx: dict[str, str] | None = None,
    tools: dict[str, Any] | None = None,
    stimuli: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """A caller that says each (text, act) in turn after every slot_readback/clarify; the last ends on terminal acts."""
    nodes = []
    for i, (text, act) in enumerate(utterances):
        nxt = f"n{i + 1}" if i + 1 < len(utterances) else None
        edges = (
            [{"on": ["slot_readback", "clarify", "clarify_civil", "ask_slot"], "goto": nxt}]
            if nxt
            else [{"on": ["booked", "failure_notice"], "goto": "END"}]
        )
        nodes.append({"node_id": f"n{i}", "say": text, "act": act, "edges": edges})
    return {
        "schema_version": 2, "case_id": case_id, "family_id": "generated", "split": "contract", "matrix_ids": [],
        **(ctx or KOL), "account_id": "acct-100",
        "caller": {"version": 2, "start": "n0", "max_turns": 20, "nodes": nodes},
        "tools": tools or {}, "stimuli": stimuli or [], "proposals": [], "oracle": oracle,
    }  # fmt: skip
