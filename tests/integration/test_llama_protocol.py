"""Real llama-server process and protocol. Set CB_LLAMA_SERVER and CB_PROTOCOL_GGUF.

With the random-weight protocol file this proves transport, grammar and limits only.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from callbench.agent.contracts import PlannerInput, validate_output
from callbench.agent.planner import LlamaServerPlanner, llama_server, peak_rss_kb

BINARY, MODEL = os.environ.get("CB_LLAMA_SERVER"), os.environ.get("CB_PROTOCOL_GGUF")
pytestmark = pytest.mark.skipif(not (BINARY and MODEL), reason="llama.cpp protocol assets not set")


def test_real_server_round_trip_is_bounded_and_repeatable(tmp_path: Path) -> None:
    assert BINARY and MODEL
    request = PlannerInput((), "Book me tomorrow at 3 pm.", {"today": "2026-03-02"}, ("ABSTAIN",))
    with llama_server(Path(BINARY), Path(MODEL), tmp_path / "log") as (url, pid):
        planner = LlamaServerPlanner(url)
        first, second = planner.plan(request), planner.plan(request)
        assert peak_rss_kb(pid)
    assert first.outcome in {"ok", "truncated"}, first
    assert (first.raw_output, first.outcome) == (second.raw_output, second.outcome)
    assert int(str(first.meta["predicted_tokens"])) <= 64
    assert first.raw_output.startswith('{"action":"')
    if first.outcome == "ok":
        assert validate_output(first, ("SET_SLOT",) + request.allowed).error in {
            None,
            "unsupported_action",
            "invalid_output:ValidationError",
            "invalid_output:empty_slot",
        }
