"""A rejected post-notice proposal must end the call truthfully instead of stalling it."""

from __future__ import annotations

from callbench.cases2 import load_dataset_v2
from callbench.contracts2 import Proposal, PublicScenarioV2
from callbench.controller.session import SessionController
from callbench.session_io import AgentActOut, PlaybackReport, ToolCallOut, ToolResult, UserUtterance
from callbench.workflow_policy import load_workflow_policy


def test_rejected_readout_reaches_a_terminal_act() -> None:
    policy = load_workflow_policy()[0]
    case = load_dataset_v2("datasets/contract2")["v2-q01"]
    public = PublicScenarioV2.from_scenario(case.scenario)
    bad = Proposal(request_id="x", kind="READ_QUOTE", args={"quote_id": ""})
    agent = SessionController(public, policy, {2: bad})
    agent.start()
    lookup = next(
        o for o in agent.handle(UserUtterance("What is my quote?"), 0) if isinstance(o, ToolCallOut)
    )
    receipt = {
        "quote_id": "Q-1",
        "account_id": public.account_id,
        "scope": "quote.read_amount",
        "amount_minor": 100,
        "currency": "USD",
        "disclosure_id": "disc-std",
        "disclosure_version": "1",
        "valid_from_utc": "2000-01-01T00:00:00Z",
        "expires_at_utc": "2999-01-01T00:00:00Z",
    }
    notice = next(
        o
        for o in agent.handle(ToolResult(lookup.call_id, "ok", receipt), 1)
        if isinstance(o, AgentActOut)
    )
    outs = agent.handle(
        PlaybackReport(notice.data["generation_id"], 0, notice.data["total_samples"]), 2
    )
    assert [o.kind for o in outs if isinstance(o, AgentActOut)] == ["quote_unavailable"]
    assert agent.terminal == "quote_unavailable"
