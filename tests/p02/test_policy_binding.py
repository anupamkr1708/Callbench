import json

import pytest
from p02util import dataset, fresh_store

from callbench.controller.slots2 import is_human_request, is_quote_request
from callbench.errors import DatasetError, RecoveryError
from callbench.gates.gate import evaluate, load_policy
from callbench.recovery import resume_run_v2
from callbench.replay.runner2 import execute_run_v2
from callbench.workflow_policy import load_workflow_policy


@pytest.mark.parametrize(
    "text",
    [
        "Do not transfer me to a human.",
        "I do not want to speak to a human.",
        "I don't want a quote.",
        "She said I want to talk to an agent.",
        "What happens if I ask for a price?",
    ],
)
def test_mentions_are_not_authority(text):
    assert not is_human_request(text) and not is_quote_request(text)


@pytest.mark.parametrize("selection", [[], ["v2-c01", "v2-c01"]])
def test_ambiguous_cohorts_rejected_before_writes(selection):
    store = fresh_store()
    try:
        with pytest.raises(DatasetError):
            execute_run_v2(
                store, "r", dataset(), "reference", case_ids=selection, allow_fixtures=False
            )
        assert not store.query("SELECT * FROM runs")
    finally:
        store.close()


def test_policy_binding_and_flags():
    store = fresh_store()
    try:
        cases = dataset()
        policy = load_workflow_policy()[0]
        altered = policy.model_copy(update={"tool_timeout_ms": policy.tool_timeout_ms + 1})
        execute_run_v2(store, "r", cases, "defect2:fabricated_amount", allow_fixtures=True)
        manifest = json.loads(store.query_one("SELECT manifest_json FROM runs")["manifest_json"])
        assert manifest["fixture_flags"] == ["test_defect:fabricated_amount"]
        with pytest.raises(RecoveryError, match="policy"):
            resume_run_v2(store, "r", cases, allow_fixtures=True, policy=altered, home=None)
        report = evaluate(
            store, "r", cases, load_policy("policies/p02.toml"), workflow_policy=altered
        )
        assert report.exit_code == 2
        assert is_human_request("Could you transfer me to a representative?")
        assert is_quote_request("Please tell me my premium.")
    finally:
        store.close()
