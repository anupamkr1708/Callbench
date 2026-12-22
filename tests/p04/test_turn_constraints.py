"""Turn constraints and evidence accounting without a model or audio device."""

import json
from pathlib import Path

import pytest

from callbench.agent.contracts import grammar_for
from callbench.speech.listening import ListeningError, run_session, summarize


def test_action_subsets() -> None:
    system = grammar_for(("READ_QUOTE", "ABSTAIN"))
    assert "body ::= read | abstain\n" in system
    caller = grammar_for(("CONFIRM", "CANCEL", "SET_SLOT"))
    assert "body ::= set | said\n" in caller
    assert "CONFIRM" in caller and "CANCEL" in caller and "DECLINE" not in caller
    assert caller == grammar_for(("CANCEL", "CONFIRM", "SET_SLOT", "CANCEL"))


@pytest.mark.parametrize("actions", [(), ("UNKNOWN",), ("CONFIRM", "INVALID")])
def test_invalid_action_set(actions: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        grammar_for(actions)


def test_failed_player_and_partial_sessions(tmp_path: Path) -> None:
    key = {"campaign": "c", "factor": "voice", "trials": {"t": {}}}
    sheet = {"campaign": "c", "trials": [{"trial_id": "t", "first_pass_clip": "a.wav"}]}
    for name, data in (("sheet", sheet), ("key", key)):
        folder = tmp_path / name
        folder.mkdir()
        (folder / f"{name}.json").write_text(json.dumps(data))
    with pytest.raises(ListeningError, match="Playback failed"):
        run_session(tmp_path, "r", "one", "missing-callbench-test-player", lambda _: "", print)
    row = {"campaign": "c", "reviewer": "r", "session": "two", "stage": "first_pass"}
    row["trial_id"] = "t"
    path = tmp_path / "responses-r-two.jsonl"
    path.write_text(json.dumps(row))
    result = summarize(tmp_path)
    assert result["sessions"] == 0 and len(result["excluded_incomplete"]) == 2
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ListeningError, match="duplicate"):
        summarize(tmp_path)
