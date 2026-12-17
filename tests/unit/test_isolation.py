"""Architecture boundaries are enforced by tests, not by convention."""

from __future__ import annotations

import ast
from pathlib import Path

import callbench
from callbench.contracts import PublicScenario

SRC = Path(callbench.__file__).resolve().parent


def imports_of(path: Path) -> set[str]:
    mods: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def test_scorer_never_imports_agent_side_code():
    forbidden = (
        "callbench.controller",
        "callbench.tools",
        "callbench.replay",
        "callbench.testing",
        "callbench.gates",
        "callbench.cases",
    )
    for path in (SRC / "scoring").glob("*.py"):
        bad = [m for m in imports_of(path) if m.startswith(forbidden)]
        assert not bad, f"{path.name} imports {bad}"


def test_agent_side_code_never_imports_scorer_or_labels():
    for pkg in ("controller", "testing"):
        for path in (SRC / pkg).glob("*.py"):
            bad = [
                m
                for m in imports_of(path)
                if m.startswith(("callbench.scoring", "callbench.cases", "callbench.gates"))
            ]
            assert not bad, f"{pkg}/{path.name} imports {bad}"
            assert "OracleLabel" not in path.read_text()


def test_agent_receives_only_public_fields():
    assert set(PublicScenario.model_fields) == {
        "opaque_case_id",
        "locale",
        "virtual_now_utc",
        "timezone",
    }


def test_agent_prompt_inputs_exclude_answer_keys(cases):
    pub = PublicScenario.from_scenario(cases["cb-001"].scenario).model_dump_json()
    for secret in ("09:30", "required_order", "forbidden", "expected", "family", "split", "fault"):
        assert secret not in pub


def test_defect_fixtures_are_not_reachable_from_reference_agent():
    text = (SRC / "controller" / "callback.py").read_text()
    assert "testing" not in text and "defect" not in text.lower()
