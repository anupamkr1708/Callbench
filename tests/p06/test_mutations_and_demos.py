"""Mutation inventory, demo meta-tests and the walls between test controls and real runs."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from p06util import ROOT

from callbench.contracts2 import HARD_FORBIDDEN_V2
from callbench.controls import demos, mutation_controls
from callbench.controls.demos import DemoFailed, judge

CONTROLS = mutation_controls.load_controls(ROOT / "datasets/demo/mutation-controls.json")
SPEC = json.loads((ROOT / "datasets/demo/regression-demo.json").read_text())


def test_inventory_covers_every_declared_invariant() -> None:
    assert sorted(c["invariant"] for c in CONTROLS) == sorted(HARD_FORBIDDEN_V2)


def test_inventory_gaps_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    doc = {"format": mutation_controls.FORMAT, "controls": CONTROLS[:-1]}
    path.write_text(json.dumps(doc))
    with pytest.raises(mutation_controls.ControlError, match="missing"):
        mutation_controls.load_controls(path)


@pytest.mark.parametrize("control", CONTROLS, ids=[c["invariant"] for c in CONTROLS])
def test_clean_passes_and_mutant_is_caught(control: dict[str, str], tmp_path: Path) -> None:
    result = mutation_controls.run_control(control, ROOT / "datasets/contract2", tmp_path)
    assert result["clean"] == "pass" and result["mutated"] == "fail", result
    assert result["caught"], result


def test_environment_variable_alone_enables_nothing_on_a_real_path(tmp_path: Path) -> None:
    """With the variable set, model-backed commands still have no route to a defect agent."""
    for command in (["agent", "replay"], ["p05", "bench-e2e"], ["p05", "bench-asr"]):
        done = mutation_controls.cb(tmp_path, *command, "--help", fixtures=True)
        assert done.returncode == 0 and "--asr" in done.stdout, done.stderr
        assert "--agent" not in done.stdout and "defect" not in done.stdout
        refused = mutation_controls.cb(
            tmp_path, *command, "--agent", "defect2:fabricated_amount", fixtures=True
        )
        assert refused.returncode == 2
    # The import graph of every model-backed and release module excludes test fixtures.
    for package in ("agent", "p05", "release"):
        for path in (ROOT / "src/callbench" / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names: list[str] = []
                if isinstance(node, ast.ImportFrom):
                    names = [f"{node.module}.{a.name}" for a in node.names]
                elif isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                barred = ("callbench.testing", "callbench.controls")
                assert not [n for n in names if n.startswith(barred)], path


def test_normal_planner_prompts_never_see_labels_or_controls(tmp_path: Path) -> None:
    """Every model-backable authored case through the production controller."""
    import sys

    sys.path.insert(0, str(ROOT / "tests" / "p04"))
    from p04util import FakeAudio, obedient

    from callbench.agent.planner import messages
    from callbench.agent.replay import Stack, run_agent
    from callbench.cases2 import load_dataset_v2
    from callbench.storage import Store
    from callbench.testing.defects2 import DEFECTS2
    from callbench.testing.planner_doubles import ScriptedPlanner
    from callbench.workflow_policy import load_workflow_policy

    seen: list[str] = []

    class Recording(ScriptedPlanner):
        def plan(self, request):  # type: ignore[no-untyped-def]
            seen.append(json.dumps(messages(request), default=str))
            return super().plan(request)

    cases = load_dataset_v2(ROOT / "datasets/contract2")
    policy = load_workflow_policy()[0]
    audio = FakeAudio(lambda t: t)
    ran = 0
    for number, case_id in enumerate(sorted(cases)):
        store = Store(tmp_path / f"{number}.db", synchronous="OFF")
        try:
            run_agent(
                store,
                "r",
                cases,
                [case_id],
                policy,
                Stack(Recording(obedient), audio, audio, audio),
                tmp_path / f"a{number}",
                real=False,
                config={},
            )
            ran += 1
        except Exception as exc:  # cases whose playback faults cannot be model-backed
            assert "model" in str(exc).lower() or "playback" in str(exc).lower(), exc
        finally:
            store.close()
    assert ran >= 20 and len(seen) >= ran
    text = "\n".join(seen).lower()
    secrets = [*HARD_FORBIDDEN_V2, *DEFECTS2, "forbidden_effects", "expected_final_state"]
    secrets += ["allowed_outcomes", "label_sha256", "approval", "mandatory_units", "defect"]
    secrets += [c.case_id for c in cases.values()]
    secrets += [c.label_sha256 for c in cases.values()]
    assert [s for s in secrets if s.lower() in text] == []


def test_demo_regression_blocks_for_the_declared_reason(tmp_path: Path) -> None:
    summary = demos.demo_regression(SPEC, ROOT, tmp_path)
    assert summary["inner_exit"] == 1


def test_demo_recovery_preserves_the_failure(tmp_path: Path) -> None:
    summary = demos.demo_recovery(SPEC, ROOT, tmp_path)
    assert summary["original"] == {"verdict": "BLOCK", "durable_effects": 2, "preserved": True}
    assert summary["corrected"] == {"verdict": "PASS", "durable_effects": 1}


def _output(decision: str, *reasons: str) -> str:
    return json.dumps({"decision": {"decision": decision, "blocking_reasons": list(reasons)}})


GOOD = "BLOCK: c1: HARD VIOLATION forbidden.duplicate_commit: twice"


@pytest.mark.parametrize(
    ("status", "output"),
    [
        (0, _output("PASS")),
        (2, _output("ERROR", GOOD)),
        (3, _output("HOLD")),
        (1, _output("BLOCK", "BLOCK: c1: final_state: wrong")),
        (1, _output("BLOCK", GOOD, "ERROR: c2 missing")),
        (1, _output("BLOCK", GOOD, "BLOCK: c2: HARD VIOLATION forbidden.effect_after_stop: x")),
        (1, _output("BLOCK", GOOD.replace("c1", "c9"))),
    ],
)
def test_demo_rejects_any_other_outcome_or_reason(status: int, output: str) -> None:
    with pytest.raises(DemoFailed):
        judge(status, output, [["c1", "forbidden.duplicate_commit"]])
    assert judge(1, _output("BLOCK", GOOD), [["c1", "forbidden.duplicate_commit"]]) == [GOOD]
