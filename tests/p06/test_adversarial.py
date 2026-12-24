"""Five adversarial cases added in P06. Each states input, path attacked and required verdict."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable

import pytest
from p06util import Scenario, codes, rechain

from callbench.release.evaluate import render_markdown

Build = Callable[..., Scenario]


def test_adv1_variant_flooding_cannot_manufacture_an_upgrade(scenario: Build) -> None:
    """Input: 40 easy variants of ONE family improve; 12 real families get worse.

    Path: aggregate statistics. Required: never PASS (utterance pooling would report +77 %).
    """

    def family(i: int) -> str:
        return "flood" if i < 40 else f"real{i}"

    s = scenario(
        units=52,
        family=family,
        baseline_ok=lambda i: i >= 40,
        candidate_ok=lambda i: i < 40,
        plan={"families": 10},
    )
    record = s.complete().evaluate()
    arms = record["statistics"]["arms"]
    assert arms["candidate"]["passes"] == 40 and arms["baseline"]["passes"] == 12
    assert record["decision"] == "BLOCK" and codes(record) == {"QUALITY_BELOW_THRESHOLD"}
    assert record["cohort"]["families"] == 13 and record["cohort"]["units"] == 52


def test_adv2_symlinked_experiment_cannot_pull_evidence_from_outside(scenario: Build) -> None:
    """Input: CB_HOME/p05/exp-0 replaced by a symlink to an outside directory.

    Path: comparison -> journal. Required: ERROR.
    """
    s = scenario().complete()
    outside = s.tmp / "outside"
    shutil.move(str(s.home / "p05/exp-0"), outside)
    (s.home / "p05/exp-0").symlink_to(outside, target_is_directory=True)
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "EVIDENCE_CORRUPT" in codes(record)


def test_adv3_self_consistent_rebinding_to_another_commit(scenario: Build) -> None:
    """Input: journal re-chained so it claims a different commit was executed.

    Path: preregistration block (hash chain stays valid). Required: ERROR.
    """
    s = scenario().complete()

    def rebind(rows: list) -> list:
        rows[0]["data"]["release"]["source"]["commit"] = "0" * 40
        return rows

    rechain(s.home / "p05/exp-0/journal.jsonl", rebind)
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "SOURCE_MISMATCH" in codes(record)


def test_adv4_smuggled_override_in_the_comparison(scenario: Build) -> None:
    """Input: comparison manifest with extra ``decision`` and ``summary`` fields.

    Path: incoming manifest. Required: ERROR; nothing submitted is used.
    """
    s = scenario().complete()
    path = s.home / "comparisons/pilot-ab.json"
    body = json.loads(path.read_text())
    body |= {"decision": "PASS", "summary": {"candidate_passes": 24}}
    path.write_text(json.dumps(body))
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "MANIFEST_INVALID" in codes(record)
    assert not record["statistics"]


@pytest.mark.parametrize("text", ["nan", "-inf", "0.05"])
def test_adv5_non_finite_or_float_threshold(scenario: Build, text: str) -> None:
    """Input: policy threshold ``nan``/``-inf``/float, which would defeat comparisons.

    Path: policy loader. Required: ERROR.
    """
    s = scenario().complete()
    policy = s.policy_path.read_text()
    s.policy_path.write_text(policy.replace("min_gain_ppm = 50000", f"min_gain_ppm = {text}"))
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "MANIFEST_INVALID" in codes(record)
    assert "Release decision: ERROR (exit 2)" in render_markdown(record)
