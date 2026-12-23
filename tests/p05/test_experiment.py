from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import sys
from pathlib import Path

import pytest
from p05util import make_items

from callbench.p05 import enrollment, experiment, report, stats
from callbench.p05.journal import P05Error
from callbench.testing.speech_doubles import ScriptedEngine

REFS = [(f"i{n:02d}", f"f{n:02d}", f"secret sentence number {n}", []) for n in range(12)]


def prepare_items(tmp: Path):  # type: ignore[no-untyped-def]
    items = make_items(tmp / "data", REFS, track="pilot")
    manifest = enrollment.build_manifest(items, 3)
    good = {i.audio_sha256: "" for i in items}
    return items, manifest, good


def engines(items, fail: bool = False):  # type: ignore[no-untyped-def]
    from callbench.speech.audio import pcm_sha256, read_wav  # noqa: F401

    perfect = {i.audio_sha256: i.reference or "" for i in items}
    broken = {items[0].audio_sha256} if fail else set()
    return {
        "baseline": (ScriptedEngine(perfect), {"model": "a", "engine_kind": "test-double"}),
        "candidate": (
            ScriptedEngine(perfect, fail_on=broken),
            {"model": "b", "engine_kind": "test-double"},
        ),
    }


def test_paired_run_report_and_public_export(tmp_path: Path) -> None:
    items, manifest, _ = prepare_items(tmp_path)
    out = tmp_path / "exp"
    state = experiment.run_asr(
        out, items, manifest, tmp_path / "data", "pilot", 9, engines(items, True)
    )
    assert state["state"] == "complete" and state["observed"] == state["expected"] == 24
    r = report.write_report(out, items=items)
    c = r["comparisons"]["asr_item_pass"]
    assert c["regression_ids"] == ["i00"] and c["interval"]["families"] == 12
    assert r["evidence"].startswith("TEST DOUBLES")
    assert (
        r["timing_us"]["baseline"]["cold"]["n"] == 1
        and r["timing_us"]["baseline"]["warm"]["n"] == 11
    )
    public = "".join(p.read_text() for p in (out / "public").iterdir())
    assert "secret sentence" not in public and "i00" not in public and str(tmp_path) not in public
    assert "secret sentence" in (out / "failures.jsonl").read_text()


def test_schedule_is_balanced_and_seeded() -> None:
    plan = experiment.schedule([f"u{n}" for n in range(10)], 4)
    assert plan == experiment.schedule([f"u{n}" for n in reversed(range(10))], 4)
    assert sum(order[0] == "baseline" for _, order in plan) == 5


def test_completed_and_stale_experiments_are_immutable(tmp_path: Path) -> None:
    items, manifest, _ = prepare_items(tmp_path)
    args = (items, manifest, tmp_path / "data", "pilot")
    experiment.run_asr(tmp_path / "e", *args, 9, engines(items))
    with pytest.raises(P05Error, match="already complete"):
        experiment.run_asr(tmp_path / "e", *args, 9, engines(items))
    with pytest.raises(P05Error, match="stale_config"):
        experiment.run_asr(tmp_path / "e", *args, 10, engines(items))


def test_relabelling_after_the_run_is_refused(tmp_path: Path) -> None:
    items, manifest, _ = prepare_items(tmp_path)
    experiment.run_asr(
        tmp_path / "e", items, manifest, tmp_path / "data", "pilot", 9, engines(items)
    )
    changed = [items[0].model_copy(update={"reference": "new answer"}), *items[1:]]
    with pytest.raises(P05Error, match="labels changed"):
        report.write_report(tmp_path / "e", items=changed)


CRASH = """
import sys
from pathlib import Path
sys.path.insert(0, {tests!r})
from test_experiment import prepare_items, engines
from callbench.p05 import experiment
items, manifest, _ = prepare_items(Path(sys.argv[1]))
experiment.run_asr(Path(sys.argv[1]) / "e", items, manifest, Path(sys.argv[1]) / "data", "pilot", 9, engines(items))
"""


def test_sigkill_leaves_evidence_and_is_refused_not_resumed(tmp_path: Path) -> None:
    env = {**os.environ, "CB_TEST_FIXTURES": "1", "CB_CRASH_AT": "p05.after_obs"}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).parents[2] / "src"), env.get("PYTHONPATH", "")]
    )
    child = subprocess.run(
        [sys.executable, "-c", CRASH.format(tests=str(Path(__file__).parent)), str(tmp_path)],
        env=env,
    )
    assert child.returncode == -signal.SIGKILL
    state = experiment.status(tmp_path / "e")
    assert (
        state["state"] == "interrupted" and state["observed"] == 1 and len(state["missing"]) == 23
    )
    before = (tmp_path / "e" / "journal.jsonl").read_bytes()
    items = enrollment.load_items(tmp_path / "data" / "enrollment.json")
    manifest = enrollment.build_manifest(items, 3)
    with pytest.raises(P05Error, match="interrupted_run"):
        experiment.run_asr(
            tmp_path / "e", items, manifest, tmp_path / "data", "pilot", 9, engines(items)
        )
    assert (tmp_path / "e" / "journal.jsonl").read_bytes() == before
    r = report.write_report(tmp_path / "e", items=items)
    assert r["state"] == "interrupted"
    assert r["comparisons"]["asr_item_pass"]["status"] == "inconclusive"
    assert json.dumps(r["metrics"]).count("inconclusive") >= 2


def test_word_error_direction_is_explicit_even_at_binary_endpoints() -> None:
    pairs = {"a": ("f1", 0.0, 1.0), "b": ("f2", 1.0, 0.0)}
    result = stats.paired_summary(pairs, 1, lower_is_better=True)
    assert result["regression_ids"] == ["a"]
    assert result["improvement_ids"] == ["b"]
    assert result["both_pass"] is None and result["exact_test"]["p_value"] is None
    assert stats.paired_summary(pairs, 1)["regression_ids"] == ["b"]


def test_linked_families_and_frozen_enrollment(tmp_path: Path) -> None:
    items, _, _ = prepare_items(tmp_path)
    items[0] = items[0].model_copy(update={"related_families": [items[1].family_id]})
    manifest = enrollment.build_manifest(items, 3)
    out = tmp_path / "exp"
    experiment.run_asr(out, items, manifest, tmp_path / "data", "pilot", 9, engines(items))
    r = report.write_report(out, items=items)
    assert r["comparisons"]["asr_item_pass"]["interval"]["families"] == len(items) - 1
    items[0] = items[0].model_copy(update={"family_id": "reassigned"})
    with pytest.raises(P05Error, match="enrollment changed"):
        report.write_report(out, items=items)


def test_completion_marker_alone_is_insufficient(tmp_path: Path) -> None:
    journal = experiment.open_experiment(tmp_path, {"units": ["u"]}, "fixture")
    journal.append("complete", "complete", "fixture", {})
    with pytest.raises(P05Error, match="assigned observations"):
        experiment.status(tmp_path)


def test_split_assignment_is_independent_of_json_key_order(tmp_path: Path) -> None:
    items = make_items(tmp_path / "data", REFS, track="evaluation")
    ratios = {"development": 2, "sealed": 1, "calibration": 1}
    reverse = dict(reversed(list(ratios.items())))
    assert enrollment.build_manifest(items, 2, ratios=ratios) == enrollment.build_manifest(
        items, 2, ratios=reverse
    )


def test_changed_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    items, manifest, _ = prepare_items(tmp_path)
    monkeypatch.setattr(experiment, "pcm_sha256", lambda pcm: "changed")
    with pytest.raises(P05Error, match="changed between"):
        experiment.run_asr(
            tmp_path / "e", items, manifest, tmp_path / "data", "pilot", 9, engines(items)
        )


def test_player_exit_failure_is_visible() -> None:
    from callbench.p05.paced import PipeOutput

    output = PipeOutput(f'"{sys.executable}" -c "import sys; sys.stdin.buffer.read(); sys.exit(7)"')
    output.write(bytes(128))
    with pytest.raises(P05Error, match="status 7"):
        output.close()
