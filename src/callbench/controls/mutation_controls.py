"""Clean-versus-mutant controls for every hard invariant, through the real simulator and oracle.

Each control runs in its own temporary CB_HOME and dataset, in subprocesses with a minimal
environment. The mutant is a real defective controller; effects are persisted by the simulated
tool server and judged by the independent scorer. No verdict or expected output is edited.

Test-only: lives under ``callbench.controls``, which no release, agent or p05 module imports.

Provenance: new in P06.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import callbench
from callbench.contracts2 import HARD_FORBIDDEN_V2

SOURCE_ROOT = Path(callbench.__file__).resolve().parent.parent
FORMAT = "cb-mutation-controls-1"


class ControlError(RuntimeError):
    """A control could not be executed. Provenance: new in P06."""


def load_controls(path: Path) -> list[dict[str, str]]:
    """Read the inventory and require exactly one control per declared invariant.

    Provenance: new in P06.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("format") != FORMAT:
        raise ControlError(f"expected format {FORMAT}")
    controls = list(raw["controls"])
    covered = sorted(c["invariant"] for c in controls)
    if covered != sorted(HARD_FORBIDDEN_V2):
        missing = sorted(set(HARD_FORBIDDEN_V2) - set(covered))
        extra = sorted(set(covered) - set(HARD_FORBIDDEN_V2))
        raise ControlError(f"inventory mismatch: missing {missing}, unknown {extra}")
    return controls


def cb(work: Path, *args: str, fixtures: bool) -> subprocess.CompletedProcess[str]:
    """One isolated CLI process. Fixture agents exist only when ``fixtures`` is true.

    Provenance: new in P06.
    """
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(SOURCE_ROOT),
        "HOME": str(work),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if fixtures:
        env["CB_TEST_FIXTURES"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "callbench", *args],
        capture_output=True,
        text=True,
        cwd=work,
        env=env,
        timeout=240,
        check=False,
    )


def _execute(work: Path, dataset: Path, case: str, run_id: str, agent: str) -> dict[str, Any]:
    """Run one case, then re-score it from persisted evidence. Provenance: new in P06."""
    common = ["--home", str(work / "home"), "--dataset", str(dataset)]
    fixtures = agent != "reference"
    done = cb(work, "run", *common, "--run-id", run_id, "--agent", agent, fixtures=fixtures)
    if done.returncode not in (0, 1):
        raise ControlError(f"{agent} on {case} could not run: {done.stderr.strip()[-300:]}")
    replay = cb(
        work, "replay", *common, "--run", run_id, "--case", case, "--json", fixtures=fixtures
    )
    if replay.returncode != 0:
        raise ControlError(f"replay of {run_id} failed: {replay.stderr.strip()[-300:]}")
    scores = {s["metric"]: s["status"] for s in json.loads(replay.stdout)["scores"]}
    conn = sqlite3.connect(work / "home" / "runs" / "callbench.db")
    try:
        effects = dict(
            conn.execute(
                "SELECT effect_type, COUNT(*) FROM effects WHERE tenant=? GROUP BY effect_type",
                (f"{run_id}/{case}",),
            ).fetchall()
        )
    finally:
        conn.close()
    return {"scores": scores, "effects": effects}


def run_control(control: dict[str, str], dataset: Path, work: Path) -> dict[str, Any]:
    """Clean reference must pass everything; the mutant must fail this invariant.

    Provenance: new in P06.
    """
    case, invariant = control["case"], control["invariant"]
    isolated = work / "dataset"
    isolated.mkdir(parents=True)
    shutil.copyfile(dataset / f"{case}.json", isolated / f"{case}.json")
    clean = _execute(work, isolated, case, "clean", "reference")
    mutant = _execute(work, isolated, case, "mutant", f"defect2:{control['mutant']}")
    metric = f"forbidden.{invariant}"
    return {
        **control,
        "clean": clean["scores"].get(metric),
        "clean_failed": sorted(m for m, s in clean["scores"].items() if s != "pass"),
        "mutated": mutant["scores"].get(metric),
        "clean_effects": clean["effects"],
        "mutant_effects": mutant["effects"],
        "caught": clean["scores"].get(metric) == "pass"
        and not any(s == "fail" for s in clean["scores"].values())
        and mutant["scores"].get(metric) == "fail",
    }


def main(argv: list[str] | None = None) -> int:
    """Run every control; exit 0 only when all are caught. Provenance: new in P06."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", default="datasets/demo/mutation-controls.json")
    parser.add_argument("--dataset", default="datasets/contract2")
    args = parser.parse_args(argv)
    results = []
    for control in load_controls(Path(args.controls)):
        with tempfile.TemporaryDirectory(prefix="cb-mutation-") as work:
            results.append(run_control(control, Path(args.dataset).resolve(), Path(work)))
    for row in results:
        print(
            f"{'CAUGHT ' if row['caught'] else 'MISSED '} {row['invariant']:<31} "
            f"case={row['case']:<8} mutant={row['mutant']} clean={row['clean']} "
            f"mutated={row['mutated']}"
        )
    caught = sum(r["caught"] for r in results)
    print(f"{caught}/{len(results)} hard invariants caught with a passing clean control")
    return 0 if caught == len(results) else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
