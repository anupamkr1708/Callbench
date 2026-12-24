"""``make demo-regression`` and ``make demo-recovery``: meta-tests over isolated evidence.

demo-regression succeeds (exit 0) only if the INNER contract gate BLOCKS (exit 1) for the declared
reason on the declared case. A different exit code, an ERROR reason or a different hard violation
fails the demo.

demo-recovery keeps that failing run untouched, replays the same case inputs with the corrected
controller as a NEW run, and verifies durable state independently of the gate.

Provenance: new in P06.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from callbench.controls.mutation_controls import cb
from callbench.release.evidence_db import EvidenceDb
from callbench.replay.digest2 import logical_run_digest_v2
from callbench.scoring.receipts2 import verify_ledger


class DemoFailed(RuntimeError):
    """A demo assertion did not hold. Provenance: new in P06."""


def require(condition: bool, message: str) -> None:
    """Explicit assertion that survives ``python -O``. Provenance: new in P06."""
    if not condition:
        raise DemoFailed(message)


def judge(exit_status: int, output: str, expected: list[list[str]]) -> list[str]:
    """Accept only a BLOCK whose hard violations are exactly the declared (case, metric) set.

    A missing, extra or different violation means the gate blocked for another reason than the
    one injected, and the demo fails.

    Provenance: new in P06.
    """
    require(exit_status == 1, f"inner gate exited {exit_status}, expected BLOCK (1)")
    decision = json.loads(output)["decision"]
    require(decision["decision"] == "BLOCK", f"inner decision was {decision['decision']}")
    reasons = [str(r) for r in decision["blocking_reasons"]]
    require(not any(r.startswith("ERROR") for r in reasons), f"unexpected ERROR: {reasons}")
    seen = set()
    for reason in reasons:
        if "HARD VIOLATION" in reason:
            _, case, detail = reason.split(": ", 2)
            seen.add((case, detail.removeprefix("HARD VIOLATION ").split(":", 1)[0]))
    wanted = {(case, metric) for case, metric in expected}
    require(seen == wanted, f"hard violations {sorted(seen)} differ from {sorted(wanted)}")
    return reasons


def prepare(spec: dict[str, Any], root: Path, work: Path) -> tuple[list[str], list[str]]:
    """Run reference and defective candidate over the full dataset in ``work``.

    Provenance: new in P06.
    """
    common = ["--home", str(work / "home"), "--dataset", str(root / spec["dataset"])]
    policy = ["--policy", str(root / spec["policy"])]
    for run_id, agent in (("baseline", "reference"), ("candidate", f"defect2:{spec['mutant']}")):
        done = cb(work, "run", *common, "--run-id", run_id, "--agent", agent, fixtures=True)
        require(done.returncode in (0, 1), f"{run_id} could not run: {done.stderr[-300:]}")
    return common, policy


def gate(work: Path, common: list[str], policy: list[str], run_id: str) -> tuple[int, str]:
    """Inner contract gate against the baseline run. Provenance: new in P06."""
    done = cb(work, "gate", *common, *policy, "--run", run_id, "--baseline", "baseline",
              fixtures=False)  # fmt: skip
    return done.returncode, done.stdout


def demo_regression(spec: dict[str, Any], root: Path, work: Path) -> dict[str, Any]:
    """Prove the gate blocks the injected defect for the right reason. Provenance: new in P06."""
    common, policy = prepare(spec, root, work)
    status, output = gate(work, common, policy, "candidate")
    reasons = judge(status, output, spec["hard_violations"])
    return {"demo": "regression", "inner_exit": status, "reasons": reasons}


def durable_state(db_path: Path, run_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Read persisted effects and verify the ledger without using stored scores.

    Provenance: new in P06.
    """
    case = spec["case"]
    with EvidenceDb(db_path) as db:
        row = db.query_one(
            "SELECT COUNT(*) AS n FROM effects WHERE tenant=? AND effect_type=?",
            (f"{run_id}/{case}", spec["effect_type"]),
        )
        inputs = db.query_one(
            "SELECT case_sha256 FROM cases WHERE run_id=? AND case_id=?", (run_id, case)
        )
        require(row is not None and inputs is not None, f"{run_id} has no record of {case}")
        problems, _ = verify_ledger(db, run_id, case, 0)
        return {
            "effects": int(row["n"]) if row else 0,
            "case_sha256": str(inputs["case_sha256"]) if inputs else "",
            "ledger_problems": problems,
            "logical_sha256": logical_run_digest_v2(db, run_id),
        }


def demo_recovery(spec: dict[str, Any], root: Path, work: Path) -> dict[str, Any]:
    """Failure preserved, corrected replay PASSes, durable state independently confirmed.

    Provenance: new in P06.
    """
    common, policy = prepare(spec, root, work)
    status, output = gate(work, common, policy, "candidate")
    judge(status, output, spec["hard_violations"])
    database = work / "home" / "runs" / "callbench.db"
    failed = durable_state(database, "candidate", spec)

    done = cb(work, "run", *common, "--run-id", "corrected", "--agent", "reference",
              fixtures=False)  # fmt: skip
    require(done.returncode == 0, f"corrected replay failed: {done.stderr[-300:]}")
    status, output = gate(work, common, policy, "corrected")
    require(status == 0, f"corrected run did not PASS (exit {status}): {output[-600:]}")
    fixed = durable_state(database, "corrected", spec)

    require(failed["case_sha256"] == fixed["case_sha256"], "replay used different inputs")
    require(failed["effects"] == 2, f"expected the duplicate to persist, saw {failed['effects']}")
    require(fixed["effects"] == 1, f"corrected run has {fixed['effects']} effects")
    require(not fixed["ledger_problems"], f"ledger: {fixed['ledger_problems']}")
    after = durable_state(database, "candidate", spec)
    require(after == failed, "the original failure evidence changed during recovery")
    for run_id, fixtures in (("candidate", True), ("corrected", False)):
        again = cb(work, "replay", *common, "--run", run_id, "--case", spec["case"],
                   "--reexecute", fixtures=fixtures)  # fmt: skip
        require(again.returncode == 0, f"{run_id} does not re-execute to the same digest")
    return {
        "demo": "recovery",
        "case": spec["case"],
        "original": {"verdict": "BLOCK", "durable_effects": failed["effects"], "preserved": True},
        "corrected": {"verdict": "PASS", "durable_effects": fixed["effects"]},
    }


def main(argv: list[str] | None = None) -> int:
    """Run one demo; 0 only if every assertion holds. Provenance: new in P06."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", choices=["regression", "recovery"])
    parser.add_argument("--spec", default="datasets/demo/regression-demo.json")
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    spec = json.loads((root / args.spec).read_text(encoding="utf-8"))
    run = demo_regression if args.demo == "regression" else demo_recovery
    try:
        with tempfile.TemporaryDirectory(prefix="cb-demo-") as work:
            summary = run(spec, root, Path(work))
    except DemoFailed as exc:
        print(f"DEMO FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    print(f"DEMO PASSED: demo-{args.demo}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
