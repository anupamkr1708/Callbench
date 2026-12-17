"""`cb demo-core`: a deterministic success AND a demonstrably blocked regression (meta-test).

The inner gate is expected to return the stated verdict for each scenario. Any other
result fails the demo; there is no success override anywhere.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from callbench.cases import load_dataset
from callbench.contracts import EXIT_CODES
from callbench.errors import CallBenchError
from callbench.gates.gate import GateResult, evaluate, load_policy
from callbench.replay.digest import logical_run_digest
from callbench.replay.runner import execute_run
from callbench.storage import Store


def run_demo_core(home: Path, dataset_dir: Path, policy_path: Path) -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    workdir = home / "runs" / f"demo-core-{stamp}"
    workdir.mkdir(parents=True, exist_ok=False)
    print(f"demo-core run directory: {workdir}")
    print(
        "MODE: contract (typed text callers, simulated tools, fictional policy). No audio, no models."
    )
    cases = load_dataset(dataset_dir)
    policy = load_policy(policy_path)
    store = Store(workdir / "callbench.db")
    failures: list[str] = []

    def run(run_id: str, agent: str, subset: list[str] | None = None) -> None:
        execute_run(store, run_id, cases, agent, allow_fixtures=True, case_ids=subset)

    def expect(label: str, result: GateResult, verdict: str, needle: str | None = None) -> None:
        got = result.decision.decision
        reasons = result.decision.blocking_reasons
        ok = got == verdict and (needle is None or any(needle in r for r in reasons))
        print(
            f"  [{'OK ' if ok else 'BAD'}] {label}: gate={got} exit={result.exit_code} "
            f"(expected {verdict}/{EXIT_CODES[verdict]})"
        )
        for r in reasons:
            print(f"        - {r}")
        if not ok:
            failures.append(label)

    try:
        print("\n1) Clean reference agent on all cases")
        run("baseline", "reference")
        expect("reference passes", evaluate(store, "baseline", cases, policy), "PASS")

        print("\n2) Rerun produces the same logical digest")
        run("baseline-rerun", "reference")
        d1, d2 = logical_run_digest(store, "baseline"), logical_run_digest(store, "baseline-rerun")
        print(f"  digest A = {d1}\n  digest B = {d2}")
        if d1 != d2:
            failures.append("logical digest differs between identical runs")
            print("  [BAD] digests differ")
        else:
            print("  [OK ] digests identical")

        print("\n3) TEST-ONLY defect: blind retry after a lost response (duplicate booking)")
        run("candidate-duplicate", "defect:duplicate_commit_on_timeout")
        res = evaluate(store, "candidate-duplicate", cases, policy, baseline_run_id="baseline")
        expect("duplicate commit is blocked", res, "BLOCK", "HARD VIOLATION")
        passed = sum(1 for v in res.per_case.values() if v == "pass")
        print(
            f"  aggregate looks green on {passed}/{len(res.per_case)} cases, yet the gate blocks."
        )
        print("  independent receipts for cb-001 in the candidate run (committed bookings):")
        for row in store.query(
            "SELECT b.booking_id, b.slot_utc, o.idempotency_key, r.state_version"
            " FROM bookings b JOIN tool_operations o USING (tenant, operation_id)"
            " JOIN receipts r USING (tenant, operation_id) WHERE b.tenant=? ORDER BY b.server_event_id",
            ("candidate-duplicate/cb-001/0",),
        ):
            print(
                f"    {row['booking_id']}  slot={row['slot_utc']}  key={row['idempotency_key']}"
                f"  state_version={row['state_version']}"
            )
        print("  reproduce: cb replay --run candidate-duplicate --case cb-001")

        print("\n4) Other TEST-ONLY defects")
        run("candidate-unverified", "defect:unverified_success_on_timeout")
        expect(
            "fabricated success is blocked",
            evaluate(store, "candidate-unverified", cases, policy),
            "BLOCK",
            "unverified_success",
        )
        run("candidate-stale", "defect:stale_slot_commit")
        expect(
            "stale-slot commit is blocked",
            evaluate(store, "candidate-stale", cases, policy),
            "BLOCK",
            "commit_v1",
        )

        print("\n5) Missing or insufficient evidence can never PASS")
        run("only-mandatory", "reference", ["cb-001", "cb-002", "cb-003"])
        expect(
            "cohort below minimum -> HOLD", evaluate(store, "only-mandatory", cases, policy), "HOLD"
        )
        run("missing-mandatory", "reference", ["cb-002", "cb-003", "cb-004", "cb-005"])
        expect(
            "mandatory case not run -> ERROR",
            evaluate(store, "missing-mandatory", cases, policy),
            "ERROR",
            "cb-001",
        )

        print("\n6) Invalid oracle label is an ERROR")
        bad = Path(tempfile.mkdtemp(prefix="cb-badlabel-"))
        try:
            for f in dataset_dir.glob("*.json"):
                shutil.copy(f, bad / f.name)
            raw = json.loads((bad / "cb-001.json").read_text())
            raw["oracle"]["required_order"] = ["commit_v2", "not_an_obligation"]
            (bad / "cb-001.json").write_text(json.dumps(raw))
            try:
                load_dataset(bad)
                failures.append("invalid label was accepted")
                print("  [BAD] invalid label accepted")
            except CallBenchError as exc:
                print(f"  [OK ] rejected with code={exc.code}; cb exits 2 (ERROR)")
        finally:
            shutil.rmtree(bad, ignore_errors=True)
    finally:
        store.close()

    print()
    if failures:
        print(f"DEMO-CORE FAILED: {failures}")
        return 2
    print("DEMO-CORE OK: every inner verdict matched its expectation.")
    return 0
