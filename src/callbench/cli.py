"""`cb` command line. Machine-readable JSON on stdout; errors as JSON on stderr, exit 2."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import callbench
from callbench.cases import CompiledCase, load_dataset
from callbench.cases2 import dataset_schema, load_dataset_v2
from callbench.controller.factory import fixtures_enabled
from callbench.errors import CallBenchError
from callbench.gates.gate import evaluate, load_policy
from callbench.replay.digest import logical_run_digest, receipt_run_digest
from callbench.replay.replayer import replay_case
from callbench.replay.runner import execute_run
from callbench.storage import Store

DEFAULT_DATASET = "datasets/contract"
DEFAULT_POLICY = "policies/p01.toml"
DEFAULT_POLICY_V2 = "policies/p02.toml"


def _load(dataset: str | Path) -> tuple[int, dict[str, Any]]:
    """Load a dataset of either schema. Returns (schema_version, cases)."""
    version = dataset_schema(dataset)
    return (2, dict(load_dataset_v2(dataset))) if version == 2 else (1, dict(load_dataset(dataset)))


def _wpolicy(args: argparse.Namespace) -> Any:
    from callbench.workflow_policy import load_workflow_policy

    return load_workflow_policy(getattr(args, "workflow_policy", None))[0]


def _home(args: argparse.Namespace) -> Path:
    return Path(args.home or os.environ.get("CB_HOME") or Path.home() / ".local/share/callbench")


def _store(args: argparse.Namespace) -> Store:
    return Store(_home(args) / "runs" / "callbench.db")


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True))


def cmd_validate(args: argparse.Namespace) -> int:
    version, cases = _load(args.dataset)
    _print(
        {
            "status": "ok",
            "dataset": str(args.dataset),
            "schema_version": version,
            "cases": sorted(cases),
        }
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    version, cases = _load(args.dataset)
    if version == 2:
        return _run_v2(args, cases)
    store = _store(args)
    try:
        ids = args.cases.split(",") if args.cases else None
        summary = execute_run(
            store,
            args.run_id,
            cases,
            args.agent,
            allow_fixtures=fixtures_enabled(),
            case_ids=ids,
        )
        summary["db"] = str(store.path)
        _print(summary)
        return 2 if summary["harness_error"] or summary["status"] != "complete" else 0
    finally:
        store.close()


def _run_v2(args: argparse.Namespace, cases: dict[str, Any]) -> int:
    from callbench.recovery import run_lock
    from callbench.replay.runner2 import execute_run_v2

    home = _home(args)
    with run_lock(home):
        store = _store(args)
        try:
            ids = args.cases.split(",") if args.cases is not None else None
            summary = execute_run_v2(
                store, args.run_id, cases, args.agent,
                allow_fixtures=fixtures_enabled(), case_ids=ids, policy=_wpolicy(args), home=home,
            )  # fmt: skip
            summary["db"] = str(store.path)
            _print(summary)
            return 2 if summary["harness_error"] or summary["status"] != "complete" else 0
        finally:
            store.close()


def cmd_resume(args: argparse.Namespace) -> int:
    from callbench.recovery import resume_run_v2, run_lock

    version, cases = _load(args.dataset)
    if version != 2:
        raise CallBenchError("resume supports schema-2 datasets only")
    home = _home(args)
    with run_lock(home):
        store = _store(args)
        try:
            out = resume_run_v2(
                store, args.run_id, cases, allow_fixtures=fixtures_enabled(), policy=_wpolicy(args), home=home
            )  # fmt: skip
            _print(out)
            return 0 if out["status"] == "complete" else 2
        finally:
            store.close()


def cmd_backup(args: argparse.Namespace) -> int:
    from callbench.backup import create_backup
    from callbench.recovery import run_lock

    with run_lock(_home(args)):
        _print(create_backup(_home(args), Path(args.dest)))
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    from callbench.backup import restore_backup

    _print(restore_backup(Path(args.src), _home(args)))
    return 0


def cmd_verify_artifacts(args: argparse.Namespace) -> int:
    from callbench.artifacts import verify_artifacts

    store = _store(args)
    try:
        out = verify_artifacts(store, _home(args), args.run)
        _print(out)
        return 0 if out["ok"] else 2
    finally:
        store.close()


def cmd_matrix(args: argparse.Namespace) -> int:
    from callbench.matrix import coverage_report

    version, cases = _load(args.dataset)
    if version != 2:
        raise CallBenchError("the coverage matrix applies to schema-2 datasets")
    report = coverage_report(Path(args.dataset) / "matrix.json", cases)
    _print(report)
    return 0 if report["complete"] else 2


def _release_gate(args: argparse.Namespace) -> int:
    """Evaluate a preregistered comparison and publish the decision record. Provenance: P06."""
    from callbench.release.evaluate import Inputs, evaluate_comparison, publish
    from callbench.release.trust import trust_dir

    home = _home(args)
    record = evaluate_comparison(
        Inputs(
            home=home,
            trust=trust_dir(args),
            comparison_id=args.comparison,
            policy=Path(args.policy),
            repo=Path(args.repo) if args.repo else None,
        )
    )
    name = Path(args.comparison).name or "invalid"
    publish(record, home / "decisions" / name)
    _print(record)
    return int(record["exit_code"])


def cmd_gate(args: argparse.Namespace) -> int:
    """Contract gate (``--run``) or release gate (``--comparison``). Provenance: extended in P06."""
    if (args.run is None) == (args.comparison is None):
        raise CallBenchError("give exactly one of --run (contract) or --comparison (release)")
    if args.comparison is not None:
        if args.policy is None or args.baseline is not None:
            raise CallBenchError("--comparison needs --policy and takes no --baseline")
        return _release_gate(args)
    if args.trust is not None or args.repo is not None:
        raise CallBenchError("--trust and --repo apply only to --comparison")
    version, cases = _load(args.dataset)
    policy = load_policy(args.policy or (DEFAULT_POLICY_V2 if version == 2 else DEFAULT_POLICY))
    store = _store(args)
    try:
        result = evaluate(
            store, args.run, cases, policy, baseline_run_id=args.baseline,
            workflow_policy=_wpolicy(args) if version == 2 else None,
        )  # fmt: skip
        _print(result.to_dict())
        return result.exit_code
    finally:
        store.close()


def cmd_replay(args: argparse.Namespace) -> int:
    version, cases = _load(args.dataset)
    if args.case not in cases:
        raise CallBenchError(f"case {args.case!r} is not in the dataset")
    store = _store(args)
    try:
        if version == 2:
            from callbench.replay.replayer2 import replay_case_v2

            out = replay_case_v2(
                store, args.run, cases[args.case], _wpolicy(args),
                reexecute=args.reexecute, allow_fixtures=fixtures_enabled(),
            )  # fmt: skip
            if args.json:
                _print(out)
            else:
                print("\n".join(out["timeline"]))
                for sc in out["scores"]:
                    print(f"  [{sc['status']:<5}] {sc['metric']}: {sc['reason']}")
            if args.reexecute:
                print(f"re-execution digest matches stored digest: {out['reexecution_matches']}")
                return 0 if out["reexecution_matches"] else 2
            return 0
        out = replay_case(
            store,
            args.run,
            cases[args.case],
            reexecute=args.reexecute,
            allow_fixtures=fixtures_enabled(),
        )
        if not args.json:
            print(f"replay of {args.run} / {args.case}")
            print("\n".join(out["timeline"]))
            for s in out["scores"]:
                print(f"  [{s['status']:<5}] {s['metric']}: {s['reason']}")
        else:
            _print(out)
        if args.reexecute:
            print(f"re-execution digest matches stored digest: {out['reexecution_matches']}")
            return 0 if out["reexecution_matches"] else 2
        return 0
    finally:
        store.close()


def cmd_digest(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        from callbench.gates.gate import persisted_schema

        first = store.query_one("SELECT case_id FROM cases WHERE run_id=? LIMIT 1", (args.run,))
        if first is not None and persisted_schema(store, args.run, str(first["case_id"])) == 2:
            from callbench.replay.digest2 import logical_run_digest_v2, receipt_run_digest_v2

            _print(
                {
                    "run_id": args.run,
                    "receipt_v2": receipt_run_digest_v2(store, args.run),
                    "logical_digest": logical_run_digest_v2(store, args.run),
                }
            )
            return 0
        _print(
            {
                "run_id": args.run,
                "receipt_v1": receipt_run_digest(store, args.run),
                "logical_digest": logical_run_digest(store, args.run),
            }
        )
        return 0
    finally:
        store.close()


def cmd_doctor(args: argparse.Namespace) -> int:
    problems: list[str] = []
    checks: dict[str, str] = {
        "callbench": callbench.__version__,
        "python": sys.version.split()[0],
        "sqlite": sqlite3.sqlite_version,
        "network_used_by_runtime": "no",
    }
    if sys.version_info < (3, 10):
        problems.append("Python >= 3.10 required")
    try:
        import pydantic

        checks["pydantic"] = pydantic.VERSION
    except ImportError:
        problems.append("pydantic is not installed (run: make setup)")
    try:
        from zoneinfo import ZoneInfo

        ZoneInfo("Asia/Kolkata")
        checks["tzdata"] = "ok"
    except Exception as exc:
        problems.append(f"timezone data unavailable: {exc}")
    home = _home(args)
    try:
        (home / "runs").mkdir(parents=True, exist_ok=True)
        probe = Store(Path(tempfile.mkdtemp(prefix="cb-doctor-", dir=home / "runs")) / "probe.db")
        probe.close()
        checks["storage_wal_and_migrations"] = "ok"
        shutil.rmtree(probe.path.parent, ignore_errors=True)
    except Exception as exc:
        problems.append(f"storage check failed in {home}: {exc}")
    checks["cb_home"] = str(home)
    checks["free_disk_mb"] = (
        str(shutil.disk_usage(home).free // (1024 * 1024)) if home.exists() else "n/a"
    )
    for dataset in (DEFAULT_DATASET,):
        if Path(dataset).is_dir():
            try:
                checks["contract_dataset_cases"] = str(len(load_dataset(dataset)))
            except CallBenchError as exc:
                problems.append(f"dataset invalid: {exc.message}")
    _print({"checks": checks, "problems": problems, "ok": not problems})
    return 0 if not problems else 2


def cmd_demo_core(args: argparse.Namespace) -> int:
    from callbench.demo import run_demo_core

    return run_demo_core(_home(args), Path(args.dataset), Path(args.policy or DEFAULT_POLICY))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cb", description="CallBench: offline workflow regression and speech evaluation."
    )
    parser.add_argument("--version", action="version", version=f"callbench {callbench.__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, *, dataset: bool = True, policy: bool = False) -> None:
        p.add_argument(
            "--home", help="CB_HOME override (default: $CB_HOME or ~/.local/share/callbench)"
        )
        if dataset:
            p.add_argument(
                "--dataset", default=DEFAULT_DATASET, help="directory of case JSON files"
            )
        if policy:
            p.add_argument(
                "--policy", default=None, help="gate policy TOML (default: by dataset schema)"
            )
        p.add_argument(
            "--workflow-policy", help="workflow policy TOML (schema 2; default: packaged)"
        )

    p = sub.add_parser("validate", help="compile and validate every case and oracle label")
    common(p)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("run", help="execute a dataset against an agent and score it")
    common(p)
    p.add_argument("--run-id", required=True)
    p.add_argument(
        "--agent",
        default="reference",
        help="'reference' or 'defect:<name>' (needs CB_TEST_FIXTURES=1)",
    )
    p.add_argument("--cases", help="comma-separated subset (recorded; the gate checks coverage)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("gate", help="gate a run: exit 0 PASS, 1 BLOCK, 2 ERROR, 3 HOLD")
    common(p, policy=True)
    p.add_argument("--run", help="contract gate: run id to evaluate")
    p.add_argument("--baseline", help="optional baseline run id for regression comparison")
    p.add_argument("--comparison", help="release gate: comparison id under CB_HOME/comparisons")
    p.add_argument("--trust", help="external trust directory (default: CB_TRUST)")
    p.add_argument("--repo", help="release gate: verify this repository HEAD against the approval")
    p.set_defaults(func=cmd_gate)

    p = sub.add_parser("replay", help="show a stored trace, re-score it, optionally re-execute")
    common(p)
    p.add_argument("--run", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--reexecute", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("resume", help="resume an interrupted schema-2 run (idempotent)")
    common(p)
    p.add_argument("--run-id", required=True)
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("backup", help="verified SQLite + artifact backup")
    common(p, dataset=False)
    p.add_argument("--dest", required=True)
    p.set_defaults(func=cmd_backup)

    p = sub.add_parser("restore", help="restore a verified backup into an empty CB_HOME")
    common(p, dataset=False)
    p.add_argument("--src", required=True)
    p.set_defaults(func=cmd_restore)

    p = sub.add_parser("verify-artifacts", help="verify the artifact index of a run")
    common(p, dataset=False)
    p.add_argument("--run", required=True)
    p.set_defaults(func=cmd_verify_artifacts)

    p = sub.add_parser("matrix", help="check scenario-family coverage and controls (schema 2)")
    common(p)
    p.set_defaults(func=cmd_matrix)

    p = sub.add_parser("digest", help="print the logical-output digest of a run")
    common(p, dataset=False)
    p.add_argument("--run", required=True)
    p.set_defaults(func=cmd_digest)

    p = sub.add_parser("doctor", help="check the local environment")
    common(p, dataset=False)
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("demo-core", help="deterministic pass + blocked-regression meta-test")
    common(p, policy=True)
    p.set_defaults(func=cmd_demo_core)

    from callbench.speech.cli import register as register_speech

    register_speech(sub, common, _store, _home, _print)
    from callbench.agent.cli import register as register_agent

    register_agent(sub, common, _store, _home, _print)
    from callbench.p05.cli import register as register_p05

    register_p05(sub, _home, _print)
    from callbench.release.cli import register as register_release

    register_release(sub, _home, _print)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except CallBenchError as exc:
        print(json.dumps(exc.to_dict(), sort_keys=True), file=sys.stderr)
        return 2
    except Exception as exc:  # never a silent success
        print(
            json.dumps({"status": "error", "code": "unexpected", "message": repr(exc)}),
            file=sys.stderr,
        )
        return 2


__all__ = ["main", "CompiledCase"]
