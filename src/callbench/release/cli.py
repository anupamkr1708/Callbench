"""``cb release`` commands. Owner actions write the trust directory; ``cb gate`` only reads it.

Provenance: new in P06.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from callbench.p05 import enrollment
from callbench.release.errors import ReleaseError
from callbench.release.models import Comparison, ExperimentCard
from callbench.release.strictio import dump_pretty, load_document, publish_once, validate_document
from callbench.release.trust import trust_dir

TRACKS = (
    "fixtures",
    "synthetic_pilot",
    "recorded_pilot",
    "development",
    "calibration",
    "sealed",
    "regression",
)


def register(sub: Any, home_fn: Callable[[Any], Path], emit: Callable[[Any], None]) -> None:
    """Attach ``cb release ...``. Provenance: new in P06."""
    from callbench.release.attest import attest, install_hook, verify_commit
    from callbench.release.changes import changed_paths, classify
    from callbench.release.draft import draft_asr, draft_e2e
    from callbench.release.evaluate import Inputs, comparison_path
    from callbench.release.fingerprint import PACKAGE_DIR, fingerprints, package_reader
    from callbench.release.gitio import clean_source, source_ref
    from callbench.release.trust import TrustStore

    root = sub.add_parser("release", help="preregister, approve, attest and enforce releases")
    commands = root.add_subparsers(dest="release_command", required=True)

    def command(
        name: str, func: Callable[[argparse.Namespace], int], help_text: str, *flags: str
    ) -> argparse.ArgumentParser:
        """One subcommand with required flags. Provenance: new in P06."""
        parser: argparse.ArgumentParser = commands.add_parser(name, help=help_text)
        parser.add_argument("--home", help="CB_HOME override")
        parser.add_argument("--trust", help="external trust directory (default: CB_TRUST)")
        for flag in flags:
            parser.add_argument(flag, required=True)
        parser.set_defaults(func=func)
        return parser

    def store(a: argparse.Namespace) -> TrustStore:
        """Trust directory, which must not sit inside CB_HOME. Provenance: new in P06."""
        path = trust_dir(a)
        path.mkdir(parents=True, exist_ok=True)
        return TrustStore(path, outside=[home_fn(a)])

    def draft(a: argparse.Namespace) -> int:
        """Write a card draft with every digest filled in. Provenance: new in P06."""
        shared = {
            "asr_root": Path(a.asr_root),
            "asr_lock": Path(a.asr_lock),
            "baseline": a.baseline,
            "candidate": a.candidate,
            "threads": a.threads,
            "claim": a.claim,
            "track": a.track,
            "seed": a.seed,
            "repetitions": a.repetitions,
        }
        if a.kind == "asr":
            if not (a.enrollment and a.manifest and a.split):
                raise ReleaseError("asr drafts need --enrollment, --manifest and --split")
            card = draft_asr(
                enrollment_path=Path(a.enrollment),
                manifest_path=Path(a.manifest),
                split=a.split,
                baseline_beam=a.baseline_beam,
                candidate_beam=a.candidate_beam,
                **shared,
            )
        else:
            if not (a.llama_server and a.model_root and a.cases):
                raise ReleaseError("e2e drafts need --llama-server, --model-root and --cases")
            card = draft_e2e(
                dataset=Path(a.dataset),
                case_ids=[c.strip() for c in a.cases.split(",") if c.strip()],
                llama_server=Path(a.llama_server),
                model_root=Path(a.model_root),
                voice=a.voice,
                speed=a.speed,
                **shared,
            )
        publish_once(Path(a.out), dump_pretty(card).encode())
        flags: list[dict[str, Any]] = []
        if a.kind == "asr":  # surfaced for a person to inspect, never auto-accepted
            data = Path(a.enrollment)
            manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
            items = enrollment.load_items(data)
            flags = enrollment.validate(items, manifest, data.parent)["review_required"]
        emit(
            {
                "near_duplicates_to_review": [f["items"] for f in flags],
                "draft": a.out,
                "units": len(card["units"]),
                "fill_in": [k for k, v in card.items() if v in ("", [])],
            }
        )
        return 0

    def baseline(a: argparse.Namespace) -> int:
        """Initialise a baseline from a card's baseline arm. Provenance: new in P06."""
        card = load_document(Path(a.card), ExperimentCard)
        entry = store(a).append_baseline(
            subject=card.subject,
            action="init",
            identity=card.arms.baseline,
            owner=a.owner,
            reason=a.reason,
        )
        emit(entry.model_dump(mode="json"))
        return 0

    def approve(a: argparse.Namespace) -> int:
        """Freeze card, policy, baseline and the clean HEAD commit. Provenance: new in P06."""
        card = load_document(Path(a.card), ExperimentCard)
        _, source = clean_source(PACKAGE_DIR)
        if fingerprints(package_reader()) != card.fingerprints:
            raise ReleaseError("card was drafted against different scorer, tools or prompts")
        approval = store(a).approve(
            card=card,
            policy_path=Path(a.policy),
            source=source,
            approval_id=a.approval_id,
            owner=a.owner,
            note=a.note,
            sign_key=Path(a.sign_key) if a.sign_key else None,
        )
        emit(approval.model_dump(mode="json"))
        return 0

    def compare(a: argparse.Namespace) -> int:
        """Write CB_HOME/comparisons/<id>.json and copy the card beside it. Provenance: P06."""
        home = home_fn(a)
        card = load_document(Path(a.card), ExperimentCard)
        card_name = f"cards/{a.id}.json"
        publish_once(home / card_name, dump_pretty(card.model_dump(mode="json")).encode())
        document = validate_document(
            Comparison,
            {
                "format": "cb-comparison-1",
                "comparison_id": a.id,
                "approval_id": a.approval_id,
                "card": card_name,
                "experiments": [e.strip() for e in a.experiments.split(",") if e.strip()],
                "enrollment": a.enrollment,
                "split_manifest": a.manifest,
                "dataset": a.dataset,
            },
            source="comparison",
        )
        path = comparison_path(home, a.id)
        publish_once(path, dump_pretty(document.model_dump(mode="json")).encode())
        emit({"written": str(path)})
        return 0

    def inputs(a: argparse.Namespace) -> Inputs:
        """Common evaluation inputs. Provenance: new in P06."""
        return Inputs(
            home=home_fn(a),
            trust=trust_dir(a),
            comparison_id=a.comparison,
            policy=Path(a.policy),
            repo=Path(a.repo),
        )

    def attest_command(a: argparse.Namespace) -> int:
        """Publish a trusted record only on PASS. Provenance: new in P06."""
        record, directory = attest(inputs(a))
        emit(
            {
                "decision": record["decision"],
                "record_sha256": record["record_sha256"],
                "attested": str(directory) if directory else None,
                "reasons": [f for f in record["findings"] if f["outcome"] != "INFO"],
            }
        )
        return int(record["exit_code"])

    def promote(a: argparse.Namespace) -> int:
        """Adopt an attested candidate as the next baseline. Provenance: new in P06."""
        trust = store(a)
        commit = source_ref(Path(a.repo), a.commit).commit
        verify_commit(trust, commit, Path(a.repo))
        releases = trust.root / "releases" / commit
        bundle = releases / (releases / "current").read_text(encoding="utf-8").strip()
        record = load_record(bundle)
        approval_id = record["subject"]["approval_id"]
        card = trust.card(approval_id)
        entry = trust.append_baseline(
            subject=card.subject,
            action="promote",
            identity=card.arms.candidate,
            owner=a.owner,
            reason=a.reason,
            approval_id=approval_id,
        )
        emit(entry.model_dump(mode="json"))
        return 0

    def load_record(bundle: Path) -> dict[str, Any]:
        """Stored decision of a verified bundle. Provenance: new in P06."""
        from callbench.release.strictio import loads_strict

        data = loads_strict((bundle / "decision.json").read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ReleaseError("stored decision is not an object")
        return data

    def rollback(a: argparse.Namespace) -> int:
        """Re-adopt an earlier baseline. Provenance: new in P06."""
        entry = store(a).rollback(
            subject=a.subject, to_seq=a.to_seq, owner=a.owner, reason=a.reason
        )
        emit(entry.model_dump(mode="json"))
        return 0

    def history(a: argparse.Namespace) -> int:
        """Baseline history. Provenance: new in P06."""
        emit(store(a).registry().model_dump(mode="json"))
        return 0

    def hook(a: argparse.Namespace) -> int:
        """Install the pre-receive hook into an explicit bare repository. Provenance: P06."""
        emit({"installed": str(install_hook(Path(a.bare), store(a)))})
        return 0

    def changed(a: argparse.Namespace) -> int:
        """Explain whether a diff needs a versioned paired run. Provenance: new in P06."""
        emit(classify(changed_paths(Path(a.repo), a.base, a.head)))
        return 0

    def verify(a: argparse.Namespace) -> int:
        """Run the hook's check for one commit without pushing. Provenance: new in P06."""
        emit({"accepted_decision": verify_commit(store(a), a.commit, Path(a.repo))})
        return 0

    p = command(
        "draft-card",
        draft,
        "draft a preregistration card",
        "--out",
        "--asr-root",
        "--asr-lock",
        "--baseline",
        "--candidate",
    )
    p.add_argument("--kind", choices=["asr", "e2e"], required=True)
    p.add_argument("--claim", choices=["quality_upgrade", "speed_upgrade"], required=True)
    p.add_argument("--track", choices=TRACKS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--repetitions", type=int, default=1)
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--enrollment")
    p.add_argument("--manifest")
    p.add_argument("--split")
    p.add_argument("--baseline-beam", type=int, default=1)
    p.add_argument("--candidate-beam", type=int, default=1)
    p.add_argument("--dataset", default="datasets/contract2")
    p.add_argument("--cases")
    p.add_argument("--llama-server")
    p.add_argument("--model-root")
    p.add_argument("--voice", default="en-us")
    p.add_argument("--speed", type=int, default=175)
    command(
        "baseline-init",
        baseline,
        "register the first baseline",
        "--card",
        "--owner",
        "--reason",
    )
    p = command(
        "approve",
        approve,
        "owner approval of card + policy + HEAD",
        "--card",
        "--policy",
        "--approval-id",
        "--owner",
        "--note",
    )
    p.add_argument("--sign-key", help="OpenSSH private key (required with allowed_signers)")
    p = command(
        "compare",
        compare,
        "write a comparison manifest",
        "--id",
        "--approval-id",
        "--card",
        "--experiments",
    )
    p.add_argument("--enrollment", help="path relative to CB_HOME (ASR)")
    p.add_argument("--manifest", help="path relative to CB_HOME (ASR)")
    p.add_argument("--dataset", help="path relative to CB_HOME (e2e)")
    command(
        "attest",
        attest_command,
        "record a PASS for the exact commit",
        "--comparison",
        "--policy",
        "--repo",
    )
    command("verify", verify, "run the hook's check for one commit", "--commit", "--repo")
    command(
        "promote",
        promote,
        "promote an attested candidate",
        "--commit",
        "--repo",
        "--owner",
        "--reason",
    )
    p = command("rollback", rollback, "re-adopt an earlier baseline", "--owner", "--reason")
    p.add_argument("--subject", choices=["asr", "e2e"], required=True)
    p.add_argument("--to-seq", type=int, required=True)
    command("history", history, "show baseline history")
    command("install-hook", hook, "install the pre-receive hook in a bare repo", "--bare")
    command("changed", changed, "does this diff need a full run?", "--repo", "--base", "--head")
