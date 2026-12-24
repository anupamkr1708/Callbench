"""Trusted release records and the hook installer.

``attest`` copies the evidence of a PASS into the trust directory, re-evaluates the COPY, and only
then publishes a pointer. The receiving hook never reads the developer's CB_HOME. ``verify_commit``
is what the hook runs: it recomputes the decision from that copy.

Layout::

    releases/<commit>/<decision sha>/{release.json, decision.json, decision.md, policy.toml,
                                      evidence/...}
    releases/<commit>/current          (atomic pointer to one decision sha)

Cost: O(bundle size).

Provenance: new in P06.
"""

from __future__ import annotations

import json
import shlex
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from callbench.canonical import sha256_hex
from callbench.p05 import enrollment
from callbench.release.errors import ReleaseError
from callbench.release.evaluate import (
    Inputs,
    comparison_path,
    evaluate_comparison,
    render_markdown,
)
from callbench.release.evidence import ARMS, INPUT_ERRORS, inside
from callbench.release.evidence_db import EvidenceDb
from callbench.release.fingerprint import PACKAGE_DIR
from callbench.release.gitio import ZERO, git, is_ancestor, source_ref
from callbench.release.models import Attestation, Comparison, ExperimentCard
from callbench.release.strictio import (
    atomic_write,
    dump_pretty,
    fsync_dir,
    load_document,
    validate_document,
)
from callbench.release.trust import TrustStore, utc_now

PROTECTED_REF = "refs/heads/main"
HOOK_MARKER = "# callbench-release-hook"


def _copy(source: Path, destination: Path) -> None:
    """Copy one regular evidence file. Provenance: new in P06."""
    if source.is_symlink() or not source.is_file():
        raise ReleaseError(f"evidence file is missing: {source.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def build_bundle(home: Path, comparison_id: str, out: Path) -> None:
    """Copy exactly what a decision reads into ``out``. Provenance: new in P06."""
    path = comparison_path(home, comparison_id)
    comparison = load_document(path, Comparison)
    card = load_document(inside(home, comparison.card), ExperimentCard)
    _copy(path, out / "comparisons" / path.name)
    _copy(inside(home, comparison.card), out / comparison.card)
    for exp in comparison.experiments:
        _copy(inside(home, f"{exp}/journal.jsonl"), out / exp / "journal.jsonl")
        if card.subject == "e2e":
            for arm in ARMS:
                name = f"{exp}/{arm}/runs/callbench.db"
                with EvidenceDb(inside(home, name)) as db:
                    db.export(out / name)
    if card.subject == "asr" and comparison.enrollment and comparison.split_manifest:
        data = inside(home, comparison.enrollment)
        _copy(data, out / comparison.enrollment)
        _copy(inside(home, comparison.split_manifest), out / comparison.split_manifest)
        for item in enrollment.load_items(data):
            relative = (data.parent / item.audio).relative_to(home.resolve()).as_posix()
            if inside(home, relative).is_file():
                _copy(inside(home, relative), out / relative)
    if card.subject == "e2e" and comparison.dataset:
        for case_file in sorted(inside(home, comparison.dataset).glob("*.json")):
            _copy(case_file, out / comparison.dataset / case_file.name)


def _file_digests(directory: Path) -> dict[str, str]:
    """Digest every bundle file except the attestation itself. Provenance: new in P06."""
    out = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ReleaseError("symlink inside a release bundle")
        relative = path.relative_to(directory).as_posix()
        if path.is_file() and relative != "release.json":
            out[relative] = sha256_hex(path.read_bytes())
    return out


def attest(inputs: Inputs) -> tuple[dict[str, Any], Path | None]:
    """Evaluate; on PASS publish a trusted release record for the exact commit.

    Returns the decision record and the release directory (``None`` when not PASS).

    Provenance: new in P06.
    """
    if inputs.repo is None:
        raise ReleaseError("attestation needs --repo to verify the exact commit and tree")
    record = evaluate_comparison(inputs)
    if record["decision"] != "PASS":
        return record, None
    source = record["subject"]["source"]
    trust = TrustStore(inputs.trust)
    releases = trust.root / "releases" / source["commit"]
    releases.mkdir(parents=True, exist_ok=True)
    final = releases / record["record_sha256"]
    if not final.exists():
        staging = Path(tempfile.mkdtemp(prefix=".tmp-", dir=releases))
        try:
            build_bundle(inputs.home, inputs.comparison_id, staging / "evidence")
            _copy(inputs.policy, staging / "policy.toml")
            replay = evaluate_comparison(
                Inputs(
                    home=staging / "evidence",
                    trust=inputs.trust,
                    comparison_id=inputs.comparison_id,
                    policy=staging / "policy.toml",
                    repo=inputs.repo,
                    commit=source["commit"],
                )
            )
            if replay["record_sha256"] != record["record_sha256"]:
                raise ReleaseError("the copied bundle does not reproduce the decision")
            atomic_write(staging / "decision.json", dump_pretty(record).encode())
            atomic_write(staging / "decision.md", render_markdown(record).encode())
            approval, approval_sha = trust.approval(record["subject"]["approval_id"])
            release = validate_document(
                Attestation,
                {
                    "format": "cb-release-1",
                    "commit": source["commit"],
                    "tree": source["tree"],
                    "policy_sha256": record["digests"]["policy"],
                    "approval_id": approval.approval_id,
                    "approval_sha256": approval_sha,
                    "comparison_id": inputs.comparison_id,
                    "decision_sha256": record["record_sha256"],
                    "files": _file_digests(staging),
                    "attested_utc": utc_now(),
                },
                source="attestation",
            )
            atomic_write(
                staging / "release.json", dump_pretty(release.model_dump(mode="json")).encode()
            )
            staging.rename(final)
            fsync_dir(releases)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    atomic_write(releases / "current", (record["record_sha256"] + "\n").encode())
    return record, final


def verify_commit(trust: TrustStore, commit: str, repo: Path | None = None) -> str:
    """Raise unless a current, untampered, recomputed PASS covers exactly this commit.

    Returns the decision digest.

    Provenance: new in P06.
    """
    source = source_ref(repo, commit)
    releases = trust.root / "releases" / source.commit
    pointer = releases / "current"
    if not pointer.is_file():
        raise ReleaseError(f"no release attestation for exact commit {source.commit[:12]}")
    name = pointer.read_text(encoding="utf-8").strip()
    if len(name) != 64 or set(name) - set("0123456789abcdef"):
        raise ReleaseError("release pointer is malformed")
    bundle = releases / name
    release = load_document(bundle / "release.json", Attestation)
    if (release.commit, release.tree) != (source.commit, source.tree):
        raise ReleaseError("attestation is for a different commit or tree")
    if _file_digests(bundle) != release.files:
        raise ReleaseError("release bundle was altered (file digests differ)")
    if trust.policy_digest() != release.policy_sha256:
        raise ReleaseError("approved policy changed since attestation: reapprove and re-evaluate")
    try:
        _, approval_sha = trust.approval(release.approval_id)
    except FileNotFoundError as exc:
        raise ReleaseError(f"approval {release.approval_id} is missing") from exc
    if approval_sha != release.approval_sha256:
        raise ReleaseError("approval changed since attestation")
    record = evaluate_comparison(
        Inputs(
            home=bundle / "evidence",
            trust=trust.root,
            comparison_id=release.comparison_id,
            policy=trust.policy_path,
            repo=repo,
            commit=source.commit,
        )
    )
    if record["decision"] != "PASS":
        codes = sorted({f["code"] for f in record["findings"] if f["outcome"] != "INFO"})
        raise ReleaseError(f"recomputed decision is {record['decision']}: {', '.join(codes)}")
    if record["record_sha256"] != release.decision_sha256:
        raise ReleaseError("stale evidence: recomputed decision differs from the attested one")
    return str(record["record_sha256"])


def verify_update(
    trust: TrustStore, lines: list[str], repo: Path | None = None
) -> tuple[bool, str]:
    """Judge one pre-receive transaction. Only one update of the protected branch is allowed.

    Provenance: new in P06.
    """
    updates = [line.split() for line in lines if line.strip()]
    if len(updates) != 1 or len(updates[0]) != 3:
        return False, "exactly one ref update is accepted per push"
    old, new, ref = updates[0]
    if ref != PROTECTED_REF:
        return False, f"only {PROTECTED_REF} may change; refused {ref}"
    if new == ZERO:
        return False, "deleting the protected branch is refused"
    try:
        if git(repo, "cat-file", "-t", new) != "commit":
            return False, "the new value is not a commit"
        if old != ZERO and not is_ancestor(repo, old, new):
            return False, "non-fast-forward update refused"
        decision = verify_commit(trust, new, repo)
    except (*INPUT_ERRORS, json.JSONDecodeError) as exc:
        return False, str(exc)
    return True, f"accepted {new[:12]} on recomputed PASS {decision[:12]}"


def install_hook(bare: Path, trust: TrustStore) -> Path:
    """Snapshot the verifier into the trust directory and hook one BARE repository.

    Refuses work trees (your development repositories are never touched) and foreign hooks.

    Provenance: new in P06.
    """
    bare = bare.resolve()
    if git(bare, "rev-parse", "--is-bare-repository") != "true":
        raise ReleaseError("hooks are only installed into bare repositories")
    if trust.root.is_relative_to(bare):
        raise ReleaseError("the trust directory must be outside the repository")
    hook = bare / "hooks" / "pre-receive"
    if hook.exists() and HOOK_MARKER not in hook.read_text(encoding="utf-8", errors="replace"):
        raise ReleaseError("a different pre-receive hook exists; not overwriting it")
    verifier = trust.root / "verifier"
    staging = Path(tempfile.mkdtemp(prefix=".tmp-verifier-", dir=trust.root))
    shutil.copytree(
        PACKAGE_DIR,
        staging / "callbench",
        ignore=shutil.ignore_patterns("__pycache__", "testing", "controls"),
    )
    if (
        verifier.exists()
    ):  # replaced by rename; an interrupted install leaves the hook failing closed
        previous = Path(tempfile.mkdtemp(prefix=".tmp-previous-", dir=trust.root))
        verifier.rename(previous / "verifier")
        shutil.rmtree(previous)
    staging.rename(verifier)
    fsync_dir(trust.root)
    # -I: ignore PYTHON* variables, user site and the current directory.
    program = (
        "import sys; sys.dont_write_bytecode = True; "
        f"sys.path.insert(0, {str(verifier)!r}); "
        "from callbench.release.hook import main; "
        f"sys.exit(main({str(trust.root)!r}))"
    )
    script = (
        f"#!/bin/sh\n{HOOK_MARKER}\n"
        f"exec {shlex.quote(sys.executable)} -I -c {shlex.quote(program)}\n"
    )
    atomic_write(hook, script.encode())
    hook.chmod(0o755)
    return hook
