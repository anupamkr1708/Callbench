"""The external trust directory: everything an incoming change must not be able to write.

    <trust>/policy.toml           the active approved policy
    <trust>/approvals/<id>.json   (+ .sig when signatures are enforced)
    <trust>/cards/<id>.json       the approved card, read by the preregistered runner
    <trust>/allowed_signers       optional; its presence makes SSH signatures mandatory
    <trust>/baseline.json         append-only baseline history (promotion and rollback)
    <trust>/ledger.jsonl          hash-chained record of every preregistered run
    <trust>/releases/<commit>/    attestation and evidence bundle
    <trust>/verifier/callbench/   pinned verifier used by the receiving hook

Trust comes from WHERE these files live: the directory must be outside the evidence root and the
submitted work tree. Signatures use OpenSSH (``ssh-keygen -Y``); no cryptography is implemented
here. Boundary: whoever can write this directory owns the gate.

Provenance: new in P06.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from callbench.canonical import canonical_json, digest_of, sha256_hex
from callbench.p05.journal import Journal, P05Error, read_journal
from callbench.release.errors import ManifestError, SignatureError, TrustError
from callbench.release.models import (
    Approval,
    ArmIdentity,
    BaselineEntry,
    BaselineRegistry,
    ExperimentCard,
    ReleasePolicy,
    SourceRef,
)
from callbench.release.strictio import (
    atomic_write,
    document_digest,
    dump_pretty,
    load_document,
    publish_once,
    read_text_limited,
    validate_document,
)

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10 only
    import tomli as tomllib

SIGN_NAMESPACE = "callbench-approval"


def utc_now() -> str:
    """Current UTC second in the contract format. Provenance: new in P06."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: UP017 (3.10)


def load_policy(path: Path) -> tuple[ReleasePolicy, str]:
    """Parse and validate a release policy TOML; returns it with its canonical digest.

    Provenance: new in P06.
    """
    text = read_text_limited(path)
    try:
        raw = tomllib.loads(text)
        canonical_json(raw)  # refuses floats and non-finite numbers
    except (tomllib.TOMLDecodeError, TypeError, ValueError) as exc:
        raise ManifestError(f"{path.name}: not a valid policy: {exc}") from exc
    policy = validate_document(ReleasePolicy, raw, source=path.name)
    return policy, document_digest(policy)


def trust_dir(args: argparse.Namespace) -> Path:
    """``--trust``, else ``CB_TRUST``, else the per-user config directory. Provenance: P06."""
    default = Path.home() / ".config/callbench/trust"
    return Path(getattr(args, "trust", None) or os.environ.get("CB_TRUST") or default)


class TrustStore:
    """Read and owner-write access to one trust directory. Provenance: new in P06."""

    def __init__(self, root: Path, *, outside: Sequence[Path] = ()) -> None:
        """``outside`` lists trees that must not contain the trust directory.

        Provenance: new in P06.
        """
        self.root = root.resolve()
        for untrusted in outside:
            if self.root.is_relative_to(untrusted.resolve()):
                raise TrustError("the trust directory is inside an untrusted tree")

    @property
    def policy_path(self) -> Path:
        """The active approved policy. Provenance: new in P06."""
        return self.root / "policy.toml"

    @property
    def ledger_path(self) -> Path:
        """Preregistered run ledger. Provenance: new in P06."""
        return self.root / "ledger.jsonl"

    def approval(self, approval_id: str) -> tuple[Approval, str]:
        """Load an approval, verifying its signature when signers are configured.

        Provenance: new in P06.
        """
        path = self.root / "approvals" / f"{approval_id}.json"
        approval = load_document(path, Approval)
        if approval.approval_id != approval_id:
            raise ManifestError("approval file name and approval_id differ")
        signers = self.root / "allowed_signers"
        if signers.exists():
            self._verify_signature(path, signers, approval.owner)
        return approval, document_digest(approval)

    def _verify_signature(self, path: Path, signers: Path, owner: str) -> None:
        """OpenSSH detached signature check over the exact file bytes. Provenance: new in P06."""
        signature = path.with_name(path.name + ".sig")
        if not signature.is_file():
            raise SignatureError("approval is unsigned but signatures are required")
        command = ["ssh-keygen", "-Y", "verify", "-f", str(signers), "-I", owner]
        command += ["-n", SIGN_NAMESPACE, "-s", str(signature)]
        try:
            done = subprocess.run(
                command, input=path.read_bytes(), capture_output=True, timeout=30, check=False
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise SignatureError(f"cannot run ssh-keygen: {exc}") from exc
        if done.returncode != 0:
            raise SignatureError("approval signature does not verify for its owner")

    def card(self, approval_id: str) -> ExperimentCard:
        """The approved card as stored at approval time. Provenance: new in P06."""
        approval, _ = self.approval(approval_id)
        card = load_document(self.root / "cards" / f"{approval_id}.json", ExperimentCard)
        if document_digest(card) != approval.card_sha256:
            raise TrustError("stored card does not match the approval")
        return card

    def registry(self) -> BaselineRegistry:
        """Baseline history; empty when none was initialised. Provenance: new in P06."""
        path = self.root / "baseline.json"
        if not path.exists():
            return BaselineRegistry(format="cb-baseline-1", entries=[])
        return load_document(path, BaselineRegistry)

    def baseline(self, subject: str) -> tuple[ArmIdentity, str] | None:
        """Current approved baseline identity and digest for a subject. Provenance: new in P06."""
        for entry in reversed(self.registry().entries):
            if entry.subject == subject:
                return entry.identity, digest_of(entry.identity)
        return None

    def append_baseline(
        self,
        *,
        subject: str,
        action: str,
        identity: ArmIdentity,
        owner: str,
        reason: str,
        approval_id: str | None = None,
    ) -> BaselineEntry:
        """Append one history entry; nothing earlier is rewritten. Provenance: new in P06."""
        entries = self.registry().entries
        if action == "init" and self.baseline(subject) is not None:
            raise TrustError(f"a {subject} baseline already exists; use promote or rollback")
        entry = validate_document(
            BaselineEntry,
            {
                "seq": len(entries) + 1,
                "subject": subject,
                "action": action,
                "identity": identity,
                "owner": owner,
                "reason": reason,
                "approval_id": approval_id,
                "utc": utc_now(),
            },
            source="baseline entry",
        )
        registry = BaselineRegistry(format="cb-baseline-1", entries=[*entries, entry])
        atomic_write(
            self.root / "baseline.json", dump_pretty(registry.model_dump(mode="json")).encode()
        )
        return entry

    def rollback(self, *, subject: str, to_seq: int, owner: str, reason: str) -> BaselineEntry:
        """Re-adopt an earlier identity as a new entry; old approvals become stale again.

        Provenance: new in P06.
        """
        match = [e for e in self.registry().entries if e.seq == to_seq and e.subject == subject]
        if not match:
            raise TrustError(f"no {subject} baseline entry with seq {to_seq}")
        return self.append_baseline(
            subject=subject,
            action="rollback",
            identity=match[0].identity,
            owner=owner,
            reason=reason,
        )

    def ledger(self) -> list[dict[str, Any]]:
        """Verified ledger rows, oldest first. Provenance: new in P06."""
        if not self.ledger_path.exists():
            return []
        try:
            return read_journal(self.ledger_path)
        except P05Error as exc:
            raise TrustError(f"run ledger is corrupt: {exc}") from exc

    def register_run(self, approval_id: str, repetition: int, data: dict[str, Any]) -> None:
        """One run per approval and repetition, ever. A retry needs a new approval.

        Provenance: new in P06.
        """
        try:
            Journal(self.ledger_path).append(
                "run_started", f"{approval_id}/{repetition}", "batch", data
            )
        except P05Error as exc:
            raise TrustError(
                f"stale_retry: repetition {repetition} of {approval_id} was already started "
                f"(stop rule: approve a new id). {exc}"
            ) from exc

    def register_finish(self, approval_id: str, repetition: int, journal_sha256: str) -> None:
        """Anchor a finished journal outside CB_HOME: any later edit becomes detectable.

        Provenance: new in P06.
        """
        try:
            Journal(self.ledger_path).append(
                "run_finished",
                f"{approval_id}/{repetition}",
                "batch",
                {"journal_sha256": journal_sha256},
            )
        except P05Error as exc:
            raise TrustError(f"this run was already finalised: {exc}") from exc

    def approve(
        self,
        *,
        card: ExperimentCard,
        policy_path: Path,
        source: SourceRef,
        approval_id: str,
        owner: str,
        note: str,
        sign_key: Path | None = None,
    ) -> Approval:
        """Freeze card, policy, baseline and source under a new approval id (owner action).

        Provenance: new in P06.
        """
        policy, policy_sha = load_policy(policy_path)
        for name in ("claim", "subject", "track", "primary_metric", "timing_mode"):
            if getattr(policy, name) != getattr(card, name):
                raise TrustError(f"policy and card disagree on {name}")
        unknown = sorted(set(policy.mandatory_units) - {u.unit_id for u in card.units})
        if unknown:
            raise TrustError(f"mandatory units are not in the card: {unknown}")
        current = self.baseline(card.subject)
        if current is None:
            raise TrustError(f"initialise the {card.subject} baseline first")
        if current[0] != card.arms.baseline:
            raise TrustError("card baseline differs from the approved baseline identity")
        approval = validate_document(
            Approval,
            {
                "format": "cb-approval-1",
                "approval_id": approval_id,
                "owner": owner,
                "approved_utc": utc_now(),
                "card_sha256": document_digest(card),
                "policy_sha256": policy_sha,
                "baseline_sha256": current[1],
                "source": source.model_dump(mode="json"),
                "note": note,
            },
            source="approval",
        )
        path = self.root / "approvals" / f"{approval_id}.json"
        if path.exists():
            raise TrustError("approval ids are never reused")
        if (self.root / "allowed_signers").exists() and sign_key is None:
            raise SignatureError("signatures are required: pass --sign-key")
        data = dump_pretty(approval.model_dump(mode="json")).encode()
        publish_once(path, data)
        if sign_key is not None:
            done = subprocess.run(
                ["ssh-keygen", "-Y", "sign", "-f", str(sign_key), "-n", SIGN_NAMESPACE, str(path)],
                capture_output=True,
                timeout=120,
                check=False,
            )
            if done.returncode != 0:
                path.unlink()
                raise SignatureError("ssh-keygen could not sign the approval")
        publish_once(
            self.root / "cards" / f"{approval_id}.json",
            dump_pretty(card.model_dump(mode="json")).encode(),
        )
        atomic_write(self.policy_path, policy_path.read_bytes())
        return approval

    def policy_digest(self) -> str:
        """Digest of the active policy. Provenance: new in P06."""
        return load_policy(self.policy_path)[1]

    def file_digest(self, relative: str) -> str:
        """SHA-256 of a trust file. Provenance: new in P06."""
        return sha256_hex((self.root / relative).read_bytes())
