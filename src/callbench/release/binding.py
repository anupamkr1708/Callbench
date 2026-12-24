"""Runner side of preregistration: refuse to start unless reality matches the approval, then seal.

``prepare`` runs BEFORE any model loads. It checks the signed approval, the committed source, the
scorer/tool/prompt content, hardware, arms, units and seed, then registers the run in the ledger.
``seal_unit`` digests each unit's durable state right after it ran, so later edits are detected.

Boundary: this is the candidate's own harness process. The receiving verifier re-derives
everything it can; it cannot prove that a model binary actually produced the text.

Provenance: new in P06.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from callbench.canonical import digest_of, sha256_hex
from callbench.release.errors import ReleaseError
from callbench.release.evidence_db import EvidenceDb
from callbench.release.fingerprint import PACKAGE_DIR, fingerprints, package_reader
from callbench.release.gitio import clean_source
from callbench.release.models import ExperimentCard, Hardware, Seal
from callbench.release.strictio import document_digest
from callbench.release.trust import TrustStore
from callbench.replay.digest2 import logical_run_digest_v2, receipt_run_digest_v2
from callbench.speech.asr import runtime_info

SEAL_VERSION: Literal["cb-seal-1"] = "cb-seal-1"


def hardware_identity(observed: Mapping[str, Any]) -> Hardware:
    """Reduce a P05 hardware record to the fields a speed claim depends on. Provenance: new in P06."""
    return Hardware(
        machine=str(observed.get("machine") or "unavailable"),
        cpu=str(observed.get("cpu") or "unavailable"),
        cpus=int(observed.get("cpus") or 1),
        affinity=int(observed.get("affinity") or 1),
        mem_total=str(observed.get("mem_total") or "unavailable"),
    )


class PreparedRun:
    """A verified, registered preregistration. Provenance: new in P06."""

    def __init__(self, trust: TrustStore, card: ExperimentCard, binding: dict[str, Any]) -> None:
        """Hold the approved card and the journal binding block. Provenance: new in P06."""
        self.trust = trust
        self.card = card
        self.binding = binding

    def finish(self, journal: Path) -> None:
        """Record the completed journal's digest in the external ledger. Provenance: P06."""
        self.trust.register_finish(
            str(self.binding["approval_id"]),
            int(self.binding["repetition"]),
            sha256_hex(journal.read_bytes()),
        )


def prepare(
    *,
    trust: TrustStore,
    approval_id: str,
    repetition: int,
    experiment_id: str,
    subject: str,
    arms: Mapping[str, Mapping[str, Any]],
    unit_ids: list[str],
    split: str | None,
    seed: int,
    hardware: Mapping[str, Any],
    frozen: Mapping[str, str],
    notice_samples: Mapping[str, int],
) -> PreparedRun:
    """Verify the run against its approval and claim the (approval, repetition) slot.

    Provenance: new in P06.
    """
    approval, approval_sha = trust.approval(approval_id)
    card = trust.card(approval_id)
    repo, source = clean_source(PACKAGE_DIR)
    if trust.root.is_relative_to(repo):
        raise ReleaseError("the trust directory is inside the work tree")
    current = fingerprints(package_reader())
    problems = [
        name
        for name, ok in (
            ("subject", card.subject == subject),
            ("source commit/tree", source == approval.source),
            ("scorer/tools/prompts", current == card.fingerprints),
            ("baseline identity", dict(arms.get("baseline", {})) == card.arms.baseline),
            ("candidate identity", dict(arms.get("candidate", {})) == card.arms.candidate),
            ("unit inventory", sorted(unit_ids) == sorted(u.unit_id for u in card.units)),
            ("split", split is None or {u.split for u in card.units} == {split}),
            ("seed (card seed + repetition)", seed == card.seed + repetition),
            ("repetition index", 0 <= repetition < card.repetitions),
            ("hardware", hardware_identity(hardware) == card.hardware),
            ("runtime versions", runtime_info() == card.runtime),
            ("frozen configuration", dict(frozen) == card.frozen or subject == "asr"),
        )
        if not ok
    ]
    if problems:
        raise ReleaseError(f"run does not match approval {approval_id}: {', '.join(problems)}")
    trust.register_run(
        approval_id,
        repetition,
        {
            "experiment_id": experiment_id,
            "dataset_sha256": card.dataset_sha256,
            "track": card.track,
            "source_commit": source.commit,
        },
    )
    binding = {
        "version": "cb-binding-1",
        "approval_id": approval_id,
        "approval_sha256": approval_sha,
        "card_sha256": document_digest(card),
        "repetition": repetition,
        "source": source.model_dump(mode="json"),
        "fingerprints": current.model_dump(mode="json"),
        "notice_samples": dict(notice_samples),
    }
    return PreparedRun(trust, card, binding)


def seal_unit(db_path: Path, run_id: str) -> dict[str, Any]:
    """Digest one finished run: manifest, logical evidence, receipts and agent events.

    Provenance: new in P06.
    """
    with EvidenceDb(db_path) as db:
        run = db.query_one("SELECT manifest_sha256 FROM runs WHERE run_id=?", (run_id,))
        if run is None:
            raise ReleaseError(f"run {run_id} is not in the database")
        events = db.query(
            "SELECT case_id, attempt, seq, kind, payload_json, payload_sha256 FROM agent_events "
            "WHERE run_id=? ORDER BY case_id, attempt, seq",
            (run_id,),
        )
        return Seal(
            version=SEAL_VERSION,
            run_id=run_id,
            manifest_sha256=str(run["manifest_sha256"]),
            logical_sha256=logical_run_digest_v2(db, run_id),
            receipt_sha256=receipt_run_digest_v2(db, run_id),
            agent_events_sha256=digest_of([dict(e) for e in events]),
        ).model_dump(mode="json")
