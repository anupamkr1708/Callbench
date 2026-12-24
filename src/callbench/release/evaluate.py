"""THE release evaluation. CLI, attestation and the receiving hook all call this one function.

Order: external approval -> policy -> baseline -> card -> evidence -> rules -> record. A failure
early in the chain becomes an ERROR finding; whatever can still be checked is still checked. The
record holds no timestamps or absolute paths, so equal inputs give byte-equal output.

Provenance: new in P06.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from callbench import __version__
from callbench.canonical import digest_of
from callbench.release.codes import Finding, exit_code, ordered, verdict
from callbench.release.decide import Assessment, decide
from callbench.release.errors import GitError, ManifestError, SignatureError, TrustError
from callbench.release.evidence import INPUT_ERRORS, Evidence, collect, inside
from callbench.release.fingerprint import (
    PACKAGE_DIR,
    fingerprints,
    package_reader,
    tree_reader,
)
from callbench.release.gitio import source_ref
from callbench.release.models import Approval, Comparison, ExperimentCard, ReleasePolicy
from callbench.release.strictio import (
    document_digest,
    dump_pretty,
    load_document,
    publish_once,
)
from callbench.release.trust import TrustStore, load_policy

RECORD_FORMAT = "cb-decision-1"


@dataclass(frozen=True)
class Inputs:
    """Locations of one evaluation. ``repo`` enables the exact-tree check. Provenance: P06."""

    home: Path
    trust: Path
    comparison_id: str
    policy: Path
    repo: Path | None = None
    commit: str | None = None  # the commit being released; default: the approved one


def comparison_path(home: Path, comparison_id: str) -> Path:
    """Where a named comparison lives. Provenance: new in P06."""
    if not comparison_id or Path(comparison_id).name != comparison_id or comparison_id[0] == ".":
        raise ManifestError("comparison must be a plain id, not a path")
    return home / "comparisons" / f"{comparison_id}.json"


def _sealed_reused(ledger: list[dict[str, Any]], approval_id: str, dataset: str) -> bool:
    """Did another approval run this sealed dataset earlier? Provenance: new in P06."""
    for row in ledger:
        owner = str(row["key"]).rpartition("/")[0]
        if owner == approval_id:
            return False
        if row["data"].get("dataset_sha256") == dataset and row["data"].get("track") == "sealed":
            return True
    return False


def _check_source(inputs: Inputs, approval: Approval, card: ExperimentCard) -> list[Finding]:
    """The proposed commit's own blobs must carry the approved scorer, tools and prompts.

    Provenance: new in P06.
    """
    if inputs.repo is None and inputs.commit is None:
        message = "no --repo: the commit's tree was not inspected; attest and the hook require it"
        return [Finding("SOURCE_TREE_NOT_VERIFIED", "comparison", message)]
    try:
        source = source_ref(inputs.repo, inputs.commit or approval.source.commit)
        if source != approval.source:
            message = "proposed commit/tree is not the approved one"
            return [Finding("SOURCE_MISMATCH", "comparison", message)]
        if fingerprints(tree_reader(inputs.repo, source.tree)) != card.fingerprints:
            message = "committed scorer, tools or prompts differ from the card"
            return [Finding("IDENTITY_MISMATCH", "comparison", message)]
    except GitError as exc:
        return [Finding("SOURCE_MISMATCH", "comparison", str(exc)[:300])]
    return []


def evaluate_comparison(inputs: Inputs) -> dict[str, Any]:
    """Return the decision record for one comparison. Provenance: new in P06."""
    findings: list[Finding] = []
    digests: dict[str, Any] = {}
    comparison: Comparison | None = None
    approval: Approval | None = None
    card: ExperimentCard | None = None
    policy: ReleasePolicy | None = None
    evidence = Evidence()
    assessment: Assessment | None = None
    approval_sha = ""

    def fail(code: str, subject: str, exc: object) -> None:
        """Record a load failure. Provenance: new in P06."""
        findings.append(Finding(code, subject, str(exc)[:400]))

    try:
        comparison = load_document(comparison_path(inputs.home, inputs.comparison_id), Comparison)
        if comparison.comparison_id != inputs.comparison_id:
            fail("MANIFEST_INVALID", "comparison", "file name and comparison_id differ")
        digests["comparison"] = document_digest(comparison)
    except FileNotFoundError:
        fail("EVIDENCE_MISSING", "comparison", "comparison manifest not found")
    except INPUT_ERRORS as exc:
        fail("MANIFEST_INVALID", "comparison", exc)

    try:
        policy, digests["policy"] = load_policy(inputs.policy)
    except FileNotFoundError:
        fail("EVIDENCE_MISSING", "policy", "policy file not found")
    except INPUT_ERRORS as exc:
        fail("MANIFEST_INVALID", "policy", exc)

    trust: TrustStore | None = None
    try:
        untrusted = [inputs.home] + ([inputs.repo] if inputs.repo else [])
        trust = TrustStore(inputs.trust, outside=untrusted)
    except TrustError as exc:
        fail("TRUST_INVALID", "trust", exc)

    if trust is not None and comparison is not None:
        try:
            approval, approval_sha = trust.approval(comparison.approval_id)
            digests["approval"] = approval_sha
        except FileNotFoundError:
            fail("APPROVAL_MISSING", comparison.approval_id, "no external approval with this id")
        except SignatureError as exc:
            fail("SIGNATURE_INVALID", comparison.approval_id, exc)
        except INPUT_ERRORS as exc:
            fail("APPROVAL_INVALID", comparison.approval_id, exc)

    if comparison is not None:
        try:
            card = load_document(inside(inputs.home, comparison.card), ExperimentCard)
            digests["card"] = document_digest(card)
        except FileNotFoundError:
            fail("EVIDENCE_MISSING", "card", "experiment card not found")
        except INPUT_ERRORS as exc:
            fail("MANIFEST_INVALID", "card", exc)

    ledger: list[dict[str, Any]] = []
    if trust is not None and approval is not None and card is not None:
        if digests.get("policy") != approval.policy_sha256:
            fail("POLICY_NOT_APPROVED", "policy", "policy differs from the approved digest")
        try:
            current = trust.baseline(card.subject)
            if current is None:
                fail("BASELINE_MISSING", "baseline", f"no approved {card.subject} baseline")
            elif (
                current[1] != approval.baseline_sha256
                or digest_of(card.arms.baseline) != current[1]
            ):
                fail(
                    "BASELINE_MISMATCH",
                    "baseline",
                    "approval or card baseline is not the current approved baseline",
                )
            ledger = trust.ledger()
        except INPUT_ERRORS as exc:
            fail("TRUST_INVALID", "trust", exc)

    if comparison is not None and approval is not None and card is not None:
        findings += _check_source(inputs, approval, card)
        evidence = collect(
            root=inputs.home,
            comparison=comparison,
            card=card,
            approval=approval,
            approval_sha=approval_sha,
            ledger=ledger,
            verifier=fingerprints(package_reader(PACKAGE_DIR)),
        )
        digests["journals"] = dict(sorted(evidence.journals.items()))
        digests["dataset"] = card.dataset_sha256

    if card is not None and policy is not None:
        try:
            evidence.findings = findings + evidence.findings
            assessment = decide(
                card,
                policy,
                evidence,
                sealed_reused=_sealed_reused(
                    ledger, comparison.approval_id if comparison else "", card.dataset_sha256
                ),
            )
            findings = assessment.findings
        except INPUT_ERRORS as exc:
            findings = evidence.findings
            fail("HARNESS_FAILURE", "decision", f"{type(exc).__name__}: {exc}")
    else:
        findings += evidence.findings
    if assessment is None and not findings:
        fail("HARNESS_FAILURE", "decision", "no decision could be made")

    reasons = ordered(findings)
    body: dict[str, Any] = {
        "format": RECORD_FORMAT,
        "decision": verdict(reasons),
        "exit_code": exit_code(reasons),
        "track": card.track if card else None,
        "claim": card.claim if card else None,
        "subject": {
            "comparison_id": inputs.comparison_id,
            "approval_id": comparison.approval_id if comparison else None,
            "kind": card.subject if card else None,
            "changed_factor": card.changed_factor if card else None,
            "source": approval.source.model_dump() if approval else None,
        },
        "provenance": {
            "verifier_version": __version__,
            "verifier_scorer_sha256": fingerprints(package_reader(PACKAGE_DIR)).scorer,
            "evidence_domain": "batch" if evidence.observations else None,
            "question": card.question if card else None,
            "owner": approval.owner if approval else None,
        },
        "digests": digests,
        "cohort": assessment.cohort if assessment else {},
        "statistics": assessment.statistics if assessment else {},
        "findings": [f.to_dict() for f in reasons],
    }
    return {**body, "record_sha256": digest_of(body)}


def render_markdown(record: dict[str, Any]) -> str:
    """Human-readable view of exactly the machine record; it decides nothing.

    Provenance: new in P06.
    """
    subject = record["subject"]
    source = subject["source"] or {}
    lines = [
        f"# Release decision: {record['decision']} (exit {record['exit_code']})",
        "",
        f"Comparison `{subject['comparison_id']}`, approval `{subject['approval_id']}`, "
        f"track `{record['track']}`, claim `{record['claim']}`.",
        f"Commit `{source.get('commit')}`, tree `{source.get('tree')}`.",
        f"Record `{record['record_sha256']}`.",
        "",
        "## Reasons",
        "",
    ]
    if not record["findings"]:
        lines.append("None. Every predeclared requirement was met.")
    for item in record["findings"]:
        refs = f" [{', '.join(item['evidence'])}]" if item["evidence"] else ""
        lines.append(
            f"- **{item['outcome']}** `{item['code']}` {item['subject']}: {item['message']}{refs}"
        )
    stats = record["statistics"]
    if stats:
        lines += ["", "## Results (recomputed from verified evidence)", ""]
        for arm, row in stats["arms"].items():
            text = f"- {arm}: {row['passes']}/{row['observations']} passed"
            if row["reference_words"]:
                text += f", word errors {row['word_errors']}/{row['reference_words']}"
            lines.append(text + f", failed runs {row['failed_runs']}")
        for name in ("success_difference", "speedup"):
            if stats[name]:
                v = stats[name]
                lines.append(
                    f"- {name}: {v['point_ppm']} ppm, interval [{v['low_ppm']}, {v['high_ppm']}] "
                    f"over {v['families']} families"
                )
    if record["cohort"]:
        lines += ["", "## Cohort", ""]
        lines += [f"- {k}: {v}" for k, v in record["cohort"].items()]
    lines += [
        "",
        "Limits: batch wall time only (no turn latency); the local owner of the trust directory",
        "can override enforcement; digests prove consistency, not that a model produced the text.",
        "",
    ]
    return "\n".join(lines)


def publish(record: dict[str, Any], directory: Path) -> Path:
    """Write ``<record sha>.json`` and ``.md`` atomically and immutably. Provenance: new in P06."""
    stem = directory / record["record_sha256"]
    publish_once(stem.with_suffix(".json"), dump_pretty(record).encode())
    publish_once(stem.with_suffix(".md"), render_markdown(record).encode())
    return Path(stem.with_suffix(".json"))
