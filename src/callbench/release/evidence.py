"""Verify both arms' raw evidence and turn it into observations. Nothing submitted is believed.

Inputs are the approved card and the journals plus databases under the evidence root. Scores,
counts and labels are re-derived here: ASR hypotheses are re-scored against enrolled labels, and
end-to-end runs go through the contract gate's own inspection (independent rescoring from trace,
receipts and durable state) and must match the seal taken when they ran.

Every problem becomes a finding; verification continues so that all reasons are reported.

Cost: O(rows of all journals + size of all databases).

Provenance: new in P06.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from callbench.canonical import digest_of, sha256_hex
from callbench.cases2 import load_dataset_v2
from callbench.errors import CallBenchError
from callbench.gates.gate import inspect_case_evidence
from callbench.p05 import enrollment, metrics
from callbench.p05.journal import P05Error, _dump, read_journal
from callbench.release.binding import hardware_identity, seal_unit
from callbench.release.codes import Finding
from callbench.release.errors import ManifestError
from callbench.release.evidence_db import EvidenceDb
from callbench.release.models import (
    TRACK_SPLITS,
    Approval,
    Binding,
    Comparison,
    ExperimentCard,
    Fingerprints,
    Hardware,
    Seal,
    Unit,
)
from callbench.release.strictio import (
    document_digest,
    loads_strict,
    read_text_limited,
    validate_document,
)
from callbench.release.units import asr_units, e2e_units, split_contamination
from callbench.speech import wer
from callbench.workflow_policy import WorkflowPolicy, load_workflow_policy

ARMS = ("baseline", "candidate")
REAL_ASR_ENGINES = frozenset({"faster-whisper"})
INPUT_ERRORS = (CallBenchError, OSError, ValueError, KeyError, TypeError, sqlite3.Error)


@dataclass(frozen=True)
class Observation:
    """One verified arm result on one unit in one repetition. Provenance: new in P06."""

    success: bool
    wall_us: int
    warm: bool
    status: str
    ref: str
    hard: tuple[str, ...] = ()
    failed_checks: tuple[str, ...] = ()
    word_errors: int = 0
    reference_words: int = 0


@dataclass
class Evidence:
    """Everything the decision function may use. Provenance: new in P06."""

    findings: list[Finding] = field(default_factory=list)
    observations: dict[tuple[int, str, str], Observation] = field(default_factory=dict)
    hardware: list[Hardware] = field(default_factory=list)
    peak_rss_kb: list[int | None] = field(default_factory=list)
    cold_load_us: list[Any] = field(default_factory=list)
    journals: dict[str, str] = field(default_factory=dict)
    excluded_units: int = 0

    def error(self, code: str, subject: str, message: str, *refs: str) -> None:
        """Record one verification problem. Provenance: new in P06."""
        self.findings.append(Finding(code, subject, message[:400], tuple(refs)))


def inside(root: Path, relative: str) -> Path:
    """Resolve a validated relative path; symlinks may not escape the root. Provenance: new in P06."""
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ManifestError(f"path escapes the evidence root: {relative}")
    return path


def journal_rows(path: Path) -> list[dict[str, Any]]:
    """Chain-verified rows whose bytes are also canonical (no duplicate or reordered keys).

    Provenance: new in P06.
    """
    rows = read_journal(path)
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if _dump(json.loads(line)) != line:
            raise P05Error(f"journal line {number} is not in canonical form")
    return rows


def journal_files(exp: str, card: ExperimentCard) -> list[str]:
    """Files of one experiment that evidence depends on. Provenance: new in P06."""
    files = [f"{exp}/journal.jsonl"]
    if card.subject == "e2e":
        files += [f"{exp}/{arm}/runs/callbench.db" for arm in ARMS]
    return files


def _check_binding(
    ev: Evidence,
    exp: str,
    config: Mapping[str, Any],
    card: ExperimentCard,
    approval: Approval,
    approval_sha: str,
    verifier: Fingerprints,
) -> Binding | None:
    """Preregistration block: approval, source, scorer and arm identities. Provenance: new in P06."""
    raw = config.get("release")
    if raw is None:
        ev.error(
            "EVIDENCE_UNSEALED",
            exp,
            "journal was not preregistered (historical or ad-hoc runs cannot authorize a release)",
            f"journal:{exp}",
        )
        return None
    binding = validate_document(Binding, raw, source=exp)
    ref = f"journal:{exp}/config"
    if (binding.approval_id, binding.approval_sha256) != (approval.approval_id, approval_sha):
        ev.error("APPROVAL_INVALID", exp, "run was bound to a different approval", ref)
    if binding.card_sha256 != approval.card_sha256:
        ev.error("CARD_NOT_APPROVED", exp, "run was bound to a different card", ref)
    if binding.source != approval.source:
        ev.error("SOURCE_MISMATCH", exp, "run executed a different commit or tree", ref)
    if binding.fingerprints.scorer != card.fingerprints.scorer:
        ev.error("SCORER_MISMATCH", exp, "run used a different scorer than the card", ref)
    if (binding.fingerprints.tools, binding.fingerprints.prompts) != (
        card.fingerprints.tools,
        card.fingerprints.prompts,
    ):
        ev.error("IDENTITY_MISMATCH", exp, "tools or prompts differ from the card", ref)
    if verifier.scorer != card.fingerprints.scorer:
        ev.error(
            "SCORER_MISMATCH",
            exp,
            "this verifier's scorer differs from the approved one: update the verifier and "
            "rerun both arms",
            ref,
        )
    if config.get("seed") != card.seed + binding.repetition:
        ev.error("IDENTITY_MISMATCH", exp, "seed differs from card seed + repetition", ref)
    if config.get("runtime") != card.runtime:
        ev.error("IDENTITY_MISMATCH", exp, "runtime versions differ from the card", ref)
    if config.get("arms") != card.arms.model_dump():
        ev.error("IDENTITY_MISMATCH", exp, "arm identities differ from the card", ref)
    for arm, identity in card.arms.model_dump().items():
        if identity["engine_kind"] not in REAL_ASR_ENGINES:
            ev.error(
                "FIXTURE_EVIDENCE", arm, f"engine {identity['engine_kind']!r} is not real", ref
            )
    return binding


def _observation_rows(
    ev: Evidence, exp: str, rows: list[dict[str, Any]], card: ExperimentCard
) -> dict[tuple[str, str], dict[str, Any]]:
    """Reconcile expected units x arms against what was observed. Provenance: new in P06."""
    config = rows[0]["data"]
    expected_units = {u.unit_id for u in card.units}
    listed = set(config.get("units", []))
    for unit in sorted(expected_units - listed):
        ev.error("UNIT_MISSING", unit, "unit absent from the run configuration", f"journal:{exp}")
    for unit in sorted(listed - expected_units):
        ev.error("UNIT_EXTRA", str(unit), "unit is not in the approved card", f"journal:{exp}")
    if rows[-1]["kind"] != "complete":
        ev.error("EVIDENCE_MISSING", exp, "interrupted run: no completion record", f"journal:{exp}")
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if row["kind"] != "obs":
            continue
        data = row["data"]
        key = (str(data.get("arm")), str(data.get("item_id")))
        ref = f"journal:{exp}/{row['key']}"
        if key in found:
            ev.error("UNIT_DUPLICATE", key[1], f"{key[0]} observed twice", ref)
        elif row["key"] != f"{key[0]}/{key[1]}" or key[0] not in ARMS:
            ev.error("EVIDENCE_CORRUPT", str(row["key"]), "observation key disagrees", ref)
        elif key[1] not in expected_units:
            ev.error("UNIT_EXTRA", key[1], "observation outside the approved cohort", ref)
        elif data.get("status") not in ("completed", "failed"):
            ev.error("HARNESS_FAILURE", key[1], f"{key[0]}: {data.get('error')}", ref)
        else:
            found[key] = data
    for unit in sorted(expected_units):
        for arm in ARMS:
            if (arm, unit) not in found:
                ev.error("UNIT_MISSING", unit, f"no valid {arm} observation", f"journal:{exp}")
    return found


def _asr_labels(
    ev: Evidence, root: Path, comparison: Comparison, card: ExperimentCard
) -> dict[str, enrollment.Item]:
    """Re-validate enrollment, audio checksums, split assignment and inventory.

    Provenance: new in P06.
    """
    if comparison.enrollment is None or comparison.split_manifest is None:
        ev.error("EVIDENCE_MISSING", "comparison", "enrollment and split manifest are required")
        return {}
    path = inside(root, comparison.enrollment)
    items = enrollment.load_items(path)
    manifest = loads_manifest(inside(root, comparison.split_manifest))
    try:
        flagged = enrollment.validate(items, manifest, path.parent)["review_required"]
        reviewed = {frozenset(pair) for pair in card.reviewed_near_duplicates}
        for flag in flagged:
            if frozenset(flag["items"]) not in reviewed:
                pair = "+".join(flag["items"])
                message = "cross-split near duplicate not reviewed by a person"
                ev.findings.append(Finding("NEAR_DUPLICATE_UNREVIEWED", pair, message))
    except P05Error as exc:
        code = "SPLIT_CONTAMINATION" if "leakage" in str(exc) else "DATASET_DRIFT"
        ev.error(code, "enrollment", str(exc))
    enrolled = digest_of(
        [i.model_dump(mode="json") for i in sorted(items, key=lambda i: i.item_id)]
    )
    if enrolled != card.enrollment_sha256:
        ev.error("LABEL_DRIFT", "enrollment", "enrollment differs from the approved card")
    if manifest.get("digest") != card.split_manifest_sha256:
        ev.error("DATASET_DRIFT", "split", "split manifest differs from the approved card")
    splits = {u.split for u in card.units}
    ev.excluded_units = len(manifest.get("excluded", []))
    if len(splits) == 1:
        _compare_units(ev, asr_units(items, manifest, next(iter(splits))), card.units)
    else:
        ev.error("SPLIT_CONTAMINATION", "card", f"card mixes splits {sorted(splits)}")
    return {i.item_id: i for i in items}


def loads_manifest(path: Path) -> dict[str, Any]:
    """P05 split manifest (its ratios are integers, so strict parsing applies). Provenance: P06."""
    data = loads_strict(read_text_limited(path))
    if not isinstance(data, dict):
        raise ManifestError("split manifest must be an object")
    return data


def _compare_units(ev: Evidence, derived: list[Unit], approved: list[Unit]) -> None:
    """Attribute any difference between the data and the frozen inventory. Provenance: new in P06."""
    have = {u.unit_id: u for u in derived}
    want = {u.unit_id: u for u in approved}
    for unit in sorted(want.keys() - have.keys()):
        ev.error("UNIT_MISSING", unit, "approved unit is absent from the data")
    for unit in sorted(have.keys() - want.keys()):
        ev.error("UNIT_EXTRA", unit, "data holds a unit the card does not approve")
    for unit in sorted(want.keys() & have.keys()):
        a, b = have[unit], want[unit]
        if a.label_sha256 != b.label_sha256:
            ev.error("LABEL_DRIFT", unit, "label differs from the approved card")
        elif a != b:
            ev.error("DATASET_DRIFT", unit, "audio, ancestry or split differs from the card")


def _score_asr(
    ev: Evidence,
    exp: str,
    rep: int,
    rows: list[dict[str, Any]],
    found: Mapping[tuple[str, str], Mapping[str, Any]],
    card: ExperimentCard,
    items: Mapping[str, enrollment.Item],
) -> None:
    """Re-score every hypothesis against the enrolled labels. Provenance: new in P06."""
    config = rows[0]["data"]
    if config.get("labels") != {u.unit_id: u.label_sha256 for u in card.units}:
        ev.error("LABEL_DRIFT", exp, "labels at run time differ from the card", f"journal:{exp}")
    if config.get("audio") != {u.unit_id: u.audio_sha256 for u in card.units}:
        ev.error("DATASET_DRIFT", exp, "audio at run time differs from the card", f"journal:{exp}")
    if config.get("manifest_digest") != card.split_manifest_sha256:
        ev.error("DATASET_DRIFT", exp, "run used another split manifest", f"journal:{exp}")
    for (arm, unit), data in found.items():
        item = items.get(unit)
        if item is None:
            continue
        obs = metrics.AsrObs(
            item_id=unit,
            family_id=item.family_id,
            status=data["status"],
            reference=item.reference,
            hypothesis=data["hypothesis"],
            silent=item.silent,
            slots=tuple(item.slots),
            audio_us=data["audio_us"],
            proc_us=data["proc_us"],
        )
        reference = wer.normalize(item.reference or "")
        errors = 0
        if reference:
            heard = data["hypothesis"] if data["status"] == "completed" else ""
            errors = _edit_distance(reference, wer.normalize(heard))
        ev.observations[(rep, unit, arm)] = Observation(
            success=metrics.item_pass(obs) == 1.0,
            wall_us=int(data["proc_us"]),
            warm=bool(data["warm"]),
            status=data["status"],
            ref=f"journal:{exp}/{arm}/{unit}",
            word_errors=errors,
            reference_words=len(reference),
        )


def _edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Word-level Levenshtein distance; O(n*m) time, O(m) space. Provenance: new in P06."""
    row = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        previous, row[0] = row[0], i
        for j, other in enumerate(hypothesis, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (word != other))
    return row[-1]


def _timed_policy(base: WorkflowPolicy, samples: Mapping[str, int]) -> WorkflowPolicy:
    """Apply recorded notice lengths; nothing else of the trusted policy may vary.

    Provenance: new in P06.
    """
    expected = {f"{did}@{ver}" for did, versions in base.disclosure.items() for ver in versions}
    if set(samples) != expected or any(n <= 0 for n in samples.values()):
        raise ManifestError("notice sample map does not cover the trusted disclosure set")
    disclosure = {
        did: {
            ver: d.model_copy(update={"virtual_samples": samples[f"{did}@{ver}"]})
            for ver, d in versions.items()
        }
        for did, versions in base.disclosure.items()
    }
    return base.model_copy(update={"disclosure": disclosure})


def _score_e2e(
    ev: Evidence,
    root: Path,
    exp: str,
    rep: int,
    rows: list[dict[str, Any]],
    found: Mapping[tuple[str, str], Mapping[str, Any]],
    card: ExperimentCard,
    binding: Binding,
    cases: Mapping[str, Any],
) -> None:
    """Independently re-score each arm database and check it against its seals.

    Provenance: new in P06.
    """
    base, base_sha = load_workflow_policy()
    ref = f"journal:{exp}/config"
    if base_sha != card.frozen["workflow_policy_sha256"]:
        ev.error("IDENTITY_MISMATCH", exp, "workflow policy differs from the trusted one", ref)
        return
    frozen = rows[0]["data"].get("frozen", {})
    observed = {
        "planner_sha256": frozen.get("planner_sha256"),
        "server_sha256": frozen.get("server_sha256"),
        "workflow_policy_sha256": frozen.get("workflow_policy_sha256"),
        "tts_sha256": frozen.get("tts_sha256"),
        "voice": str((frozen.get("voice") or ["", ""])[0]),
        "speed": str((frozen.get("voice") or ["", ""])[-1]),
        "context": str(frozen.get("context")),
    }
    if observed != card.frozen:
        ev.error("IDENTITY_MISMATCH", exp, "planner, server or TTS differ from the card", ref)
    if frozen.get("cases") != {u.unit_id: u.case_sha256 for u in card.units}:
        ev.error("DATASET_DRIFT", exp, "cases at run time differ from the card", ref)
    if frozen.get("labels") != {u.unit_id: u.label_sha256 for u in card.units}:
        ev.error("LABEL_DRIFT", exp, "labels at run time differ from the card", ref)
    timed = _timed_policy(base, binding.notice_samples)
    policy_hash = digest_of(timed.model_dump(mode="json"))
    seals = {r["key"]: r["data"] for r in rows if r["kind"] == "seal"}
    arms = card.arms.model_dump()
    for arm in ARMS:
        db_path = inside(root, f"{exp}/{arm}/runs/callbench.db")
        units = sorted(u for a, u in found if a == arm)
        try:
            with EvidenceDb(db_path) as db:
                runs = {str(r["run_id"]): r for r in db.query("SELECT * FROM runs")}
                for extra in sorted(set(runs) - {f"{arm}-{u.unit_id}" for u in card.units}):
                    ev.error("UNIT_EXTRA", extra, f"unexpected run in the {arm} database")
                for unit in units:
                    run_id = f"{arm}-{unit}"
                    where = f"run:{exp}/{arm}/{run_id}"
                    run = runs.get(run_id)
                    case = cases.get(unit)
                    if run is None or case is None:
                        ev.error("EVIDENCE_MISSING", unit, f"{arm} run or case is absent", where)
                        continue
                    manifest = json.loads(run["manifest_json"])
                    expected_models = {
                        "asr": arms[arm]["digest"],
                        "planner": card.frozen["planner_sha256"],
                    }
                    if (
                        run["agent_id"] != "planner"
                        or manifest.get("fixture_flags") != []
                        or manifest.get("mode") != "full_replay"
                    ):
                        ev.error("FIXTURE_EVIDENCE", unit, f"{arm} is not a model run", where)
                        continue
                    if manifest.get("model_hashes") != expected_models:
                        ev.error("MODEL_MISMATCH", unit, f"{arm} model hashes differ", where)
                    if sha256_hex(run["manifest_json"]) != run["manifest_sha256"]:
                        ev.error("EVIDENCE_ALTERED", unit, f"{arm} manifest was edited", where)
                        continue
                    if manifest.get("policy_hash") != policy_hash:
                        ev.error("EVIDENCE_ALTERED", unit, f"{arm} used another policy", where)
                        continue
                    attempts = db.query(
                        "SELECT case_id, attempt, status FROM attempts WHERE run_id=?", (run_id,)
                    )
                    recorded = db.query("SELECT * FROM cases WHERE run_id=?", (run_id,))
                    if [(a["case_id"], a["attempt"]) for a in attempts] != [(unit, 0)]:
                        ev.error("STALE_ATTEMPT", unit, f"{arm} has other than one attempt", where)
                        continue
                    if [r["case_id"] for r in recorded] != [unit]:
                        ev.error("UNIT_EXTRA", unit, f"{arm} run holds other cases", where)
                        continue
                    raw_seal = seals.get(f"{arm}/{unit}")
                    if raw_seal is None:
                        ev.error("EVIDENCE_UNSEALED", unit, f"{arm} has no seal", where)
                        continue
                    seal = validate_document(Seal, raw_seal, source=where)
                    bad_event = any(
                        sha256_hex(e["payload_json"]) != e["payload_sha256"]
                        for e in db.query("SELECT * FROM agent_events WHERE run_id=?", (run_id,))
                    )
                    try:
                        intact = seal.model_dump(mode="json") == seal_unit(db_path, run_id)
                    except INPUT_ERRORS:
                        intact = False
                    if bad_event or not intact:
                        ev.error("EVIDENCE_ALTERED", unit, f"{arm} differs from its seal", where)
                        continue
                    result = inspect_case_evidence(db, run_id, unit, case, recorded[0], 0, timed)
                    if result.state == "invalid":
                        ev.error("EVIDENCE_ALTERED", unit, f"{arm}: {result.problem}", where)
                        continue
                    scores = {s.metric_id: s.status for s in result.scores}
                    failed = tuple(sorted(m for m, s in scores.items() if s == "fail"))
                    status = str(attempts[0]["status"])
                    data = found[(arm, unit)]
                    ev.observations[(rep, unit, arm)] = Observation(
                        success=status == "complete" and scores.get("task_success") == "pass",
                        wall_us=int(data["wall_us"]),
                        warm=bool(data["warm"]),
                        status="completed" if status == "complete" else "failed",
                        ref=where,
                        hard=tuple(
                            m.removeprefix("forbidden.")
                            for m in failed
                            if m.startswith("forbidden.")
                        ),
                        failed_checks=failed,
                    )
        except FileNotFoundError:
            ev.error("EVIDENCE_MISSING", f"{exp}/{arm}", "arm database is missing")
        except INPUT_ERRORS as exc:
            ev.error("EVIDENCE_CORRUPT", f"{exp}/{arm}", f"{type(exc).__name__}: {exc}")


def _check_ledger(
    ev: Evidence,
    ledger: list[dict[str, Any]],
    approval_id: str,
    seen: Mapping[int, str],
) -> None:
    """Every run started under this approval must be presented, unchanged since it finished.

    Provenance: new in P06.
    """
    started: dict[int, str] = {}
    finished: dict[int, str] = {}
    for row in ledger:
        prefix, _, index = str(row["key"]).rpartition("/")
        if prefix != approval_id:
            continue
        if row["kind"] == "run_started":
            started[int(index)] = str(row["data"]["experiment_id"])
        elif row["kind"] == "run_finished":
            finished[int(index)] = str(row["data"]["journal_sha256"])
    presented = {Path(exp).name: digest for exp, digest in ev.journals.items()}
    for rep, experiment in sorted(started.items()):
        if seen.get(rep) != experiment:
            ev.error(
                "OMITTED_RUN", experiment, f"repetition {rep} was started but is not presented"
            )
    for rep, experiment in sorted(seen.items()):
        if started.get(rep) != experiment:
            ev.error("UNREGISTERED_RUN", experiment, f"repetition {rep} is not in the ledger")
        elif rep not in finished:
            ev.error("EVIDENCE_MISSING", experiment, "the run never finished (no ledger anchor)")
        elif presented.get(experiment) != finished[rep]:
            ev.error(
                "EVIDENCE_ALTERED", experiment, "journal differs from the digest taken at finish"
            )


def collect(
    *,
    root: Path,
    comparison: Comparison,
    card: ExperimentCard,
    approval: Approval,
    approval_sha: str,
    ledger: list[dict[str, Any]],
    verifier: Fingerprints,
) -> Evidence:
    """Verify every listed experiment. Never raises for bad evidence. Provenance: new in P06."""
    ev = Evidence()
    if document_digest(card) != approval.card_sha256:
        ev.error("CARD_NOT_APPROVED", "card", "presented card differs from the approved digest")
    if len(comparison.experiments) != card.repetitions:
        ev.error("REPETITION_MISMATCH", "comparison", f"card requires {card.repetitions} runs")
    bad_splits = sorted({u.split for u in card.units} - TRACK_SPLITS[card.track])
    if bad_splits:
        ev.error("SPLIT_CONTAMINATION", "card", f"track {card.track} holds splits {bad_splits}")
    items: dict[str, enrollment.Item] = {}
    cases: Mapping[str, Any] = {}
    try:
        if card.subject == "asr":
            items = _asr_labels(ev, root, comparison, card)
        elif comparison.dataset is None:
            ev.error("EVIDENCE_MISSING", "comparison", "dataset directory is required")
        else:
            cases = load_dataset_v2(inside(root, comparison.dataset))
            for family in split_contamination(cases):
                ev.error("SPLIT_CONTAMINATION", family, "family appears in several splits")
            ids = [u.unit_id for u in card.units if u.unit_id in cases]
            _compare_units(ev, e2e_units(cases, ids, card.frozen["voice"]), card.units)
    except INPUT_ERRORS as exc:
        ev.error("DATASET_DRIFT", "dataset", f"{type(exc).__name__}: {exc}")
    seen: dict[int, str] = {}
    for exp in comparison.experiments:
        try:
            path = inside(root, f"{exp}/journal.jsonl")
            if not path.is_file():
                ev.error("EVIDENCE_MISSING", exp, "journal is missing", f"journal:{exp}")
                continue
            rows = journal_rows(path)
            if not rows or rows[0]["kind"] != "config":
                raise P05Error("journal has no configuration record")
            ev.journals[exp] = sha256_hex(path.read_bytes())
            config = rows[0]["data"]
            frozen_config = {k: v for k, v in config.items() if k != "config_digest"}
            if config.get("config_digest") != digest_of(frozen_config):
                raise P05Error("configuration digest mismatch")
            domains = {r["domain"] for r in rows}
            if "fixture" in domains:
                ev.error("FIXTURE_EVIDENCE", exp, "test-fixture evidence can never release")
                continue
            if domains != {"batch"}:
                raise P05Error(f"unexpected evidence domains {sorted(domains)}")
            if config.get("experiment") != card.subject:
                ev.error("INCOMPATIBLE_MODE", exp, f"journal is not a {card.subject} experiment")
                continue
            binding = _check_binding(ev, exp, config, card, approval, approval_sha, verifier)
            if binding is None:
                continue
            rep = binding.repetition
            if rep in seen or rep >= card.repetitions:
                ev.error("REPETITION_MISMATCH", exp, f"repetition index {rep} is invalid")
                continue
            seen[rep] = Path(exp).name
            ev.hardware.append(hardware_identity(config["hardware"]))
            peaks = [rows[-1]["data"].get("peak_rss_kb")]
            if card.subject == "e2e":
                peaks.append(rows[-1]["data"].get("llama_server_peak_rss_kb"))
            known = [p for p in peaks if isinstance(p, int) and p > 0]
            ev.peak_rss_kb.append(sum(known) if len(known) == len(peaks) else None)
            loads = {r["key"]: r["data"].get("cold_load_us") for r in rows if r["kind"] == "load"}
            ev.cold_load_us.append(loads or None)  # e2e runs do not record model load time
            found = _observation_rows(ev, exp, rows, card)
            if card.subject == "asr":
                _score_asr(ev, exp, rep, rows, found, card, items)
            else:
                _score_e2e(ev, root, exp, rep, rows, found, card, binding, cases)
        except INPUT_ERRORS as exc:
            ev.error("EVIDENCE_CORRUPT", exp, f"{type(exc).__name__}: {exc}", f"journal:{exp}")
    _check_ledger(ev, ledger, approval.approval_id, seen)
    return ev
