"""Typed, versioned release documents. Strict: unknown fields refused, nothing coerced.

Every quantity is an integer. Rates and thresholds are parts per million (ppm): 1_000_000 = 100 %.

Trust classes:
  incoming (untrusted)  Comparison, ExperimentCard (accepted only if its digest is approved)
  external (trusted)    ReleasePolicy, Approval, BaselineRegistry, Attestation

Provenance: new in P06.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, StringConstraints, model_validator

from callbench.canonical import digest_of
from callbench.contracts import Sha256, StrictModel, UtcInstant

PPM = 1_000_000
MIN_FAMILIES_FLOOR = 10  # fewer independent families never yield an interval (matches p05.stats)


def _relative(value: str) -> str:
    """Refuse absolute paths, parent traversal and backslashes. Provenance: new in P06."""
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or value in ("", "."):
        raise ValueError("must be a relative path inside the evidence root")
    return value


Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")]
Hex40 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Text = Annotated[str, StringConstraints(min_length=1, max_length=2000, pattern=r"\S")]
RelPath = Annotated[str, StringConstraints(max_length=300), AfterValidator(_relative)]
Claim = Literal["quality_upgrade", "speed_upgrade"]
Subject = Literal["asr", "e2e"]
Track = Literal[
    "fixtures",
    "synthetic_pilot",
    "recorded_pilot",
    "development",
    "calibration",
    "sealed",
    "regression",
]
RELEASE_TRACKS: frozenset[str] = frozenset({"sealed"})
TRACK_SPLITS: dict[str, frozenset[str]] = {
    "fixtures": frozenset({"contract"}),
    "synthetic_pilot": frozenset({"pilot", "contract", "development"}),
    "recorded_pilot": frozenset({"pilot", "contract", "development"}),
    "development": frozenset({"development"}),
    "calibration": frozenset({"calibration"}),
    "sealed": frozenset({"sealed"}),
    "regression": frozenset({"regression"}),
}
# Roadmap section 8.1 planned minimums (families or utterances). Criteria, not achieved results.
ROADMAP_PLAN: dict[str, tuple[str, int]] = {
    "fixtures": ("families", 22),
    "recorded_pilot": ("units", 30),
    "development": ("families", 60),
    "calibration": ("families", 20),
    "sealed": ("families", 40),
}
PRIMARY_METRIC: dict[str, str] = {"asr": "asr_item_pass", "e2e": "task_success"}
ChangedFactor = Literal["asr_model", "asr_beam_size"]
FACTOR_KEYS: dict[str, frozenset[str]] = {
    "asr_model": frozenset({"model", "digest", "model_bytes"}),
    "asr_beam_size": frozenset({"beam_size", "decode"}),
}
E2E_FROZEN_KEYS = frozenset(
    {
        "planner_sha256",
        "server_sha256",
        "workflow_policy_sha256",
        "tts_sha256",
        "voice",
        "speed",
        "context",
    }
)
ArmIdentity = dict[str, str | int | dict[str, str]]


class SourceRef(StrictModel):
    """Exact proposed commit and tree. Provenance: new in P06."""

    commit: Hex40
    tree: Hex40


class Hardware(StrictModel):
    """Hardware that must match for a speed claim. Provenance: new in P06."""

    machine: Text
    cpu: Text
    cpus: int = Field(ge=1)
    affinity: int = Field(ge=1)
    mem_total: Text


class Fingerprints(StrictModel):
    """Content digests of scorer, simulated tools and prompts. Provenance: new in P06."""

    scorer: Sha256
    tools: Sha256
    prompts: Sha256


class Unit(StrictModel):
    """One expected comparison unit, frozen before any run. Provenance: new in P06."""

    unit_id: Name
    family: Text
    component: Text  # independent ancestry group: the statistical resampling unit
    split: Text
    case_sha256: Sha256 | None = None
    label_sha256: Sha256
    audio_sha256: Sha256 | None = None
    speaker: Text
    session: Text
    source_id: Text
    source_kind: Literal["human", "synthetic"]
    condition: Text


def units_digest(units: list[Unit]) -> str:
    """Dataset digest: ids, labels, audio, families, ancestry and splits. Provenance: new in P06."""
    return digest_of([u.model_dump(mode="json") for u in sorted(units, key=lambda u: u.unit_id)])


class Arms(StrictModel):
    """Baseline and candidate identities. Provenance: new in P06."""

    baseline: ArmIdentity
    candidate: ArmIdentity


class ExperimentCard(StrictModel):
    """Preregistration written before any measured run. Provenance: new in P06."""

    format: Literal["cb-card-1"]
    card_id: Name
    owner: Text
    question: Text
    claim: Claim
    subject: Subject
    track: Track
    changed_factor: ChangedFactor
    primary_metric: Literal["asr_item_pass", "task_success"]
    expected_failure_modes: list[Text] = Field(min_length=1)
    budget_rationale: Text
    stop_rule: Text
    seed: int = Field(ge=0)
    repetitions: int = Field(ge=1, le=20)
    timing_mode: Literal["batch_wall", "paced_turn"]
    arms: Arms
    units: list[Unit] = Field(min_length=1)
    dataset_sha256: Sha256
    split_manifest_sha256: Sha256 | None = None
    enrollment_sha256: Sha256 | None = None
    fingerprints: Fingerprints
    frozen: dict[str, str]
    runtime: dict[str, str]  # ASR library and interpreter versions
    reviewed_near_duplicates: list[list[Name]] = Field(default_factory=list)
    hardware: Hardware
    reviewers: list[Name] = Field(min_length=1)
    adjudication: Literal["authored", "adjudicated"]
    prior_sealed_uses: int = Field(ge=0)

    @model_validator(mode="after")
    def _consistent(self) -> ExperimentCard:
        """Internal consistency and the sole-changed-factor rule. Provenance: new in P06."""
        ids = [u.unit_id for u in self.units]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate unit ids")
        if len(set(self.reviewers)) != len(self.reviewers):
            raise ValueError("duplicate reviewers")
        if self.dataset_sha256 != units_digest(self.units):
            raise ValueError("dataset_sha256 does not match the unit inventory")
        if self.primary_metric != PRIMARY_METRIC[self.subject]:
            raise ValueError(f"{self.subject} experiments use {PRIMARY_METRIC[self.subject]}")
        base, cand = self.arms.baseline, self.arms.candidate
        for arm in (base, cand):
            for key in ("model", "digest", "engine_kind"):
                if not isinstance(arm.get(key), str):
                    raise ValueError(f"arm identity needs a string {key!r}")
        changed = {k for k in base.keys() | cand.keys() if base.get(k) != cand.get(k)}
        undeclared = sorted(changed - FACTOR_KEYS[self.changed_factor])
        if undeclared:
            raise ValueError(f"arms differ outside the declared factor: {undeclared}")
        if self.subject == "asr":
            if not (self.split_manifest_sha256 and self.enrollment_sha256):
                raise ValueError("ASR cards must bind the split manifest and enrollment")
            if any(u.audio_sha256 is None for u in self.units):
                raise ValueError("ASR units need audio digests")
        else:
            if set(self.frozen) != E2E_FROZEN_KEYS:
                raise ValueError(f"e2e cards must freeze exactly {sorted(E2E_FROZEN_KEYS)}")
            if any(u.case_sha256 is None for u in self.units):
                raise ValueError("e2e units need case digests")
        return self


class PlannedMinimums(StrictModel):
    """Owner-approved cohort criteria. Provenance: new in P06."""

    families: int = Field(ge=MIN_FAMILIES_FLOOR)
    units: int = Field(ge=1)
    speakers: int = Field(ge=1)
    sessions: int = Field(ge=1)
    reviewers: int = Field(ge=1)


class ReleasePolicy(StrictModel):
    """Thresholds chosen before the candidate is seen. Provenance: new in P06."""

    format: Literal["cb-release-policy-1"]
    policy_version: Text
    owner: Text
    claim: Claim
    subject: Subject
    track: Track
    primary_metric: Literal["asr_item_pass", "task_success"]
    min_gain_ppm: int = Field(ge=0, le=PPM)
    noninferiority_margin_ppm: int = Field(ge=-PPM, le=0)
    min_speedup_ppm: int = Field(ge=0, lt=PPM)
    level_permille: int = Field(ge=500, le=999)
    replicates: int = Field(ge=1000, le=100_000)
    min_repetitions: int = Field(ge=1, le=20)
    timing_mode: Literal["batch_wall", "paced_turn"]
    mandatory_units: list[Name]
    max_peak_rss_kb: int | None = Field(default=None, ge=1)
    budget_rationale: Text
    planned_minimums: PlannedMinimums

    @model_validator(mode="after")
    def _consistent(self) -> ReleasePolicy:
        """Metric/subject agreement and unique mandatory ids. Provenance: new in P06."""
        if self.primary_metric != PRIMARY_METRIC[self.subject]:
            raise ValueError(f"{self.subject} policies use {PRIMARY_METRIC[self.subject]}")
        if len(set(self.mandatory_units)) != len(self.mandatory_units):
            raise ValueError("duplicate mandatory units")
        return self


class Approval(StrictModel):
    """Owner's external approval of one card, policy, baseline and source. Provenance: new in P06."""

    format: Literal["cb-approval-1"]
    approval_id: Name
    owner: Name
    approved_utc: UtcInstant
    card_sha256: Sha256
    policy_sha256: Sha256
    baseline_sha256: Sha256
    source: SourceRef
    note: Text


class Comparison(StrictModel):
    """Incoming pointer to evidence; grants nothing by itself. Provenance: new in P06."""

    format: Literal["cb-comparison-1"]
    comparison_id: Name
    approval_id: Name
    card: RelPath
    experiments: list[RelPath] = Field(min_length=1)
    enrollment: RelPath | None = None
    split_manifest: RelPath | None = None
    dataset: RelPath | None = None

    @model_validator(mode="after")
    def _distinct(self) -> Comparison:
        """A repetition cannot be listed twice. Provenance: new in P06."""
        if len(set(self.experiments)) != len(self.experiments):
            raise ValueError("duplicate experiment directory")
        return self


class BaselineEntry(StrictModel):
    """One promotion, rollback or initialisation. History is append-only. Provenance: new in P06."""

    seq: int = Field(ge=1)
    subject: Subject
    action: Literal["init", "promote", "rollback"]
    identity: ArmIdentity
    owner: Name
    reason: Text
    approval_id: Name | None = None
    utc: UtcInstant


class BaselineRegistry(StrictModel):
    """External registry of approved baselines. Provenance: new in P06."""

    format: Literal["cb-baseline-1"]
    entries: list[BaselineEntry]

    @model_validator(mode="after")
    def _contiguous(self) -> BaselineRegistry:
        """Sequence numbers prove nothing was dropped from the middle. Provenance: new in P06."""
        if [e.seq for e in self.entries] != list(range(1, len(self.entries) + 1)):
            raise ValueError("baseline history is not contiguous")
        return self


class Binding(StrictModel):
    """Written into a journal's first record when a run is preregistered. Provenance: new in P06."""

    version: Literal["cb-binding-1"]
    approval_id: Name
    approval_sha256: Sha256
    card_sha256: Sha256
    repetition: int = Field(ge=0)
    source: SourceRef
    fingerprints: Fingerprints
    notice_samples: dict[str, int]


class Seal(StrictModel):
    """Digest of one unit's durable state taken immediately after it ran. Provenance: new in P06."""

    version: Literal["cb-seal-1"]
    run_id: Name
    manifest_sha256: Sha256
    logical_sha256: Sha256
    receipt_sha256: Sha256
    agent_events_sha256: Sha256


class Attestation(StrictModel):
    """Trusted record that one exact commit passed. Provenance: new in P06."""

    format: Literal["cb-release-1"]
    commit: Hex40
    tree: Hex40
    policy_sha256: Sha256
    approval_id: Name
    approval_sha256: Sha256
    comparison_id: Name
    decision_sha256: Sha256
    files: dict[RelPath, Sha256]
    attested_utc: UtcInstant


MODELS_P06: dict[str, type[StrictModel]] = {
    "ExperimentCard": ExperimentCard,
    "ReleasePolicy": ReleasePolicy,
    "Approval": Approval,
    "Comparison": Comparison,
    "BaselineRegistry": BaselineRegistry,
    "Binding": Binding,
    "Seal": Seal,
    "Attestation": Attestation,
}
