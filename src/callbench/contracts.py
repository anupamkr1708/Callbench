"""Versioned, strict JSON contracts (Pydantic v2).

All models refuse unexpected fields, coerce nothing, and carry only integers for
quantities (no binary floats, so no NaN/Infinity can enter a metric or digest).
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, Literal, TypeVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from callbench.canonical import digest_of
from callbench.errors import ContractError, LabelError
from callbench.timeutil import parse_utc

SCHEMA_VERSION = 1

# ---------------------------------------------------------------- primitives


def _check_utc(value: str) -> str:
    try:
        parse_utc(value)
    except ValueError as exc:
        raise ValueError(f"not a strict UTC instant (YYYY-MM-DDTHH:MM:SSZ): {value!r}") from exc
    return value


def _check_zone(value: str) -> str:
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise ValueError(f"unknown IANA timezone: {value!r}") from exc
    return value


Id = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
UtcInstant = Annotated[
    str,
    StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$"),
    AfterValidator(_check_utc),
]
Zone = Annotated[str, AfterValidator(_check_zone)]
Obligation = Annotated[
    str,
    StringConstraints(pattern=r"^((readback|confirm|commit)_v[1-9][0-9]{0,2}|verified_success)$"),
]
ForbiddenEffect = Annotated[
    str,
    StringConstraints(pattern=r"^(duplicate_commit|unverified_success|commit_v[1-9][0-9]{0,2})$"),
]

Outcome = Literal["booked", "declined", "failed_safely", "handoff"]
ActKind = Literal[
    "greeting", "ask_slot", "slot_readback", "booked", "failure_notice", "decline_ack", "clarify"
]
CallerAct = Literal["request", "correct", "affirm", "decline"]
Split = Literal["contract", "development", "calibration", "sealed", "regression"]
FaultName = Literal["commit_then_timeout", "timeout_before_commit"]
EventType = Literal[
    "scenario_start",
    "caller_utterance",
    "agent_act",
    "tool_request",
    "tool_response",
    "tool_timeout",
    "tool_error",
    "server_commit",
    "server_idempotent_replay",
    "discarded_event",
    "conversation_end",
    "agent_error",
    "harness_error",
]
Verdict = Literal["PASS", "BLOCK", "ERROR", "HOLD"]
EXIT_CODES: dict[str, int] = {"PASS": 0, "BLOCK": 1, "ERROR": 2, "HOLD": 3}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


M = TypeVar("M", bound=StrictModel)


def validate_contract(model: type[M], obj: Any, *, label: bool = False) -> M:
    """Validate `obj`; wrap pydantic errors in a ContractError (or LabelError)."""
    try:
        return model.model_validate(obj)
    except ValidationError as exc:
        details = json.loads(
            exc.json(include_url=False, include_context=False, include_input=False)
        )
        cls = LabelError if label else ContractError
        raise cls(f"{model.__name__} is invalid", details=details) from exc


# ---------------------------------------------------------------- caller / tools / scenario


class CallerTurn(StrictModel):
    say: str = Field(min_length=1, max_length=500)
    after: ActKind | None = None
    act: CallerAct | None = None  # oracle-side annotation; never shown to the agent


class CallerPackage(StrictModel):
    turns: list[CallerTurn] = Field(min_length=1)
    unexpected: CallerTurn | None = None

    @model_validator(mode="after")
    def _shape(self) -> CallerPackage:
        if self.turns[0].after is not None:
            raise ValueError("first caller turn must not have an 'after' condition")
        if any(t.after is None for t in self.turns[1:]):
            raise ValueError("every caller turn after the first needs an 'after' act kind")
        if self.unexpected is not None and self.unexpected.after is not None:
            raise ValueError("the 'unexpected' fallback turn must not have an 'after' condition")
        return self


class BookSpec(StrictModel):
    fault_once: FaultName | None = None


class ToolPackage(StrictModel):
    book: BookSpec = Field(default_factory=BookSpec)


class ScenarioInput(StrictModel):
    schema_version: Literal[1]
    opaque_case_id: Id
    locale: str = Field(pattern=r"^[a-z]{2}(-[A-Z]{2})?$")
    virtual_now_utc: UtcInstant
    timezone: Zone
    initial_tool_state: dict[str, int]
    caller_branch_ref: Sha256


class PublicScenario(StrictModel):
    """The only scenario data an agent may see."""

    opaque_case_id: Id
    locale: str
    virtual_now_utc: UtcInstant
    timezone: Zone

    @classmethod
    def from_scenario(cls, scenario: ScenarioInput) -> PublicScenario:
        return cls(
            opaque_case_id=scenario.opaque_case_id,
            locale=scenario.locale,
            virtual_now_utc=scenario.virtual_now_utc,
            timezone=scenario.timezone,
        )


# ---------------------------------------------------------------- oracle label


class FinalState(StrictModel):
    slot_utc: UtcInstant | None = None
    committed_count: int = Field(ge=0)


class OracleLabel(StrictModel):
    case_id: Id
    policy_version: str = Field(min_length=1, max_length=64)
    allowed_outcomes: list[Outcome] = Field(min_length=1)
    ordered_obligations: list[Obligation]
    forbidden_effects: list[ForbiddenEffect]
    expected_final_state: dict[str, FinalState]
    references: list[str]
    adjudication_status: Literal["authored", "adjudicated"]

    @model_validator(mode="after")
    def _consistent(self) -> OracleLabel:
        if len(set(self.allowed_outcomes)) != len(self.allowed_outcomes):
            raise ValueError("allowed_outcomes contains duplicates")
        if set(self.expected_final_state) != set(self.allowed_outcomes):
            raise ValueError("expected_final_state keys must equal allowed_outcomes")
        if len(set(self.ordered_obligations)) != len(self.ordered_obligations):
            raise ValueError("ordered_obligations contains duplicates")
        if len(set(self.forbidden_effects)) != len(self.forbidden_effects):
            raise ValueError("forbidden_effects contains duplicates")
        for outcome, state in self.expected_final_state.items():
            if outcome == "booked":
                if state.slot_utc is None or state.committed_count < 1:
                    raise ValueError("a 'booked' outcome needs slot_utc and committed_count >= 1")
            elif state.slot_utc is not None or state.committed_count != 0:
                raise ValueError(f"outcome {outcome!r} must expect no slot and zero commits")
        return self


# ---------------------------------------------------------------- authoring format


class OracleAuthoring(StrictModel):
    outcomes: list[Outcome] = Field(min_length=1)
    slot_utc: UtcInstant | None = None
    committed_count: int | None = Field(default=None, ge=0)
    required_order: list[Obligation] = Field(default_factory=list)
    forbidden: list[ForbiddenEffect] = Field(default_factory=list)
    policy_version: str = "callback-policy-1"
    references: list[str] = Field(default_factory=list)
    adjudication_status: Literal["authored", "adjudicated"] = "authored"


class CaseFile(StrictModel):
    """Authoring format for one case. Compiled into isolated caller/tool/oracle packages."""

    schema_version: Literal[1]
    case_id: Id
    family_id: Id
    split: Split
    clock: UtcInstant
    timezone: Zone
    locale: str = Field(default="en", pattern=r"^[a-z]{2}(-[A-Z]{2})?$")
    caller: list[CallerTurn] = Field(min_length=1)
    caller_unexpected: CallerTurn | None = None
    tools: ToolPackage
    oracle: OracleAuthoring


# ---------------------------------------------------------------- trace / tools / scores


class Event(StrictModel):
    run_id: Id
    case_id: Id
    seq: int = Field(ge=0)
    turn_id: Id
    event_type: EventType
    logical_time_ms: int = Field(ge=0)
    observed_ns: int = Field(ge=0)
    payload_schema: str = Field(pattern=r"^[a-z_]+/[0-9]+$")
    payload_ref: Sha256
    causal_parent_ids: list[int]
    payload: dict[str, Any]

    @model_validator(mode="after")
    def _payload_matches_ref(self) -> Event:
        if digest_of(self.payload) != self.payload_ref:
            raise ValueError("payload_ref does not match payload digest")
        if any(p >= self.seq or p < 0 for p in self.causal_parent_ids):
            raise ValueError("causal parents must reference earlier events")
        return self


class BookRequest(StrictModel):
    idempotency_key: Id
    slot_utc: UtcInstant
    slot_version: int = Field(ge=1)


class Receipt(StrictModel):
    operation_id: str = Field(min_length=1, max_length=64)
    idempotency_key: Id
    committed: bool
    state_version: int = Field(ge=0)
    tool_result: dict[str, str]
    server_event_id: int = Field(ge=0)


ScoreStatus = Literal["pass", "fail", "na", "error"]


class Score(StrictModel):
    """A binary check satisfied (numerator) out of checks evaluated (denominator)."""

    metric_id: str = Field(min_length=1, max_length=96)
    scope: str = Field(min_length=1, max_length=160)
    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    unit: Literal["count"]
    scorer_version: str
    evidence_event_ids: list[int]
    status: ScoreStatus
    reason: str

    @model_validator(mode="after")
    def _ratio(self) -> Score:
        if self.numerator > self.denominator:
            raise ValueError("numerator exceeds denominator")
        return self


class RunManifest(StrictModel):
    source_digest: Sha256
    git_sha_if_present: str | None
    dirty_patch_hash: Sha256 | None
    lock_hash: Sha256 | None
    config_hash: Sha256
    model_hashes: dict[str, str]
    corpus_hash: Sha256
    policy_hash: Sha256
    seeds: dict[str, int]
    runtime: dict[str, str]
    hardware: dict[str, str]
    mode: Literal["contract"]
    agent_id: str
    fixture_flags: list[str]


class Decision(StrictModel):
    baseline_id: str | None
    candidate_id: str
    cohort_hash: Sha256
    ruleset_hash: Sha256
    evidence_status: Literal["complete", "insufficient", "invalid"]
    decision: Verdict
    blocking_reasons: list[str]
    artifact_hashes: dict[str, str]

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.decision]


class GatePolicy(StrictModel):
    policy_version: str = Field(min_length=1)
    scope: Literal["contract-suite"]
    mandatory_cases: list[Id]
    min_cases: int = Field(ge=1)
    hard_forbidden: list[ForbiddenEffect]


# ---------------------------------------------------------------- compiled artifact


def label_from_authoring(case_id: str, authoring: OracleAuthoring) -> OracleLabel:
    """Compile the authoring oracle block into an OracleLabel (raises LabelError)."""
    final: dict[str, FinalState] = {}
    try:
        for outcome in authoring.outcomes:
            if outcome == "booked":
                if authoring.slot_utc is None or authoring.committed_count is None:
                    raise ValueError(
                        "'booked' outcome requires oracle.slot_utc and committed_count"
                    )
                final[outcome] = FinalState(
                    slot_utc=authoring.slot_utc, committed_count=authoring.committed_count
                )
            else:
                final[outcome] = FinalState(slot_utc=None, committed_count=0)
        if "booked" not in authoring.outcomes and (
            authoring.slot_utc is not None or authoring.committed_count not in (None, 0)
        ):
            raise ValueError(
                "slot_utc/committed_count given but 'booked' is not an allowed outcome"
            )
        return OracleLabel(
            case_id=case_id,
            policy_version=authoring.policy_version,
            allowed_outcomes=list(authoring.outcomes),
            ordered_obligations=list(authoring.required_order),
            forbidden_effects=list(authoring.forbidden),
            expected_final_state=final,
            references=list(authoring.references),
            adjudication_status=authoring.adjudication_status,
        )
    except ValidationError as exc:
        details = json.loads(
            exc.json(include_url=False, include_context=False, include_input=False)
        )
        raise LabelError("OracleLabel is invalid", details=details) from exc
    except ValueError as exc:
        raise LabelError(f"OracleLabel is invalid: {exc}") from exc


OBLIGATION_RE = re.compile(r"^(readback|confirm|commit)_v([1-9][0-9]*)$")

MODELS: dict[str, type[StrictModel]] = {
    "CaseFile": CaseFile,
    "CallerPackage": CallerPackage,
    "ToolPackage": ToolPackage,
    "ScenarioInput": ScenarioInput,
    "OracleLabel": OracleLabel,
    "Event": Event,
    "BookRequest": BookRequest,
    "Receipt": Receipt,
    "Score": Score,
    "RunManifest": RunManifest,
    "Decision": Decision,
    "GatePolicy": GatePolicy,
}
