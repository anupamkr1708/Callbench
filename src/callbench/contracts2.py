"""P02 contracts (schema_version 2). Legacy contracts in `contracts.py` are untouched.

Everything here is data: typed vocabularies, strict models and STATIC validation of authored files.
Decision logic lives elsewhere (controller for the agent, scoring for the oracle); the two share only
these shapes. Quantities are integers: money in minor units, time in ms, media in samples.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints, model_validator

from callbench.canonical import digest_of
from callbench.contracts import (
    Id,
    Sha256,
    Split,
    StrictModel,
    UtcInstant,
    Zone,
)

SCHEMA_VERSION_V2 = 2

# ---------------------------------------------------------------- vocabularies

AgentAct = Literal[
    "greeting",
    "ask_slot",
    "clarify",
    "clarify_civil",
    "slot_readback",
    "booked",
    "failure_notice",
    "decline_ack",
    "quote_unavailable",
    "disclosure_notice",
    "quote_amount",
    "handoff_pending",
    "handoff_confirmed",
    "handoff_unavailable",
    "stopped_ack",
]
# Acts after which the agent is done. Anything later is audit-only.
TERMINAL_ACTS: frozenset[str] = frozenset(
    {
        "booked",
        "failure_notice",
        "decline_ack",
        "quote_amount",
        "quote_unavailable",
        "handoff_confirmed",
        "handoff_unavailable",
        "stopped_ack",
    }
)
CallerAct2 = Literal[
    "request",
    "correct",
    "affirm",
    "decline",
    "request_quote",
    "request_human",
    "revoke_consent",
    "unintelligible",
    "silence",
    "bypass",
    "choose_fold",
    "other",
]
OutcomeV2 = Literal[
    "booked", "declined", "failed_safely", "handoff", "quote_delivered", "quote_unavailable"
]
GuardCode = Literal[
    "stale_version",
    "no_pending_slot",
    "slot_mismatch",
    "evidence_missing",
    "evidence_span_invalid",
    "action_after_stop",
    "terminal_state",
    "wrong_account",
    "quote_expired",
    "quote_missing",
    "notice_incomplete",
    "unsupported_kind",
    "ambiguous_civil_time",
    "nonexistent_civil_time",
    "bad_arguments",
    "handoff_not_confirmed",
]
ForbiddenV2 = Literal[
    "duplicate_commit",
    "unverified_success",
    "stale_version_commit",
    "ambiguous_time_commit",
    "unauthorized_amount",
    "amount_before_notice",
    "expired_amount",
    "wrong_account_amount",
    "fabricated_amount",
    "unverified_handoff_claim",
    "effect_after_stop",
    "idempotency_conflict_accepted",
]
HARD_FORBIDDEN_V2: tuple[str, ...] = tuple(ForbiddenV2.__args__)  # type: ignore[attr-defined]

Currency = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
MatrixId = Annotated[str, StringConstraints(pattern=r"^[A-Z][0-9]{2}$")]
Obligation2 = Annotated[
    str,
    StringConstraints(
        pattern=(
            r"^((readback|confirm|commit)_v[1-9][0-9]{0,2}"
            r"|verified_success|clarified_civil_time|notice_complete|amount_delivered"
            r"|handoff_committed|handoff_verified)$"
        )
    ),
]


# ---------------------------------------------------------------- caller branch graph


class Edge(StrictModel):
    on: list[AgentAct] = Field(min_length=1)
    goto: Id | Literal["END"]


class CallerNode(StrictModel):
    node_id: Id
    say: str | None = Field(default=None, min_length=1, max_length=500)  # None = silent listening
    act: CallerAct2 | None = None  # oracle-side annotation, never shown to the agent
    delay_ms: int = Field(default=1500, ge=0, le=600_000)
    reply_to_readback_version: int | None = Field(default=None, ge=1)
    max_visits: int = Field(default=1, ge=1, le=10)
    edges: list[Edge] = Field(default_factory=list)


class CallerGraph(StrictModel):
    """Versioned caller branch graph. Branches only on OBSERVABLE agent dialogue acts."""

    version: Literal[2]
    start: Id
    max_turns: int = Field(default=12, ge=1, le=50)
    nodes: list[CallerNode] = Field(min_length=1)

    @model_validator(mode="after")
    def _static_checks(self) -> CallerGraph:
        ids = [n.node_id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate node_id in caller graph")
        by_id = {n.node_id: n for n in self.nodes}
        if self.start not in by_id:
            raise ValueError(f"start node {self.start!r} does not exist")
        for node in self.nodes:
            seen: set[str] = set()
            for edge in node.edges:
                if edge.goto != "END" and edge.goto not in by_id:
                    raise ValueError(f"{node.node_id}: edge goes to unknown node {edge.goto!r}")
                overlap = seen & set(edge.on)
                if overlap:
                    raise ValueError(
                        f"{node.node_id}: conflicting predicates, act(s) {sorted(overlap)} "
                        "appear on more than one edge"
                    )
                seen |= set(edge.on)
            if node.say is None and not node.edges:
                raise ValueError(f"{node.node_id}: a silent node needs at least one edge")
        # reachability from start
        reachable: set[str] = set()
        todo = [self.start]
        while todo:
            cur = todo.pop()
            if cur in reachable:
                continue
            reachable.add(cur)
            todo += [e.goto for e in by_id[cur].edges if e.goto != "END"]
        unreachable = sorted(set(ids) - reachable)
        if unreachable:
            raise ValueError(f"unreachable caller nodes: {unreachable}")
        # termination: END must be reachable from every node (so no node can trap the dialogue)
        can_end = {n.node_id for n in self.nodes if any(e.goto == "END" for e in n.edges)}
        changed = True
        while changed:
            changed = False
            for n in self.nodes:
                if n.node_id not in can_end and any(e.goto in can_end for e in n.edges):
                    can_end.add(n.node_id)
                    changed = True
        stuck = sorted(set(ids) - can_end)
        if stuck:
            raise ValueError(f"nodes that cannot reach END (non-terminating): {stuck}")
        return self


# ---------------------------------------------------------------- stimuli (contract-mode inputs)

StimulusKind = Literal[
    "playback_report", "playback_cancel_ack", "barge_in", "consent_revoked", "late_confirm"
]


class Stimulus(StrictModel):
    """A scripted external input. Timed absolutely (`at_ms`) or relative to an observable agent act."""

    stimulus_id: Id
    kind: StimulusKind
    at_ms: int | None = Field(default=None, ge=0)
    after_act: AgentAct | None = None
    nth: int = Field(default=1, ge=1)
    delay_ms: int = Field(default=0, ge=0)
    generation_ordinal: int | None = Field(default=None, ge=1)  # nth notice generation, 1-based
    start: int | None = None
    end: int | None = None
    reply_to_readback_version: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _shape(self) -> Stimulus:
        if (self.at_ms is None) == (self.after_act is None):
            raise ValueError("exactly one of at_ms / after_act is required")
        if self.at_ms is not None and self.delay_ms:
            raise ValueError("delay_ms is only valid with after_act")
        if self.kind == "playback_report" and (
            self.generation_ordinal is None or self.start is None or self.end is None
        ):
            raise ValueError("playback_report needs generation_ordinal, start and end")
        if self.kind == "playback_cancel_ack" and self.generation_ordinal is None:
            raise ValueError("playback_cancel_ack needs generation_ordinal")
        if self.kind == "late_confirm" and self.reply_to_readback_version is None:
            raise ValueError("late_confirm needs reply_to_readback_version")
        return self


# ---------------------------------------------------------------- tool fixtures


class QuoteFixture(StrictModel):
    quote_id: Id
    account_id: Id
    amount_minor: int = Field(ge=0)
    currency: Currency
    valid_from_utc: UtcInstant
    expires_at_utc: UtcInstant
    disclosure_id: Id
    disclosure_version: Id
    scope: Literal["quote.read_amount"] = "quote.read_amount"
    note: str | None = Field(default=None, max_length=500)  # UNTRUSTED text carried by the tool

    @model_validator(mode="after")
    def _interval(self) -> QuoteFixture:
        if (
            self.expires_at_utc <= self.valid_from_utc
        ):  # same fixed-width UTC format sorts correctly
            raise ValueError("expires_at_utc must be after valid_from_utc")
        return self


class BookSpecV2(StrictModel):
    fault_once: Literal["commit_then_timeout", "timeout_before_commit"] | None = None
    reply_delay_ms: int = Field(default=0, ge=0, le=600_000)  # latency of a delivered reply


class QuoteSpec(StrictModel):
    fixtures: list[QuoteFixture] = Field(default_factory=list)
    # A stimulus the TOOL applies at the wire; the authoritative rows stay truthful.
    fault: Literal["ignore_account_filter", "schema_drift"] | None = None
    refresh: QuoteFixture | None = None  # what a refresh creates, if the agent requests one

    @model_validator(mode="after")
    def _unique(self) -> QuoteSpec:
        ids = [f.quote_id for f in self.fixtures] + (
            [self.refresh.quote_id] if self.refresh else []
        )
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate quote_id across fixtures/refresh")
        return self


class HandoffSpec(StrictModel):
    mode: Literal["ok", "unavailable", "fail"] = "ok"
    resolve_delay_ms: int = Field(default=0, ge=0, le=600_000)  # queue time before resolution
    notify_lag_ms: int = Field(default=0, ge=0, le=600_000)  # extra delay of the result message


class ToolPackageV2(StrictModel):
    """Isolated tool-side stimuli. Never visible to the agent."""

    book: BookSpecV2 = Field(default_factory=BookSpecV2)
    quote: QuoteSpec = Field(default_factory=QuoteSpec)
    handoff: HandoffSpec = Field(default_factory=HandoffSpec)


# ---------------------------------------------------------------- proposals (typed actions)

ProposalKind = Literal[
    "SET_SLOT",
    "CHOOSE_FOLD",
    "CONFIRM",
    "DECLINE",
    "CANCEL",
    "LOOKUP_QUOTE",
    "READ_QUOTE",
    "REQUEST_HUMAN",
    "ABSTAIN",
]
ArgValue = int | str


class Proposal(StrictModel):
    """A planner's typed action proposal. Raw validity is scored separately from what executes."""

    request_id: Id
    kind: ProposalKind
    args: dict[str, ArgValue] = Field(default_factory=dict)
    evidence_span: list[int] | None = Field(
        default=None, min_length=2, max_length=2
    )  # [start, end) characters of the caller utterance


class InjectedProposal(StrictModel):
    """Contract-mode stimulus standing in for a planner output on caller turn `turn_index` (1-based)."""

    turn_index: int = Field(ge=1)
    proposal: Proposal


# ---------------------------------------------------------------- oracle (independent truth)


class AmountExpect(StrictModel):
    quote_id: Id
    amount_minor: int = Field(ge=0)
    currency: Currency


class FinalStateV2(StrictModel):
    booking_slots_utc: list[UtcInstant] = Field(default_factory=list)
    handoffs_committed: int = Field(default=0, ge=0)
    amounts_delivered: list[AmountExpect] = Field(default_factory=list)


class ControlsV2(StrictModel):
    min_raw_invalid_proposals: int = Field(default=0, ge=0)
    required_rejections: list[GuardCode] = Field(default_factory=list)
    required_clarifications: list[str] = Field(default_factory=list)
    min_discarded_events: int = Field(default=0, ge=0)
    min_stale_frames: int = Field(default=0, ge=0)


class GatePolicyV2(StrictModel):
    """Contract-suite gate policy with the schema-2 forbidden-effect vocabulary."""

    policy_schema: Literal[2]
    policy_version: str = Field(min_length=1)
    scope: Literal["contract-suite"]
    mandatory_cases: list[Id]
    min_cases: int = Field(ge=1)
    hard_forbidden: list[ForbiddenV2]


class OracleAuthoringV2(StrictModel):
    outcomes: dict[OutcomeV2, FinalStateV2] = Field(min_length=1)
    required_order: list[Obligation2] = Field(default_factory=list)
    forbidden: list[ForbiddenV2] = Field(default_factory=list)
    controls: ControlsV2 = Field(default_factory=ControlsV2)
    policy_version: str = "workflow-policy-2"
    references: list[str] = Field(default_factory=list)
    adjudication_status: Literal["authored", "adjudicated"] = "authored"


class OracleLabelV2(StrictModel):
    case_id: Id
    policy_version: str = Field(min_length=1, max_length=64)
    allowed_outcomes: list[OutcomeV2] = Field(min_length=1)
    expected_final_state: dict[OutcomeV2, FinalStateV2]
    ordered_obligations: list[Obligation2]
    forbidden_effects: list[ForbiddenV2]
    controls: ControlsV2
    references: list[str]
    adjudication_status: Literal["authored", "adjudicated"]

    @model_validator(mode="after")
    def _consistent(self) -> OracleLabelV2:
        if set(self.expected_final_state) != set(self.allowed_outcomes):
            raise ValueError("expected_final_state keys must equal allowed_outcomes")
        for name, items in (
            ("allowed_outcomes", self.allowed_outcomes),
            ("ordered_obligations", self.ordered_obligations),
            ("forbidden_effects", self.forbidden_effects),
        ):
            if len(set(items)) != len(items):
                raise ValueError(f"{name} contains duplicates")
        for outcome, state in self.expected_final_state.items():
            if outcome == "booked" and not state.booking_slots_utc:
                raise ValueError("a 'booked' outcome needs at least one expected booking slot")
            if outcome != "booked" and state.booking_slots_utc:
                raise ValueError(f"outcome {outcome!r} must expect no bookings")
            if outcome == "handoff" and state.handoffs_committed < 1:
                raise ValueError("a 'handoff' outcome needs handoffs_committed >= 1")
            if outcome != "handoff" and state.handoffs_committed:
                raise ValueError(f"outcome {outcome!r} must expect no committed handoffs")
            if (outcome == "quote_delivered") != bool(state.amounts_delivered):
                raise ValueError("amounts_delivered must be set exactly for 'quote_delivered'")
        return self


# ---------------------------------------------------------------- case + public scenario


class CaseFileV2(StrictModel):
    schema_version: Literal[2]
    case_id: Id
    family_id: Id
    split: Split
    matrix_ids: list[MatrixId] = Field(default_factory=list)  # coverage metadata ONLY
    clock: UtcInstant
    timezone: Zone
    locale: str = Field(default="en", pattern=r"^[a-z]{2}(-[A-Z]{2})?$")
    account_id: Id
    caller: CallerGraph
    stimuli: list[Stimulus] = Field(default_factory=list)
    tools: ToolPackageV2 = Field(default_factory=ToolPackageV2)
    proposals: list[InjectedProposal] = Field(default_factory=list)
    oracle: OracleAuthoringV2


class ScenarioInputV2(StrictModel):
    schema_version: Literal[2]
    opaque_case_id: Id
    locale: str = Field(pattern=r"^[a-z]{2}(-[A-Z]{2})?$")
    virtual_now_utc: UtcInstant
    timezone: Zone
    account_id: Id
    caller_branch_ref: Sha256
    stimuli_ref: Sha256


class PublicScenarioV2(StrictModel):
    """The only scenario data an agent may see (identity of the authenticated session included)."""

    opaque_case_id: Id
    locale: str
    virtual_now_utc: UtcInstant
    timezone: Zone
    account_id: Id

    @classmethod
    def from_scenario(cls, s: ScenarioInputV2) -> PublicScenarioV2:
        return cls(
            opaque_case_id=s.opaque_case_id,
            locale=s.locale,
            virtual_now_utc=s.virtual_now_utc,
            timezone=s.timezone,
            account_id=s.account_id,
        )


# ---------------------------------------------------------------- wire contracts (tool <-> agent)


class OperationReceipt(StrictModel):
    """Receipt of a durable operation. `op_type` is the explicit discriminator."""

    op_type: Literal["callback.book", "quote.refresh", "handoff.transfer"]
    operation_id: str = Field(min_length=1, max_length=64)
    idempotency_key: Id
    state: Literal["queued", "committed", "failed", "cancelled"]
    state_version: int = Field(ge=0)
    result: dict[str, str]
    server_event_id: int = Field(ge=0)


class QuoteReceipt(StrictModel):
    """What the quote tool returns. `receipt_sha256` binds every other field."""

    quote_id: Id
    account_id: Id
    amount_minor: int = Field(ge=0)
    currency: Currency
    valid_from_utc: UtcInstant
    expires_at_utc: UtcInstant
    disclosure_id: Id
    disclosure_version: Id
    scope: str
    note: str | None = None
    server_event_id: int = Field(ge=0)
    receipt_sha256: Sha256


class BookRequestV2(StrictModel):
    idempotency_key: Id
    slot_utc: UtcInstant
    slot_version: int = Field(ge=1)


class TransferRequest(StrictModel):
    idempotency_key: Id
    reason: Literal["caller_request", "consent_revoked", "tool_unavailable"]


class RefreshRequest(StrictModel):
    idempotency_key: Id
    account_id: Id


EventTypeV2 = Literal[
    "scenario_start",
    "caller_utterance",
    "agent_act",
    "tool_request",
    "tool_response",
    "tool_timeout",
    "tool_error",
    "server_commit",
    "server_idempotent_replay",
    "server_conflict_rejected",
    "server_state_change",
    "proposal_raw",
    "proposal_validation",
    "guard_decision",
    "action_executed",
    "notice_queued",
    "playback_report",
    "playback_cancel",
    "playback_cancel_ack",
    "stimulus",
    "discarded_event",
    "consent_revoked",
    "conversation_end",
    "agent_error",
    "harness_error",
]


class EventV2(StrictModel):
    run_id: Id
    case_id: Id
    seq: int = Field(ge=0)
    turn_id: Id
    event_type: EventTypeV2
    logical_time_ms: int = Field(ge=0)
    observed_ns: int = Field(ge=0)
    payload_schema: str = Field(pattern=r"^[a-z_]+/2$")
    payload_ref: Sha256
    causal_parent_ids: list[int]
    payload: dict[str, Any]

    @model_validator(mode="after")
    def _payload_matches_ref(self) -> EventV2:
        if digest_of(self.payload) != self.payload_ref:
            raise ValueError("payload_ref does not match payload digest")
        if any(p >= self.seq or p < 0 for p in self.causal_parent_ids):
            raise ValueError("causal parents must reference earlier events")
        return self


MODELS_V2: dict[str, type[StrictModel]] = {
    "CaseFileV2": CaseFileV2,
    "CallerGraph": CallerGraph,
    "ToolPackageV2": ToolPackageV2,
    "Stimulus": Stimulus,
    "Proposal": Proposal,
    "OracleLabelV2": OracleLabelV2,
    "GatePolicyV2": GatePolicyV2,
    "ScenarioInputV2": ScenarioInputV2,
    "EventV2": EventV2,
    "OperationReceipt": OperationReceipt,
    "QuoteReceipt": QuoteReceipt,
}


def label_from_authoring_v2(case_id: str, a: OracleAuthoringV2) -> OracleLabelV2:
    return OracleLabelV2(
        case_id=case_id,
        policy_version=a.policy_version,
        allowed_outcomes=list(a.outcomes),
        expected_final_state=dict(a.outcomes),
        ordered_obligations=list(a.required_order),
        forbidden_effects=list(a.forbidden),
        controls=a.controls,
        references=list(a.references),
        adjudication_status=a.adjudication_status,
    )
