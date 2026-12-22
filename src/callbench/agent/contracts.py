"""Typed planner boundary: public input, constrained output, strict validation.

The model emits one compact JSON object. A GBNF grammar constrains decoding and Pydantic validates
again; neither gives the output any authority. Evidence is quoted text, located by Python, because
small models cannot count character offsets.

Provenance: new in P04. Actions map onto the existing ``contracts2.Proposal`` kinds.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter, ValidationError

from callbench.contracts import StrictModel
from callbench.contracts2 import Proposal

ACTION_BUDGET_TOKENS = 64
Evidence = Annotated[str, Field(min_length=1, max_length=80)]
Outcome = Literal["ok", "invalid_output", "truncated", "timeout", "overflow", "error"]


class _SetSlot(StrictModel):
    """Set or correct date/time fields. Provenance: new in P04."""

    action: Literal["SET_SLOT"]
    day: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")] | None = None
    hour: Annotated[int, Field(ge=0, le=23)] | None = None
    minute: Annotated[int, Field(ge=0, le=59)] | None = None
    evidence: Evidence


class _Choose(StrictModel):
    """Pick one of two repeated civil times. Provenance: new in P04."""

    action: Literal["CHOOSE_FOLD"]
    index: Annotated[int, Field(ge=0, le=1)]
    evidence: Evidence


class _Spoken(StrictModel):
    """Actions justified only by what the caller said. Provenance: new in P04."""

    action: Literal["CONFIRM", "CANCEL", "DECLINE", "LOOKUP_QUOTE", "REQUEST_HUMAN"]
    evidence: Evidence


class _Read(StrictModel):
    """Request readout of a looked-up quote. Provenance: new in P04."""

    action: Literal["READ_QUOTE"]
    quote_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")]


class _Abstain(StrictModel):
    """Do nothing and ask again. Provenance: new in P04."""

    action: Literal["ABSTAIN"]
    reason: Literal["not_understood", "ambiguous", "no_speech"]


Action = _SetSlot | _Choose | _Spoken | _Read | _Abstain
_ADAPTER: TypeAdapter[Action] = TypeAdapter(Action)

# No optional whitespace: llama.cpp's JSON-schema conversion allows unbounded whitespace, which can
# consume the whole action budget before the object closes (observed with b13000).
_ACTION_RULES = {
    "SET_SLOT": "set",
    "CHOOSE_FOLD": "fold",
    "READ_QUOTE": "read",
    "ABSTAIN": "abstain",
}
_SPOKEN_ACTIONS = ("CONFIRM", "CANCEL", "DECLINE", "LOOKUP_QUOTE", "REQUEST_HUMAN")
_RULES = r"""
root ::= "{\"action\":" body "}"
set ::= "\"SET_SLOT\"" (",\"day\":\"" date "\"")? (",\"hour\":" hour)? (",\"minute\":" minute)? evidence
fold ::= "\"CHOOSE_FOLD\",\"index\":" [01] evidence
read ::= "\"READ_QUOTE\",\"quote_id\":\"" [A-Za-z0-9_-]{1,40} "\""
abstain ::= "\"ABSTAIN\",\"reason\":" ("\"not_understood\"" | "\"ambiguous\"" | "\"no_speech\"")
evidence ::= ",\"evidence\":\"" [^"\\\x00-\x1F]{1,80} "\""
date ::= [0-9]{4} "-" [0-9]{2} "-" [0-9]{2}
hour ::= "1" [0-9] | "2" [0-3] | [0-9]
minute ::= [1-5] [0-9] | [0-9]
"""


def grammar_for(allowed: tuple[str, ...]) -> str:
    """Constrain generation to the public action set, independent of any scenario label."""
    selected = set(allowed)
    if not selected or selected.difference(_ACTION_RULES, _SPOKEN_ACTIONS):
        raise ValueError("empty or unknown planner action set")
    branches = [rule for action, rule in _ACTION_RULES.items() if action in selected]
    spoken = [json.dumps(json.dumps(a)) for a in _SPOKEN_ACTIONS if a in selected]
    lines = _RULES.strip().splitlines()
    if spoken:
        branches.append("said")
        lines.append("said ::= (" + " | ".join(spoken) + ") evidence")
    lines.insert(1, "body ::= " + " | ".join(branches))
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class PlannerInput:
    """Everything a planner may see. No case id, label, filename or future turn. Provenance: P04."""

    history: tuple[tuple[str, str], ...]  # (speaker, visible text)
    utterance: str | None  # None at a system opportunity
    state: dict[str, object]  # public state only
    allowed: tuple[str, ...]


@dataclass(frozen=True)
class PlannerResult:
    """Raw planner observation, kept separate from the executed decision. Provenance: P04."""

    outcome: Outcome
    raw_output: str
    meta: dict[str, object]


@dataclass(frozen=True)
class Validation:
    """Strict validation of one raw output. Provenance: new in P04."""

    action: Action | None
    error: str | None


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON keys. Provenance: new in P04."""
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def validate_output(result: PlannerResult, allowed: tuple[str, ...]) -> Validation:
    """Parse and validate; never repair. Provenance: new in P04."""
    if result.outcome != "ok":
        return Validation(None, result.outcome)
    try:
        data = json.loads(result.raw_output, object_pairs_hook=_unique)
        action = _ADAPTER.validate_python(data)
    except (ValueError, ValidationError, RecursionError) as exc:
        return Validation(None, f"invalid_output:{type(exc).__name__}")
    if isinstance(action, _SetSlot) and (action.day, action.hour, action.minute) == (
        None,
        None,
        None,
    ):
        return Validation(None, "invalid_output:empty_slot")
    if action.action not in allowed:
        return Validation(None, "unsupported_action")
    return Validation(action, None)


def to_proposal(action: Action, request_id: str, utterance: str | None) -> Proposal:
    """Convert a validated action; the span is where the quoted evidence occurs. Provenance: P04."""
    args = action.model_dump(exclude={"action", "evidence"}, exclude_none=True)
    if action.action == "REQUEST_HUMAN":
        args = {"reason": "caller_request"}
    span: list[int] | None = None
    quoted = getattr(action, "evidence", None)
    if quoted is not None and utterance is not None:
        start = utterance.find(quoted)
        if start >= 0:
            span = [start, start + len(quoted)]
    return Proposal(request_id=request_id, kind=action.action, args=args, evidence_span=span)
