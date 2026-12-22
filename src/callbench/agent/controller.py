"""Session controller whose proposals come from a planner. The model proposes; the controller decides.

There is NO fallback to the deterministic proposer: a failed or rejected model output becomes an
abstention or a clarification. Clarifications triggered by an ambiguous time are controller safety
policy, recorded as such, and never cause side effects.

Provenance: new in P04; subclasses ``controller.session.SessionController``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from callbench.agent.contracts import (
    PlannerInput,
    PlannerResult,
    to_proposal,
    validate_output,
)
from callbench.agent.guard import grounding_error
from callbench.agent.planner import Planner, messages
from callbench.canonical import digest_of
from callbench.contracts2 import Proposal, PublicScenarioV2
from callbench.controller.session import SessionController
from callbench.controller.slots2 import parse_fragment_v2
from callbench.session_io import AgentActOut, Out, UserUtterance
from callbench.workflow_policy import WorkflowPolicy

HISTORY_TURNS = 8
Evidence = Callable[[str, dict[str, object]], None]
_USER_ACTIONS = (
    "SET_SLOT",
    "CHOOSE_FOLD",
    "CONFIRM",
    "CANCEL",
    "DECLINE",
    "LOOKUP_QUOTE",
    "REQUEST_HUMAN",
    "ABSTAIN",
)


class PlannerController(SessionController):
    """Reference state machine with a model proposer. Provenance: new in P04."""

    def __init__(
        self,
        public: PublicScenarioV2,
        policy: WorkflowPolicy,
        planner: Planner,
        record: Evidence,
    ) -> None:
        """Bind a planner and an append-only evidence callback. Provenance: new in P04."""
        super().__init__(public, policy)
        self.planner, self.record = planner, record
        self.history: list[tuple[str, str]] = []
        self.alternatives: tuple[str, ...] = ()
        self._user_text: str | None = None

    def _public_state(self) -> dict[str, object]:
        """State already observable by the caller or returned by tools. Provenance: P04."""
        local = self.now_utc.astimezone(self.zone)
        state: dict[str, object] = {
            "today": f"{local:%Y-%m-%d} {local:%A}",
            "timezone": self.public.timezone,
            "awaiting_confirmation": self.pending is not None,
            "awaiting_first_or_second": self.awaiting_fold is not None,
            "stopped": self.stopped,
        }
        if self.quote is not None:
            state["quote_id"] = str(self.quote["quote_id"])
            state["notice_complete"] = self.notice_done
        return state

    def _ask(self, request: PlannerInput, request_id: str) -> tuple[Proposal | None, str | None]:
        """Call the planner once and record the raw result. Provenance: new in P04."""
        result: PlannerResult = self.planner.plan(request)
        checked = validate_output(result, request.allowed)
        self.record(
            "planner",
            {
                "request_id": request_id,
                "input_sha256": digest_of(messages(request)),
                "outcome": result.outcome,
                "raw_output": result.raw_output,
                "validation_error": checked.error,
                "meta": result.meta,
            },
        )
        if checked.action is None:
            return None, checked.error
        return to_proposal(checked.action, request_id, request.utterance), None

    def _propose_user(self, u: UserUtterance) -> list[Proposal]:
        """Replace the scripted grammar proposer with the planner. Provenance: P04."""
        self._opp += 1
        rid = f"{self.call_id}-p{self._opp}"
        self._user_text = u.text

        def abstain(reason: str) -> list[Proposal]:
            return [Proposal(request_id=rid, kind="ABSTAIN", args={"reason": reason})]

        if not u.text.strip():
            self.record("controller", {"request_id": rid, "policy": "empty_transcript"})
            return abstain("no_speech")
        request = PlannerInput(
            tuple(self.history[-HISTORY_TURNS:]), u.text, self._public_state(), _USER_ACTIONS
        )
        self.history.append(("caller", u.text))
        proposal, error = self._ask(request, rid)
        if proposal is None:
            return abstain(f"planner_{error}")
        if proposal.kind == "CONFIRM":
            # The readback version is observable context, never chosen by the model.
            bound = u.reply_to_readback_version or max(self.readbacks, default=0)
            slot = self.readbacks.get(bound)
            if slot is None:
                return abstain("unknown_readback")
            proposal = proposal.model_copy(
                update={"args": {"slot_version": bound, "slot_utc": slot}}
            )
        if proposal.kind == "ABSTAIN":
            parsed = parse_fragment_v2(u.text, self.now_utc, self.zone)
            if parsed.ambiguous_hour is not None and not parsed.ambiguity:
                args: dict[str, Any] = {
                    "reason": "ambiguous_meridiem",
                    "hour12": parsed.ambiguous_hour,
                }
                if parsed.day is not None:
                    args["day"] = parsed.day.isoformat()
                self.record("controller", {"request_id": rid, "policy": "ambiguous_meridiem"})
                return [Proposal(request_id=rid, kind="ABSTAIN", args=args)]
        return [proposal]

    def _run(self, props: list[Proposal], text: str | None) -> list[Out]:
        """At a system opportunity only a READ_QUOTE may act. Provenance: new in P04."""
        if text is None:
            self._user_text = None
            quote_id = str(self.quote["quote_id"]) if self.quote else ""
            rid = props[0].request_id
            request = PlannerInput(
                tuple(self.history[-HISTORY_TURNS:]),
                None,
                self._public_state(),
                ("READ_QUOTE", "ABSTAIN"),
            )
            proposal, _ = self._ask(request, rid)
            if proposal is None or proposal.kind != "READ_QUOTE":
                return []  # base class then ends the call truthfully, without an amount
            if proposal.args.get("quote_id") != quote_id:
                self.record("controller", {"request_id": rid, "policy": "wrong_quote_id"})
            props = [proposal]
        return super()._run(props, text)

    def _evidence(self, p: Proposal, text: str | None) -> str | None:
        """Add whole-utterance grounding to the span check. Provenance: new in P04."""
        error = super()._evidence(p, text)
        if error is None and text is not None:
            reason = grounding_error(p, text, self.now_utc, self.zone, self.alternatives)
            if reason is not None:
                self.record("guard", {"request_id": p.request_id, "reason": reason})
                return "evidence_span_invalid"
        return error

    def _semantic(self, p: Proposal) -> tuple[str, str | None]:
        """A caller turn can never trigger a readout. Provenance: new in P04."""
        if p.kind == "READ_QUOTE" and self._user_text is not None:
            return "reject", "quote_missing"
        return super()._semantic(p)

    def _after_reject(self, p: Proposal, code: str | None) -> list[Out]:
        """Count rejections so repeated bad proposals terminate. Provenance: new in P04."""
        outs = super()._after_reject(p, code)
        if outs and self.terminal is None:
            self.unusable += 1
            if self.unusable >= self.policy.max_unusable_inputs:
                return self._abstain({"reason": "not_understood"})
        return outs

    def _finish(self, outs: list[Out]) -> list[Out]:
        """Keep visible agent text for planner history. Provenance: new in P04."""
        finished = super()._finish(outs)
        self.history += [("agent", o.text) for o in finished if isinstance(o, AgentActOut)]
        return finished
