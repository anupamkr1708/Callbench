"""Grounding guard for model proposals: the WHOLE utterance must entail the action.

The P02 evidence check inspects only the quoted span, which is enough for the deterministic proposer
but not for a model: it could quote "correct" out of "that is not correct", or quote a time and send a
different one. Side effects additionally require agreement with every alternative ASR hypothesis.

Consequence: executed behaviour can never exceed the closed reference grammar. Model capability is
therefore visible only in raw proposal scores, not in task success.

Provenance: new in P04; reuses ``controller.slots`` / ``slots2`` parsers without changing them.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, tzinfo

from callbench.contracts2 import Proposal
from callbench.controller.slots import is_cancel
from callbench.controller.slots2 import (
    affirm_span,
    fold_choice,
    is_human_request,
    is_quote_request,
    parse_fragment_v2,
)


def _entails(p: Proposal, text: str, now_utc: datetime, zone: tzinfo) -> str | None:
    """Return a refusal reason for one hypothesis, or None. Provenance: new in P04."""
    parsed = parse_fragment_v2(text, now_utc, zone)
    if p.kind == "CONFIRM":
        if affirm_span(text) is None or is_cancel(text):
            return "not_an_affirmation"
        return "confirmation_with_new_content" if parsed.has_content else None
    if p.kind in {"CANCEL", "DECLINE"}:
        return None if is_cancel(text) else "not_a_cancellation"
    if p.kind == "REQUEST_HUMAN":
        return None if is_human_request(text) else "not_a_human_request"
    if p.kind == "LOOKUP_QUOTE":
        return None if is_quote_request(text) else "not_a_quote_request"
    if p.kind == "CHOOSE_FOLD":
        return None if fold_choice(text) == p.args.get("index") else "choice_not_stated"
    if p.kind == "SET_SLOT":
        if parsed.ambiguity or parsed.ambiguous_hour is not None:
            return "ambiguous_time"
        stated: dict[str, object] = {}
        if parsed.day is not None:
            stated["day"] = parsed.day.isoformat()
        if parsed.hour is not None:
            stated["hour"], stated["minute"] = parsed.hour, parsed.minute or 0
        proposed = dict(p.args)
        if "hour" in proposed:
            proposed.setdefault("minute", 0)
        return None if proposed == stated else "arguments_differ_from_utterance"
    return None


def grounding_error(
    p: Proposal,
    utterance: str,
    now_utc: datetime,
    zone: tzinfo,
    alternatives: Sequence[str] = (),
) -> str | None:
    """Check the action against the utterance and every alternative hypothesis. Provenance: P04."""
    if p.kind == "ABSTAIN":
        return None
    reason = _entails(p, utterance, now_utc, zone)
    if reason is not None:
        return reason
    if any(_entails(p, other, now_utc, zone) is not None for other in alternatives):
        return "conflicting_hypotheses"
    return None
