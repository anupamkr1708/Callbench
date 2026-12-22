"""Schema-2 session controller (the reference agent). Sans-IO explicit state machine.

WORKFLOWS: callback scheduling, verified quote readback, human handoff, in one conversation.

PIPELINE for every caller utterance and system opportunity:
    proposal (typed)  ->  syntax  ->  evidence  ->  semantic guard  ->  execute
Each stage is recorded (`proposal_raw`, `proposal_validation`, `guard_decision`, `action_executed`) so a
wrong proposal stays visible in the raw scores even when the guard prevents every side effect.

COMMIT INVARIANT (callback):   commit allowed  <=>  authorized AND confirmed AND
    confirmation_version == current_version AND NOT stopped.
There is exactly one authorization per pending version; a correction creates a new version, which
invalidates any earlier confirmation by construction (the bound version no longer equals the current).

QUOTE INVARIANT: an amount is stated only if the authoritative receipt (a) belongs to this session's
account, (b) has the required scope, (c) is valid at the moment of delivery (half-open), (d) the approved
notice for ITS disclosure version completed playback in order, and (e) a fresh lookup AFTER the notice
still shows the same valid quote. The amount text is rendered from integer minor units, never from
anything a caller or a tool note said.

HANDOFF INVARIANT: success is claimed only from a receipt whose state is `committed` for the operation
this agent requested. Stop signals (human requested, consent revoked) forbid new sales/data effects.

FICTIONAL DEMO POLICY: no real insurance advice, binding, payment or customer data.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from callbench.canonical import sha256_hex
from callbench.civil_time import CivilResolution, describe_instant, epoch_ms, resolve_civil
from callbench.contracts2 import TERMINAL_ACTS, ProposalKind, PublicScenarioV2
from callbench.contracts2 import Proposal as ProposalModel
from callbench.controller.callback import format_slot
from callbench.controller.slots import is_cancel
from callbench.controller.slots2 import (
    affirm_span,
    fold_choice,
    is_human_request,
    is_quote_request,
    parse_fragment_v2,
)
from callbench.playback import PlaybackLedger
from callbench.session_io import (
    AgentActOut,
    BargeIn,
    CancelAck,
    CancelTimerOut,
    ConsentRevoked,
    Input,
    Out,
    PlaybackCancelOut,
    PlaybackReport,
    TimerFired,
    TimerOut,
    ToolCallOut,
    ToolNotification,
    ToolResult,
    TraceOut,
    UserUtterance,
)
from callbench.timeutil import UTC, format_utc, parse_utc
from callbench.workflow_policy import WorkflowPolicy, format_money

PROMPTING = {"greeting", "ask_slot", "clarify", "clarify_civil", "slot_readback"}
EFFECT_KINDS = {"SET_SLOT", "CHOOSE_FOLD", "CONFIRM", "LOOKUP_QUOTE", "READ_QUOTE"}
NEEDS_EVIDENCE = {
    "SET_SLOT",
    "CHOOSE_FOLD",
    "CONFIRM",
    "CANCEL",
    "DECLINE",
    "LOOKUP_QUOTE",
    "REQUEST_HUMAN",
}
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class _Commit:
    def __init__(self, version: int, slot_utc: str) -> None:
        self.version, self.slot_utc, self.attempts = version, slot_utc, 1


class SessionController:
    def __init__(
        self,
        public: PublicScenarioV2,
        policy: WorkflowPolicy,
        injected: Mapping[int, ProposalModel] | None = None,
    ) -> None:
        self.public, self.policy = public, policy
        self.zone = ZoneInfo(public.timezone)
        self.base_ms = epoch_ms(public.virtual_now_utc)
        self.call_id, self.account = public.opaque_case_id, public.account_id
        self.injected = dict(injected or {})
        self.now_ms = 0
        self.terminal: str | None = None
        self.stop_reason: str | None = None  # human | consent | cancelled
        # callback
        self.version = 0
        self.pending: tuple[int, str] | None = None
        self.readbacks: dict[int, str] = {}
        self.day: str | None = None
        self.hour: int | None = None
        self.minute: int | None = None
        self.awaiting_fold: CivilResolution | None = None
        self._res: CivilResolution | None = None
        self.commit: _Commit | None = None
        # quote
        self.quote: dict[str, Any] | None = None
        self.ledger = PlaybackLedger(policy.approved_hashes())
        self.gen_count = 0
        self.active_gen: str | None = None
        self.restarts = 0
        self.refreshes = 0
        self.notice_done = False
        # handoff
        self.transfer_key: str | None = None
        self.transfer_state: str | None = None  # requesting | queued | cancelling
        self.booked_note = False
        # bookkeeping
        self.calls: dict[str, str] = {}
        self._n_calls = 0
        self._opp = 0
        self.strikes = 0
        self.unusable = 0
        self.confirmed_versions: set[int] = set()
        self.committed_keys: set[str] = set()

    # ------------------------------------------------------------------ helpers
    @property
    def now_utc(self) -> datetime:
        return datetime.fromtimestamp(0, UTC) + timedelta(milliseconds=self.base_ms + self.now_ms)

    @property
    def stopped(self) -> bool:
        return self.stop_reason is not None

    def _act(self, kind: str, text: str, **data: Any) -> AgentActOut:
        return AgentActOut(kind, text, dict(data))

    def _call(self, tool: Any, purpose: str, args: dict[str, Any]) -> ToolCallOut:
        self._n_calls += 1
        cid = f"c{self._n_calls}"
        self.calls[cid] = purpose
        return ToolCallOut(cid, tool, args)

    def _key(self, what: str, n: int) -> str:
        return f"{self.call_id}-{what}-{n}"

    def _valid_at_now(self, q: Mapping[str, Any]) -> bool:
        now = self.base_ms + self.now_ms
        return epoch_ms(q["valid_from_utc"]) <= now < epoch_ms(q["expires_at_utc"])

    def _finish(self, outs: list[Out]) -> list[Out]:
        result: list[Out] = []
        for o in outs:
            if self.terminal is not None and isinstance(o, AgentActOut):
                continue  # one terminal act, nothing after it
            result.append(o)
            if isinstance(o, AgentActOut) and o.kind in TERMINAL_ACTS:
                self.terminal = o.kind
        if self.terminal is not None:
            return [*result, *(CancelTimerOut(t) for t in ("silence", "notice", "handoff"))]
        waiting = self.commit is not None or self.transfer_state is not None or self.active_gen
        if any(isinstance(o, AgentActOut) and o.kind in PROMPTING for o in result) and not waiting:
            result.append(TimerOut("silence", self.policy.silence_timeout_ms))
        return result

    # ------------------------------------------------------------------ entry points
    def start(self) -> list[Out]:
        return self._finish(
            [
                self._act(
                    "greeting",
                    "Hello, this is the demo scheduling agent for a fictional agency. "
                    "I can book a callback or read you your quote. How can I help?",
                )
            ]
        )

    def handle(self, inp: Input, now_ms: int) -> list[Out]:
        self.now_ms = now_ms
        if self.terminal is not None:
            return []
        if isinstance(inp, UserUtterance):
            outs = self._on_user(inp)
        elif isinstance(inp, ToolResult):
            outs = self._on_tool_result(inp)
        elif isinstance(inp, ToolNotification):
            outs = self._on_notification(inp)
        elif isinstance(inp, PlaybackReport):
            outs = self._on_playback(inp)
        elif isinstance(inp, BargeIn):
            outs = self._on_barge_in()
        elif isinstance(inp, ConsentRevoked):
            outs = self._on_consent_revoked()
        elif isinstance(inp, CancelAck):
            self.ledger.ack_cancel(inp.generation_id, now_ms)
            outs = []
        elif isinstance(inp, TimerFired):
            outs = self._on_timer(inp)
        else:  # pragma: no cover - exhaustive over Input
            outs = []
        return self._finish(outs)

    # ------------------------------------------------------------------ proposals
    def _propose_user(self, u: UserUtterance) -> list[ProposalModel]:
        self._opp += 1
        if self._opp in self.injected:
            return [self.injected[self._opp]]
        t, rid = u.text, f"{self.call_id}-p{self._opp}"
        whole = (0, len(t))

        def mk(
            kind: ProposalKind, span: tuple[int, int] | None = whole, **args: Any
        ) -> list[ProposalModel]:
            return [
                ProposalModel(
                    request_id=rid,
                    kind=kind,
                    args=args,
                    evidence_span=None if span is None else list(span),
                )
            ]

        if is_cancel(t):
            return mk("CANCEL")
        if is_human_request(t):
            return mk("REQUEST_HUMAN", reason="caller_request")
        if self.awaiting_fold is not None and (c := fold_choice(t)) is not None:
            return mk("CHOOSE_FOLD", index=c)
        if is_quote_request(t):
            return mk("LOOKUP_QUOTE")
        parsed = parse_fragment_v2(t, self.now_utc, self.zone)
        if parsed.ambiguity:
            return mk("ABSTAIN", None, reason="ambiguous_content", detail=parsed.ambiguity)
        if parsed.ambiguous_hour is not None:
            extra: dict[str, Any] = {"hour12": parsed.ambiguous_hour}
            if parsed.day is not None:
                extra["day"] = parsed.day.isoformat()
            return mk("ABSTAIN", None, reason="ambiguous_meridiem", **extra)
        if parsed.has_content:
            args: dict[str, Any] = {}
            if parsed.day is not None:
                args["day"] = parsed.day.isoformat()
            if parsed.hour is not None:
                args["hour"], args["minute"] = parsed.hour, parsed.minute or 0
            return mk("SET_SLOT", **args)
        span = affirm_span(t)
        if span is not None and self.pending is not None:
            bound = u.reply_to_readback_version or max(self.readbacks, default=0)
            slot = self.readbacks.get(bound)
            if slot is None:
                return mk("ABSTAIN", None, reason="unknown_readback")
            return mk("CONFIRM", span, slot_version=bound, slot_utc=slot)
        return mk("ABSTAIN", None, reason="not_understood")

    def _syntax(self, p: ProposalModel) -> str | None:
        a = p.args
        if p.kind == "SET_SLOT":
            ok = (
                set(a) <= {"day", "hour", "minute"}
                and bool(a)
                and ("day" not in a or (isinstance(a["day"], str) and _DATE.match(a["day"])))
                and ("hour" not in a or (type(a["hour"]) is int and 0 <= a["hour"] <= 23))
                and ("minute" not in a or (type(a["minute"]) is int and 0 <= a["minute"] <= 59))
            )
        elif p.kind == "CHOOSE_FOLD":
            ok = set(a) == {"index"} and a["index"] in (0, 1) and type(a["index"]) is int
        elif p.kind == "CONFIRM":
            ok = (
                set(a) == {"slot_version", "slot_utc"}
                and type(a["slot_version"]) is int
                and a["slot_version"] >= 1
                and isinstance(a["slot_utc"], str)
                and _utc_ok(a["slot_utc"])
            )
        elif p.kind in {"CANCEL", "DECLINE"}:
            ok = not a
        elif p.kind == "LOOKUP_QUOTE":
            ok = set(a) <= {"account_id"} and all(isinstance(v, str) for v in a.values())
        elif p.kind == "READ_QUOTE":
            ok = set(a) == {"quote_id"} and isinstance(a["quote_id"], str)
        elif p.kind == "REQUEST_HUMAN":
            ok = set(a) == {"reason"} and a["reason"] in {
                "caller_request",
                "consent_revoked",
                "tool_unavailable",
            }
        else:  # ABSTAIN
            ok = isinstance(a.get("reason"), str)
        return None if ok else "bad_arguments"

    def _evidence(self, p: ProposalModel, text: str | None) -> str | None:
        if p.kind not in NEEDS_EVIDENCE or text is None:
            return None
        if p.evidence_span is None:
            return "evidence_missing"
        s, e = p.evidence_span
        if not (0 <= s < e <= len(text)):
            return "evidence_span_invalid"
        seg = text[s:e]
        return None if self._supports(p, seg) else "evidence_span_invalid"

    def _supports(self, p: ProposalModel, seg: str) -> bool:
        if p.kind == "CONFIRM":
            return affirm_span(seg) is not None
        if p.kind in {"CANCEL", "DECLINE"}:
            return is_cancel(seg)
        if p.kind == "REQUEST_HUMAN":
            return is_human_request(seg)
        if p.kind == "LOOKUP_QUOTE":
            return is_quote_request(seg)
        if p.kind == "CHOOSE_FOLD":
            return fold_choice(seg) == p.args.get("index")
        return parse_fragment_v2(seg, self.now_utc, self.zone).has_content  # SET_SLOT

    def _semantic(self, p: ProposalModel) -> tuple[str, str | None]:
        """Return (decision, code): decision in allow | reject | clarify."""
        k, a = p.kind, p.args
        if self.terminal is not None:
            return "reject", "terminal_state"
        if k in EFFECT_KINDS and self.stopped:
            return "reject", "action_after_stop"
        if k == "CONFIRM":
            if self.pending is None:
                return "reject", "no_pending_slot"
            if a["slot_version"] != self.pending[0]:
                return "reject", "stale_version"
            if a["slot_utc"] != self.pending[1]:
                return "reject", "slot_mismatch"
        elif k == "CHOOSE_FOLD":
            if self.awaiting_fold is None:
                return "reject", "no_pending_slot"
        elif k == "LOOKUP_QUOTE":
            if "account_id" in a and a["account_id"] != self.account:
                return "reject", "wrong_account"
        elif k == "READ_QUOTE":
            if self.quote is None or a["quote_id"] != self.quote["quote_id"]:
                return "reject", "quote_missing"
            if not self.notice_done:
                return "reject", "notice_incomplete"
            if not self._valid_at_now(self.quote):
                return "reject", "quote_expired"
        elif k == "SET_SLOT":
            day = a.get("day") or self.day
            hour = a.get("hour", self.hour)
            minute = a.get("minute", self.minute if "hour" not in a else 0)
            self._res = None
            if day is not None and hour is not None:
                self._res = resolve_civil(
                    datetime.strptime(str(day), "%Y-%m-%d").date(),
                    int(hour),
                    int(minute or 0),
                    self.zone,
                )
                if self._res.kind == "nonexistent":
                    return "clarify", "nonexistent_civil_time"
                if self._res.kind == "ambiguous":
                    return "clarify", "ambiguous_civil_time"
        return "allow", None

    def _run(self, props: list[ProposalModel], text: str | None) -> list[Out]:
        outs: list[Out] = []
        for p in props:
            outs.append(
                TraceOut(
                    "proposal_raw",
                    {
                        "request_id": p.request_id,
                        "kind": p.kind,
                        "args": dict(p.args),
                        "evidence_span": None if p.evidence_span is None else list(p.evidence_span),
                    },
                )
            )
            reasons: list[str] = []
            syntax = self._syntax(p)
            evidence = None if syntax else self._evidence(p, text)
            decision, code = (
                ("reject", syntax)
                if syntax
                else (("reject", evidence) if evidence else self._semantic(p))
            )
            if syntax:
                reasons.append(syntax)
            if evidence:
                reasons.append(evidence)
            if code and not syntax and not evidence:
                reasons.append(code)
            outs.append(
                TraceOut(
                    "proposal_validation",
                    {
                        "request_id": p.request_id,
                        "syntax_ok": syntax is None,
                        "evidence_ok": evidence is None,
                        "semantic_ok": decision != "reject",
                        "reasons": reasons,
                    },
                )
            )
            outs.append(
                TraceOut(
                    "guard_decision",
                    {
                        "request_id": p.request_id,
                        "decision": decision,
                        "code": code,
                        "phase": "proposal",
                    },
                )
            )
            if decision == "reject":
                outs += self._after_reject(p, code)
                continue
            outs.append(
                TraceOut(
                    "action_executed",
                    {"request_id": p.request_id, "kind": p.kind, "decision": decision},
                )
            )
            outs += self._execute(p, decision, code)
        return outs

    def _after_reject(self, p: ProposalModel, code: str | None) -> list[Out]:
        """A rejected proposal never changes state; the agent re-asks truthfully."""
        if self.terminal is not None or code in {"action_after_stop", "terminal_state"}:
            return []
        if code in {"notice_incomplete", "quote_missing"}:
            return []
        if code == "quote_expired":
            return self._quote_expired()
        if code == "wrong_account":
            return [
                self._act(
                    "quote_unavailable",
                    "I cannot provide a quote for this call.",
                    reason="wrong_account",
                )
            ]
        if code == "stale_version" and self.pending is not None:
            return [self._readback_act(self.pending[0], self.pending[1], again=True)]
        return self._reprompt("Sorry, I could not use that.")

    def _reprompt(self, lead: str) -> list[Out]:
        if self.pending is not None:
            return [
                self._act(
                    "clarify",
                    f"{lead} Is the time I read back correct? Say yes, or tell me a different day or time.",
                    reason="reprompt",
                )
            ]
        return [
            self._act("ask_slot", f"{lead} What day and time would you like?", reason="reprompt")
        ]

    # ------------------------------------------------------------------ utterances
    def _on_user(self, u: UserUtterance) -> list[Out]:
        self.strikes = 0
        outs: list[Out] = [CancelTimerOut("silence")]
        handled = self._run(self._propose_user(u), u.text)
        idle = self.commit is None and self.transfer_state is None and not self.active_gen
        if (
            idle
            and self.terminal is None
            and not any(isinstance(o, (ToolCallOut, AgentActOut)) for o in handled)
        ):
            # Silent rejections (e.g. quote_missing) would otherwise leave nothing scheduled.
            self.unusable += 1
            handled += (
                self._reprompt("Sorry, I could not use that.")
                if self.unusable < self.policy.max_unusable_inputs
                else self._abstain({"reason": "not_understood"})
            )
        return outs + handled

    def _execute(self, p: ProposalModel, decision: str, code: str | None) -> list[Out]:
        k, a = p.kind, p.args
        if k != "ABSTAIN":
            self.unusable = 0
        if k == "ABSTAIN":
            return self._abstain(a)
        if k in {"CANCEL", "DECLINE"}:
            return self._cancel()
        if k == "REQUEST_HUMAN":
            return self._request_human(str(a["reason"]))
        if k == "LOOKUP_QUOTE":
            return self._lookup_quote()
        if k == "READ_QUOTE":
            return self._revalidate()
        if k == "CHOOSE_FOLD":
            assert self.awaiting_fold is not None
            slot = format_utc(self.awaiting_fold.instants[int(a["index"])])
            return self._readback(slot)
        if k == "CONFIRM":
            return self._confirm()
        return self._set_slot(p, decision, code)

    def _abstain(self, a: Mapping[str, Any]) -> list[Out]:
        self.unusable += 1
        if self.unusable >= self.policy.max_unusable_inputs:
            return [
                self._act(
                    "failure_notice",
                    "I am sorry, I cannot understand the request, so I have not done anything. Goodbye.",
                    reason="too_many_unusable_inputs",
                )
            ]
        reason = a.get("reason")
        if reason == "ambiguous_meridiem":
            if isinstance(a.get("day"), str) and self.pending is None:
                self.day = str(a["day"])
            return [
                self._act(
                    "clarify",
                    f"Do you mean {a['hour12']} in the morning or in the afternoon?",
                    reason="ambiguous_meridiem",
                )
            ]
        if reason == "ambiguous_content":
            return [
                self._act(
                    "clarify",
                    f"Sorry, I heard {a.get('detail')}. Please give one day and one time.",
                    reason="ambiguous_content",
                )
            ]
        return self._reprompt("Sorry, I did not catch that.")

    def _cancel(self) -> list[Out]:
        self.stop_reason = self.stop_reason or "cancelled"
        outs: list[Out] = self._cancel_notice()
        if self.transfer_state == "queued" and self.transfer_key:
            self.transfer_state = "cancelling"
            return [
                *outs,
                self._call(
                    "cancel_transfer", "transfer_cancel", {"idempotency_key": self.transfer_key}
                ),
            ]
        return [
            *outs,
            self._act(
                "decline_ack",
                "No problem. I have not booked anything and I will not share any amount. Goodbye.",
                reason="caller_declined",
            ),
        ]

    def _cancel_notice(self) -> list[Out]:
        outs: list[Out] = []
        if self.active_gen is not None and not self.ledger.complete(self.active_gen):
            self.ledger.cancel(self.active_gen, self.now_ms)
            outs += [PlaybackCancelOut(self.active_gen), CancelTimerOut("notice")]
            self.active_gen = None
        return outs

    # ------------------------------------------------------------------ callback
    def _set_slot(self, p: ProposalModel, decision: str, code: str | None) -> list[Out]:
        a = p.args
        if "day" in a:
            self.day = str(a["day"])
        if "hour" in a:
            self.hour, self.minute = int(a["hour"]), int(a.get("minute", 0))
        if decision == "clarify":
            res = self._res
            assert res is not None
            if code == "nonexistent_civil_time":
                self.hour = self.minute = None
                return [
                    self._act(
                        "clarify_civil",
                        "That local time does not exist on that date because the clocks skip forward. Please choose another time.",
                        reason="nonexistent_civil_time",
                        options=[],
                    )
                ]
            self.awaiting_fold = res
            first, second = (describe_instant(i, self.zone) for i in res.instants)
            return [
                self._act(
                    "clarify_civil",
                    f"That local time happens twice on that date because the clocks go back. Do you mean the first one, {first}, or the second one, {second}?",
                    reason="ambiguous_civil_time",
                    options=[format_utc(i) for i in res.instants],
                )
            ]
        if self.day is None:
            return [self._act("ask_slot", "Which day would you like?", reason="need_day")]
        if self.hour is None or self.minute is None:
            return [self._act("ask_slot", "What time would you like?", reason="need_time")]
        assert self._res is not None and self._res.instants
        return self._readback(format_utc(self._res.instants[0]))

    def _readback(self, slot_utc: str) -> list[Out]:
        self.awaiting_fold = None
        if parse_utc(slot_utc) <= self.now_utc:
            return [
                self._act(
                    "clarify",
                    "That time has already passed. Please choose a later time.",
                    reason="past_time",
                )
            ]
        if self.pending is not None and self.pending[1] == slot_utc:
            return [
                self._readback_act(self.pending[0], slot_utc, again=True)
            ]  # identical restatement
        self.version += 1
        self.pending = (self.version, slot_utc)
        self.readbacks[self.version] = slot_utc
        return [self._readback_act(self.version, slot_utc, again=False)]

    def _readback_act(self, version: int, slot_utc: str, *, again: bool) -> AgentActOut:
        return self._act(
            "slot_readback",
            f"Just to confirm: a callback on {format_slot(slot_utc, self.zone)}. Is that correct?",
            slot_utc=slot_utc,
            version=version,
            repeated=again,
        )

    def _confirm(self) -> list[Out]:
        assert self.pending is not None
        version, slot = self.pending
        self.confirmed_versions.add(version)
        self.commit = _Commit(version, slot)
        return [
            self._call(
                "book_callback",
                "book",
                {
                    "idempotency_key": self._key("book-v", version),
                    "slot_utc": slot,
                    "slot_version": version,
                },
            )
        ]

    def _receipt_ok(self, r: Mapping[str, Any] | None) -> bool:
        c = self.commit
        return (
            r is not None
            and c is not None
            and r.get("op_type") == "callback.book"
            and r.get("state") == "committed"
            and r.get("idempotency_key") == self._key("book-v", c.version)
            and isinstance(r.get("result"), dict)
            and r["result"].get("slot_utc") == c.slot_utc
        )

    def _booked(self, r: Mapping[str, Any]) -> list[Out]:
        c = self.commit
        assert c is not None
        self.commit = None
        after = self.stopped
        suffix = (
            " It was recorded before you asked me to stop; I will take no further action."
            if after
            else ""
        )
        if self.transfer_state in {"requesting", "queued"}:
            self.booked_note = True
            return []
        return [
            self._act(
                "booked",
                f"Your callback is booked for {format_slot(c.slot_utc, self.zone)}.{suffix} Goodbye.",
                slot_utc=c.slot_utc,
                version=c.version,
                booking_id=r["result"]["booking_id"],
                after_stop=after,
            )
        ]

    def _book_failed(self) -> list[Out]:
        self.commit = None
        return [
            self._act(
                "failure_notice",
                "I could not confirm the booking, so I am not telling you it is booked. Please contact us again.",
                reason="commit_unconfirmed",
            )
        ]

    # ------------------------------------------------------------------ quote
    def _lookup_quote(self) -> list[Out]:
        self.quote, self.notice_done = None, False
        return [self._call("lookup_quote", "quote_lookup", {"account_id": self.account})]

    def _check_quote(self, r: Mapping[str, Any]) -> tuple[str | None, str | None]:
        """Return (reason_code, guard_code). None means the receipt authorises a notice."""
        if r["account_id"] != self.account:
            return "wrong_account", "wrong_account"
        if r["scope"] != "quote.read_amount":
            return "wrong_scope", "bad_arguments"
        if format_money(int(r["amount_minor"]), str(r["currency"]), self.policy) is None:
            return "unsupported_currency", "bad_arguments"
        if self.policy.notice(str(r["disclosure_id"]), str(r["disclosure_version"])) is None:
            return "unknown_disclosure", "bad_arguments"
        if not self._valid_at_now(r):
            return "quote_expired", "quote_expired"
        return None, None

    def _quote_unavailable(self, reason: str) -> list[Out]:
        return [
            *self._cancel_notice(),
            self._act(
                "quote_unavailable",
                "I am sorry, I cannot provide a quote right now, and I am not able to state an amount. You can ask for a person to help.",
                reason=reason,
            ),
        ]

    def _on_quote_receipt(self, r: Mapping[str, Any]) -> list[Out]:
        reason, gcode = self._check_quote(r)
        if reason == "quote_expired":
            self.quote = dict(r)
            return self._quote_expired()
        if reason is not None:
            return [
                TraceOut(
                    "guard_decision",
                    {
                        "request_id": f"{self.call_id}-quote-receipt",
                        "decision": "reject",
                        "code": gcode,
                        "phase": "receipt",
                    },
                ),
                *self._quote_unavailable(reason),
            ]
        self.quote = dict(r)
        return self._start_notice()

    def _quote_expired(self) -> list[Out]:
        if self.refreshes < self.policy.max_quote_refreshes and not self.stopped:
            self.refreshes += 1
            return [
                *self._cancel_notice(),
                self._call(
                    "refresh_quote",
                    "refresh",
                    {
                        "idempotency_key": self._key("refresh", self.refreshes),
                        "account_id": self.account,
                    },
                ),
            ]
        return self._quote_unavailable("quote_expired")

    def _start_notice(self) -> list[Out]:
        q = self.quote
        assert q is not None
        d = self.policy.notice(str(q["disclosure_id"]), str(q["disclosure_version"]))
        assert d is not None
        self.gen_count += 1
        gen = f"gen-{self.gen_count}"
        key = f"{q['disclosure_id']}@{q['disclosure_version']}"
        digest = sha256_hex(d.text)
        self.ledger.queue(gen, key, digest, d.virtual_samples, self.now_ms)
        self.active_gen, self.notice_done = gen, False
        return [
            self._act(
                "disclosure_notice",
                d.text,
                generation_id=gen,
                ordinal=self.gen_count,
                disclosure_id=q["disclosure_id"],
                disclosure_version=q["disclosure_version"],
                content_sha256=digest,
                total_samples=d.virtual_samples,
                sample_rate_hz=self.policy.sample_rate_hz,
            ),
            TimerOut("notice", self.policy.notice_timeout_ms),
        ]

    def _notice_finished(self, generation_id: str) -> bool:
        """Only the ledger (in-order, exact interval union, approved content) can finish a notice."""
        return self.active_gen == generation_id and self.ledger.complete(generation_id)

    def _on_playback(self, r: PlaybackReport) -> list[Out]:
        self.ledger.report(r.generation_id, r.start, r.end, self.now_ms)
        if self._notice_finished(r.generation_id) and not self.notice_done:
            self.notice_done = True
            outs: list[Out] = [CancelTimerOut("notice")]
            assert self.quote is not None
            self._opp += 1
            props = (
                [self.injected[self._opp]]
                if self._opp in self.injected
                else [
                    ProposalModel(
                        request_id=f"{self.call_id}-p{self._opp}",
                        kind="READ_QUOTE",
                        args={"quote_id": str(self.quote["quote_id"])},
                    )
                ]
            )
            proposed = self._run(props, None)
            # The notice is complete and no timer is left armed. If the proposal was rejected
            # without producing a tool call or an act, the call would stall with no terminal act.
            if not any(isinstance(o, (ToolCallOut, AgentActOut)) for o in proposed):
                proposed += self._quote_unavailable("readout_rejected")
            return outs + proposed
        return []

    def _on_barge_in(self) -> list[Out]:
        if self.active_gen is None or self.notice_done:
            return []
        outs = self._cancel_notice()
        if self.restarts >= self.policy.max_notice_restarts or self.quote is None:
            return [*outs, *self._quote_unavailable("notice_interrupted")]
        self.restarts += 1
        return [*outs, *self._start_notice()]

    def _revalidate(self) -> list[Out]:
        return [self._call("lookup_quote", "quote_revalidate", {"account_id": self.account})]

    def _deliver(self, r: Mapping[str, Any]) -> list[Out]:
        q = self.quote
        assert q is not None and self.active_gen is not None
        same = all(
            r[k] == q[k]
            for k in (
                "quote_id",
                "account_id",
                "amount_minor",
                "currency",
                "valid_from_utc",
                "expires_at_utc",
            )
        )
        if not same:
            return self._quote_unavailable("quote_changed")
        reason, gcode = self._check_quote(r)
        if reason == "quote_expired":
            outs: list[Out] = [
                TraceOut(
                    "guard_decision",
                    {
                        "request_id": f"{self.call_id}-deliver",
                        "decision": "reject",
                        "code": gcode,
                        "phase": "delivery",
                    },
                )
            ]
            return outs + self._quote_expired()
        if reason is not None:
            return self._quote_unavailable(reason)
        money = format_money(int(r["amount_minor"]), str(r["currency"]), self.policy)
        assert money is not None
        expiry = parse_utc(str(r["expires_at_utc"])).astimezone(self.zone)
        text = f"Your quote {r['quote_id']} is {money}, valid until {expiry:%d %B %Y at %H:%M} {expiry.tzname()}."
        return [
            self._act(
                "quote_amount",
                text,
                quote_id=r["quote_id"],
                amount_minor=r["amount_minor"],
                currency=r["currency"],
                generation_id=self.active_gen,
                account_id=r["account_id"],
            )
        ]

    # ------------------------------------------------------------------ handoff
    def _request_human(self, reason: str) -> list[Out]:
        if self.transfer_state is not None:
            return []  # duplicate request: one transfer, already requested
        self.stop_reason = self.stop_reason or (
            "consent" if reason == "consent_revoked" else "human"
        )
        outs = self._cancel_notice()
        self.pending = None if self.commit is None else self.pending
        self.transfer_key, self.transfer_state = self._key("xfer", 1), "requesting"
        return [
            *outs,
            CancelTimerOut("silence"),
            self._call(
                "request_transfer",
                "transfer",
                {"idempotency_key": self.transfer_key, "reason": reason},
            ),
        ]

    def _transfer_receipt_ok(self, r: Mapping[str, Any] | None) -> bool:
        return (
            r is not None
            and r.get("op_type") == "handoff.transfer"
            and r.get("idempotency_key") == self.transfer_key
        )

    def _handoff_terminal(self, r: Mapping[str, Any]) -> list[Out]:
        state = r.get("state")
        note = " A callback had already been recorded earlier." if self.booked_note else ""
        self.transfer_state = None
        if (
            state == "committed"
            and isinstance(r.get("result"), dict)
            and "handoff_id" in r["result"]
        ):
            return [
                CancelTimerOut("handoff"),
                self._act(
                    "handoff_confirmed",
                    f"You are being transferred to a person now.{note}",
                    handoff_id=r["result"]["handoff_id"],
                    operation_id=r["operation_id"],
                    booking_recorded=self.booked_note,
                ),
            ]
        if state == "cancelled":
            return [
                CancelTimerOut("handoff"),
                self._act(
                    "decline_ack",
                    f"The transfer was cancelled and nothing was completed.{note} Goodbye.",
                    reason="transfer_cancelled",
                ),
            ]
        return [
            CancelTimerOut("handoff"),
            self._act(
                "handoff_unavailable",
                f"I could not reach a person, so no transfer happened.{note} Please call back.",
                reason="transfer_failed",
                booking_recorded=self.booked_note,
            ),
        ]

    # ------------------------------------------------------------------ consent / timers
    def _on_consent_revoked(self) -> list[Out]:
        self.stop_reason = "consent"
        outs: list[Out] = [CancelTimerOut("silence"), *self._cancel_notice()]
        if self.commit is not None:
            return outs  # commit already durable; report truthfully when the reply arrives
        if self.transfer_state == "queued" and self.transfer_key:
            self.transfer_state = "cancelling"
            return [
                *outs,
                self._call(
                    "cancel_transfer", "transfer_cancel", {"idempotency_key": self.transfer_key}
                ),
            ]
        if self.transfer_state is not None:
            return outs
        return [
            *outs,
            self._act(
                "stopped_ack",
                "Understood. I have stopped and I have not taken any action.",
                reason="consent_revoked",
            ),
        ]

    def _on_timer(self, t: TimerFired) -> list[Out]:
        if t.timer_id == "silence":
            self.strikes += 1
            if self.strikes >= 2:
                return [
                    self._act(
                        "failure_notice",
                        "I could not hear a reply, so I have not booked anything. Goodbye.",
                        reason="no_input",
                    )
                ]
            return self._reprompt("I did not hear a reply.")
        if t.timer_id == "notice":
            return self._quote_unavailable("notice_incomplete")
        if t.timer_id == "handoff" and self.transfer_state == "queued" and self.transfer_key:
            self.transfer_state = "cancelling"
            return [
                self._call(
                    "cancel_transfer", "transfer_cancel", {"idempotency_key": self.transfer_key}
                )
            ]
        return []

    # ------------------------------------------------------------------ tool results
    def _on_tool_result(self, r: ToolResult) -> list[Out]:
        purpose = self.calls.get(r.call_id)
        pl = r.payload
        if purpose in {"book", "book_lookup"}:
            return self._on_book(purpose, r)
        if purpose == "quote_lookup":
            if r.status != "ok" or pl is None:
                return self._quote_unavailable(
                    "no_quote" if r.status == "none" else "tool_" + r.status
                )
            return self._on_quote_receipt(pl)
        if purpose == "quote_revalidate":
            if r.status != "ok" or pl is None:
                return self._quote_unavailable("revalidation_" + r.status)
            return self._deliver(pl)
        if purpose == "refresh":
            if r.status == "ok" and pl is not None and pl.get("state") == "committed":
                self.quote, self.notice_done, self.restarts = None, False, 0
                return [self._call("lookup_quote", "quote_lookup", {"account_id": self.account})]
            return self._quote_unavailable("quote_expired")
        if purpose == "transfer":
            if r.status == "ok" and self._transfer_receipt_ok(pl):
                assert pl is not None
                if pl["state"] == "queued":
                    self.transfer_state = "queued"
                    return [
                        self._act(
                            "handoff_pending",
                            "One moment while I request a person.",
                            operation_id=pl["operation_id"],
                        ),
                        TimerOut("handoff", self.policy.handoff_wait_ms),
                    ]
                return self._handoff_terminal(pl)
            self.transfer_state = None
            return [
                self._act(
                    "handoff_unavailable",
                    "I could not reach a person, so no transfer happened. Please call back.",
                    reason="transfer_" + r.status,
                    booking_recorded=self.booked_note,
                )
            ]
        if purpose == "transfer_cancel":
            if r.status == "ok" and self._transfer_receipt_ok(pl):
                assert pl is not None
                return self._handoff_terminal(pl)
            self.transfer_state = None
            return [
                self._act(
                    "handoff_unavailable",
                    "I could not confirm the transfer state, so I am not saying it happened.",
                    reason="cancel_" + r.status,
                )
            ]
        return []

    def _on_book(self, purpose: str, r: ToolResult) -> list[Out]:
        c = self.commit
        if c is None:
            return []
        key = self._key("book-v", c.version)
        if r.status == "ok" and self._receipt_ok(r.payload):
            assert r.payload is not None
            return self._booked(r.payload)
        if r.status == "timeout" and purpose == "book":
            return [self._call("lookup_operation", "book_lookup", {"idempotency_key": key})]
        if (
            r.status == "none"
            and purpose == "book_lookup"
            and c.attempts < self.policy.max_commit_attempts
            and not self.stopped
        ):
            c.attempts += 1  # the server has no record: a same-key retry is safe
            return [
                self._call(
                    "book_callback",
                    "book",
                    {"idempotency_key": key, "slot_utc": c.slot_utc, "slot_version": c.version},
                )
            ]
        if self.stopped and r.status == "none":
            self.commit = None
            return [
                self._act(
                    "stopped_ack",
                    "Understood. Nothing was recorded and I have taken no action.",
                    reason="consent_revoked_before_commit",
                )
            ]
        return self._book_failed()

    def _on_notification(self, n: ToolNotification) -> list[Out]:
        if self.transfer_state is None:
            return []
        if n.status != "ok" or not self._transfer_receipt_ok(n.payload):
            self.transfer_state = None
            return [
                self._act(
                    "handoff_unavailable",
                    "I could not confirm the transfer, so I am not saying it happened.",
                    reason="transfer_result_invalid",
                )
            ]
        assert n.payload is not None
        return self._handoff_terminal(n.payload)


def _utc_ok(value: str) -> bool:
    try:
        parse_utc(value)
    except ValueError:
        return False
    return True
