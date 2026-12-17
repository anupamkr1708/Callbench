"""Callback-scheduling controller (the reference agent). Explicit state machine.

States: collecting -> pending -> committing -> booked | failed; declined from any
active state. A confirmation is bound to the CURRENT pending version; a correction
creates a new version and so invalidates the earlier approval. After a lost response
the controller queries the operation by idempotency key and only retries with the
SAME key when the server has no record of it. Terminal states ignore later input.

FICTIONAL DEMO POLICY: no real insurance advice, binding, payment or customer data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Protocol
from zoneinfo import ZoneInfo

from callbench.contracts import PublicScenario, Receipt
from callbench.controller.slots import Parsed, is_affirm, is_cancel, parse_slot_fragment
from callbench.timeutil import format_utc, parse_utc
from callbench.tools.errors import IdempotencyConflict, ToolRejected, ToolSchemaError, ToolTimeout

POLICY_VERSION = "callback-policy-1"
TERMINAL_STATES = {"booked", "failed", "declined"}


@dataclass(frozen=True)
class AgentAct:
    kind: str
    text: str
    slot_utc: str | None = None
    version: int | None = None


class ToolClientProtocol(Protocol):
    def book_callback(
        self, *, slot_utc: str, slot_version: int, idempotency_key: str
    ) -> Receipt: ...

    def lookup_operation(self, idempotency_key: str) -> Receipt | None: ...


def format_slot(slot_utc: str, zone: ZoneInfo) -> str:
    local = parse_utc(slot_utc).astimezone(zone)
    hour12 = local.hour % 12 or 12
    meridiem = "AM" if local.hour < 12 else "PM"
    return (
        f"{local:%A}, {local.day} {local:%B} at {hour12}:{local.minute:02d} {meridiem} "
        f"{local.tzname()}"
    )


class CallbackController:
    MAX_COMMIT_ATTEMPTS = 3

    def __init__(self, public: PublicScenario, tools: ToolClientProtocol) -> None:
        self.tools = tools
        self.zone = ZoneInfo(public.timezone)
        self.now_utc = parse_utc(public.virtual_now_utc)
        self.call_id = public.opaque_case_id
        self.state = "collecting"
        self.version = 0
        self.pending: tuple[int, str] | None = None
        self.slot_history: list[str] = []
        self._day: date | None = None
        self._hour: int | None = None
        self._minute: int | None = None

    # ---------------------------------------------------------------- public API
    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    def greet(self) -> list[AgentAct]:
        return [
            AgentAct(
                "greeting",
                "Hello, this is the demo scheduling agent for a fictional agency. "
                "What day and time would you like your callback?",
            )
        ]

    def on_user(self, text: str) -> list[AgentAct]:
        if self.is_terminal:
            return []
        if is_cancel(text):
            self.state = "declined"
            return [AgentAct("decline_ack", "No problem. I have not booked anything. Goodbye.")]
        parsed = parse_slot_fragment(text, self.now_utc, self.zone)
        if parsed.ambiguity:
            return [
                AgentAct(
                    "clarify",
                    f"Sorry, I heard {parsed.ambiguity}. Please give one day and one time.",
                )
            ]
        if self.state == "pending" and not parsed.has_content and is_affirm(text):
            return self._confirm()
        if parsed.has_content:
            return self._update_slot(parsed, affirmed=is_affirm(text))
        if self.state == "pending":
            return [
                AgentAct(
                    "clarify",
                    "Sorry, I did not catch that. Is the time I read back correct? "
                    "Say yes, or tell me a different day or time.",
                )
            ]
        return [
            AgentAct("ask_slot", "Sorry, I did not catch that. What day and time would you like?")
        ]

    # ---------------------------------------------------------------- slot handling
    def _update_slot(self, parsed: Parsed, *, affirmed: bool) -> list[AgentAct]:
        day = parsed.day or self._day
        hour, minute = self._hour, self._minute
        if parsed.ambiguous_hour is not None:
            if self.state == "collecting" and parsed.day is not None:
                self._day = parsed.day
            return [
                AgentAct(
                    "clarify",
                    f"Do you mean {parsed.ambiguous_hour} in the morning or in the afternoon?",
                )
            ]
        if parsed.hour is not None:
            hour, minute = parsed.hour, parsed.minute or 0
        if day is None:
            self._hour, self._minute = hour, minute
            return [AgentAct("ask_slot", "Which day would you like?")]
        if hour is None or minute is None:
            self._day = day
            return [AgentAct("ask_slot", "What time would you like?")]
        slot_utc = self._to_utc(day, hour, minute)
        if parse_utc(slot_utc) <= self.now_utc:
            return [
                AgentAct("clarify", "That time has already passed. Please choose a later time.")
            ]
        if affirmed and self.pending is not None and self.pending[1] == slot_utc:
            return self._confirm()
        self._day, self._hour, self._minute = day, hour, minute
        self.version += 1
        self.pending = (self.version, slot_utc)
        self.slot_history.append(slot_utc)
        self.state = "pending"
        return [
            AgentAct(
                "slot_readback",
                f"Just to confirm: a callback on {format_slot(slot_utc, self.zone)}. Is that correct?",
                slot_utc=slot_utc,
                version=self.version,
            )
        ]

    def _to_utc(self, day: date, hour: int, minute: int) -> str:
        local = datetime.combine(day, time(hour, minute), tzinfo=self.zone)
        return format_utc(local)

    # ---------------------------------------------------------------- commit
    def _key(self, version: int) -> str:
        return f"{self.call_id}-book-v{version}"

    def _confirm(self) -> list[AgentAct]:
        assert self.pending is not None
        version, slot_utc = self.pending
        self.state = "committing"
        receipt = self._book_with_recovery(slot_utc, version)
        if receipt is None or not self._receipt_ok(receipt, slot_utc, version):
            self.state = "failed"
            return [
                AgentAct(
                    "failure_notice",
                    "I could not confirm the booking, so I am not telling you it is booked. "
                    "Please contact us again.",
                )
            ]
        booked_slot = receipt.tool_result["slot_utc"]
        self.state = "booked"
        return [
            AgentAct(
                "booked",
                f"Your callback is booked for {format_slot(booked_slot, self.zone)}. Goodbye.",
                slot_utc=booked_slot,
                version=version,
            )
        ]

    def _receipt_ok(self, receipt: Receipt, slot_utc: str, version: int) -> bool:
        return (
            receipt.committed
            and receipt.idempotency_key == self._key(version)
            and receipt.tool_result.get("slot_utc") == slot_utc
        )

    def _book_with_recovery(self, slot_utc: str, version: int) -> Receipt | None:
        key = self._key(version)
        for _ in range(self.MAX_COMMIT_ATTEMPTS):
            try:
                return self.tools.book_callback(
                    slot_utc=slot_utc, slot_version=version, idempotency_key=key
                )
            except ToolTimeout:
                try:
                    known = self.tools.lookup_operation(key)  # query by key, never blind-commit
                except (ToolTimeout, ToolSchemaError):
                    return None
                if known is not None:
                    return known
                continue  # server has no record: a same-key retry is safe
            except (IdempotencyConflict, ToolRejected, ToolSchemaError):
                return None
        return None
