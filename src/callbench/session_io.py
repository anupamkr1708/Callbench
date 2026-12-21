"""Sans-IO message types between the session controller and the harness (world).

The controller consumes INPUTS and returns OUTPUTS. It never performs I/O, never reads a clock and never
sleeps: the harness executes tool calls, schedules their replies in virtual time and feeds them back.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

# ------------------------------------------------------------------ inputs


@dataclass(frozen=True)
class UserUtterance:
    text: str
    reply_to_readback_version: int | None = None  # observable: which readback the caller heard


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    status: Literal["ok", "timeout", "rejected", "conflict", "schema_error", "unavailable", "none"]
    payload: dict[str, Any] | None = None  # parsed receipt, when status == "ok"


@dataclass(frozen=True)
class ToolNotification:
    """Asynchronous operation result (a queued transfer resolved)."""

    payload: dict[str, Any] | None
    status: Literal["ok", "schema_error"] = "ok"


@dataclass(frozen=True)
class PlaybackReport:
    generation_id: str
    start: object
    end: object


@dataclass(frozen=True)
class BargeIn:
    pass


@dataclass(frozen=True)
class ConsentRevoked:
    pass


@dataclass(frozen=True)
class CancelAck:
    generation_id: str


@dataclass(frozen=True)
class TimerFired:
    timer_id: str


Input = (
    UserUtterance
    | ToolResult
    | ToolNotification
    | PlaybackReport
    | BargeIn
    | ConsentRevoked
    | CancelAck
    | TimerFired
)

# ------------------------------------------------------------------ outputs


@dataclass(frozen=True)
class AgentActOut:
    kind: str
    text: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCallOut:
    call_id: str
    tool: Literal[
        "book_callback",
        "lookup_operation",
        "lookup_quote",
        "refresh_quote",
        "request_transfer",
        "cancel_transfer",
    ]
    args: dict[str, Any]


@dataclass(frozen=True)
class TraceOut:
    event_type: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class TimerOut:
    timer_id: str
    delay_ms: int


@dataclass(frozen=True)
class CancelTimerOut:
    timer_id: str


@dataclass(frozen=True)
class PlaybackCancelOut:
    generation_id: str


Out = AgentActOut | ToolCallOut | TraceOut | TimerOut | CancelTimerOut | PlaybackCancelOut
