"""Errors visible across the agent/tool boundary."""

from __future__ import annotations


class ToolTimeout(Exception):
    """The response was lost. The operation may or may not have been committed."""


class IdempotencyConflict(Exception):
    """An idempotency key was reused with different arguments (fails closed)."""


class ToolRejected(Exception):
    """The server rejected a malformed request."""


class ToolSchemaError(Exception):
    """The server returned a response that does not match the Receipt contract."""


class ToolUnavailable(Exception):
    """The tool endpoint is down: nothing was attempted and nothing is durable."""
