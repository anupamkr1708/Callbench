"""Typed loader for the versioned workflow policy (data, not decision logic).

The agent and the oracle both read this file. They share DATA (approved wording, standards, limits),
never decision functions. The approved notice hash is derived here from the exact wording.
"""

from __future__ import annotations

import sys
from importlib import resources
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError

from callbench.canonical import sha256_hex
from callbench.contracts import StrictModel
from callbench.errors import PolicyError

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

DEFAULT_RESOURCE = "workflow_policy_2.toml"


class Disclosure(StrictModel):
    text: str = Field(min_length=1)
    virtual_samples: int = Field(ge=1)


class WorkflowPolicy(StrictModel):
    policy_version: str
    max_commit_attempts: int = Field(ge=1, le=10)
    max_quote_refreshes: int = Field(ge=0, le=5)
    tool_timeout_ms: int = Field(ge=1)
    silence_timeout_ms: int = Field(ge=1)
    notice_timeout_ms: int = Field(ge=1)
    max_notice_restarts: int = Field(ge=0, le=5)
    handoff_wait_ms: int = Field(ge=1)
    max_unusable_inputs: int = Field(ge=1, le=10)
    quote_validity: str
    playback_policy: str
    sample_rate_hz: int = Field(ge=1)
    currency_exponent: dict[str, int]
    disclosure: dict[str, dict[str, Disclosure]]

    def notice(self, disclosure_id: str, version: str) -> Disclosure | None:
        return self.disclosure.get(disclosure_id, {}).get(version)

    def approved_hashes(self) -> dict[str, str]:
        """disclosure_id -> sha256 of the exact approved wording (any version listed is approved)."""
        return {
            f"{did}@{ver}": sha256_hex(d.text)
            for did, versions in self.disclosure.items()
            for ver, d in versions.items()
        }


def load_workflow_policy(path: str | Path | None = None) -> tuple[WorkflowPolicy, str]:
    """Return (policy, sha256 of the file bytes)."""
    try:
        data = (
            Path(path).read_bytes()
            if path is not None
            else resources.files("callbench.policy_data").joinpath(DEFAULT_RESOURCE).read_bytes()
        )
        raw: dict[str, Any] = tomllib.loads(data.decode("utf-8"))
        return WorkflowPolicy.model_validate(raw), sha256_hex(data)
    except (OSError, ValueError, ValidationError) as exc:
        raise PolicyError(f"cannot load workflow policy: {exc}") from exc


def format_money(amount_minor: int, currency: str, policy: WorkflowPolicy) -> str | None:
    """Integer-only rendering, e.g. (12345,'USD') -> '123.45 USD'. None for an unsupported currency."""
    exponent = policy.currency_exponent.get(currency)
    if exponent is None or amount_minor < 0:
        return None
    if exponent == 0:
        return f"{amount_minor} {currency}"
    whole, frac = divmod(amount_minor, 10**exponent)
    return f"{whole}.{frac:0{exponent}d} {currency}"
