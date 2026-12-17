"""Agent factory. Defective fixtures are refused unless fixtures are explicitly enabled."""

from __future__ import annotations

import os

from callbench.contracts import PublicScenario
from callbench.controller.callback import CallbackController, ToolClientProtocol
from callbench.errors import FixtureNotAllowed, UnknownAgent

FIXTURE_ENV = "CB_TEST_FIXTURES"
DEFECT_PREFIX = "defect:"


def fixtures_enabled() -> bool:
    return os.environ.get(FIXTURE_ENV) == "1"


def make_controller(
    agent_id: str,
    public: PublicScenario,
    tools: ToolClientProtocol,
    *,
    allow_fixtures: bool = False,
) -> CallbackController:
    if agent_id == "reference":
        return CallbackController(public, tools)
    if agent_id.startswith(DEFECT_PREFIX):
        if not allow_fixtures:
            raise FixtureNotAllowed(
                f"agent {agent_id!r} is a test-only defect fixture; set {FIXTURE_ENV}=1 to use it"
            )
        from callbench.testing.defects import DEFECTS

        name = agent_id[len(DEFECT_PREFIX) :]
        if name not in DEFECTS:
            raise UnknownAgent(f"unknown defect fixture {name!r}; known: {sorted(DEFECTS)}")
        return DEFECTS[name](public, tools)
    raise UnknownAgent(f"unknown agent {agent_id!r}")


def validate_agent_id(agent_id: str, *, allow_fixtures: bool) -> None:
    """Fail early (before any run row is written) for unknown or disallowed agents."""
    from callbench.testing.defects import DEFECTS

    if agent_id == "reference":
        return
    if agent_id.startswith(DEFECT_PREFIX):
        if not allow_fixtures:
            raise FixtureNotAllowed(
                f"agent {agent_id!r} is a test-only defect fixture; set {FIXTURE_ENV}=1 to use it"
            )
        if agent_id[len(DEFECT_PREFIX) :] not in DEFECTS:
            raise UnknownAgent(f"unknown defect fixture {agent_id!r}; known: {sorted(DEFECTS)}")
        return
    raise UnknownAgent(f"unknown agent {agent_id!r}")
