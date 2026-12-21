"""Agent factory for schema-2 sessions. Defective fixtures are refused unless fixtures are enabled."""

from __future__ import annotations

from collections.abc import Mapping

from callbench.contracts2 import Proposal, PublicScenarioV2
from callbench.controller.factory import FIXTURE_ENV
from callbench.controller.session import SessionController
from callbench.errors import FixtureNotAllowed, UnknownAgent
from callbench.tools.workflow import WorkflowServer
from callbench.workflow_policy import WorkflowPolicy

DEFECT2_PREFIX = "defect2:"


def known_defects() -> dict[str, type[SessionController]]:
    from callbench.testing.defects2 import DEFECTS2

    return dict(DEFECTS2)


def server_class(agent_id: str) -> type[WorkflowServer]:
    """The tool server class. Only one test-only fixture replaces it (a lenient-idempotency tool defect)."""
    if agent_id == f"{DEFECT2_PREFIX}key_reuse_accepted":
        from callbench.testing.defects2 import LenientServer

        return LenientServer
    return WorkflowServer


def validate_agent_id_v2(agent_id: str, *, allow_fixtures: bool) -> None:
    if agent_id == "reference":
        return
    if agent_id.startswith(DEFECT2_PREFIX):
        if not allow_fixtures:
            raise FixtureNotAllowed(
                f"agent {agent_id!r} is a test-only defect fixture; set {FIXTURE_ENV}=1 to use it"
            )
        name = agent_id[len(DEFECT2_PREFIX) :]
        if name not in known_defects():
            raise UnknownAgent(f"unknown defect fixture {name!r}; known: {sorted(known_defects())}")
        return
    raise UnknownAgent(f"unknown agent {agent_id!r}")


def make_session(
    agent_id: str,
    public: PublicScenarioV2,
    policy: WorkflowPolicy,
    injected: Mapping[int, Proposal],
    *,
    allow_fixtures: bool,
) -> SessionController:
    validate_agent_id_v2(agent_id, allow_fixtures=allow_fixtures)
    if agent_id == "reference":
        return SessionController(public, policy, injected)
    return known_defects()[agent_id[len(DEFECT2_PREFIX) :]](public, policy, injected)
