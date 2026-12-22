"""TEST-ONLY planner doubles. Real mode refuses them.

Provenance: new in P04; mirrors the discipline of ``testing.speech_doubles``.
"""

from __future__ import annotations

from collections.abc import Callable

from callbench.agent.contracts import PlannerInput, PlannerResult


class ScriptedPlanner:
    """Return outputs produced by a test-supplied function. Provenance: new in P04."""

    kind = "test-double"

    def __init__(self, respond: Callable[[PlannerInput], str]) -> None:
        """Store the responder and record every request. Provenance: new in P04."""
        self.respond = respond
        self.requests: list[PlannerInput] = []

    def plan(self, request: PlannerInput) -> PlannerResult:
        """Return the scripted output. Provenance: new in P04."""
        self.requests.append(request)
        return PlannerResult("ok", self.respond(request), {"double": True})
