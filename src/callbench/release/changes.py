"""Which changes need a versioned paired run, not just the fast suite.

Default is "full run": only documentation and tests are exempt. This is advice for the developer
and CI; the receiving hook requires a release attestation for EVERY protected-branch update.

Provenance: new in P06.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from callbench.release.gitio import git

FAST_ONLY_PREFIXES = ("docs/", "tests/")


def classify(paths: list[str]) -> dict[str, Any]:
    """Split changed paths into fast-suite-only and full-run triggers. Provenance: new in P06."""
    full = sorted(p for p in paths if not (p.startswith(FAST_ONLY_PREFIXES) or p.endswith(".md")))
    return {
        "full_run_required": bool(full),
        "full_run_paths": full,
        "fast_only_paths": sorted(set(paths) - set(full)),
    }


def changed_paths(repo: Path, base: str, head: str) -> list[str]:
    """Paths that differ between two commits, including both sides of renames.

    Provenance: new in P06.
    """
    out = git(repo, "diff", "--name-only", "--no-renames", base, head, "--")
    return [line for line in out.splitlines() if line]
