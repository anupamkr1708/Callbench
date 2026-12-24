"""Content fingerprints of the scorer, the simulated tools and the planner prompts.

The same function reads the installed package (verifier) or blobs of a proposed git tree, so the
receiving side can check what a commit contains without checking it out or importing it.

Cost: O(total bytes of the listed files).

Provenance: new in P06.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from callbench.canonical import digest_of, sha256_hex
from callbench.release.gitio import git_bytes
from callbench.release.models import Fingerprints

GROUPS: dict[str, tuple[str, ...]] = {
    "scorer": (
        "canonical.py",
        "contracts.py",
        "contracts2.py",
        "gates/gate.py",
        "p05/metrics.py",
        "playback.py",
        "replay/digest.py",
        "replay/digest2.py",
        "scoring/oracle2.py",
        "scoring/receipts2.py",
        "speech/entities.py",
        "speech/wer.py",
    ),
    "tools": (
        "policy_data/workflow_policy_2.toml",
        "replay/runner2.py",
        "scheduler.py",
        "session_io.py",
        "tools/booking.py",
        "tools/errors.py",
        "tools/workflow.py",
        "trace/recorder2.py",
        "workflow_policy.py",
    ),
    "prompts": (
        "agent/contracts.py",
        "agent/controller.py",
        "agent/guard.py",
        "agent/planner.py",
    ),
}
PACKAGE_DIR = Path(__file__).resolve().parent.parent
Reader = Callable[[str], bytes]


def package_reader(root: Path = PACKAGE_DIR) -> Reader:
    """Read files of an installed or snapshotted package. Provenance: new in P06."""
    return lambda relative: (root / relative).read_bytes()


def tree_reader(repo: Path | None, tree: str) -> Reader:
    """Read ``src/callbench`` blobs of one tree without checking it out. Provenance: new in P06."""
    return lambda relative: git_bytes(repo, "cat-file", "blob", f"{tree}:src/callbench/{relative}")


def fingerprints(read: Reader) -> Fingerprints:
    """Digest every group; a missing file raises. Provenance: new in P06."""
    return Fingerprints(
        **{
            group: digest_of({name: sha256_hex(read(name)) for name in names})
            for group, names in GROUPS.items()
        }
    )
