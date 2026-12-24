"""Read-only git plumbing. Never checks out, never runs repository hooks or submitted code.

Provenance: new in P06.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from callbench.release.errors import GitError
from callbench.release.models import SourceRef

ZERO = "0" * 40


def git_bytes(repo: Path | None, *args: str) -> bytes:
    """Run one git command. With ``repo=None`` the ambient GIT_DIR is used (inside a hook).

    Provenance: new in P06.
    """
    env = dict(os.environ)
    command = ["git", "-c", "core.fsmonitor=false"]
    if repo is not None:
        env = {k: v for k, v in env.items() if not k.startswith("GIT_")}
        command += ["-C", str(repo)]
    try:
        done = subprocess.run(
            [*command, *args], capture_output=True, timeout=60, check=False, env=env
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GitError(f"git {args[0]} could not run: {exc}") from exc
    if done.returncode != 0:
        detail = done.stderr.decode("utf-8", "replace").strip()[:200]
        raise GitError(f"git {args[0]} failed: {detail}")
    return done.stdout


def git(repo: Path | None, *args: str) -> str:
    """Text output of :func:`git_bytes`. Provenance: new in P06."""
    return git_bytes(repo, *args).decode("utf-8", "replace").strip()


def is_ancestor(repo: Path | None, old: str, new: str) -> bool:
    """True when ``new`` fast-forwards ``old``. Provenance: new in P06."""
    try:
        git_bytes(repo, "merge-base", "--is-ancestor", old, new)
    except GitError:
        return False
    return True


def source_ref(repo: Path | None, commit: str) -> SourceRef:
    """Resolve a commit and its tree. Provenance: new in P06."""
    full = git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}")
    return SourceRef(commit=full, tree=git(repo, "rev-parse", "--verify", f"{full}^{{tree}}"))


def work_tree(path: Path) -> Path:
    """Top of the work tree containing ``path``. Provenance: new in P06."""
    return Path(git(path, "rev-parse", "--show-toplevel")).resolve()


def clean_source(package_dir: Path) -> tuple[Path, SourceRef]:
    """The commit the running package was loaded from; refuses any uncommitted change.

    Provenance: new in P06.
    """
    repo = work_tree(package_dir)
    if package_dir.resolve() != repo / "src" / "callbench":
        raise GitError("the running package is not <repo>/src/callbench; set PYTHONPATH=<repo>/src")
    dirty = git(repo, "status", "--porcelain", "--untracked-files=all")
    if dirty:
        raise GitError(f"work tree is not clean: {dirty.splitlines()[0][:120]}")
    return repo, source_ref(repo, "HEAD")
