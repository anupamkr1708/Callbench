"""Print a transcript of the isolated Git enforcement scenarios (temporary repositories only).

Uses real ``git push`` when this machine's git runs repository hooks; otherwise runs the installed
hook script directly and says so. Temporary paths are replaced by ``$TMP``.

Provenance: new in P06.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests" / "p06"), str(ROOT / "src")]

from p06util import git, make_dev_repo  # noqa: E402
from test_git_enforcement import Push, Repos, commit, direct_hook, git_push, head  # noqa: E402

from callbench.release.attest import attest, install_hook  # noqa: E402


def transport(tmp: Path) -> tuple[Push, str]:
    """Probe whether git executes a rejecting hook. Provenance: new in P06."""
    dev, bare = make_dev_repo(tmp / "probe-dev"), tmp / "probe.git"
    git(dev, "init", "-q", "--bare", str(bare))
    (bare / "hooks").mkdir(exist_ok=True)
    (bare / "hooks/pre-receive").write_text("#!/bin/sh\nexit 1\n")
    (bare / "hooks/pre-receive").chmod(0o755)
    if git_push(dev, bare)[0]:
        return direct_hook, "hook-direct (this git ignores repository hooks; NOT a git push)"
    return git_push, "git push"


def main() -> int:
    """Run the scenarios and print what happened. Provenance: new in P06."""
    with (
        tempfile.TemporaryDirectory(prefix="cb-transcript-") as name,
        pytest.MonkeyPatch.context() as mp,
    ):
        tmp = Path(name).resolve()
        push, mode = transport(tmp)
        (tmp / "work").mkdir()
        repos = Repos(tmp / "work", mp)
        dev, bare = repos.dev, repos.bare
        trust = repos.scenario().trust
        install_hook(bare, trust)
        failures = 0

        def step(title: str, expect: bool, *refspecs: str) -> None:
            nonlocal failures
            before = head(bare)
            ok, log = push(dev, bare, *refspecs)
            lines = [x.replace("remote: ", "").strip() for x in log.splitlines()]
            verdict = next((x for x in lines if "callbench gate:" in x), "(refused by git)")
            print(f"\n## {title}")
            print(f"update {' '.join(refspecs) or 'main'} -> {'ACCEPTED' if ok else 'REJECTED'}")
            print(verdict.replace(str(tmp), "$TMP"))
            print(f"main: {before[:12]} -> {head(bare)[:12]}")
            failures += ok != expect

        print(f"# Isolated Git enforcement transcript\ntransport: {mode}")
        print(f"base: {repos.base[:12]} (temporary repository, not your history)")

        commit(dev, "docs/change.md", "candidate\n")
        step("fast-forward without attestation", False)
        s = repos.release("ff-1")
        original = git(dev, "rev-parse", "HEAD")
        git(dev, "commit", "-q", "--amend", "-m", "reworded")
        step("same tree, different commit", False)
        git(dev, "reset", "-q", "--hard", original)
        step("unexpected branch", False, "main:feature")
        step("multiple ref updates", False, "main", "main:other")
        step("deletion", False, ":main")
        policy = s.trust.policy_path.read_text()
        s.trust.policy_path.write_text(policy.replace("min_gain_ppm = 50000", "min_gain_ppm = 1"))
        step("changed policy", False)
        s.trust.policy_path.write_text(policy)
        releases = s.trust.root / "releases" / original
        report = releases / (releases / "current").read_text().strip() / "decision.md"
        text = report.read_text()
        report.write_text(text + "edited\n")
        step("altered report", False)
        report.write_text(text)
        approval = s.trust.root / "approvals/ff-1.json"
        saved = approval.read_text()
        approval.unlink()
        step("missing approval", False)
        approval.write_text(saved)
        step("known clean fast-forward", True)
        step("non-fast-forward", False, f"+{repos.base}:refs/heads/main")

        git(dev, "checkout", "-q", "-b", "feature")
        commit(dev, "docs/feature.md", "feature\n")
        git(dev, "checkout", "-q", "main")
        commit(dev, "docs/mainline.md", "main\n")
        git(dev, "merge", "-q", "--no-ff", "feature", "-m", "merge feature")
        bad = repos.scenario()
        bad.write_policy(mandatory_units=["u000"])
        bad.texts["candidate"] = {k: "wrong words" for k in bad.texts["candidate"]}
        bad.approve("failing-merge")
        bad.run("exp-0")
        bad.compare()
        record, _ = attest(bad.inputs())
        print(f"\nfailing merge candidate evaluates to {record['decision']}")
        step("failing merge commit", False)
        repos.release("merge-ok")
        step("merge commit with its own PASS", True)
        print(f"\nunexpected outcomes: {failures}")
        return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
