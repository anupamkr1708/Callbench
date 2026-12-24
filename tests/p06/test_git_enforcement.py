"""The receiving side, for real: bare repository, installed pre-receive hook, both update shapes.

Every scenario runs over two transports:

  git-push     ``git push`` into the bare repository; git itself runs the hook. Skipped, with the
               reason, where git does not execute repository hooks.
  hook-direct  the SAME installed hook script, run as receive-pack runs it (cwd = bare repo,
               GIT_DIR=".", "old new ref" lines on stdin). It does not cover git's object
               quarantine or git's own invocation of the hook.

Everything happens under tmp_path. No existing repository, hook or global configuration is used.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from p06util import GIT_ENV, Scenario, git, make_dev_repo

from callbench.release.attest import attest, install_hook, verify_commit
from callbench.release.errors import ReleaseError

Push = Callable[..., tuple[bool, str]]
ZERO = "0" * 40


def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=False, **kwargs)  # type: ignore[call-overload,no-any-return]


def git_push(dev: Path, bare: Path, *refspecs: str) -> tuple[bool, str]:
    done = run(
        ["git", "-C", str(dev), "push", str(bare), *(refspecs or ("main",))],
        env={**os.environ, **GIT_ENV},
    )
    return done.returncode == 0, done.stderr


def direct_hook(dev: Path, bare: Path, *refspecs: str) -> tuple[bool, str]:
    """Transfer objects, run the installed hook, move refs only if it accepts."""
    git(bare, "fetch", "-q", "--no-tags", str(dev), "+refs/heads/*:refs/incoming/*")
    updates = []
    for spec in refspecs or ("main",):
        source, _, target = spec.lstrip("+").partition(":")
        target = target if ":" in spec else source
        ref = target if target.startswith("refs/") else f"refs/heads/{target}"
        new = git(dev, "rev-parse", f"{source}^{{commit}}") if source else ZERO
        probe = run(["git", "-C", str(bare), "rev-parse", "--verify", "-q", ref])
        old = probe.stdout.strip() if probe.returncode == 0 else ZERO
        if old != new:
            updates.append((old, new, ref))
    done = run(
        [str(bare / "hooks/pre-receive")],
        input="".join(f"{old} {new} {ref}\n" for old, new, ref in updates),
        cwd=bare,
        env={**os.environ, **GIT_ENV, "GIT_DIR": "."},
    )
    if done.returncode == 0:
        for _, new, ref in updates:
            git(bare, "update-ref", ref, new)
    return done.returncode == 0, done.stderr


@pytest.fixture(scope="module")
def git_runs_hooks(tmp_path_factory: pytest.TempPathFactory) -> bool:
    """Probe: does a rejecting pre-receive hook actually stop a push on this machine?"""
    root = tmp_path_factory.mktemp("probe")
    dev, bare = make_dev_repo(root / "dev"), root / "bare.git"
    subprocess.run(
        ["git", "init", "-q", "--bare", str(bare)], check=True, env={**os.environ, **GIT_ENV}
    )
    (bare / "hooks").mkdir(exist_ok=True)
    (bare / "hooks/pre-receive").write_text("#!/bin/sh\nexit 1\n")
    (bare / "hooks/pre-receive").chmod(0o755)
    return not git_push(dev, bare)[0]


@pytest.fixture(params=["git-push", "hook-direct"])
def push(request: pytest.FixtureRequest) -> Push:
    if request.param == "hook-direct":
        return direct_hook
    if not request.getfixturevalue("git_runs_hooks"):
        pytest.skip("git on this machine does not execute repository hooks")
    return git_push


def commit(dev: Path, name: str, text: str, message: str | None = None) -> str:
    path = dev / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    git(dev, "add", "-A")
    git(dev, "commit", "-q", "-m", message or name)
    return git(dev, "rev-parse", "HEAD")


def head(bare: Path) -> str:
    return git(bare, "rev-parse", "refs/heads/main")


class Repos:
    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp, self.monkeypatch = tmp, monkeypatch
        self.dev = make_dev_repo(tmp / "dev")
        self.bare = tmp / "protected.git"
        subprocess.run(
            ["git", "clone", "-q", "--bare", str(self.dev), str(self.bare)],
            check=True,
            env={**os.environ, **GIT_ENV},
        )
        self.base = head(self.bare)
        self.releases = 0

    def scenario(self) -> Scenario:
        """A fresh sealed cohort and CB_HOME over the one trust directory."""
        self.releases += 1
        return Scenario(
            self.tmp,
            self.monkeypatch,
            self.dev,
            home=self.tmp / f"home{self.releases}",
            trust=self.tmp / "trust",
            offset=1000 * self.releases,
        )

    def release(self, approval_id: str) -> Scenario:
        """Preregister, run and attest the current HEAD."""
        s = self.scenario()
        s.approve(approval_id)
        s.run("exp-0")
        s.compare()
        record, directory = attest(s.inputs())
        assert record["decision"] == "PASS" and directory is not None, record["findings"]
        return s


@pytest.fixture()
def repos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repos:
    return Repos(tmp_path, monkeypatch)


def test_fast_forward_is_accepted_only_with_current_exact_evidence(
    repos: Repos, push: Push
) -> None:
    dev, bare = repos.dev, repos.bare
    trust = repos.scenario().trust
    hook = install_hook(bare, trust)
    assert hook.is_file() and os.access(hook, os.X_OK)

    marker = repos.tmp / "incoming-code-ran"
    hostile = f"open({str(marker)!r}, 'w').write('ran')\n"
    target = dev / "src/callbench/release/hook.py"
    target.write_text(
        hostile + target.read_text().replace("from __future__ import annotations\n", "")
    )
    candidate = commit(dev, "docs/change.md", "candidate\n")

    ok, log = push(dev, bare)
    assert not ok and "no release attestation" in log and head(bare) == repos.base

    s = repos.release("ff-1")

    # Same tree, different commit: the attestation does not transfer.
    git(dev, "commit", "-q", "--amend", "-m", "reworded")
    ok, log = push(dev, bare)
    assert not ok and "no release attestation" in log
    git(dev, "reset", "-q", "--hard", candidate)

    # Unexpected and multiple ref updates.
    ok, log = push(dev, bare, "main:feature")
    assert not ok and "only refs/heads/main" in log
    ok, log = push(dev, bare, "main", "main:other")
    assert not ok and "exactly one ref update" in log
    ok, log = push(dev, bare, ":main")
    assert not ok and head(bare) == repos.base

    # Changed policy.
    policy = s.trust.policy_path.read_text()
    s.trust.policy_path.write_text(policy.replace("min_gain_ppm = 50000", "min_gain_ppm = 1"))
    ok, log = push(dev, bare)
    assert not ok and "policy changed" in log
    s.trust.policy_path.write_text(policy)

    # Altered report inside the trusted bundle.
    releases = s.trust.root / "releases" / candidate
    bundle = releases / (releases / "current").read_text().strip()
    report = (bundle / "decision.md").read_text()
    (bundle / "decision.md").write_text(report + "edited\n")
    ok, log = push(dev, bare)
    assert not ok and "altered" in log
    (bundle / "decision.md").write_text(report)

    # Missing approval.
    approval = s.trust.root / "approvals/ff-1.json"
    saved = approval.read_text()
    approval.unlink()
    ok, log = push(dev, bare)
    assert not ok and "approval ff-1 is missing" in log and head(bare) == repos.base
    approval.write_text(saved)

    # Stale: another baseline was promoted after attestation.
    s.trust.append_baseline(
        subject="asr",
        action="promote",
        identity=s.card.arms.candidate,
        owner="owner",
        reason="moved on",
    )
    ok, log = push(dev, bare)
    assert not ok and "BASELINE_MISMATCH" in log
    s.trust.rollback(subject="asr", to_seq=1, owner="owner", reason="restore")

    ok, log = push(dev, bare)
    assert ok, log
    assert head(bare) == candidate and "ACCEPT" in log
    assert not marker.exists()  # the pinned verifier ran, never the pushed code

    ok, log = push(dev, bare, f"+{repos.base}:refs/heads/main")
    assert not ok and "non-fast-forward" in log and head(bare) == candidate


def test_merge_commit_needs_its_own_attestation(repos: Repos, push: Push) -> None:
    dev, bare = repos.dev, repos.bare
    install_hook(bare, repos.scenario().trust)

    git(dev, "checkout", "-q", "-b", "feature")
    commit(dev, "docs/feature.md", "feature\n")
    repos.release("feature-tip")  # evidence for the branch tip only
    git(dev, "checkout", "-q", "main")
    commit(dev, "docs/mainline.md", "main\n")
    git(dev, "merge", "-q", "--no-ff", "feature", "-m", "merge feature")
    merged = git(dev, "rev-parse", "HEAD")
    assert len(git(dev, "rev-list", "--parents", "-n", "1", merged).split()) == 3

    ok, log = push(dev, bare)
    assert not ok and "no release attestation" in log and head(bare) == repos.base

    s = repos.release("merge-commit")
    assert verify_commit(s.trust, merged, dev)
    ok, log = push(dev, bare)
    assert ok, log
    assert head(bare) == merged


def test_failing_merge_is_rejected_and_the_target_is_unchanged(repos: Repos, push: Push) -> None:
    dev, bare = repos.dev, repos.bare
    install_hook(bare, repos.scenario().trust)
    git(dev, "checkout", "-q", "-b", "feature")
    commit(dev, "docs/feature.md", "feature\n")
    git(dev, "checkout", "-q", "main")
    commit(dev, "docs/mainline.md", "main\n")
    git(dev, "merge", "-q", "--no-ff", "feature", "-m", "merge feature")
    s = repos.scenario()
    s.write_policy(mandatory_units=["u000"])
    s.texts["candidate"] = {k: "wrong words" for k in s.texts["candidate"]}
    s.approve("failing-merge")
    s.run("exp-0")
    s.compare()
    record, directory = attest(s.inputs())
    assert record["decision"] == "BLOCK" and directory is None
    ok, log = push(dev, bare)
    assert not ok and "no release attestation" in log
    assert head(bare) == repos.base


def test_attestation_is_refused_for_a_failing_candidate(repos: Repos) -> None:
    s = repos.scenario()
    s.write_policy(mandatory_units=["u000"])
    s.texts["candidate"] = {k: "wrong words" for k in s.texts["candidate"]}
    s.approve("bad")
    s.run("exp-0")
    s.compare()
    record, directory = attest(s.inputs())
    assert record["decision"] == "BLOCK" and directory is None
    assert not (s.trust.root / "releases").exists()


def test_hook_is_never_installed_into_a_work_tree(repos: Repos) -> None:
    trust = repos.scenario().trust
    with pytest.raises(ReleaseError, match="bare"):
        install_hook(repos.dev, trust)
    assert not (repos.dev / ".git/hooks/pre-receive").exists()
    (repos.bare / "hooks/pre-receive").write_text("#!/bin/sh\nexit 0\n")
    with pytest.raises(ReleaseError, match="not overwriting"):
        install_hook(repos.bare, trust)


def test_hook_fails_closed_without_its_verifier(repos: Repos, push: Push) -> None:
    trust = repos.scenario().trust
    install_hook(repos.bare, trust)
    (trust.root / "verifier").rename(trust.root / "verifier.gone")
    commit(repos.dev, "docs/x.md", "x\n")
    ok, _ = push(repos.dev, repos.bare)
    assert not ok and head(repos.bare) == repos.base
