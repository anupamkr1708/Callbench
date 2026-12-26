"""Default gate decisions must cover the proposed revision, even for identical trees."""

from pathlib import Path
from types import SimpleNamespace

from p06util import git, make_dev_repo

from callbench.release.codes import exit_code
from callbench.release.evaluate import Inputs, _check_source
from callbench.release.fingerprint import fingerprints, package_reader
from callbench.release.gitio import source_ref


def test_gate_requires_source_context(tmp_path: Path) -> None:
    inputs = Inputs(tmp_path, tmp_path, "trial", tmp_path / "policy")
    reasons = _check_source(inputs, SimpleNamespace(), SimpleNamespace())
    assert [reason.code for reason in reasons] == ["SOURCE_TREE_NOT_VERIFIED"]
    assert exit_code(reasons) == 2


def test_default_follows_head_but_explicit_replay_stays_pinned(tmp_path: Path) -> None:
    repo = make_dev_repo(tmp_path / "dev")
    source = source_ref(repo, "HEAD")
    approval = SimpleNamespace(source=source)
    card = SimpleNamespace(fingerprints=fingerprints(package_reader()))
    args = (tmp_path, tmp_path, "trial", tmp_path / "policy")
    current = Inputs(*args, repo=repo)
    assert _check_source(current, approval, card) == []
    git(repo, "commit", "-q", "--allow-empty", "-m", "different revision")
    assert source_ref(repo, "HEAD").tree == source.tree
    reasons = _check_source(current, approval, card)
    assert [reason.code for reason in reasons] == ["SOURCE_MISMATCH"]
    pinned = Inputs(*args, repo=repo, commit=source.commit)
    assert _check_source(pinned, approval, card) == []
