from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from p06util import Scenario, make_dev_repo


@pytest.fixture(scope="session")
def dev_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Shared read-only checkout; tests that commit make their own."""
    return make_dev_repo(tmp_path_factory.mktemp("dev") / "repo")


@pytest.fixture()
def scenario(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dev_repo: Path
) -> Callable[..., Scenario]:
    def build(**kwargs: Any) -> Scenario:
        return Scenario(tmp_path, monkeypatch, kwargs.pop("dev", dev_repo), **kwargs)

    return build
