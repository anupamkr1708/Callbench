from __future__ import annotations

import json
from pathlib import Path

import pytest

from callbench.cases import CompiledCase, load_dataset
from callbench.gates.gate import load_policy
from callbench.storage import Store

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "contract"
POLICY = ROOT / "policies" / "p01.toml"


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    s = Store(tmp_path / "t.db", synchronous="OFF")
    yield s
    s.close()


@pytest.fixture(scope="session")
def cases() -> dict[str, CompiledCase]:
    return load_dataset(DATASET)


@pytest.fixture()
def policy():
    return load_policy(POLICY)


@pytest.fixture()
def raw_case() -> dict:
    return json.loads((DATASET / "cb-001.json").read_text())
