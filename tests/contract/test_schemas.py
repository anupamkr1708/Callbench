"""Committed JSON Schemas must match the Pydantic models (schema compatibility check)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from callbench.contracts import MODELS

SCHEMAS = Path(__file__).resolve().parent.parent.parent / "schemas"


@pytest.mark.parametrize("name", sorted(MODELS))
def test_committed_schema_matches_model(name):
    path = SCHEMAS / f"{name}.schema.json"
    assert path.is_file(), f"missing {path.name}; run `make schemas`"
    committed = json.loads(path.read_text(encoding="utf-8"))
    assert committed == MODELS[name].model_json_schema(), (
        f"{name} schema drifted; run `make schemas`"
    )


def test_every_contract_forbids_extra_fields():
    for name, model in MODELS.items():
        assert model.model_json_schema().get("additionalProperties") is False, name
