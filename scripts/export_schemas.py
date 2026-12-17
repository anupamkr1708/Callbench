"""Write JSON Schemas for every contract to schemas/. Run via `make schemas`."""

import json
from pathlib import Path

from callbench.contracts import MODELS

out = Path(__file__).resolve().parent.parent / "schemas"
out.mkdir(exist_ok=True)
for name, model in MODELS.items():
    (out / f"{name}.schema.json").write_text(
        json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
print(f"wrote {len(MODELS)} schemas to {out}")
