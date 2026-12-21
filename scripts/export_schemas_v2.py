"""Write JSON Schemas for every schema-2 contract to schemas/v2/. Legacy schemas/ is never touched."""

import json
from pathlib import Path

from callbench.contracts2 import MODELS_V2

out = Path(__file__).resolve().parent.parent / "schemas" / "v2"
out.mkdir(parents=True, exist_ok=True)
for name, model in MODELS_V2.items():
    (out / f"{name}.schema.json").write_text(
        json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
print(f"wrote {len(MODELS_V2)} schemas to {out}")
