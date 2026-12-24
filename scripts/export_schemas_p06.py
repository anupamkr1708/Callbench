"""Write (or with --check, verify) the JSON Schemas of the release documents in schemas/p06/.

Provenance: new in P06.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from callbench.release.models import MODELS_P06

OUT = Path(__file__).resolve().parent.parent / "schemas" / "p06"


def rendered() -> dict[str, str]:
    """File name to schema text. Provenance: new in P06."""
    return {
        f"{name}.schema.json": json.dumps(model.model_json_schema(), indent=2, sort_keys=True)
        + "\n"
        for name, model in MODELS_P06.items()
    }


def main(check: bool) -> int:
    """Export, or fail when committed schemas drifted. Provenance: new in P06."""
    wanted = rendered()
    if check:
        drift = [
            name
            for name, text in wanted.items()
            if not (OUT / name).is_file() or (OUT / name).read_text(encoding="utf-8") != text
        ]
        print(f"schema drift: {drift}" if drift else f"{len(wanted)} P06 schemas match")
        return 1 if drift else 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in wanted.items():
        (OUT / name).write_text(text, encoding="utf-8")
    print(f"wrote {len(wanted)} schemas to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
