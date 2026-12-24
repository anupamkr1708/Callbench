"""Strict parsing and crash-safe publication.

Parsing refuses what ``json`` silently accepts: duplicate keys, NaN/Infinity and floats. Release
documents carry integers only (rates are parts per million), so digests are exact.

Publication writes a temporary file in the destination directory, fsyncs it, renames it over the
target and fsyncs the directory. A crash leaves either the old state or the new one; a leftover
``.tmp-*`` file is never read.

Cost: O(n) time and space in the document size.

Provenance: new in P06.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, NoReturn, TypeVar

from pydantic import ValidationError

from callbench.canonical import canonical_json, digest_of
from callbench.contracts import StrictModel
from callbench.release.errors import ManifestError

M = TypeVar("M", bound=StrictModel)
MAX_DOCUMENT_BYTES = 4 * 1024 * 1024


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject a repeated key instead of keeping the last one. Provenance: new in P06."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ManifestError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _no_number(text: str) -> NoReturn:
    """Reject floats and non-finite constants. Provenance: new in P06."""
    raise ManifestError(f"non-integer number {text!r} is not allowed (use parts per million)")


def loads_strict(text: str) -> Any:
    """Parse JSON with duplicate keys, floats and non-finite values refused. Provenance: new in P06."""
    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicates,
            parse_float=_no_number,
            parse_constant=_no_number,
        )
    except ValueError as exc:
        raise ManifestError(f"not valid JSON: {exc}") from exc


def read_text_limited(path: Path) -> str:
    """Read a bounded UTF-8 regular file; symlinks are refused. Provenance: new in P06."""
    if path.is_symlink():
        raise ManifestError(f"refusing a symlink: {path.name}")
    if not path.is_file():
        raise FileNotFoundError(path.name)
    if path.stat().st_size > MAX_DOCUMENT_BYTES:
        raise ManifestError(f"{path.name} exceeds {MAX_DOCUMENT_BYTES} bytes")
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ManifestError(f"{path.name} is not UTF-8") from exc


def validate_document(model: type[M], obj: Any, *, source: str) -> M:
    """Validate parsed data against a strict model (JSON schema). Provenance: new in P06."""
    try:
        return model.model_validate_json(canonical_json(obj))
    except ValidationError as exc:
        first = exc.errors(include_url=False, include_context=False, include_input=False)[0]
        where = ".".join(str(p) for p in first["loc"]) or "<root>"
        raise ManifestError(
            f"{source}: {model.__name__} invalid at {where}: {first['msg']}"
        ) from exc
    except (TypeError, ValueError) as exc:
        raise ManifestError(f"{source}: {model.__name__} invalid: {exc}") from exc


def load_document(path: Path, model: type[M]) -> M:
    """Read, strictly parse and validate one JSON document. Provenance: new in P06."""
    return validate_document(model, loads_strict(read_text_limited(path)), source=path.name)


def document_digest(model: StrictModel) -> str:
    """Canonical SHA-256 of a validated document. Provenance: new in P06."""
    return digest_of(model.model_dump(mode="json"))


def dump_pretty(obj: Any) -> str:
    """Deterministic human-diffable JSON. Provenance: new in P06."""
    canonical_json(obj)  # rejects floats before anything is written
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def fsync_dir(directory: Path) -> None:
    """Make a rename in ``directory`` durable. Provenance: new in P06."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: Path, data: bytes) -> None:
    """Replace ``path`` atomically with ``data``. Provenance: new in P06."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        fsync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def publish_once(path: Path, data: bytes) -> None:
    """Publish immutable evidence: identical content is a no-op, different content is refused.

    Provenance: new in P06.
    """
    if path.exists():
        if path.read_bytes() != data:
            raise ManifestError(f"refusing to overwrite different evidence at {path.name}")
        return
    atomic_write(path, data)
