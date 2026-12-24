"""Read a run database without modifying it.

The database and any WAL files are copied to a private temporary directory and opened there.
Unlike ``Store`` nothing is migrated: the schema must already be exactly this verifier's
migrations, with every append-only trigger still present.

Cost: O(file size) per open.

Provenance: new in P06.
"""

from __future__ import annotations

import re
import shutil
import sqlite3
import tempfile
from pathlib import Path
from types import TracebackType

from callbench.errors import StorageError
from callbench.storage import Store, _migrations

_TRIGGER = re.compile(r"CREATE\s+TRIGGER\s+(?:IF\s+NOT\s+EXISTS\s+)?(\w+)", re.IGNORECASE)


class EvidenceDb(Store):
    """Snapshot view usable by every scorer that accepts a ``Store``. Provenance: new in P06."""

    def __init__(self, path: Path) -> None:
        """Snapshot, open and verify schema integrity. Provenance: new in P06."""
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(path.name)
        self._tmp = tempfile.TemporaryDirectory(prefix="cb-evidence-")
        self.path = Path(self._tmp.name) / "snapshot.db"
        for suffix in ("", "-wal", "-shm"):
            source = path.with_name(path.name + suffix)
            if source.is_file():
                shutil.copyfile(source, self.path.with_name(self.path.name + suffix))
        self.conn = sqlite3.connect(str(self.path), isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self._depth = 0
        try:
            self._verify_schema()
        except BaseException:
            self.close()
            raise

    def _verify_schema(self) -> None:
        """Migration hashes, integrity and append-only triggers. Provenance: new in P06."""
        known = {version: digest for version, _, _, digest in _migrations()}
        applied = {
            int(r["version"]): str(r["sha256"])
            for r in self.conn.execute("SELECT version, sha256 FROM schema_migrations")
        }
        if applied != known:
            raise StorageError("evidence database schema differs from this verifier's migrations")
        expected = {name for _, _, sql, _ in _migrations() for name in _TRIGGER.findall(sql)}
        present = {
            str(r[0])
            for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")
        }
        if expected - present:
            raise StorageError("evidence database is missing append-only triggers")
        if self.conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise StorageError("evidence database failed its integrity check")

    def export(self, destination: Path) -> None:
        """Write a single-file consistent copy for an evidence bundle. Provenance: new in P06."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        target = sqlite3.connect(str(destination))
        try:
            self.conn.backup(target)
            target.execute("PRAGMA journal_mode=DELETE")
        finally:
            target.close()

    def close(self) -> None:
        """Close and discard the snapshot. Provenance: new in P06."""
        self.conn.close()
        self._tmp.cleanup()

    def __enter__(self) -> EvidenceDb:
        """Context-managed use. Provenance: new in P06."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Always discard the snapshot. Provenance: new in P06."""
        self.close()
