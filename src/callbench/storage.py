"""SQLite storage: WAL, foreign keys, versioned migrations, explicit transactions."""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib import resources
from pathlib import Path
from typing import Any

from callbench.canonical import sha256_hex
from callbench.errors import StorageError
from callbench.timeutil import utc_now_iso

_MIGRATION_NAME = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")


def _migrations() -> list[tuple[int, str, str, str]]:
    root = resources.files("callbench.migrations")
    found: list[tuple[int, str, str, str]] = []
    for entry in root.iterdir():
        match = _MIGRATION_NAME.match(entry.name)
        if match:
            sql = entry.read_text(encoding="utf-8")
            found.append((int(match.group(1)), match.group(2), sql, sha256_hex(sql)))
    found.sort()
    versions = [v for v, *_ in found]
    if versions != list(range(1, len(versions) + 1)):
        raise StorageError(f"migration versions are not contiguous from 1: {versions}")
    return found


class Store:
    """One writer, one connection. Durable by default (synchronous=FULL)."""

    def __init__(self, path: str | os.PathLike[str], *, synchronous: str | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), isolation_level=None, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._depth = 0
        sync = (synchronous or os.environ.get("CB_SQLITE_SYNC") or "FULL").upper()
        if sync not in {"FULL", "NORMAL", "OFF"}:
            raise StorageError(f"invalid synchronous mode: {sync}")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=5000")
        mode = self.conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        if str(mode).lower() != "wal":
            raise StorageError(f"could not enable WAL (journal_mode={mode})")
        self.conn.execute(f"PRAGMA synchronous={sync}")
        self.migrate()

    # ------------------------------------------------------------ migrations
    def migrate(self) -> None:
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version INTEGER PRIMARY KEY, name TEXT NOT NULL, sha256 TEXT NOT NULL,"
            " applied_utc TEXT NOT NULL)"
        )
        applied = {
            int(r["version"]): str(r["sha256"])
            for r in self.conn.execute("SELECT version, sha256 FROM schema_migrations")
        }
        known = _migrations()
        known_versions = {v for v, *_ in known}
        newer = sorted(set(applied) - known_versions)
        if newer:
            raise StorageError(f"database has migrations unknown to this code: {newer}")
        for version, name, sql, digest in known:
            if version in applied:
                if applied[version] != digest:
                    raise StorageError(
                        f"migration {version:04d}_{name} changed after it was applied"
                    )
                continue
            script = (
                "BEGIN IMMEDIATE;\n"
                + sql
                + "\nINSERT INTO schema_migrations(version, name, sha256, applied_utc) VALUES "
                + f"({version}, '{name}', '{digest}', '{utc_now_iso()}');\nCOMMIT;"
            )
            try:
                self.conn.executescript(script)
            except sqlite3.Error as exc:
                try:
                    self.conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise StorageError(f"migration {version:04d}_{name} failed: {exc}") from exc

    # ------------------------------------------------------------ helpers
    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Outermost block begins/commits/rolls back; nested blocks join it."""
        if self._depth == 0:
            self.conn.execute("BEGIN IMMEDIATE")
        self._depth += 1
        try:
            yield
        except BaseException:
            self._depth -= 1
            if self._depth == 0:
                self.conn.execute("ROLLBACK")
            raise
        else:
            self._depth -= 1
            if self._depth == 0:
                self.conn.execute("COMMIT")

    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        return self.conn.execute(sql, params)

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        return list(self.conn.execute(sql, params).fetchall())

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        return self.conn.execute(sql, params).fetchone()  # type: ignore[no-any-return]

    def close(self) -> None:
        self.conn.close()
