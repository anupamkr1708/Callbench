"""Model pin discipline with a fake hub, and upgrade/rollback of a populated older store."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest

from callbench import storage
from callbench.agent import assets
from callbench.errors import ModelAssetError, StorageError

BLOB = b"not a model" * 100


def _hub(revision: str = "a" * 40, served: bytes = BLOB) -> assets.Opener:
    meta = {
        "sha": revision,
        "cardData": {"license": "apache-2.0"},
        "siblings": [
            {
                "rfilename": assets.FILE,
                "size": len(BLOB),
                "lfs": {"sha256": hashlib.sha256(BLOB).hexdigest()},
            }
        ],
    }
    return lambda url: io.BytesIO(json.dumps(meta).encode() if "/api/" in url else served)


def test_fetch_verify_and_drift(tmp_path: Path) -> None:
    lock = tmp_path / "planner.lock.json"
    assets.fetch_planner_model(tmp_path, lock, "main", _hub())
    assert assets.verify_planner_model(tmp_path, lock)["revision"] == "a" * 40
    with pytest.raises(ModelAssetError, match="drift"):
        assets.fetch_planner_model(tmp_path, lock, "main", _hub("b" * 40))
    (tmp_path / assets.FILE).write_bytes(BLOB[:-1] + b"!")
    with pytest.raises(ModelAssetError, match="checksum"):
        assets.verify_planner_model(tmp_path, lock)


def test_incomplete_download_publishes_nothing(tmp_path: Path) -> None:
    lock = tmp_path / "planner.lock.json"
    with pytest.raises(ModelAssetError, match="incomplete"):
        assets.fetch_planner_model(tmp_path, lock, "main", _hub(served=BLOB[:10]))
    assert not list(tmp_path.iterdir())
    with pytest.raises(ModelAssetError, match="not found"):
        assets.verify_planner_model(tmp_path, lock)


def _populated_v3(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    every = storage._migrations()
    monkeypatch.setattr(storage, "_migrations", lambda: every[:3])
    store = storage.Store(path)
    store.execute("INSERT INTO schema_migrations VALUES (0,'marker','x','t')")
    store.execute("DELETE FROM schema_migrations WHERE version=0")
    store.execute("CREATE TABLE user_rows(x)")
    store.execute("INSERT INTO user_rows VALUES (42)")
    store.close()
    monkeypatch.undo()


def test_upgrade_keeps_rows_and_reopens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "old.sqlite3"
    _populated_v3(db, monkeypatch)
    for _ in range(2):
        store = storage.Store(db)
        assert store.query_one("SELECT x FROM user_rows")["x"] == 42
        assert store.query_one("SELECT COUNT(*) n FROM agent_events")["n"] == 0
        store.close()


def test_failed_migration_rolls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "old.sqlite3"
    _populated_v3(db, monkeypatch)
    every = storage._migrations()
    version, name, sql, sha = every[3]
    broken = [*every[:3], (version, name, sql + "\nSELECT * FROM missing_table;", sha)]
    monkeypatch.setattr(storage, "_migrations", lambda: broken)
    with pytest.raises(StorageError):
        storage.Store(db)
    monkeypatch.setattr(storage, "_migrations", lambda: every[:3])
    store = storage.Store(db)
    assert store.query_one("SELECT x FROM user_rows")["x"] == 42
    assert store.query_one("SELECT name FROM sqlite_master WHERE name='agent_events'") is None


@pytest.mark.parametrize(
    ("key", "bad"),
    [("revision", "main"), ("license", ""), ("url", "unrelated"), ("size", True)],
)
def test_inconsistent_lock(tmp_path: Path, key: str, bad: object) -> None:
    lock = tmp_path / "planner.lock.json"
    assets.fetch_planner_model(tmp_path, lock, "main", _hub())
    entry = json.loads(lock.read_text())
    entry[key] = bad
    lock.write_text(json.dumps(entry))
    with pytest.raises(ModelAssetError):
        assets.verify_planner_model(tmp_path, lock)
