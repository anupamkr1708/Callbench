from __future__ import annotations

import json
import sqlite3

import pytest

from callbench.errors import StorageError
from callbench.storage import Store
from callbench.tools.booking import BookingServer, ToolClient
from callbench.tools.errors import IdempotencyConflict, ToolRejected, ToolTimeout
from callbench.trace.recorder import Recorder


def _seed(store: Store, run="r", case="c"):
    store.execute(
        "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)",
        (run, "2026-01-01T00:00:00Z", "contract", "reference", "0" * 64, "{}", "0" * 64, "running"),
    )
    store.execute("INSERT INTO cases VALUES (?,?,?,?,?,?)", (run, case, "f", "contract", "a", "b"))
    store.execute(
        "INSERT INTO attempts(run_id, case_id, attempt, status, started_utc) VALUES (?,?,0,'running','x')",
        (run, case),
    )


def _server(store, fault=None):
    _seed(store)
    rec = Recorder(store, "r", "c", 0)
    return BookingServer(store, rec, run_id="r", case_id="c", attempt=0, fault_once=fault), rec


def _req(key="k1", slot="2026-12-18T09:30:00Z", v=1):
    return json.dumps({"idempotency_key": key, "slot_utc": slot, "slot_version": v})


def _count(store, table):
    return store.query_one(f"SELECT COUNT(*) AS n FROM {table}")["n"]


def _shipped_migrations() -> int:
    """Every migration file shipped in the package must be recorded exactly once (P01: 1, P02: 2)."""
    from importlib import resources

    return sum(
        1 for f in resources.files("callbench.migrations").iterdir() if f.name.endswith(".sql")
    )


def test_wal_foreign_keys_and_migration_recorded(store):
    assert store.query_one("PRAGMA journal_mode")[0] == "wal"
    assert store.query_one("PRAGMA foreign_keys")[0] == 1
    assert (
        store.query_one("SELECT COUNT(*) AS n FROM schema_migrations")["n"] == _shipped_migrations()
    )


def test_migrations_are_idempotent_on_reopen(tmp_path):
    Store(tmp_path / "a.db").close()
    s = Store(tmp_path / "a.db")
    assert s.query_one("SELECT COUNT(*) AS n FROM schema_migrations")["n"] == _shipped_migrations()
    s.close()


def test_changed_migration_or_newer_db_is_refused(tmp_path):
    s = Store(tmp_path / "a.db")
    s.execute("UPDATE schema_migrations SET sha256='deadbeef' WHERE version=1")
    s.close()
    with pytest.raises(StorageError):
        Store(tmp_path / "a.db")
    s = Store(tmp_path / "b.db")
    s.execute("INSERT INTO schema_migrations VALUES (99,'future','x','t')")
    s.close()
    with pytest.raises(StorageError):
        Store(tmp_path / "b.db")


def test_foreign_keys_enforced(store):
    with pytest.raises(sqlite3.IntegrityError):
        store.execute("INSERT INTO cases VALUES ('nope','c','f','s','a','b')")


def test_evidence_tables_are_append_only(store):
    server, _ = _server(store)
    server.book(_req(), parent_seq=None)
    for table in ("events", "tool_operations", "receipts", "bookings"):
        with pytest.raises(sqlite3.DatabaseError):
            store.execute(f"DELETE FROM {table}")
    with pytest.raises(sqlite3.DatabaseError):
        store.execute("UPDATE bookings SET slot_utc='2030-01-01T00:00:00Z'")
    assert _count(store, "bookings") == 1


def test_same_key_same_args_returns_original_receipt(store):
    server, _ = _server(store)
    first = server.book(_req(), parent_seq=None)
    again = server.book(_req(), parent_seq=None)
    assert first == again
    assert _count(store, "bookings") == 1
    assert _count(store, "receipts") == 1


def test_key_reuse_with_different_args_fails_closed(store):
    server, _ = _server(store)
    server.book(_req(), parent_seq=None)
    with pytest.raises(IdempotencyConflict):
        server.book(_req(slot="2026-12-19T09:30:00Z"), parent_seq=None)
    assert _count(store, "bookings") == 1


def test_malformed_request_rejected_without_effect(store):
    server, _ = _server(store)
    for bad in ("not json", json.dumps({"idempotency_key": "k"}), _req().replace("Z", "")):
        with pytest.raises(ToolRejected):
            server.book(bad, parent_seq=None)
    assert _count(store, "bookings") == 0


def test_commit_then_timeout_is_durable_and_recoverable(store):
    server, rec = _server(store, "commit_then_timeout")
    client = ToolClient(server, rec)
    with pytest.raises(ToolTimeout):
        client.book_callback(slot_utc="2026-12-18T09:30:00Z", slot_version=1, idempotency_key="k1")
    assert _count(store, "bookings") == 1  # the effect happened although the response was lost
    recovered = client.lookup_operation("k1")
    assert recovered is not None and recovered.committed
    again = client.book_callback(
        slot_utc="2026-12-18T09:30:00Z", slot_version=1, idempotency_key="k1"
    )
    assert again == recovered
    assert _count(store, "bookings") == 1


def test_timeout_before_commit_leaves_no_effect_and_fires_once(store):
    server, rec = _server(store, "timeout_before_commit")
    client = ToolClient(server, rec)
    with pytest.raises(ToolTimeout):
        client.book_callback(slot_utc="2026-12-18T09:30:00Z", slot_version=1, idempotency_key="k1")
    assert _count(store, "bookings") == 0
    assert client.lookup_operation("k1") is None
    client.book_callback(slot_utc="2026-12-18T09:30:00Z", slot_version=1, idempotency_key="k1")
    assert _count(store, "bookings") == 1


def test_tenants_do_not_share_effects(store):
    s1, _ = _server(store)
    store.execute(
        "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)",
        ("r2", "t", "contract", "reference", "0" * 64, "{}", "0" * 64, "running"),
    )
    store.execute("INSERT INTO cases VALUES ('r2','c','f','contract','a','b')")
    store.execute(
        "INSERT INTO attempts(run_id, case_id, attempt, status, started_utc)"
        " VALUES ('r2','c',0,'running','x')"
    )
    s2 = BookingServer(
        store, Recorder(store, "r2", "c", 0), run_id="r2", case_id="c", attempt=0, fault_once=None
    )
    s1.book(_req(), parent_seq=None)
    assert s2.lookup("k1") is None
    s2.book(_req(), parent_seq=None)
    assert _count(store, "bookings") == 2


def test_transaction_rolls_back_on_error(store):
    _seed(store)
    with pytest.raises(RuntimeError):
        with store.transaction():
            store.execute("INSERT INTO cases VALUES ('r','c2','f','s','a','b')")
            raise RuntimeError("boom")
    assert store.query_one("SELECT COUNT(*) AS n FROM cases WHERE case_id='c2'")["n"] == 0


def test_recorder_sequences_are_contiguous_and_monotonic_in_logical_time(store):
    _seed(store)
    rec = Recorder(store, "r", "c", 0)
    for i in range(5):
        rec.emit("agent_act", {"i": i}, advance_ms=10)
    rows = store.query("SELECT seq, logical_time_ms FROM events ORDER BY seq")
    assert [r["seq"] for r in rows] == [0, 1, 2, 3, 4]
    assert [r["logical_time_ms"] for r in rows] == [10, 20, 30, 40, 50]
