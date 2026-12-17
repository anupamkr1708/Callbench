from __future__ import annotations

import json
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from callbench.canonical import canonical_json, digest_of
from callbench.storage import Store
from callbench.tools.booking import BookingServer
from callbench.tools.errors import IdempotencyConflict
from callbench.trace.recorder import Recorder

SETTINGS = settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)

json_leaf = st.one_of(st.integers(-(10**9), 10**9), st.text(max_size=8), st.booleans(), st.none())
json_obj = st.recursive(
    json_leaf,
    lambda c: st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=4), c, max_size=3),
    max_leaves=12,
)


@given(json_obj)
@SETTINGS
def test_canonical_json_roundtrip_is_stable(obj):
    text = canonical_json(obj)
    assert canonical_json(json.loads(text)) == text
    assert digest_of(obj) == digest_of(json.loads(text))


def _server():
    d = tempfile.mkdtemp(prefix="cb-prop-")
    store = Store(Path(d) / "p.db", synchronous="OFF")
    store.execute(
        "INSERT INTO runs VALUES ('r','t','contract','reference',?,'{}',?,'running')",
        ("0" * 64, "0" * 64),
    )
    store.execute("INSERT INTO cases VALUES ('r','c','f','contract','a','b')")
    store.execute(
        "INSERT INTO attempts(run_id, case_id, attempt, status, started_utc) VALUES ('r','c',0,'running','x')"
    )
    return store, BookingServer(
        store, Recorder(store, "r", "c", 0), run_id="r", case_id="c", attempt=0, fault_once=None
    )


slots = st.sampled_from(["2026-12-18T09:30:00Z", "2026-12-19T10:00:00Z", "2026-12-20T04:15:00Z"])
keys = st.sampled_from(["k1", "k2", "k3"])
ops = st.lists(st.tuples(keys, slots, st.integers(1, 3)), min_size=1, max_size=12)


@given(ops)
@SETTINGS
def test_idempotency_one_effect_per_key_and_conflicts_fail_closed(sequence):
    store, server = _server()
    first_args: dict[str, tuple[str, int]] = {}
    for key, slot, ver in sequence:
        body = json.dumps({"idempotency_key": key, "slot_utc": slot, "slot_version": ver})
        if key in first_args and first_args[key] != (slot, ver):
            try:
                server.book(body, parent_seq=None)
                raise AssertionError("conflicting reuse must fail closed")
            except IdempotencyConflict:
                pass
        else:
            first_args.setdefault(key, (slot, ver))
            server.book(body, parent_seq=None)
    n = store.query_one("SELECT COUNT(*) AS n FROM bookings")["n"]
    assert n == len(first_args)  # exactly one durable effect per distinct key
    for key, (slot, _) in first_args.items():
        r = json.loads(server.lookup(key))
        assert r["tool_result"]["slot_utc"] == slot and r["committed"] is True
    store.close()


@given(st.lists(st.sampled_from(["request", "correct", "affirm"]), min_size=1, max_size=6))
@SETTINGS
def test_confirmation_only_binds_current_readback_and_terminal_state_is_immutable(script):
    from callbench.contracts import PublicScenario
    from callbench.controller.callback import CallbackController

    class FakeTools:  # contract-test double, labeled: records calls only
        def __init__(self):
            self.calls = []

        def book_callback(self, *, slot_utc, slot_version, idempotency_key):
            from callbench.contracts import Receipt

            self.calls.append((slot_utc, slot_version, idempotency_key))
            return Receipt(
                operation_id="op",
                idempotency_key=idempotency_key,
                committed=True,
                state_version=len(self.calls),
                tool_result={"booking_id": "b", "slot_utc": slot_utc},
                server_event_id=0,
            )

        def lookup_operation(self, key):
            return None

    tools = FakeTools()
    agent = CallbackController(
        PublicScenario(
            opaque_case_id="p",
            locale="en",
            virtual_now_utc="2026-12-17T04:30:00Z",
            timezone="Asia/Kolkata",
        ),
        tools,
    )
    said = {
        "request": "book tomorrow at 2 pm",
        "correct": "make that 4 pm",
        "affirm": "yes that is correct",
    }
    last_readback = None
    for step in script:
        was_terminal = agent.is_terminal
        before = len(tools.calls)
        acts = agent.on_user(said[step])
        if was_terminal:
            assert acts == [] and len(tools.calls) == before  # terminal immutability
        for a in acts:
            if a.kind == "slot_readback":
                last_readback = (a.version, a.slot_utc)
    assert len(tools.calls) <= 1  # at most one commit, ever
    if tools.calls:
        slot, version, key = tools.calls[0]
        assert agent.state == "booked"
        assert key == f"p-book-v{version}"
        assert (version, slot) == agent.pending  # committed exactly the confirmed version/slot
        assert last_readback == (version, slot)  # ...which was the most recent readback
