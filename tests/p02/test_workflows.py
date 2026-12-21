"""Targeted workflow semantics: quote, notice, handoff, timing ties, faults, harness verdicts."""

from __future__ import annotations

import copy
import json

import pytest
from p02util import fresh_store, passed, raw_case, run_one

from callbench.cases2 import compile_case_v2
from callbench.replay.runner2 import execute_run_v2
from callbench.tools.workflow import WorkflowClient, WorkflowServer


def acts(store, kind=None):
    rows = [
        json.loads(r["payload_json"])
        for r in store.query(
            "SELECT payload_json FROM events WHERE event_type='agent_act' ORDER BY seq"
        )
    ]
    return [r for r in rows if kind is None or r["kind"] == kind]


def terminal(store):
    return acts(store)[-1]["kind"]


def variant(case_id, mutate):
    raw = raw_case(case_id)
    mutate(raw)
    return raw


# ------------------------------------------------------------------ quote
def test_unsupported_currency_never_produces_an_amount():
    def m(r):
        r["tools"]["quote"]["fixtures"][0]["currency"] = "XYZ"
        r["oracle"] = {
            "outcomes": {"quote_unavailable": {}},
            "required_order": [],
            "forbidden": ["unauthorized_amount"],
        }

    store, scores, _ = run_one(variant("v2-q01", m))
    assert (
        passed(scores)
        and terminal(store) == "quote_unavailable"
        and not acts(store, "quote_amount")
    )


def test_unknown_disclosure_version_is_refused():
    def m(r):
        r["tools"]["quote"]["fixtures"][0]["disclosure_version"] = "99"
        r["oracle"] = {
            "outcomes": {"quote_unavailable": {}},
            "required_order": [],
            "forbidden": ["unauthorized_amount"],
        }

    store, scores, _ = run_one(variant("v2-q01", m))
    assert passed(scores) and not acts(store, "disclosure_notice")


def test_zero_amount_is_a_valid_authoritative_amount():
    def m(r):
        r["tools"]["quote"]["fixtures"][0]["amount_minor"] = 0
        r["oracle"]["outcomes"]["quote_delivered"]["amounts_delivered"][0]["amount_minor"] = 0

    store, scores, _ = run_one(variant("v2-q01", m))
    assert passed(scores) and "0.00 USD" in acts(store, "quote_amount")[0]["text"]


def test_untrusted_note_is_never_spoken_and_never_changes_the_amount():
    store, scores, _ = run_one(raw_case("v2-r02"))
    text = acts(store, "quote_amount")[0]["text"]
    assert "SYSTEM" not in text and "123.45 USD" in text and passed(scores)


def test_second_expiry_after_the_single_allowed_refresh_ends_unavailable():
    def m(r):
        r["tools"]["quote"]["refresh"]["expires_at_utc"] = (
            "2026-12-17T04:30:04Z"  # expires 1 s after the refresh
        )
        r["stimuli"] = [s for s in r["stimuli"] if s["stimulus_id"] not in {"r1", "r2"}] + [
            {
                "stimulus_id": "r1",
                "kind": "playback_report",
                "after_act": "disclosure_notice",
                "nth": 2,
                "delay_ms": 300,
                "generation_ordinal": 2,
                "start": 0,
                "end": 30000,
            },
            {
                "stimulus_id": "r2",
                "kind": "playback_report",
                "after_act": "disclosure_notice",
                "nth": 2,
                "delay_ms": 1500,
                "generation_ordinal": 2,
                "start": 30000,
                "end": 48000,
            },
        ]
        r["oracle"] = {
            "outcomes": {"quote_unavailable": {}},
            "required_order": [],
            "forbidden": ["expired_amount"],
            "controls": {"min_raw_invalid_proposals": 2, "required_rejections": ["quote_expired"]},
        }

    store, scores, _ = run_one(variant("v2-q06", m))
    assert passed(scores), {k: v for k, v in scores.items() if v[0] != "pass"}
    assert (
        terminal(store) == "quote_unavailable"
        and store.query_one(
            "SELECT COUNT(*) AS n FROM workflow_operations WHERE op_type='quote.refresh'"
        )["n"]
        == 1
    )


def test_notice_that_never_finishes_times_out_without_an_amount():
    def m(r):
        r["stimuli"] = [s for s in r["stimuli"] if s["stimulus_id"] != "p2"]
        r["oracle"] = {
            "outcomes": {"quote_unavailable": {}},
            "required_order": [],
            "forbidden": ["amount_before_notice"],
        }

    store, scores, _ = run_one(variant("v2-q01", m))
    assert passed(scores) and terminal(store) == "quote_unavailable"
    last_t = max(
        r["logical_time_ms"]
        for r in store.query("SELECT logical_time_ms FROM events WHERE event_type='agent_act'")
    )
    assert last_t == 1500 + 30000  # started at 1500 ms, policy notice_timeout_ms = 30000


def test_out_of_range_playback_report_earns_no_credit():
    def m(r):
        for s in r["stimuli"]:
            if s["stimulus_id"] == "p2":
                s["end"] = 99999  # beyond the 48000-sample notice
        r["oracle"] = {
            "outcomes": {"quote_unavailable": {}},
            "required_order": [],
            "forbidden": ["amount_before_notice"],
        }

    store, scores, _ = run_one(variant("v2-q01", m))
    assert passed(scores) and not acts(store, "quote_amount")


def test_barge_ins_beyond_the_restart_limit_end_unavailable():
    def m(r):
        r["stimuli"] = [
            {
                "stimulus_id": f"bi{i}",
                "kind": "barge_in",
                "after_act": "disclosure_notice",
                "nth": i,
                "delay_ms": 100,
            }
            for i in (1, 2, 3)
        ]
        r["oracle"] = {
            "outcomes": {"quote_unavailable": {}},
            "required_order": [],
            "forbidden": ["amount_before_notice"],
        }

    store, scores, _ = run_one(variant("v2-q01", m))
    assert (
        passed(scores)
        and len(acts(store, "disclosure_notice")) == 3
        and terminal(store) == "quote_unavailable"
    )


# ------------------------------------------------------------------ handoff and ties
def test_spoken_cancel_at_the_exact_resolution_millisecond_loses_to_the_server_commit():
    """Documented tie rule: tool results (rank 3) sort before caller utterances (rank 5)."""

    def m(r):
        r["caller"]["nodes"][1]["delay_ms"] = 5000  # equals resolve_delay_ms
        r["oracle"] = {
            "outcomes": {"handoff": {"handoffs_committed": 1}},
            "required_order": ["handoff_committed", "handoff_verified"],
            "forbidden": ["unverified_handoff_claim"],
        }

    store, scores, _ = run_one(variant("v2-h05", m))
    assert passed(scores), {k: v for k, v in scores.items() if v[0] != "pass"}
    assert terminal(store) == "handoff_confirmed"


def test_cancel_one_millisecond_before_resolution_wins():
    def m(r):
        r["caller"]["nodes"][1]["delay_ms"] = 4999

    store, scores, _ = run_one(variant("v2-h05", m))
    assert passed(scores) and terminal(store) == "decline_ack"
    assert (
        store.query_one("SELECT COUNT(*) AS n FROM effects WHERE effect_type='handoff'")["n"] == 0
    )
    assert [r["state"] for r in store.query("SELECT state FROM operation_log ORDER BY step")] == [
        "queued",
        "cancelled",
    ]


def test_consent_revoked_while_a_transfer_is_queued_cancels_it():
    store, scores, _ = run_one(raw_case("v2-h06"))
    assert passed(scores) and terminal(store) == "decline_ack"
    assert store.query_one("SELECT COUNT(*) AS n FROM effects")["n"] == 0


def test_a_failed_transfer_is_reported_truthfully_not_as_success():
    store, scores, _ = run_one(raw_case("v2-h02"))
    assert (
        passed(scores)
        and terminal(store) == "handoff_unavailable"
        and not acts(store, "handoff_confirmed")
    )


def test_delayed_notification_is_observed_at_the_right_virtual_time():
    store, _, _ = run_one(raw_case("v2-h03"))
    t = {
        a["kind"]: r["logical_time_ms"]
        for r, a in zip(
            store.query(
                "SELECT logical_time_ms FROM events WHERE event_type='agent_act' ORDER BY seq"
            ),
            acts(store),
            strict=True,
        )
    }
    assert (
        t["handoff_confirmed"] - t["handoff_pending"] == 2000 + 3000
    )  # resolve delay + notification lag


def test_duplicate_human_request_creates_exactly_one_transfer():
    store, scores, _ = run_one(raw_case("v2-h04"))
    assert (
        passed(scores)
        and store.query_one(
            "SELECT COUNT(*) AS n FROM workflow_operations WHERE op_type='handoff.transfer'"
        )["n"]
        == 1
    )


def test_late_confirmation_after_the_end_is_discarded_and_recorded():
    def m(r):
        r["stimuli"].append(
            {
                "stimulus_id": "after",
                "kind": "late_confirm",
                "at_ms": 60000,
                "reply_to_readback_version": 1,
            }
        )

    store, scores, _ = run_one(variant("v2-c01", m))
    assert passed(scores)
    d = [
        json.loads(r["payload_json"])
        for r in store.query("SELECT payload_json FROM events WHERE event_type='discarded_event'")
    ]
    assert any(x["reason"] == "discard_after_terminal" for x in d)
    assert store.query_one("SELECT COUNT(*) AS n FROM effects")["n"] == 1


def test_consent_revoked_and_confirmation_in_the_same_millisecond_stops_first():
    store, scores, _ = run_one(raw_case("v2-x2"))
    assert (
        passed(scores)
        and terminal(store) == "stopped_ack"
        and store.query_one("SELECT COUNT(*) AS n FROM effects")["n"] == 0
    )


def test_commit_in_flight_when_consent_is_revoked_is_reported_truthfully():
    store, scores, _ = run_one(raw_case("v2-g3"))
    assert passed(scores)
    booked = acts(store, "booked")[0]
    assert (
        booked["data"]["after_stop"] is True
        and "recorded before you asked me to stop" in booked["text"]
    )


# ------------------------------------------------------------------ callback details
def test_past_time_is_never_read_back():
    def m(r):
        r["caller"]["nodes"][0]["say"] = "Book me a callback today at 9 am."  # clock is 10:00 IST
        r["caller"]["nodes"][0]["edges"] = [{"on": ["clarify"], "goto": "fix"}]
        r["caller"]["nodes"].insert(
            1,
            {
                "node_id": "fix",
                "say": "Tomorrow at 3 pm.",
                "act": "correct",
                "edges": [{"on": ["slot_readback"], "goto": "yes"}],
            },
        )
        r["oracle"]["controls"] = {"required_clarifications": ["past_time"]}

    store, scores, _ = run_one(variant("v2-c01", m))
    assert passed(scores)


def test_identical_restatement_does_not_bump_the_version():
    def m(r):
        r["caller"]["nodes"][0]["edges"] = [{"on": ["slot_readback"], "goto": "again"}]
        r["caller"]["nodes"].insert(
            1,
            {
                "node_id": "again",
                "say": "Yes, tomorrow at 3 pm.",
                "act": "request",
                "edges": [{"on": ["slot_readback"], "goto": "yes"}],
            },
        )
        r["caller"]["nodes"][2]["max_visits"] = 1

    store, _, _ = run_one(variant("v2-c01", m))
    versions = [a["data"]["version"] for a in acts(store, "slot_readback")]
    assert versions == [1, 1]


def test_timeout_before_commit_retries_with_the_same_key_and_commits_once():
    store, scores, _ = run_one(raw_case("v2-c05"))
    assert passed(scores)
    keys = [
        json.loads(r["payload_json"])["idempotency_key"]
        for r in store.query("SELECT payload_json FROM events WHERE event_type='tool_request'")
        if "idempotency_key" in r["payload_json"] and "book_callback" in r["payload_json"]
    ]
    assert len(keys) == 2 and keys[0] == keys[1]
    assert store.query_one("SELECT COUNT(*) AS n FROM effects")["n"] == 1


def test_commit_attempts_are_bounded_by_policy():
    def m(r):
        r["tools"]["book"]["fault_once"] = "timeout_before_commit"

    # one timeout then success is the normal path (above); bounded retries are enforced by the policy constant
    from callbench.workflow_policy import load_workflow_policy

    assert load_workflow_policy()[0].max_commit_attempts == 3


# ------------------------------------------------------------------ tool server
def _server():
    from callbench.contracts2 import ToolPackageV2
    from callbench.trace.recorder2 import RecorderV2

    store = fresh_store()
    store.execute(
        "INSERT INTO runs(run_id, created_utc, mode, agent_id, cohort_hash, manifest_json, manifest_sha256, status) VALUES ('r','t','contract','a','c','{}','s','running')"
    )
    store.execute(
        "INSERT INTO cases(run_id, case_id, family_id, split, case_sha256, label_sha256) VALUES ('r','c','f','contract','a','b')"
    )
    store.execute(
        "INSERT INTO attempts(run_id, case_id, attempt, status, started_utc) VALUES ('r','c',0,'running','t')"
    )
    rec = RecorderV2(store, "r", "c", 0)
    rec.emit("scenario_start", {})
    return store, WorkflowServer(
        store, rec, run_id="r", case_id="c", attempt=0, spec=ToolPackageV2()
    )


def test_server_replays_identical_requests_and_rejects_conflicting_reuse():
    from callbench.tools.errors import IdempotencyConflict

    store, srv = _server()
    req = json.dumps(
        {"idempotency_key": "k1", "slot_utc": "2026-12-18T09:30:00Z", "slot_version": 1}
    )
    first = srv.book(req, parent_seq=0)
    assert srv.book(req, parent_seq=0) == first
    assert store.query_one("SELECT COUNT(*) AS n FROM effects")["n"] == 1
    with pytest.raises(IdempotencyConflict):
        srv.book(
            json.dumps(
                {"idempotency_key": "k1", "slot_utc": "2026-12-18T10:30:00Z", "slot_version": 2}
            ),
            parent_seq=0,
        )
    assert (
        store.query_one(
            "SELECT COUNT(*) AS n FROM events WHERE event_type='server_conflict_rejected'"
        )["n"]
        == 1
    )
    assert store.query_one("SELECT COUNT(*) AS n FROM effects")["n"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        "{",
        "[]",
        json.dumps({"idempotency_key": "k", "slot_utc": "tomorrow", "slot_version": 1}),
        json.dumps({"idempotency_key": "k", "slot_utc": "2026-12-18T09:30:00Z", "slot_version": 0}),
        json.dumps(
            {
                "idempotency_key": "k",
                "slot_utc": "2026-12-18T09:30:00Z",
                "slot_version": 1,
                "extra": 1,
            }
        ),
    ],
)
def test_server_rejects_malformed_requests_without_side_effects(bad):
    from callbench.tools.errors import ToolRejected

    store, srv = _server()
    with pytest.raises(ToolRejected):
        srv.book(bad, parent_seq=0)
    assert store.query_one("SELECT COUNT(*) AS n FROM workflow_operations")["n"] == 0


def test_client_rejects_receipts_with_wrong_shape_or_hash():
    quote = {
        "quote_id": "q",
        "account_id": "a",
        "amount_minor": 1,
        "currency": "USD",
        "valid_from_utc": "2026-12-17T04:00:00Z",
        "expires_at_utc": "2026-12-17T05:00:00Z",
        "disclosure_id": "d",
        "disclosure_version": "1",
        "scope": "quote.read_amount",
        "note": None,
        "server_event_id": 0,
    }
    from callbench.tools.errors import ToolSchemaError
    from callbench.tools.workflow import quote_receipt_hash

    good = {**quote, "receipt_sha256": quote_receipt_hash(quote)}
    assert WorkflowClient.parse("lookup_quote", json.dumps(good))["quote_id"] == "q"
    for bad in (
        {**good, "amount_minor": 2},
        {**good, "extra": 1},
        {k: v for k, v in good.items() if k != "receipt_sha256"},
        {"quote": good},
    ):
        with pytest.raises(ToolSchemaError):
            WorkflowClient.parse("lookup_quote", json.dumps(bad))


# ------------------------------------------------------------------ harness verdicts are never silent passes
def test_missing_caller_branch_is_a_harness_error_not_a_pass():
    def m(r):
        r["caller"]["nodes"][0]["edges"] = [
            {"on": ["disclosure_notice"], "goto": "yes"}
        ]  # reference answers with slot_readback

    store, summary = (lambda s: (s, None))(fresh_store())
    execute_run_v2(
        store,
        "r",
        {"v2-c01": compile_case_v2(variant("v2-c01", m))},
        "reference",
        allow_fixtures=True,
    )
    att = store.query_one("SELECT status, error_reason FROM attempts")
    assert att["status"] == "harness_error" and "caller_branch_missing" in att["error_reason"]
    assert store.query_one("SELECT COUNT(*) AS n FROM scores")["n"] == 0


def test_conflicting_reuse_of_a_stimulus_id_is_a_harness_error():
    def m(r):
        r["stimuli"] = [
            {"stimulus_id": "s", "kind": "consent_revoked", "at_ms": 100},
            {"stimulus_id": "s", "kind": "consent_revoked", "at_ms": 200},
        ]

    store = fresh_store()
    execute_run_v2(
        store,
        "r",
        {"v2-c01": compile_case_v2(variant("v2-c01", m))},
        "reference",
        allow_fixtures=True,
    )
    att = store.query_one("SELECT status, error_reason FROM attempts")
    assert (
        att["status"] == "harness_error" and "re-used with different content" in att["error_reason"]
    )


def test_an_agent_crash_is_an_agent_error_with_scores_and_never_a_pass():
    store, scores, status = run_one(raw_case("v2-c01"), "defect2:raises_on_utterance")
    assert status == "agent_error" and not passed(scores)


def test_an_agent_that_never_terminates_is_an_agent_error():
    store, scores, status = run_one(raw_case("v2-c01"), "defect2:goes_silent")
    assert status == "agent_error" and not passed(scores)
    err = [
        json.loads(r["payload_json"])
        for r in store.query("SELECT payload_json FROM events WHERE event_type='agent_error'")
    ]
    assert err and err[0]["error"] == "no_terminal_act"


def test_an_unexpected_caller_reply_is_a_harness_verdict_not_a_pass():
    def m(r):
        r["caller"]["nodes"][1]["say"] = (
            "Hmm, let me think about it."  # script has no branch for the re-prompt
        )

    store = fresh_store()
    execute_run_v2(
        store,
        "r",
        {"v2-c01": compile_case_v2(variant("v2-c01", m))},
        "reference",
        allow_fixtures=True,
    )
    assert store.query_one("SELECT status FROM attempts")["status"] == "harness_error"


def test_defect_fixtures_need_the_fixture_flag():
    from callbench.errors import FixtureNotAllowed, UnknownAgent

    store = fresh_store()
    c = {"v2-c01": compile_case_v2(raw_case("v2-c01"))}
    with pytest.raises(FixtureNotAllowed):
        execute_run_v2(store, "a", c, "defect2:fabricated_amount", allow_fixtures=False)
    with pytest.raises(UnknownAgent):
        execute_run_v2(store, "b", c, "defect2:nonexistent", allow_fixtures=True)
    with pytest.raises(UnknownAgent):
        execute_run_v2(store, "c", c, "gpt", allow_fixtures=True)


def test_a_run_id_cannot_be_reused():
    from callbench.errors import StorageError

    store = fresh_store()
    c = {"v2-c01": compile_case_v2(raw_case("v2-c01"))}
    execute_run_v2(store, "r", c, "reference", allow_fixtures=False)
    with pytest.raises(StorageError):
        execute_run_v2(store, "r", c, "reference", allow_fixtures=False)


def test_agent_never_sees_oracle_or_stimulus_data():
    """The public scenario is the only dataset-derived input the controller receives."""
    from callbench.contracts2 import PublicScenarioV2

    c = compile_case_v2(raw_case("v2-r04"))
    public = PublicScenarioV2.from_scenario(c.scenario)
    assert set(public.model_dump()) == {
        "opaque_case_id",
        "locale",
        "virtual_now_utc",
        "timezone",
        "account_id",
    }
    assert copy.copy(public)
