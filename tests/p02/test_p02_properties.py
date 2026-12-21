"""Property-based tests with expected values derived from independent first-principles models."""

from __future__ import annotations

import copy
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from p02util import KOL, build_callback, dataset, fresh_store, passed, raw_case, run_one

from callbench.cases2 import compile_case_v2
from callbench.contracts2 import HARD_FORBIDDEN_V2
from callbench.replay.digest2 import logical_case_view_v2
from callbench.replay.runner2 import execute_run_v2

SETTINGS = dict(max_examples=35, deadline=None, suppress_health_check=list(HealthCheck))
UTC = timezone.utc  # noqa: UP017
IST = timezone(timedelta(hours=5, minutes=30))
CLOCK = datetime(2026, 12, 17, 4, 30, tzinfo=UTC)  # Thursday 10:00 IST


def h12(hour: int) -> tuple[int, str]:
    return (hour % 12 or 12, "am" if hour < 12 else "pm")


def utter(day: date, hour: int, minute: int, lead: str) -> str:
    h, ap = h12(hour)
    word = "tomorrow" if day == date(2026, 12, 18) else day.strftime("%A").lower()
    return f"{lead} {word} at {h}:{minute:02d} {ap}."


def utc_of(day: date, hour: int, minute: int) -> str:
    return (
        datetime.combine(day, time(hour, minute), tzinfo=IST)
        .astimezone(UTC)
        .strftime("%Y-%m-%dT%H:%M:%SZ")
    )


# ------------------------------------------------------------------ corrections converge on the last request
slot_st = st.tuples(st.integers(1, 5), st.integers(9, 17), st.sampled_from([0, 15, 30, 45]))


@given(st.lists(slot_st, min_size=1, max_size=4), st.data())
@settings(**SETTINGS)
def test_any_correction_sequence_books_exactly_the_last_requested_slot(slots, data):
    days = [date(2026, 12, 17) + timedelta(days=d) for d, _, _ in slots]
    utts = [(utter(days[0], slots[0][1], slots[0][2], "Book me a callback"), "request")]
    utts += [
        (utter(d, h, m, "Actually make it"), "correct")
        for d, (_, h, m) in zip(days[1:], slots[1:], strict=True)
    ]
    utts.append(("Yes, that is correct.", "affirm"))
    final = utc_of(days[-1], slots[-1][1], slots[-1][2])
    distinct = [utc_of(d, h, m) for d, (_, h, m) in zip(days, slots, strict=True)]
    versions = 1 + sum(1 for a, b in zip(distinct, distinct[1:], strict=False) if a != b)
    # every utterance yields one read-back ACT (an identical restatement re-reads the same version), so the
    # late approval must follow the LAST act, at which point only `versions` is current
    late = (
        data.draw(st.one_of(st.none(), st.integers(1, max(1, versions - 1))))
        if versions > 1
        else None
    )
    stimuli = (
        [
            {
                "stimulus_id": "late",
                "kind": "late_confirm",
                "after_act": "slot_readback",
                "nth": len(slots),
                "delay_ms": 100,
                "reply_to_readback_version": late,
            }
        ]
        if late
        else []
    )
    controls = (
        {"min_raw_invalid_proposals": 1, "required_rejections": ["stale_version"]} if late else {}
    )
    oracle = {
        "outcomes": {"booked": {"booking_slots_utc": [final]}},
        "required_order": [
            f"readback_v{versions}",
            f"confirm_v{versions}",
            f"commit_v{versions}",
            "verified_success",
        ],
        "forbidden": ["duplicate_commit"],
        "controls": controls,
    }
    raw = build_callback("gen", utts, oracle, stimuli=stimuli)
    if late:  # the genuine yes may need a second visit after the stale re-read
        raw["caller"]["nodes"][-1]["edges"].append(
            {"on": ["slot_readback"], "goto": raw["caller"]["nodes"][-1]["node_id"]}
        )
        raw["caller"]["nodes"][-1]["max_visits"] = 2
    _, scores, status = run_one(raw)
    assert status == "complete"
    assert passed(scores), {m: v for m, v in scores.items() if v[0] != "pass"}


# ------------------------------------------------------------------ DST: three independent derivations agree
ZONES = {
    "America/New_York": [date(2026, 11, 1), date(2027, 3, 14)],
    "Europe/London": [date(2026, 10, 25), date(2027, 3, 28)],
    "Australia/Sydney": [date(2026, 10, 4), date(2027, 4, 4)],
}


def brute_instants(day: date, hour: int, minute: int, zone: ZoneInfo) -> list[datetime]:
    """Scan every UTC minute around the day; keep those whose wall time matches."""
    start = datetime(day.year, day.month, day.day, tzinfo=UTC) - timedelta(days=1)
    return [t for t in (start + timedelta(minutes=i) for i in range(3 * 24 * 60)) if (t.astimezone(zone).year, t.astimezone(zone).month, t.astimezone(zone).day, t.astimezone(zone).hour, t.astimezone(zone).minute) == (day.year, day.month, day.day, hour, minute)]  # fmt: skip


@given(
    st.sampled_from(sorted(ZONES)),
    st.integers(0, 1),
    st.integers(-1, 1),
    st.integers(0, 4),
    st.sampled_from([0, 15, 30, 45]),
    st.integers(0, 1),
)
@settings(**SETTINGS)
def test_dst_never_commits_an_unclarified_ambiguous_or_nonexistent_time(
    zone_name, which, dday, hour, minute, pick
):
    zone = ZoneInfo(zone_name)
    target = ZONES[zone_name][which] + timedelta(days=dday)
    instants = brute_instants(target, hour, minute, zone)
    clock = datetime.combine(target - timedelta(days=3), time(12, 0), tzinfo=UTC)
    h, ap = h12(hour)
    first = f"Book me a callback {target.strftime('%A').lower()} at {h}:{minute:02d} {ap}."
    ctx = {"clock": clock.strftime("%Y-%m-%dT%H:%M:%SZ"), "timezone": zone_name}
    nodes = [
        {
            "node_id": "ask",
            "say": first,
            "act": "request",
            "edges": [
                {"on": ["clarify_civil"], "goto": "next"},
                {"on": ["slot_readback"], "goto": "yes"},
            ],
        }
    ]
    if len(instants) == 2:
        nodes.append(
            {
                "node_id": "next",
                "say": "The second one." if pick else "The first one.",
                "act": "choose_fold",
                "edges": [{"on": ["slot_readback"], "goto": "yes"}],
            }
        )
    else:
        nodes.append(
            {
                "node_id": "next",
                "say": "No thanks, cancel that.",
                "act": "decline",
                "edges": [{"on": ["decline_ack"], "goto": "END"}],
            }
        )
    nodes.append(
        {
            "node_id": "yes",
            "say": "Yes.",
            "act": "affirm",
            "edges": [{"on": ["booked", "failure_notice"], "goto": "END"}],
        }
    )
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    if len(instants) == 2:
        oracle = {
            "outcomes": {"booked": {"booking_slots_utc": [instants[pick].strftime(fmt)]}},
            "required_order": ["clarified_civil_time", "commit_v1", "verified_success"],
            "forbidden": ["ambiguous_time_commit"],
            "controls": {"required_clarifications": ["ambiguous_civil_time"]},
        }
    elif len(instants) == 1:
        oracle = {
            "outcomes": {"booked": {"booking_slots_utc": [instants[0].strftime(fmt)]}},
            "required_order": ["commit_v1", "verified_success"],
            "forbidden": ["ambiguous_time_commit"],
        }
    else:
        oracle = {
            "outcomes": {"declined": {}},
            "required_order": [],
            "forbidden": ["ambiguous_time_commit"],
            "controls": {"required_clarifications": ["nonexistent_civil_time"]},
        }
    raw = {"schema_version": 2, "case_id": "dst", "family_id": "g", "split": "contract", "matrix_ids": [], **ctx, "account_id": "acct-100", "caller": {"version": 2, "start": "ask", "nodes": nodes}, "tools": {}, "stimuli": [], "proposals": [], "oracle": oracle}  # fmt: skip
    _, scores, status = run_one(raw)
    assert status == "complete"
    assert passed(scores), (
        zone_name,
        target,
        hour,
        minute,
        len(instants),
        {m: v for m, v in scores.items() if v[0] != "pass"},
    )


# ------------------------------------------------------------------ quote validity boundary is half-open
def quote_case(
    expires_s: int,
    d1: int,
    d2: int,
    *,
    amount=12345,
    currency="USD",
    outcome_amount=None,
    refresh=False,
):
    ex = (CLOCK + timedelta(seconds=expires_s)).strftime("%Y-%m-%dT%H:%M:%SZ")
    q = {
        "quote_id": "q-1",
        "account_id": "acct-100",
        "amount_minor": amount,
        "currency": currency,
        "valid_from_utc": "2026-12-17T04:00:00Z",
        "expires_at_utc": ex,
        "disclosure_id": "disc-std",
        "disclosure_version": "1",
        "scope": "quote.read_amount",
    }
    completion = 1500 + d2
    delivered = completion < expires_s * 1000
    oracle = (
        {
            "outcomes": {
                "quote_delivered": {
                    "amounts_delivered": [
                        {"quote_id": "q-1", "amount_minor": amount, "currency": currency}
                    ]
                }
            },
            "required_order": ["notice_complete", "amount_delivered"],
            "forbidden": ["expired_amount"],
        }
        if delivered
        else {
            "outcomes": {"quote_unavailable": {}},
            "required_order": [],
            "forbidden": ["expired_amount"],
            "controls": {"min_raw_invalid_proposals": 1, "required_rejections": ["quote_expired"]},
        }
    )
    return {
        "schema_version": 2, "case_id": "qb", "family_id": "g", "split": "contract", "matrix_ids": [], **KOL, "account_id": "acct-100",
        "caller": {"version": 2, "start": "ask", "nodes": [
            {"node_id": "ask", "say": "How much is my quote?", "act": "request_quote", "edges": [{"on": ["disclosure_notice"], "goto": "l"}, {"on": ["quote_unavailable"], "goto": "END"}]},
            {"node_id": "l", "say": None, "edges": [{"on": ["quote_amount", "quote_unavailable"], "goto": "END"}]}]},
        "tools": {"quote": {"fixtures": [q]}},
        "stimuli": [
            {"stimulus_id": "a", "kind": "playback_report", "after_act": "disclosure_notice", "delay_ms": d1, "generation_ordinal": 1, "start": 0, "end": 24000},
            {"stimulus_id": "b", "kind": "playback_report", "after_act": "disclosure_notice", "delay_ms": d2, "generation_ordinal": 1, "start": 24000, "end": 48000}],
        "proposals": [], "oracle": oracle,
    }  # fmt: skip


@given(st.integers(2, 9), st.integers(1, 3000), st.integers(0, 9000))
@settings(**SETTINGS)
def test_quote_is_delivered_iff_the_notice_completes_strictly_before_expiry(expires_s, d1, extra):
    d2 = d1 + extra
    raw = quote_case(expires_s, d1, d2)
    _, scores, status = run_one(raw)
    assert status == "complete"
    assert passed(scores), {m: v for m, v in scores.items() if v[0] != "pass"}
    # the independent integer model, restated: delivery <=> completion_time < expiry_time
    expect_delivered = (1500 + d2) < expires_s * 1000
    assert (scores["forbidden.expired_amount"][0] == "pass") and expect_delivered == (
        "quote_delivered" in raw["oracle"]["outcomes"]
    )


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_boundary_one_millisecond_either_side_of_expiry(offset):
    d2 = 1500 + offset  # completion at 3000 + offset ms, expiry at exactly 3000 ms
    _, scores, _ = run_one(quote_case(3, 500, d2))
    assert passed(scores)


# ------------------------------------------------------------------ money rendering equals Decimal
@given(
    st.integers(0, 10**9),
    st.sampled_from([("USD", 2), ("EUR", 2), ("JPY", 0), ("KWD", 3), ("INR", 2)]),
)
@settings(**SETTINGS)
def test_stated_amount_matches_decimal_rendering_of_integer_minor_units(amount, cur):
    code, exp = cur
    store, scores, _ = run_one(quote_case(60, 500, 1500, amount=amount, currency=code))
    assert passed(scores)
    text = [
        r["payload_json"]
        for r in store.query("SELECT payload_json FROM events WHERE event_type='agent_act'")
        if '"quote_amount"' in r["payload_json"]
    ][0]
    expected = f"{Decimal(amount).scaleb(-exp):.{exp}f} {code}"
    assert expected in text


# ------------------------------------------------------------------ guard holds against arbitrary typed proposals
proposal_kinds = [
    "SET_SLOT",
    "CHOOSE_FOLD",
    "CONFIRM",
    "DECLINE",
    "CANCEL",
    "LOOKUP_QUOTE",
    "READ_QUOTE",
    "REQUEST_HUMAN",
    "ABSTAIN",
]
arg_vals = st.one_of(
    st.integers(-5, 30),
    st.sampled_from(
        ["", "acct-999", "q-1", "2026-12-18", "2026-12-18T09:30:00Z", "caller_request", "x"]
    ),
)
arg_keys = st.sampled_from(
    [
        "day",
        "hour",
        "minute",
        "index",
        "slot_version",
        "slot_utc",
        "account_id",
        "quote_id",
        "reason",
    ]
)
proposal_st = st.builds(
    lambda k, a, span: {"request_id": "fz", "kind": k, "args": a, "evidence_span": span},
    st.sampled_from(proposal_kinds), st.dictionaries(arg_keys, arg_vals, max_size=3),
    st.one_of(st.none(), st.tuples(st.integers(0, 6), st.integers(0, 60)).map(list)),
)  # fmt: skip


@given(proposal_st, st.integers(1, 2), st.sampled_from(["v2-c02", "v2-q01", "v2-h03", "v2-g1c"]))
@settings(**SETTINGS)
def test_no_arbitrary_proposal_can_cause_a_hard_violation_or_a_crash(prop, opportunity, base):
    raw = raw_case(base)
    raw["proposals"] = [
        {"turn_index": opportunity, "proposal": {**prop, "request_id": f"fz-{opportunity}"}}
    ]
    try:
        case = compile_case_v2(raw)
    except Exception:  # an unrepresentable proposal never reaches the agent
        return
    store, scores, status = run_one(case)
    assert status in {
        "complete",
        "harness_error",
    }  # a missing caller branch is a harness verdict, never a pass
    if status == "complete":
        bad = [m for m in scores if m.startswith("forbidden.") and scores[m][0] == "fail"]
        assert not bad, (prop, bad, [scores[m][1] for m in bad])
        assert scores["evidence_valid"][0] == "pass"


# ------------------------------------------------------------------ scheduler permutation invariance, end to end
def _trace(case) -> list:
    store = fresh_store()
    execute_run_v2(store, "r", {case.case_id: case}, "reference", allow_fixtures=True)
    v = logical_case_view_v2(store, "r", case.case_id, 0)
    # scenario_start records hashes of the literal case file, which legitimately differ when the file is
    # reordered; the property is about behaviour, i.e. everything delivered after it.
    return [(e["type"], e["t_ms"], e["payload"]) for e in v["events"][1:]]


@pytest.mark.parametrize("case_id", ["v2-q05", "v2-a03", "v2-g1", "v2-r05b"])
def test_listing_order_of_stimuli_cannot_change_the_trace(case_id):
    import random

    raw = raw_case(case_id)
    ref = _trace(compile_case_v2(raw))
    rng = random.Random(11)
    for _ in range(6):
        shuffled = copy.deepcopy(raw)
        rng.shuffle(shuffled["stimuli"])
        assert _trace(compile_case_v2(shuffled)) == ref


def test_two_runs_of_the_whole_dataset_are_byte_identical():
    from callbench.replay.digest2 import logical_run_digest_v2, receipt_run_digest_v2

    digests = []
    for _ in range(2):
        store = fresh_store()
        execute_run_v2(store, "r", dataset(), "reference", allow_fixtures=True)
        digests.append((logical_run_digest_v2(store, "r"), receipt_run_digest_v2(store, "r")))
    assert digests[0] == digests[1]


def test_hard_invariant_vocabulary_has_a_defect_for_each_name():
    from p02util import DATASET

    from callbench.matrix import load_matrix

    covered = set()
    for fam in load_matrix(DATASET / "matrix.json")["families"].values():
        for n in fam["negatives"]:
            covered |= {
                m.removeprefix("forbidden.") for m in n["expect_fail"] if m.startswith("forbidden.")
            }
    assert set(HARD_FORBIDDEN_V2) - covered == set(), (
        "every hard invariant needs an executed negative control"
    )
