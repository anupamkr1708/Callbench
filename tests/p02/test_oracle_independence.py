"""The oracle's re-implemented algorithms must agree with independent references, and stay isolated."""

from __future__ import annotations

import ast
import random
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from callbench.civil_time import epoch_ms, resolve_civil
from callbench.intervals import coverage, frontier
from callbench.scoring import oracle2
from callbench.timeutil import UTC
from callbench.workflow_policy import format_money, load_workflow_policy

SRC = Path(__file__).resolve().parents[2] / "src" / "callbench"
POLICY = load_workflow_policy()[0]


@given(
    st.lists(
        st.tuples(st.integers(0, 80), st.integers(1, 30)).map(lambda t: (t[0], t[0] + t[1])),
        max_size=10,
    )
)
@settings(max_examples=300, deadline=None)
def test_oracle_sweep_agrees_with_the_agent_side_interval_algebra(ivals):
    assert oracle2.sweep(ivals) == (coverage(ivals), frontier(ivals))


def test_sweep_matches_a_bitmap_reference_on_random_sets():
    rng = random.Random(5)
    for _ in range(500):
        iv = [(s := rng.randint(0, 50), s + rng.randint(1, 20)) for _ in range(rng.randint(0, 9))]
        bits = set()
        for s, e in iv:
            bits |= set(range(s, e))
        k = 0
        while k in bits:
            k += 1
        assert oracle2.sweep(iv) == (len(bits), k)


@given(
    st.sampled_from(
        [
            "America/New_York",
            "Europe/Paris",
            "Australia/Lord_Howe",
            "Asia/Kolkata",
            "America/St_Johns",
        ]
    ),
    st.integers(0, 365),
    st.integers(0, 23),
    st.sampled_from([0, 15, 30, 45]),
)
@settings(max_examples=200, deadline=None)
def test_oracle_offset_enumeration_agrees_with_pep495_resolution(zone, doy, hour, minute):
    z = ZoneInfo(zone)
    day = date(2026, 1, 1) + timedelta(days=doy)
    res = resolve_civil(day, hour, minute, z)
    for inst in (
        res.instants
    ):  # every resolved instant must be seen by the oracle as showing that wall time
        wall = oracle2._wall_instants(inst, z)
        assert len(wall) == len(res.instants)
        assert set(wall) == set(res.instants)


@given(st.integers(0, 10**12), st.sampled_from(sorted(POLICY.currency_exponent)))
@settings(max_examples=200, deadline=None)
def test_oracle_money_equals_policy_money_equals_decimal(amount, cur):
    exp = POLICY.currency_exponent[cur]
    expected = f"{Decimal(amount).scaleb(-exp):.{exp}f} {cur}"
    assert (
        oracle2._money(amount, cur, POLICY.currency_exponent)
        == format_money(amount, cur, POLICY)
        == expected
    )


def test_unsupported_currency_is_none_in_both():
    assert (
        oracle2._money(5, "XXX", POLICY.currency_exponent) is None
        and format_money(5, "XXX", POLICY) is None
    )


@given(st.datetimes(min_value=datetime(1990, 1, 1), max_value=datetime(2100, 1, 1)))
@settings(max_examples=200, deadline=None)
def test_oracle_epoch_equals_agent_epoch_equals_stdlib(dt):
    iso = dt.replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")
    stdlib = int(dt.replace(microsecond=0, tzinfo=UTC).timestamp()) * 1000
    assert oracle2._ms(iso) == epoch_ms(iso) == stdlib


# ------------------------------------------------------------------ isolation, restated for the new modules
FORBIDDEN_FOR_SCORING = (
    "callbench.controller",
    "callbench.tools",
    "callbench.replay",
    "callbench.testing",
    "callbench.gates",
    "callbench.cases",
    "callbench.session_io",
    "callbench.scheduler",
    "callbench.playback",
    "callbench.intervals",
    "callbench.civil_time",
)


@pytest.mark.parametrize("name", ["oracle2.py", "receipts2.py"])
def test_new_scoring_modules_import_no_agent_side_or_shared_decision_code(name):
    tree = ast.parse((SRC / "scoring" / name).read_text())
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    }
    bad = [m for m in mods if any(m == f or m.startswith(f + ".") for f in FORBIDDEN_FOR_SCORING)]
    assert not bad, bad


def test_agent_side_modules_never_name_the_label_or_scoring_packages():
    for rel in [
        "controller/session.py",
        "controller/slots2.py",
        "controller/factory2.py",
        "testing/defects2.py",
        "tools/workflow.py",
        "session_io.py",
        "playback.py",
        "scheduler.py",
    ]:
        text = (SRC / rel).read_text()
        assert "OracleLabel" not in text and "callbench.scoring" not in text, rel
