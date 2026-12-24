"""The pure decision rules: exact boundaries, independence, priorities and resources."""

from __future__ import annotations

import itertools
import json
from fractions import Fraction
from typing import Any

import pytest

from callbench.p05 import stats as p05_stats
from callbench.release import stats
from callbench.release.codes import CODES, Finding, exit_code, ordered, verdict
from callbench.release.decide import decide
from callbench.release.evidence import Evidence, Observation
from callbench.release.models import (
    ExperimentCard,
    Hardware,
    ReleasePolicy,
    Unit,
    units_digest,
)

HW = Hardware(machine="x86_64", cpu="cpu", cpus=4, affinity=4, mem_total="8 kB")
ARM = {"model": "base.en", "digest": "a" * 64, "engine_kind": "faster-whisper"}
OTHER = {"model": "tiny.en", "digest": "b" * 64, "engine_kind": "faster-whisper"}


def make_card(n: int = 40, *, component: Any = None, **changes: Any) -> ExperimentCard:
    units = [
        Unit(
            unit_id=f"u{i:03d}",
            family=f"f{i:03d}",
            component=component(i) if component else f"f{i:03d}",
            split="sealed",
            label_sha256="1" * 64,
            audio_sha256="2" * 64,
            speaker="spk",
            session="s",
            source_id=f"s{i}",
            source_kind="synthetic",
            condition="clean",
        )
        for i in range(n)
    ]
    body = {
        "format": "cb-card-1",
        "card_id": "c",
        "owner": "o",
        "question": "q",
        "claim": "quality_upgrade",
        "subject": "asr",
        "track": "sealed",
        "changed_factor": "asr_model",
        "primary_metric": "asr_item_pass",
        "expected_failure_modes": ["x"],
        "budget_rationale": "r",
        "stop_rule": "s",
        "seed": 7,
        "repetitions": 1,
        "timing_mode": "batch_wall",
        "arms": {"baseline": ARM, "candidate": OTHER},
        "units": [u.model_dump(mode="json") for u in units],
        "dataset_sha256": units_digest(units),
        "split_manifest_sha256": "3" * 64,
        "enrollment_sha256": "4" * 64,
        "fingerprints": {"scorer": "5" * 64, "tools": "6" * 64, "prompts": "7" * 64},
        "frozen": {},
        "runtime": {"python": "3"},
        "hardware": HW.model_dump(),
        "reviewers": ["a", "b"],
        "adjudication": "adjudicated",
        "prior_sealed_uses": 0,
    }
    return ExperimentCard.model_validate_json(json.dumps({**body, **changes}))


def make_policy(families: int = 10, **changes: Any) -> ReleasePolicy:
    body = {
        "format": "cb-release-policy-1",
        "policy_version": "1",
        "owner": "o",
        "claim": "quality_upgrade",
        "subject": "asr",
        "track": "sealed",
        "primary_metric": "asr_item_pass",
        "min_gain_ppm": 0,
        "noninferiority_margin_ppm": -100_000,
        "min_speedup_ppm": 100_000,
        "level_permille": 950,
        "replicates": 2000,
        "min_repetitions": 1,
        "timing_mode": "batch_wall",
        "mandatory_units": [],
        "budget_rationale": "r",
        "planned_minimums": {
            "families": families,
            "units": 1,
            "speakers": 1,
            "sessions": 1,
            "reviewers": 1,
        },
    }
    return ReleasePolicy.model_validate_json(json.dumps({**body, **changes}))


def make_evidence(
    base: list[int], cand: list[int], *, times: list[tuple[int, int]] | None = None, **kw: Any
) -> Evidence:
    ev = Evidence(hardware=[kw.pop("hardware", HW)], peak_rss_kb=[kw.pop("peak", 1000)])
    for i, (b, c) in enumerate(zip(base, cand, strict=True)):
        tb, tc = times[i] if times else (1000, 1000)
        unit = f"u{i:03d}"
        ev.observations[(0, unit, "baseline")] = Observation(bool(b), tb, True, "completed", "b")
        ev.observations[(0, unit, "candidate")] = Observation(
            bool(c), tc, True, "completed", "c", hard=kw.get("hard", {}).get(i, ())
        )
    return ev


def gating(assessment: Any) -> set[str]:
    return {f.code for f in assessment.findings if f.outcome.value != "INFO"}


# 16 improve, 2 regress, 22 unchanged: both sides observed, so the raw bootstrap applies.
BASE = [0] * 16 + [1] * 2 + [1] * 11 + [0] * 11
CAND = [1] * 16 + [0] * 2 + [1] * 11 + [0] * 11


def raw_bounds() -> tuple[int, int]:
    result = decide(make_card(), make_policy(), make_evidence(BASE, CAND))
    block = result.statistics["success_difference"]
    assert (block["low_ppm"], block["high_ppm"]) == (
        block["bootstrap_low_ppm"],
        block["bootstrap_high_ppm"],
    )
    return block["low_ppm"], block["high_ppm"]


def test_quality_threshold_equality_is_exact() -> None:
    low, high = raw_bounds()
    assert low % 25_000 == 0 and high % 25_000 == 0 and 0 < low < high  # k/40 exactly

    def at(gain: int) -> set[str]:
        policy = make_policy(min_gain_ppm=gain)
        return gating(decide(make_card(), policy, make_evidence(BASE, CAND)))

    assert at(low - 1) == set()
    assert at(low) == {"QUALITY_UNRESOLVED"}  # must EXCEED
    assert at(high - 1) == {"QUALITY_UNRESOLVED"}
    assert at(high) == {"QUALITY_BELOW_THRESHOLD"}


def test_noninferiority_equality_is_inclusive() -> None:
    low, high = raw_bounds()
    # Swapping the arms negates the interval: a real, observed degradation [-high, -low].
    evidence = make_evidence(CAND, BASE)
    card = make_card(claim="speed_upgrade")

    def at(margin: int) -> set[str]:
        policy = make_policy(
            claim="speed_upgrade", noninferiority_margin_ppm=margin, min_speedup_ppm=0
        )
        found = gating(decide(card, policy, evidence))
        return {c for c in found if c.startswith("NONINF")}

    mirrored = decide(card, make_policy(claim="speed_upgrade"), evidence).statistics[
        "success_difference"
    ]
    lo, hi = mirrored["low_ppm"], mirrored["high_ppm"]
    assert at(lo) == set()  # L >= m holds
    assert at(lo + 1) == {"NONINFERIORITY_UNRESOLVED"}
    assert at(hi) == {"NONINFERIORITY_UNRESOLVED"}
    assert hi < 0 and at(hi + 1) == {"NONINFERIORITY_VIOLATED"}


def test_ties_cannot_prove_a_tight_margin() -> None:
    """A percentile bootstrap says [0, 0]; 40 families cannot exclude a 1 % drop."""
    evidence = make_evidence([1] * 40, [1] * 40, times=[(1000, 500)] * 40)
    policy = make_policy(claim="speed_upgrade", noninferiority_margin_ppm=-10_000)
    result = decide(make_card(claim="speed_upgrade"), policy, evidence)
    block = result.statistics["success_difference"]
    assert block["bootstrap_low_ppm"] == 0 and block["low_ppm"] < -80_000
    assert gating(result) == {"NONINFERIORITY_UNRESOLVED"}
    loose = make_policy(claim="speed_upgrade", noninferiority_margin_ppm=-100_000)
    assert gating(decide(make_card(claim="speed_upgrade"), loose, evidence)) == set()


@pytest.mark.parametrize(
    ("gain", "expected"), [(50_000, "QUALITY_UNRESOLVED"), (100_000, "QUALITY_BELOW_THRESHOLD")]
)
def test_all_ties_for_a_quality_claim(gain: int, expected: str) -> None:
    evidence = make_evidence([1] * 40, [1] * 40)
    result = decide(make_card(), make_policy(min_gain_ppm=gain), evidence)
    assert gating(result) == {expected}


def test_clean_sweep_passes_despite_the_floor() -> None:
    result = decide(
        make_card(), make_policy(min_gain_ppm=50_000), make_evidence([0] * 40, [1] * 40)
    )
    assert verdict(result.findings) == "PASS"
    assert result.statistics["success_difference"]["low_ppm"] > 900_000


def test_dependent_variants_do_not_buy_independence() -> None:
    card = make_card(40, component=lambda i: f"c{i % 8}")  # 40 utterances, 8 ancestries
    result = decide(card, make_policy(), make_evidence([0] * 40, [1] * 40))
    assert result.cohort["units"] == 40 and result.cohort["families"] == 8
    assert gating(result) == {"TOO_FEW_FAMILIES", "COHORT_REQUIREMENT_UNMET"}
    assert result.statistics["success_difference"] is None
    assert result.statistics["arms"]["candidate"]["passes"] == 40  # descriptive results remain


def test_underpowered_cohort_holds_but_never_blocks_on_aggregate() -> None:
    result = decide(make_card(20), make_policy(families=40), make_evidence([1] * 20, [0] * 20))
    assert verdict(result.findings) == "HOLD"
    assert result.statistics["success_difference"]["families"] == 20


def test_hard_violation_is_never_averaged() -> None:
    evidence = make_evidence([0] * 40, [1] * 40, hard={3: ("duplicate_commit",)})
    result = decide(make_card(), make_policy(), evidence)
    assert verdict(result.findings) == "BLOCK" and gating(result) == {"HARD_VIOLATION"}


def test_no_eligible_denominator_is_never_a_pass() -> None:
    result = decide(make_card(), make_policy(), Evidence())
    assert verdict(result.findings) == "HOLD"
    assert "NO_ELIGIBLE_DENOMINATOR" in gating(result)
    assert result.statistics["success_difference"] is None


def test_unknown_mandatory_unit_is_an_error() -> None:
    result = decide(
        make_card(), make_policy(mandatory_units=["nope"]), make_evidence([0] * 40, [1] * 40)
    )
    assert verdict(result.findings) == "ERROR"


@pytest.mark.parametrize(
    ("peak", "limit", "expected"),
    [
        (None, 2000, {"RESOURCE_UNKNOWN"}),
        (2001, 2000, {"RESOURCE_LIMIT_EXCEEDED"}),
        (2000, 2000, set()),
        (None, None, set()),
    ],
)
def test_peak_memory_unknown_is_not_zero(
    peak: int | None, limit: int | None, expected: set[str]
) -> None:
    evidence = make_evidence([0] * 40, [1] * 40, peak=peak)
    result = decide(make_card(), make_policy(max_peak_rss_kb=limit), evidence)
    assert gating(result) == expected


# ---------------------------------------------------------------- speed
def speed(times: list[tuple[int, int]], **kw: Any) -> set[str]:
    policy = make_policy(claim="speed_upgrade", **kw.pop("policy", {}))
    evidence = make_evidence([1] * 40, [1] * 40, times=times, **kw)
    return gating(decide(make_card(claim="speed_upgrade"), policy, evidence))


def test_speed_claim() -> None:
    assert speed([(1000, 500)] * 40) == set()
    assert speed([(1000, 990)] * 40) == {"SPEEDUP_BELOW_THRESHOLD"}
    assert speed([(1000, 900)] * 40) == {"SPEEDUP_BELOW_THRESHOLD"}  # equality does not exceed
    assert speed([(1000, 100 if i % 2 else 1700) for i in range(40)]) == {"SPEEDUP_UNRESOLVED"}


def test_speed_needs_the_same_hardware_and_an_existing_timing_mode() -> None:
    other = HW.model_copy(update={"cpu": "another"})
    assert "HARDWARE_MISMATCH" in speed([(1000, 500)] * 40, hardware=other)
    paced = make_card(claim="speed_upgrade", timing_mode="paced_turn")
    policy = make_policy(claim="speed_upgrade", timing_mode="paced_turn")
    evidence = make_evidence([1] * 40, [1] * 40)
    assert "TIMING_UNAVAILABLE" in gating(decide(paced, policy, evidence))


def test_cold_calls_are_excluded_and_disclosed() -> None:
    evidence = make_evidence([1] * 40, [1] * 40, times=[(1000, 500)] * 40)
    first = evidence.observations[(0, "u000", "candidate")]
    cold = Observation(first.success, 99_999, False, "completed", "c")
    evidence.observations[(0, "u000", "candidate")] = cold
    result = decide(make_card(claim="speed_upgrade"), make_policy(claim="speed_upgrade"), evidence)
    assert any(f.code == "COLD_PAIRS_EXCLUDED" for f in result.findings)
    assert result.statistics["speedup"]["point_ppm"] == 500_000
    assert result.statistics["arms"]["candidate"]["cold_wall_us"] == [99_999]


# ---------------------------------------------------------------- statistics and priority
def test_exact_bootstrap_matches_p05() -> None:
    values = {f"f{i:02d}": [1, -1, 1][: 1 + i % 3] for i in range(17)}
    pairs = {k: [(0.0, float(x)) if x > 0 else (1.0, 0.0) for x in v] for k, v in values.items()}
    exact = stats.bootstrap(values, 5, 2000, 950)
    floats = p05_stats.bootstrap(pairs, 5, replicates=2000, level=950)
    assert exact is not None
    assert float(exact.low) == pytest.approx(floats["low"])
    assert float(exact.high) == pytest.approx(floats["high"])
    assert stats.bootstrap({"a": [1]}, 5, 2000, 950) is None


@pytest.mark.parametrize("families", [10, 40, 368, 369])
def test_unseen_rate_is_a_tight_upper_bound(families: int) -> None:
    bound = stats.unseen_rate(families, 950)
    alpha = Fraction(1, 40)
    assert (1 - bound) ** families <= alpha < (1 - bound + Fraction(1, 10**9)) ** families


ONE_OF = {
    "ERROR": "EVIDENCE_MISSING",
    "BLOCK": "HARD_VIOLATION",
    "HOLD": "TOO_FEW_FAMILIES",
    "INFO": "SINGLE_REVIEWER",
}


@pytest.mark.parametrize(
    "present",
    [c for n in range(5) for c in itertools.combinations(ONE_OF, n)],
    ids=lambda c: "+".join(c) or "none",
)
def test_priority_over_every_combination(present: tuple[str, ...]) -> None:
    findings = [Finding(ONE_OF[o], "u", "m") for o in present]
    expected = next((o for o in ("ERROR", "BLOCK", "HOLD") if o in present), "PASS")
    assert verdict(findings) == expected
    assert exit_code(findings) == {"PASS": 0, "BLOCK": 1, "ERROR": 2, "HOLD": 3}[expected]
    assert len(ordered(findings + findings)) == len(findings)  # every reason kept once


def test_reason_codes_are_closed_and_stable() -> None:
    assert len(CODES) == len(set(CODES)) and set(CODES.values()) == {
        "ERROR",
        "BLOCK",
        "HOLD",
        "INFO",
    }
    with pytest.raises(ValueError, match="undeclared"):
        Finding("NOT_A_CODE", "u", "m")
