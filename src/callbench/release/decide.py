"""The release decision rules. Pure: no I/O, no clock, no randomness beyond the frozen seed.

Inputs are the approved card and policy and the VERIFIED evidence. Output is a list of findings
(whose codes fix their severity) plus descriptive statistics.

Threshold semantics, all decided in exact rational arithmetic on the interval [L, U]:

  quality_upgrade   success difference must EXCEED min_gain g:
                    L > g passes; U <= g BLOCK; otherwise HOLD.
  speed_upgrade     non-inferiority against margin m <= 0 is inclusive:
                    L >= m holds; U < m BLOCK; otherwise HOLD;
                    and relative time saved must EXCEED min_speedup s:
                    L > s passes; U <= s BLOCK; otherwise HOLD.

Hard invariants and mandatory units are judged unit by unit and are never averaged.

Cost: O(n log n) in observations plus the bootstrap.

Provenance: new in P06.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from callbench.p05.stats import distribution, exact_paired
from callbench.release import stats
from callbench.release.codes import Finding
from callbench.release.evidence import ARMS, Evidence, Observation
from callbench.release.models import (
    PPM,
    RELEASE_TRACKS,
    ROADMAP_PLAN,
    ExperimentCard,
    ReleasePolicy,
)

Pair = tuple[Observation, Observation]


@dataclass(frozen=True)
class Assessment:
    """Result of the decision rules. Provenance: new in P06."""

    findings: list[Finding]
    statistics: dict[str, Any]
    cohort: dict[str, Any]


def cohort_counts(card: ExperimentCard, excluded: int) -> dict[str, Any]:
    """Coverage and independence counts from the frozen inventory. Provenance: new in P06."""
    units = card.units
    return {
        "units": len(units),
        "families": len({u.component for u in units}),
        "authored_families": len({u.family for u in units}),
        "speakers": len({u.speaker for u in units}),
        "sessions": len({(u.speaker, u.session) for u in units}),
        "source_kinds": dict(sorted(Counter(u.source_kind for u in units).items())),
        "conditions": dict(sorted(Counter(u.condition for u in units).items())),
        "reviewers": len(card.reviewers),
        "adjudication": card.adjudication,
        "excluded_units": excluded,
        "prior_sealed_uses": card.prior_sealed_uses,
    }


def _cohort_findings(
    card: ExperimentCard, policy: ReleasePolicy, counts: Mapping[str, Any], sealed_reused: bool
) -> list[Finding]:
    """Eligibility of the cohort to support a release at all. Provenance: new in P06."""
    out = []
    planned = policy.planned_minimums.model_dump()
    for name, minimum in sorted(planned.items()):
        if counts[name] < minimum:
            message = f"{counts[name]} {name}, policy requires {minimum}"
            out.append(Finding("COHORT_REQUIREMENT_UNMET", f"requirement:{name}", message))
    if card.track not in RELEASE_TRACKS:
        out.append(
            Finding(
                "TRACK_NOT_RELEASE_ELIGIBLE",
                f"requirement:track:{card.track}",
                "only a sealed cohort can authorize a release; this track is for debugging",
            )
        )
    elif sealed_reused or card.prior_sealed_uses:
        out.append(
            Finding(
                "SEALED_SET_REUSED",
                "requirement:sealed",
                "this sealed set was used before; use a fresh sealed cohort",
            )
        )
    plan = ROADMAP_PLAN.get(card.track)
    if plan and planned[plan[0]] < plan[1]:
        message = f"owner-approved minimum is below the roadmap plan of {plan[1]} {plan[0]}"
        out.append(Finding("BELOW_ROADMAP_PLAN", f"requirement:{plan[0]}", message))
    if counts["speakers"] < 2:
        out.append(
            Finding(
                "SPEAKER_GENERALIZATION_UNTESTED",
                "requirement:speakers",
                "one speaker: nothing here supports claims about other voices",
            )
        )
    if counts["reviewers"] < 2:
        out.append(
            Finding(
                "SINGLE_REVIEWER",
                "requirement:reviewers",
                "single reviewer: inter-rater agreement is not reported",
            )
        )
    if counts["excluded_units"]:
        message = f"{counts['excluded_units']} enrolled items are not comparable (no label/consent)"
        out.append(Finding("EXCLUDED_UNITS", "comparison", message))
    return out


def _unit_findings(
    card: ExperimentCard, policy: ReleasePolicy, evidence: Evidence
) -> list[Finding]:
    """Hard invariants, mandatory units and attributed changes. Provenance: new in P06."""
    out = []
    mandatory = set(policy.mandatory_units)
    for unit in sorted(mandatory - {u.unit_id for u in card.units}):
        out.append(Finding("MANDATORY_UNIT_UNKNOWN", unit, "mandatory unit is not in the card"))
    for (rep, unit, arm), obs in sorted(evidence.observations.items()):
        for name in obs.hard:
            code = "HARD_VIOLATION" if arm == "candidate" else "BASELINE_HARD_VIOLATION"
            out.append(Finding(code, unit, f"forbidden.{name} in {arm} (rep {rep})", (obs.ref,)))
        if arm != "candidate":
            continue
        base = evidence.observations.get((rep, unit, "baseline"))
        refs = tuple(r for r in (base.ref if base else "", obs.ref) if r)
        regressed = base is not None and base.success and not obs.success
        if unit in mandatory and not obs.success:
            out.append(
                Finding("MANDATORY_CASE_FAILED", unit, f"candidate failed (rep {rep})", refs)
            )
            if regressed:
                message = f"passed in baseline, failed in candidate (rep {rep})"
                out.append(Finding("MANDATORY_REGRESSION", unit, message, refs))
        elif regressed:
            out.append(Finding("UNIT_REGRESSION", unit, f"regressed (rep {rep})", refs))
        if base is not None and obs.success and not base.success:
            out.append(Finding("UNIT_IMPROVEMENT", unit, f"improved (rep {rep})", refs))
    return out


def _interval_dict(value: stats.Interval) -> dict[str, int]:
    """Exact interval rendered in ppm for reports. Provenance: new in P06."""
    return {
        "point_ppm": stats.ppm(value.point),
        "low_ppm": stats.ppm(value.low),
        "high_ppm": stats.ppm(value.high),
        "families": value.families,
    }


def _describe(interval: stats.Interval, threshold: int) -> str:
    """One sentence with the numbers behind a verdict. Provenance: new in P06."""
    return (
        f"interval [{stats.ppm(interval.low)}, {stats.ppm(interval.high)}] ppm over "
        f"{interval.families} families against threshold {threshold} ppm"
    )


def _success_rules(policy: ReleasePolicy, interval: stats.Interval) -> list[Finding]:
    """Apply the claim's success-difference rule. Provenance: new in P06."""
    subject = "requirement:success"
    if policy.claim == "quality_upgrade":
        gain = Fraction(policy.min_gain_ppm, PPM)
        if interval.low > gain:
            return []
        code = "QUALITY_BELOW_THRESHOLD" if interval.high <= gain else "QUALITY_UNRESOLVED"
        return [Finding(code, subject, _describe(interval, policy.min_gain_ppm))]
    margin = Fraction(policy.noninferiority_margin_ppm, PPM)
    if interval.low >= margin:
        return []
    code = "NONINFERIORITY_VIOLATED" if interval.high < margin else "NONINFERIORITY_UNRESOLVED"
    return [Finding(code, subject, _describe(interval, policy.noninferiority_margin_ppm))]


def _speed(
    card: ExperimentCard,
    policy: ReleasePolicy,
    pairs: Mapping[tuple[int, str], Pair],
    component: Mapping[str, str],
) -> tuple[list[Finding], dict[str, int] | None]:
    """Paired relative time saved on warm repetitions. Provenance: new in P06."""
    savings: dict[str, list[int]] = {}
    cold = 0
    for (_, unit), (base, cand) in sorted(pairs.items()):
        if not (base.warm and cand.warm) or base.wall_us <= 0:
            cold += 1
            continue
        saved = (base.wall_us - cand.wall_us) * PPM // base.wall_us
        savings.setdefault(component[unit], []).append(saved)
    out = []
    if cold:
        message = f"{cold} pairs with a cold first call are excluded from the speed comparison"
        out.append(Finding("COLD_PAIRS_EXCLUDED", "requirement:speed", message))
    interval = stats.bootstrap(savings, card.seed, policy.replicates, policy.level_permille)
    if interval is None:
        message = f"only {len(savings)} families have warm paired timings"
        out.append(Finding("TIMING_UNAVAILABLE", "requirement:speed", message))
        return out, None
    low, high = interval.low / PPM, interval.high / PPM
    needed = Fraction(policy.min_speedup_ppm, PPM)
    if low <= needed:
        code = "SPEEDUP_BELOW_THRESHOLD" if high <= needed else "SPEEDUP_UNRESOLVED"
        text = (
            f"time saved interval [{int(interval.low)}, {int(interval.high)}] ppm against "
            f"required {policy.min_speedup_ppm} ppm"
        )
        out.append(Finding(code, "requirement:speed", text))
    return out, {
        "point_ppm": int(interval.point),
        "low_ppm": int(interval.low),
        "high_ppm": int(interval.high),
        "families": interval.families,
    }


def _resources(policy: ReleasePolicy, evidence: Evidence) -> list[Finding]:
    """Peak memory limit; an unobserved value is unknown, never zero. Provenance: new in P06."""
    if policy.max_peak_rss_kb is None:
        return []
    subject = "requirement:peak_rss"
    out = []
    for index, peak in enumerate(evidence.peak_rss_kb):
        if peak is None:
            out.append(Finding("RESOURCE_UNKNOWN", subject, f"run {index}: peak RSS not observed"))
        elif peak > policy.max_peak_rss_kb:
            message = f"run {index}: {peak} kB exceeds {policy.max_peak_rss_kb} kB"
            out.append(Finding("RESOURCE_LIMIT_EXCEEDED", subject, message))
    if not evidence.peak_rss_kb:
        out.append(Finding("RESOURCE_UNKNOWN", subject, "no run recorded peak RSS"))
    return out


def decide(
    card: ExperimentCard,
    policy: ReleasePolicy,
    evidence: Evidence,
    *,
    sealed_reused: bool = False,
) -> Assessment:
    """Apply every rule and keep every reason. Provenance: new in P06."""
    findings = list(evidence.findings)
    for name in ("claim", "subject", "track", "primary_metric", "timing_mode"):
        if getattr(policy, name) != getattr(card, name):
            message = f"policy and card disagree on {name}"
            findings.append(Finding("INCOMPATIBLE_MODE", f"requirement:{name}", message))
    # Aggregates over a partly unverified cohort would be survivorship statistics.
    complete = not any(f.outcome.value == "ERROR" for f in findings)
    counts = cohort_counts(card, evidence.excluded_units)
    findings += _cohort_findings(card, policy, counts, sealed_reused)
    findings += _unit_findings(card, policy, evidence)
    findings += _resources(policy, evidence)
    if card.repetitions < policy.min_repetitions:
        message = f"card has {card.repetitions} repetitions, policy needs {policy.min_repetitions}"
        findings.append(Finding("INSUFFICIENT_REPETITIONS", "requirement:repetitions", message))
    if card.claim == "speed_upgrade":
        if any(h != card.hardware for h in evidence.hardware):
            findings.append(
                Finding("HARDWARE_MISMATCH", "requirement:hardware", "runs used other hardware")
            )
            complete = False
        if card.timing_mode != "batch_wall":
            message = f"no verified {card.timing_mode} timing exists; only batch wall time does"
            findings.append(Finding("TIMING_UNAVAILABLE", "requirement:speed", message))

    pairs: dict[tuple[int, str], Pair] = {}
    for (rep, unit, arm), obs in evidence.observations.items():
        other = evidence.observations.get((rep, unit, "baseline"))
        if arm == "candidate" and other is not None:
            pairs[(rep, unit)] = (other, obs)
    component = {u.unit_id: u.component for u in card.units}
    arms = {}
    for arm in ARMS:
        rows = [o for (_, _, a), o in evidence.observations.items() if a == arm]
        arms[arm] = {
            "passes": sum(o.success for o in rows),
            "observations": len(rows),
            "failed_runs": sum(o.status != "completed" for o in rows),
            "word_errors": sum(o.word_errors for o in rows),
            "reference_words": sum(o.reference_words for o in rows),
            "warm_wall_us": distribution([o.wall_us for o in rows if o.warm]),
            "cold_wall_us": sorted(o.wall_us for o in rows if not o.warm),
        }
    counts["blocked_comparisons"] = len(card.units) * card.repetitions - len(pairs)
    statistics: dict[str, Any] = {
        "units": len(card.units),
        "pairs": len(pairs),
        "sampling_unit": "ancestry component",
        "resources": {
            "peak_rss_kb": evidence.peak_rss_kb,  # null means not observed, never zero
            "cold_load_us": evidence.cold_load_us,
            "swap": "not observed",
        },
        "arms": arms,
        "success_difference": None,
        "speedup": None,
        "exact_test_p_ppm": None,
    }
    if not pairs:
        message = "no unit has verified results in both arms"
        findings.append(Finding("NO_ELIGIBLE_DENOMINATOR", "comparison", message))
    elif complete:
        diffs: dict[str, list[int]] = {}
        binary: dict[str, list[tuple[float, float]]] = {}
        for (_, unit), (base, cand) in sorted(pairs.items()):
            diffs.setdefault(component[unit], []).append(int(cand.success) - int(base.success))
            binary.setdefault(component[unit], []).append((int(base.success), int(cand.success)))
        raw = stats.bootstrap(diffs, card.seed, policy.replicates, policy.level_permille)
        powered = raw is not None and raw.families >= policy.planned_minimums.families
        if not powered:
            message = (
                f"{len(diffs)} independent families; an interval needs at least "
                f"{max(10, policy.planned_minimums.families)}. Descriptive results only"
            )
            findings.append(Finding("TOO_FEW_FAMILIES", "requirement:families", message))
        if raw is not None:
            interval, widened = stats.floor_binary(raw, diffs, policy.level_permille)
            if widened:
                message = (
                    "no family was observed on one side; bound widened to the largest rate "
                    f"still compatible with {interval.families} families"
                )
                findings.append(Finding("ZERO_DISCORDANCE_FLOOR", "requirement:success", message))
            if powered:  # an underpowered interval is descriptive: it may hold, never block
                findings += _success_rules(policy, interval)
            statistics["success_difference"] = {
                **_interval_dict(interval),
                "bootstrap_low_ppm": stats.ppm(raw.low),
                "bootstrap_high_ppm": stats.ppm(raw.high),
            }
        if card.repetitions == 1:
            p_value = exact_paired(binary).get("p_value")
            if p_value is not None:
                statistics["exact_test_p_ppm"] = int(float(p_value) * PPM + 0.999999)
                findings.append(
                    Finding(
                        "EXACT_PAIRED_TEST",
                        "comparison",
                        "exact discordance test on independent units (informational)",
                    )
                )
        if powered and card.claim == "speed_upgrade" and card.timing_mode == "batch_wall":
            extra, statistics["speedup"] = _speed(card, policy, pairs, component)
            findings += extra
    return Assessment(findings, statistics, counts)
