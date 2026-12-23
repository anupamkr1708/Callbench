"""Paired estimates with family-clustered uncertainty.

ESTIMAND. The mean, over families, of each family's mean paired difference (candidate - baseline).
Every family weighs the same however many variants it has; the case-weighted difference is
reported beside it. Variants and repeats inside a family are NOT independent samples.

INTERVAL. Percentile bootstrap resampling FAMILIES with replacement; both arms and all variants of
a family move together. With B replicates and level L (per mille) the bounds are the order
statistics k and B-1-k, k = B*(1000-L)//2000, so swapping the arms mirrors the interval exactly.
With fewer than ``MIN_FAMILIES`` families no interval is reported.

Cost: O(B*F) time, O(B) space for F families.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from math import comb
from typing import Any

from callbench.p05.journal import P05Error

MIN_FAMILIES = 10
REPLICATES = 10_000
LEVEL_PERMILLE = 950
Pairs = Mapping[str, Sequence[tuple[float, float]]]  # family -> [(baseline, candidate), ...]


def family_effect(pairs: Pairs) -> float | None:
    means = [sum(c - b for b, c in v) / len(v) for v in pairs.values() if v]
    return sum(means) / len(means) if means else None


def bootstrap(
    pairs: Pairs, seed: int, *, replicates: int = REPLICATES, level: int = LEVEL_PERMILLE
) -> dict[str, Any]:
    if replicates < 100 or not 500 <= level < 1000:
        raise P05Error("need at least 100 replicates and a level between 500 and 999 per mille")
    means = [sum(c - b for b, c in pairs[f]) / len(pairs[f]) for f in sorted(pairs) if pairs[f]]
    base: dict[str, Any] = {
        "method": "family-cluster percentile bootstrap",
        "families": len(means),
        "seed": seed,
        "replicates": replicates,
        "level_permille": level,
    }
    if len(means) < MIN_FAMILIES:
        return {**base, "low": None, "high": None, "reason": f"fewer than {MIN_FAMILIES} families"}
    rng = random.Random(seed)
    n = len(means)
    draws = sorted(sum(means[rng.randrange(n)] for _ in range(n)) / n for _ in range(replicates))
    k = replicates * (1000 - level) // 2000
    return {**base, "low": draws[k], "high": draws[replicates - 1 - k], "reason": None}


def exact_paired(pairs: Pairs) -> dict[str, Any]:
    """Two-sided exact test on discordant binary pairs; only valid with one unit per family."""
    if any(len(v) > 1 for v in pairs.values()):
        return {"p_value": None, "reason": "families contain several units; not independent"}
    flat = [v[0] for v in pairs.values() if v]
    if any(x not in (0, 1) for pair in flat for x in pair):
        return {"p_value": None, "reason": "outcomes are not binary"}
    up = sum(b == 0 and c == 1 for b, c in flat)
    down = sum(b == 1 and c == 0 for b, c in flat)
    n = up + down
    if n == 0:
        return {"p_value": None, "reason": "no discordant pairs"}
    tail = sum(comb(n, i) for i in range(min(up, down) + 1)) / 2**n
    return {"p_value": min(1.0, 2 * tail), "discordant": n, "reason": None}


def paired_summary(
    ids: Mapping[str, tuple[str, float | None, float | None]],
    seed: int,
    *,
    lower_is_better: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """``ids``: unit id -> (family, baseline, candidate); None means that arm has no evidence."""
    pairs: dict[str, list[tuple[float, float]]] = {}
    unpaired: list[str] = []
    regressions: list[str] = []
    improvements: list[str] = []
    both_pass = both_fail = 0
    binary = not lower_is_better and all(
        v in (0, 1, None) for _, b, c in ids.values() for v in (b, c)
    )
    for unit in sorted(ids):
        family, b, c = ids[unit]
        if b is None or c is None:
            unpaired.append(unit)
            continue
        pairs.setdefault(family, []).append((b, c))
        if lower_is_better and c != b:
            (regressions if c > b else improvements).append(unit)
        if binary:
            if b == 1 and c == 0:
                regressions.append(unit)
            elif b == 0 and c == 1:
                improvements.append(unit)
            elif b == 1:
                both_pass += 1
            else:
                both_fail += 1
    flat = [p for v in pairs.values() for p in v]
    sizes = sorted((len(v) for v in pairs.values()), reverse=True)
    return {
        "status": "inconclusive" if unpaired or not flat else "descriptive",
        "assigned": len(ids),
        "paired": len(flat),
        "unpaired_ids": unpaired,
        "regression_ids": regressions,
        "improvement_ids": improvements,
        "both_pass": both_pass if binary else None,
        "both_fail": both_fail if binary else None,
        "baseline_total": sum(b for b, _ in flat) if flat else None,
        "candidate_total": sum(c for _, c in flat) if flat else None,
        "case_weighted_difference": sum(c - b for b, c in flat) / len(flat) if flat else None,
        "family_weighted_difference": family_effect(pairs),
        "largest_family_share": sizes[0] / len(flat) if flat else None,
        "interval": bootstrap(pairs, seed, **kwargs),
        "exact_test": exact_paired(pairs)
        if binary
        else {"p_value": None, "reason": "continuous metric"},
    }


def zero_failure_upper_bound(trials: int, level: float = 0.95) -> float | None:
    """One-sided bound after zero failures, for INDEPENDENT equal-risk Bernoulli trials only."""
    if trials <= 0 or not 0 < level < 1:
        return None
    return float(1 - (1 - level) ** (1 / trials))


def percentile(values: Sequence[float], q: int) -> float | None:
    """Nearest-rank quantile: the ceil(q*n/100)-th smallest value."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, -(-q * len(ordered) // 100)) - 1]


def distribution(values: Sequence[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values) if values else None,
        "convention": "nearest-rank",
    }
