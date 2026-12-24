"""Family-clustered percentile bootstrap in exact rational arithmetic.

Same estimand, RNG sequence and order statistics as ``p05.stats.bootstrap``, but integer inputs
and ``Fraction`` results so that threshold equality is decided exactly, never by float rounding.

ZERO-DISCORDANCE FLOOR. A percentile bootstrap cannot produce a bound on a side where no family
was ever observed. With n families and none worse, a worsening rate up to 1 - alpha**(1/n) is
still compatible with the data (alpha = one tail). ``floor_binary`` therefore widens the bound on
an unobserved side to ``mean -/+ that rate``. It only ever widens.

Cost: O(B*F) time and O(B) space for B replicates and F families.

Provenance: new in P06; method follows ``p05.stats``.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import lcm

from callbench.release.models import MIN_FAMILIES_FLOOR, PPM

_RESOLUTION = 10**9


@dataclass(frozen=True)
class Interval:
    """Point estimate and bounds, in the unit of the input values. Provenance: new in P06."""

    point: Fraction
    low: Fraction
    high: Fraction
    families: int


def bootstrap(
    values: Mapping[str, Sequence[int]], seed: int, replicates: int, level_permille: int
) -> Interval | None:
    """Mean over families of family means; ``None`` below the family floor.

    Provenance: new in P06.
    """
    groups = [values[k] for k in sorted(values) if values[k]]
    n = len(groups)
    if n < MIN_FAMILIES_FLOOR:
        return None
    scale = lcm(*(len(g) for g in groups))
    means = [sum(g) * (scale // len(g)) for g in groups]  # exact integers
    rng = random.Random(seed)
    draws = sorted(sum(means[rng.randrange(n)] for _ in range(n)) for _ in range(replicates))
    k = replicates * (1000 - level_permille) // 2000
    unit = n * scale
    return Interval(
        Fraction(sum(means), unit),
        Fraction(draws[k], unit),
        Fraction(draws[replicates - 1 - k], unit),
        n,
    )


def unseen_rate(families: int, level_permille: int) -> Fraction:
    """Upper bound ``1 - alpha**(1/n)`` for an event never seen in n families, rounded up.

    Found by bisection on exact arithmetic: smallest r/1e9 with (1-r)**n <= alpha.

    Provenance: new in P06.
    """
    alpha = Fraction(1000 - level_permille, 2000)
    low, high = 0, _RESOLUTION
    while low < high:
        middle = (low + high) // 2
        if Fraction(_RESOLUTION - middle, _RESOLUTION) ** families <= alpha:
            high = middle
        else:
            low = middle + 1
    return Fraction(low, _RESOLUTION)


def floor_binary(
    interval: Interval, values: Mapping[str, Sequence[int]], level_permille: int
) -> tuple[Interval, bool]:
    """Widen bounds of a paired binary difference on any side with no observed family.

    Provenance: new in P06.
    """
    totals = [sum(v) for v in values.values() if v]
    bound = unseen_rate(interval.families, level_permille)
    low, high = interval.low, interval.high
    if all(t >= 0 for t in totals):
        low = max(Fraction(-1), min(low, interval.point - bound))
    if all(t <= 0 for t in totals):
        high = min(Fraction(1), max(high, interval.point + bound))
    changed = (low, high) != (interval.low, interval.high)
    return Interval(interval.point, low, high, interval.families), changed


def ppm(value: Fraction) -> int:
    """Display rounding of a fraction to ppm (floor). Decisions never use this.

    Provenance: new in P06.
    """
    return value.numerator * PPM // value.denominator
