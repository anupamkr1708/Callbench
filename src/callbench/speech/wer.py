"""Word error rate with explicit alignments. Exact integer arithmetic; no heuristics.

NORMALISATION `norm-1` (the only text transformation): Unicode NFKC, lower-case, typographic apostrophes
to ASCII, then tokens are maximal runs matching  [a-z0-9']+ (?: [.:,] [0-9]+ )*  so '3:30', '123.45' and
'1,000' stay single tokens. Everything else separates tokens. Numbers are NOT converted between digits and
words here: WER is literal. Semantic equivalence of times and amounts is judged by the typed-entity metric.

ALIGNMENT. Levenshtein with unit costs. Ties in the backtrace resolve deterministically in the order
match/substitution (diagonal) > deletion > insertion. The number of distinct optimal alignments is counted
exactly (big integers), so ambiguity is reported instead of hidden.

DENOMINATORS. WER = (S + D + I) / N with N the reference word count.
  N == 0  : WER is UNDEFINED (status `undefined_empty_reference`); insertions are still reported as
            `hallucinated_words`.
  no label: status `unlabeled`; never counted in any denominator.
WER may exceed 1 (many insertions); it is never clipped.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from fractions import Fraction

_TOKEN = re.compile(r"[a-z0-9']+(?:[.:,][0-9]+)*")
NORMALISATION = "norm-1"


def normalize(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", text).lower().replace("\u2019", "'").replace("\u2018", "'")
    return _TOKEN.findall(t)


@dataclass(frozen=True)
class Op:
    kind: str  # match | sub | del | ins
    ref: str | None
    hyp: str | None


@dataclass(frozen=True)
class WerResult:
    status: str  # ok | undefined_empty_reference | unlabeled
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    matches: int = 0
    reference_words: int = 0
    optimal_alignments: int = 1
    ops: tuple[Op, ...] = field(default_factory=tuple)

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> Fraction | None:
        return Fraction(self.errors, self.reference_words) if self.status == "ok" else None

    @property
    def exceeds_100pct(self) -> bool:
        return self.status == "ok" and self.errors > self.reference_words

    @property
    def hallucinated_words(self) -> int:
        return self.insertions if self.status == "undefined_empty_reference" else 0


def align(ref: list[str], hyp: list[str]) -> tuple[tuple[Op, ...], int]:
    n, m = len(ref), len(hyp)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    ways = [[1] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = cost[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1)
            dele, ins = cost[i - 1][j] + 1, cost[i][j - 1] + 1
            best = min(diag, dele, ins)
            cost[i][j] = best
            ways[i][j] = (
                (ways[i - 1][j - 1] if diag == best else 0)
                + (ways[i - 1][j] if dele == best else 0)
                + (ways[i][j - 1] if ins == best else 0)
            )
    ops: list[Op] = []
    i, j = n, m
    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and cost[i][j] == cost[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1)
        ):
            ops.append(Op("match" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(Op("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(Op("ins", None, hyp[j - 1]))
            j -= 1
    return tuple(reversed(ops)), ways[n][m]


def score(reference: str | None, hypothesis: str) -> WerResult:
    if reference is None:
        return WerResult(status="unlabeled")
    ref, hyp = normalize(reference), normalize(hypothesis)
    ops, ways = align(ref, hyp)
    c = {k: sum(1 for o in ops if o.kind == k) for k in ("match", "sub", "del", "ins")}
    return WerResult(
        status="ok" if ref else "undefined_empty_reference",
        substitutions=c["sub"], deletions=c["del"], insertions=c["ins"], matches=c["match"],
        reference_words=len(ref), optimal_alignments=ways, ops=ops,
    )  # fmt: skip
