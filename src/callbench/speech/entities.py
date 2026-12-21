"""Typed critical entities extracted by a FORMAL grammar (`entity-grammar-1`). Text outside it yields nothing.

Kinds and canonical values:
  weekday       monday..sunday
  relative_day  today | tomorrow
  time          'HH:MM' (24 h) when a meridiem or 24-hour form is stated; 'HH:MM?' when only a bare 12-hour
                clock number is said ('at three' -> '03:00?'). The missing meridiem is NEVER guessed.
  money         '<minor units> <ISO code>', e.g. '12345 USD'; exponents are ISO 4217 (JPY 0, KWD 3, others 2)

Cardinals: English number words 0..999,999,999 (explicit state machine below) and digit strings with
optional ',' thousands groups. Currency symbols $ £ € ₹ ¥ are rewritten to currency words before tokenising.

Time forms:  H:MM [meridiem]  |  after at/around/by: <hour> [<minute>] [o'clock] [meridiem]  |  <hour> meridiem.
Meridiem: am, pm, 'in the morning' (am), 'in the afternoon|evening' (pm). A currency word right after a
number disqualifies a time reading.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from callbench.speech.wer import normalize

UNITS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
TENS = {
    w: 10 * (i + 2)
    for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())
}
SCALES = {"thousand": 1_000, "million": 1_000_000}
WEEKDAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
CURRENCY_WORDS = {"dollar": "USD", "dollars": "USD", "usd": "USD", "euro": "EUR", "euros": "EUR", "eur": "EUR", "pound": "GBP", "pounds": "GBP", "gbp": "GBP", "rupee": "INR", "rupees": "INR", "inr": "INR", "yen": "JPY", "jpy": "JPY", "dinar": "KWD", "dinars": "KWD", "kwd": "KWD"}  # fmt: skip
SYMBOLS = {"$": "dollars", "£": "pounds", "€": "euros", "₹": "rupees", "¥": "yen"}
MINOR_WORDS = {"cent", "cents", "penny", "pence", "paise", "paisa"}
EXPONENT = {"USD": 2, "EUR": 2, "GBP": 2, "INR": 2, "JPY": 0, "KWD": 3}
MERIDIEM = {"am": "am", "pm": "pm"}
PREPOSITIONS = {"at", "around", "by"}


@dataclass(frozen=True)
class Entity:
    kind: str
    value: str


def _is_number_token(t: str) -> bool:
    return t in UNITS or t in TENS or re.fullmatch(r"\d{1,3}(,\d{3})+|\d+", t) is not None


def parse_cardinal(tokens: list[str], i: int) -> tuple[int, int] | None:
    """Parse a cardinal starting at tokens[i]. Returns (value, next_index) or None."""
    if i >= len(tokens):
        return None
    if re.fullmatch(r"\d{1,3}(,\d{3})+|\d+", tokens[i]):
        return int(tokens[i].replace(",", "")), i + 1
    total = cur = 0
    last: str | None = None  # None | unit | teen | tens | hundred | scale | and
    j = i
    while j < len(tokens):
        w = tokens[j]
        if w in UNITS:
            v = UNITS[w]
            if v == 0:
                if last is None and j == i:
                    return 0, j + 1
                break
            if last in (None, "hundred", "scale", "and") or (last == "tens" and v < 10):
                cur += v
                last = "unit" if v < 10 else "teen"
            else:
                break
        elif w in TENS:
            if last not in (None, "hundred", "scale", "and"):
                break
            cur += TENS[w]
            last = "tens"
        elif w == "hundred":
            if last != "unit" or cur >= 10:
                break
            cur, last = cur * 100, "hundred"
        elif w in SCALES:
            if last not in ("unit", "teen", "tens", "hundred"):
                break
            total, cur, last = total + cur * SCALES[w], 0, "scale"
        elif w == "and":
            if (
                last in ("hundred", "scale")
                and j + 1 < len(tokens)
                and (tokens[j + 1] in UNITS and UNITS[tokens[j + 1]] > 0 or tokens[j + 1] in TENS)
            ):
                last = "and"
            else:
                break
        else:
            break
        j += 1
    return (total + cur, j) if last is not None else None


def _meridiem(tk: list[str], j: int) -> tuple[str | None, int]:
    if j < len(tk) and tk[j] in MERIDIEM:
        return MERIDIEM[tk[j]], j + 1
    if (
        j + 2 < len(tk)
        and tk[j] == "in"
        and tk[j + 1] == "the"
        and tk[j + 2] in {"morning", "afternoon", "evening"}
    ):
        return ("am" if tk[j + 2] == "morning" else "pm"), j + 3
    return None, j


def _hhmm(h: int, m: int, mer: str | None) -> str | None:
    if not 0 <= m <= 59:
        return None
    if mer is None:
        if 1 <= h <= 12:
            return f"{h:02d}:{m:02d}?"
        return f"{h:02d}:{m:02d}" if h == 0 or 13 <= h <= 23 else None
    if not 1 <= h <= 12:
        return None
    return f"{h % 12 + (12 if mer == 'pm' else 0):02d}:{m:02d}"


def _clock(tk: list[str], i: int) -> tuple[str, int] | None:
    c = re.fullmatch(r"(\d{1,2}):(\d{2})", tk[i])
    if c:
        h, m, j, form = int(c.group(1)), int(c.group(2)), i + 1, "colon"
    elif _is_number_token(tk[i]):
        p = parse_cardinal(tk, i)
        if p is None or p[0] > 24:
            return None
        h, j, m = p[0], p[1], 0
        form = "prep" if i > 0 and tk[i - 1] in PREPOSITIONS else "bare"
        q = parse_cardinal(tk, j) if j < len(tk) and _is_number_token(tk[j]) else None
        if q is not None and q[0] <= 59 and (form == "prep" or _meridiem(tk, q[1])[0] is not None):
            m, j = (
                q[0],
                q[1],
            )  # minutes: after a preposition, or when a meridiem confirms a bare clock
        elif j < len(tk) and tk[j] == "o'clock":
            j += 1
    else:
        return None
    mer, j2 = _meridiem(tk, j)
    if form == "bare" and mer is None:
        return None  # a number alone is not a time
    if j2 < len(tk) and tk[j2] in CURRENCY_WORDS:
        return None
    v = _hhmm(h, m, mer)
    return (v, j2) if v else None


def _money(tk: list[str], i: int) -> tuple[str, int] | None:
    frac: str | None = None
    if re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d+)\.\d+", tk[i]):
        whole, frac = tk[i].split(".")
        val, j = int(whole.replace(",", "")), i + 1
    else:
        p = parse_cardinal(tk, i)
        if p is None:
            return None
        val, j = p
        if j + 1 < len(tk) and tk[j] == "point" and tk[j + 1].isdigit():
            frac, j = tk[j + 1], j + 2
    if j >= len(tk) or tk[j] not in CURRENCY_WORDS:
        return None
    cur = CURRENCY_WORDS[tk[j]]
    exp = EXPONENT[cur]
    minor = val * 10**exp
    j += 1
    if frac is not None:
        if len(frac) > exp:
            return None  # more decimals than the currency has: not representable, not guessed
        minor += int(frac.ljust(exp, "0")) if exp else 0
    elif exp and j + 1 < len(tk) and tk[j] == "and":
        p2 = parse_cardinal(tk, j + 1)
        if p2 is not None and p2[1] < len(tk) and tk[p2[1]] in MINOR_WORDS and p2[0] < 10**exp:
            minor, j = minor + p2[0], p2[1] + 1
    return f"{minor} {cur}", j


def extract(text: str) -> list[Entity]:
    for sym, word in SYMBOLS.items():
        text = re.sub(re.escape(sym) + r"\s*(\d[\d,]*(?:\.\d+)?)", rf"\1 {word}", text)
    tk = normalize(text)
    out: list[Entity] = []
    i = 0
    while i < len(tk):
        w = tk[i]
        if w in WEEKDAYS:
            out.append(Entity("weekday", w))
        elif w in {"today", "tomorrow"}:
            out.append(Entity("relative_day", w))
        else:
            hit = _money(tk, i) if (_is_number_token(w) or "." in w) else None
            if hit is not None:
                out.append(Entity("money", hit[0]))
                i = hit[1]
                continue
            t = _clock(tk, i)
            if t is not None:
                out.append(Entity("time", t[0]))
                i = t[1]
                continue
        i += 1
    return out


def match_required(
    required: list[tuple[str, str]], hypothesis: str
) -> tuple[int, list[tuple[str, str]], list[Entity]]:
    """(correct, missing, spurious). Each hypothesis entity may satisfy at most one requirement."""
    remaining = extract(hypothesis)
    correct, missing = 0, []
    for kind, value in required:
        hit = next((e for e in remaining if e.kind == kind and e.value == value), None)
        if hit is None:
            missing.append((kind, value))
        else:
            remaining.remove(hit)
            correct += 1
    kinds = {k for k, _ in required}
    return correct, missing, [e for e in remaining if e.kind in kinds]
