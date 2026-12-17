"""Deliberately small, versioned grammar for callback slots and caller intents.

Scope (slot-grammar-1): relative days (today, tomorrow, day after tomorrow), weekday
names (resolved to the next occurrence strictly after today), and clock times with
digits or number words one..twelve plus minutes fifteen/thirty/forty-five. A time
without am/pm/morning/afternoon/evening is AMBIGUOUS and is never guessed. Anything
outside the grammar yields no slot content, so the controller asks again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo

GRAMMAR_VERSION = "slot-grammar-1"

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_HOUR_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}  # fmt: skip
_MINUTE_WORDS = {"fifteen": 15, "thirty": 30, "forty five": 45}
_PERIODS = {
    "am": "am", "pm": "pm",
    "in the morning": "am", "in the afternoon": "pm", "in the evening": "pm",
}  # fmt: skip


def normalize(text: str) -> str:
    """Lowercase, drop apostrophes, keep digits/letters/colons, collapse spaces."""
    t = text.lower().replace("o'clock", "oclock")
    t = re.sub(r"(\d)\s*([ap])\.?\s?m\b\.?", r"\1 \2m", t)
    t = t.replace("'", "").replace("\u2019", "")
    t = re.sub(r"[^a-z0-9: ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _words_to_digits(t: str) -> str:
    for words, value in _MINUTE_WORDS.items():
        t = re.sub(rf"\b{words}\b", str(value), t)
    for word, value in _HOUR_WORDS.items():
        t = re.sub(rf"\b{word}\b", str(value), t)
    return t


@dataclass(frozen=True)
class Parsed:
    day: date | None = None
    hour: int | None = None  # 0..23, resolved
    minute: int | None = None
    ambiguous_hour: int | None = None  # a clock hour 1..12 with no am/pm
    ambiguity: str | None = None  # conflicting content in one utterance

    @property
    def has_content(self) -> bool:
        return (
            self.day is not None
            or self.hour is not None
            or self.ambiguous_hour is not None
            or self.ambiguity is not None
        )


def _to_24h(hour: int, period: str) -> int:
    if period == "am":
        return 0 if hour == 12 else hour
    return 12 if hour == 12 else hour + 12


def _parse_days(t: str, today: date) -> tuple[set[date], str | None]:
    days: set[date] = set()
    rest = t
    if re.search(r"\bday after tomorrow\b", rest):
        days.add(today + timedelta(days=2))
        rest = re.sub(r"\bday after tomorrow\b", " ", rest)
    if re.search(r"\btomorrow\b", rest):
        days.add(today + timedelta(days=1))
    if re.search(r"\btoday\b", rest):
        days.add(today)
    for index, name in enumerate(_WEEKDAYS):
        if re.search(rf"\b{name}\b", rest):
            ahead = (index - today.weekday()) % 7 or 7
            days.add(today + timedelta(days=ahead))
    return days, None


def _parse_times(t: str) -> list[tuple[int | None, int, int | None]]:
    """Return candidates as (resolved_hour24, minute, ambiguous_hour)."""
    found: list[tuple[int | None, int, int | None]] = []
    used: set[int] = set()

    def add(start: int, hour: int | None, minute: int, ambiguous: int | None) -> None:
        if start in used:
            return
        used.add(start)
        found.append((hour, minute, ambiguous))

    for m in re.finditer(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b", t):
        hh, mm, per = int(m.group(1)), int(m.group(2)), m.group(3)
        if mm > 59:
            continue
        if per:
            if 1 <= hh <= 12:
                add(m.start(1), _to_24h(hh, per), mm, None)
        elif hh == 0 or 13 <= hh <= 23:
            add(m.start(1), hh, mm, None)
        elif 1 <= hh <= 12:
            add(m.start(1), None, mm, hh)
    period_alt = "|".join(re.escape(p) for p in _PERIODS)
    for m in re.finditer(rf"\b(\d{{1,2}})(?:\s+(\d{{2}}))?\s*({period_alt})\b", t):
        hh, mm = int(m.group(1)), int(m.group(2) or 0)
        if 1 <= hh <= 12 and mm <= 59:
            add(m.start(1), _to_24h(hh, _PERIODS[m.group(3)]), mm, None)
    for m in re.finditer(
        r"\b(?:at|around|make it|make that|say)\s+(\d{1,2})(?:\s+(\d{2}))?(?:\s+oclock)?\b", t
    ):
        hh, mm = int(m.group(1)), int(m.group(2) or 0)
        if mm > 59:
            continue
        if hh == 0 or 13 <= hh <= 23:
            add(m.start(1), hh, mm, None)
        elif 1 <= hh <= 12:
            add(m.start(1), None, mm, hh)
    if re.search(r"\bnoon\b", t):
        found.append((12, 0, None))
    return found


def parse_slot_fragment(text: str, now_utc: datetime, zone: tzinfo) -> Parsed:
    t = _words_to_digits(normalize(text))
    today = now_utc.astimezone(zone).date()
    days, _ = _parse_days(t, today)
    times = _parse_times(t)
    if len(days) > 1:
        return Parsed(ambiguity="more than one day mentioned")
    distinct = set(times)
    if len(distinct) > 1:
        return Parsed(ambiguity="more than one time mentioned")
    day = next(iter(days)) if days else None
    if not distinct:
        return Parsed(day=day)
    hour, minute, ambiguous = next(iter(distinct))
    return Parsed(day=day, hour=hour, minute=minute, ambiguous_hour=ambiguous)


# ---------------------------------------------------------------- intents

_NEGATIONS = {"no", "not", "nope", "cant", "dont", "wrong", "incorrect", "never"}
_AFFIRM = re.compile(
    r"^(?:(?:yes|yeah|yep|yup|correct|ok|okay|sure|confirm|confirmed|right)\b"
    r"|that (?:is |s )?(?:correct|right)\b|thats (?:correct|right)\b|sounds good\b|go ahead\b"
    r"|please do\b)"
)
_CANCEL = re.compile(
    r"\b(?:cancel|never ?mind|forget it|dont book|do not book|stop|no thanks|no thank you)\b"
)


def _intent_text(text: str) -> str:
    return normalize(text)


def is_cancel(text: str) -> bool:
    return bool(_CANCEL.search(_intent_text(text)))


def is_affirm(text: str) -> bool:
    t = _intent_text(text)
    if set(t.split()) & _NEGATIONS:
        return False
    return bool(_AFFIRM.match(t))
