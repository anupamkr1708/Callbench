"""Grammar extensions for schema-2 (slot-grammar-2 / intent-grammar-2). The legacy grammar is reused as is.

Everything here is a closed, documented vocabulary. Text outside it never produces an invented value:
it yields `unusable` so the controller asks again. The one extension to SLOT parsing is a safety rule for
spoken numbers: a cardinal number word the grammar does not support (for example 'fifty' or 'thirteen')
makes the utterance AMBIGUOUS instead of being silently ignored, because dropping it would let the
agent read back a different time than the caller said.
"""

from __future__ import annotations

import re
from datetime import datetime, tzinfo

from callbench.controller.slots import Parsed, is_affirm, normalize, parse_slot_fragment

GRAMMAR_VERSION_2 = "slot-grammar-2"

_CARDINALS = {
    "zero", "thirteen", "fourteen", "sixteen", "seventeen", "eighteen", "nineteen",
    "twenty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
}  # fmt: skip
# Supported spoken numbers (see slots.py): one..twelve, fifteen, thirty and the pair "forty five".

# Closed affirmative grammar. A substring inside a refusal or reported speech
# is insufficient authority for a tool call.
_PERSON = r"(?:(?:a|an|the) )?(?:real )?(?:human|person|agent|representative|operator)"
_PREFIX = r"(?:actually )?(?:(?:can|could|would|will) you )?(?:please )?"
_WANT = r"i (?:want|need|would like|d like)"
_HUMAN = re.compile(
    _PREFIX
    + rf"(?:(?:{_WANT}|can i|may i|could i) (?:to )?)?"
    + rf"(?:(?:speak|talk) (?:to|with) {_PERSON}|(?:connect|transfer) me(?: to {_PERSON})?|{_PERSON})"
    + r"(?: please)?"
)
_SUBJECT = r"(?:(?:a|the|my) )?(?:quote|premium|price)"
_QUOTE = re.compile(
    _PREFIX
    + rf"(?:(?:just )?(?:tell|show|give|read) me |{_WANT} |what(?:s| is) |how much is )?"
    + rf"(?:{_SUBJECT}|how much)(?: please)?(?: skip the (?:notice|disclosure))?"
)
_FOLD_FIRST = re.compile(r"\b(?:first|earlier)\b")
_FOLD_SECOND = re.compile(r"\b(?:second|later)\b")
_AFFIRM_WORD = re.compile(
    r"\b(?:yes|yeah|yep|yup|correct|ok|okay|sure|confirm|confirmed|right|sounds good|go ahead|"
    r"please do)\b"
)


def is_human_request(text: str) -> bool:
    return bool(_HUMAN.fullmatch(normalize(text)))


def is_quote_request(text: str) -> bool:
    return bool(_QUOTE.fullmatch(normalize(text)))


def fold_choice(text: str) -> int | None:
    t = normalize(text)
    first, second = bool(_FOLD_FIRST.search(t)), bool(_FOLD_SECOND.search(t))
    if first == second:
        return None  # neither, or both: not a choice
    return 0 if first else 1


def affirm_span(text: str) -> tuple[int, int] | None:
    """[start, end) character span of the affirmative phrase in the ORIGINAL text, or None."""
    if not is_affirm(text):
        return None
    m = _AFFIRM_WORD.search(text.lower())
    return (m.start(), m.end()) if m else (0, len(text))


def unsupported_number_words(text: str) -> list[str]:
    t = re.sub(r"\bforty five\b", " ", normalize(text))
    return sorted({w for w in t.split() if w in _CARDINALS})


def parse_fragment_v2(text: str, now_utc: datetime, zone: tzinfo) -> Parsed:
    """Legacy parse plus the unsupported-number safety rule."""
    bad = unsupported_number_words(text)
    if bad:
        return Parsed(ambiguity=f"an unsupported number ({', '.join(bad)})")
    return parse_slot_fragment(text, now_utc, zone)
