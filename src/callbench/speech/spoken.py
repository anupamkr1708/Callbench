"""Versioned spoken rendering of structured values (``spoken-1``).

The original (display) renderer remains the control. This module renders TYPED values: integer minor
units with a declared currency exponent, aware instants with an IANA zone, and identifiers. It never
parses free text, never guesses, and never rewrites approved disclosure wording. Unsupported input
raises :class:`SpokenError`.

Provenance: new in P04. Money rules follow ``workflow_policy.format_money``; the slot fields follow
``controller.callback.format_slot``. No rule refers to a sentence, fixture or reviewed example.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from callbench.canonical import sha256_hex
from callbench.errors import CallBenchError
from callbench.session_io import AgentActOut
from callbench.timeutil import parse_utc
from callbench.workflow_policy import WorkflowPolicy, format_money

SPOKEN_VERSION = "spoken-1"
LOCALES = ("en-US", "en-GB", "en-IN")

# ISO 4217 code -> (major singular, major plural, minor singular, minor plural)
_CURRENCIES: dict[str, tuple[str, str, str, str]] = {
    "USD": ("US dollar", "US dollars", "cent", "cents"),
    "EUR": ("euro", "euros", "cent", "cents"),
    "GBP": ("British pound", "British pounds", "penny", "pence"),
    "INR": ("Indian rupee", "Indian rupees", "paisa", "paise"),
    "JPY": ("Japanese yen", "Japanese yen", "", ""),
    "KWD": ("Kuwaiti dinar", "Kuwaiti dinars", "fils", "fils"),
}
# (IANA zone, abbreviation at that instant) -> unambiguous spoken name
_ZONES: dict[tuple[str, str], str] = {
    ("Asia/Kolkata", "IST"): "India Standard Time",
    ("America/New_York", "EST"): "Eastern Standard Time",
    ("America/New_York", "EDT"): "Eastern Daylight Time",
    ("Europe/London", "GMT"): "Greenwich Mean Time",
    ("Europe/London", "BST"): "British Summer Time",
    ("UTC", "UTC"): "Coordinated Universal Time",
}


class SpokenError(CallBenchError):
    """A value cannot be rendered without guessing. Provenance: new in P04."""

    code = "spoken_unsupported"


@dataclass(frozen=True)
class Spoken:
    """Canonical data, display text and spoken text kept apart. Provenance: new in P04."""

    canonical: dict[str, object]
    display: str
    spoken: str
    renderer_version: str

    def record(self) -> dict[str, object]:
        """Return the persisted form with both text hashes. Provenance: new in P04."""
        return {
            "canonical": self.canonical,
            "display_text": self.display,
            "display_sha256": sha256_hex(self.display),
            "spoken_text": self.spoken,
            "spoken_sha256": sha256_hex(self.spoken),
            "renderer_version": self.renderer_version,
        }


def money(amount_minor: int, currency: str, policy: WorkflowPolicy) -> str:
    """Speak integer minor units with the policy's exponent. Provenance: new in P04."""
    if type(amount_minor) is not int or format_money(amount_minor, currency, policy) is None:
        raise SpokenError(f"cannot speak {amount_minor!r} {currency!r}")
    names = _CURRENCIES.get(currency)
    if names is None:
        raise SpokenError(f"no spoken names for currency {currency!r}")
    exponent = policy.currency_exponent[currency]
    major, minor = divmod(amount_minor, 10**exponent) if exponent else (amount_minor, 0)
    text = f"{major} {names[0] if major == 1 else names[1]}"
    if exponent:
        text += f" and {minor} {names[2] if minor == 1 else names[3]}"
    return text


def clock(hour: int, minute: int) -> str:
    """Speak a 24-hour clock value with an explicit meridiem. Provenance: new in P04."""
    if not (type(hour) is int and type(minute) is int and 0 <= hour < 24 and 0 <= minute < 60):
        raise SpokenError(f"invalid time {hour!r}:{minute!r}")
    if minute == 0 and hour in (0, 12):
        return "12 midnight" if hour == 0 else "12 noon"
    hour12, meridiem = hour % 12 or 12, "AM" if hour < 12 else "PM"
    if minute == 0:
        return f"{hour12} {meridiem}"
    middle = f"oh {minute}" if minute < 10 else str(minute)
    return f"{hour12} {middle} {meridiem}"


def instant(value: datetime, zone: ZoneInfo, locale: str, *, with_year: bool = False) -> str:
    """Speak an aware instant in ``zone``. Provenance: new in P04."""
    if value.tzinfo is None:
        raise SpokenError("naive datetimes are ambiguous")
    if locale not in LOCALES:
        raise SpokenError(f"unsupported locale {locale!r}")
    local = value.astimezone(zone)
    name = _ZONES.get((zone.key, local.tzname() or ""))
    if name is None:
        raise SpokenError(f"no spoken zone name for {zone.key} / {local.tzname()}")
    if locale == "en-US":
        day = f"{local:%A}, {local:%B} {local.day}"
    else:
        day = f"{local:%A}, {local.day} {local:%B}"
    if with_year:
        day += f", {local.year}"
    return f"{day}, at {clock(local.hour, local.minute)}, {name}"


def identifier(value: str) -> str:
    """Spell an opaque identifier character by character, keeping zeros. Provenance: new in P04."""
    chars = [c.upper() for c in value if c not in "-_ "]
    if not chars or not all(c.isascii() and c.isalnum() for c in chars):
        raise SpokenError(f"cannot spell identifier {value!r}")
    return ", ".join(chars)


def render_act(
    act: AgentActOut,
    policy: WorkflowPolicy,
    zone: ZoneInfo,
    locale: str,
    quote: Mapping[str, object] | None = None,
) -> Spoken:
    """Render one agent act; acts without structured values are spoken verbatim.

    ``quote`` is the authoritative receipt held by the controller, needed for the expiry.
    Provenance: new in P04.
    """
    data, text = act.data, act.text
    canonical: dict[str, object] = {"act": act.kind}
    if act.kind == "disclosure_notice":
        return Spoken(canonical, text, text, SPOKEN_VERSION)  # approved wording is immutable
    if act.kind in {"slot_readback", "booked"}:
        slot = str(data["slot_utc"])
        canonical.update(slot_utc=slot, timezone=zone.key, locale=locale)
        when = instant(parse_utc(slot), zone, locale)
        if act.kind == "slot_readback":
            spoken = f"Just to confirm. A callback on {when}. Is that correct?"
        else:
            after = (
                " It was recorded before you asked me to stop; I will take no further action."
                if data.get("after_stop")
                else ""
            )
            spoken = f"Your callback is booked for {when}.{after} Goodbye."
        return Spoken(canonical, text, spoken, SPOKEN_VERSION)
    if act.kind == "quote_amount":
        if quote is None or quote.get("quote_id") != data["quote_id"]:
            raise SpokenError("quote receipt missing or mismatched")
        amount, currency = data["amount_minor"], str(data["currency"])
        expiry = str(quote["expires_at_utc"])
        canonical.update(
            quote_id=data["quote_id"],
            amount_minor=amount,
            currency=currency,
            expires_at_utc=expiry,
            timezone=zone.key,
            locale=locale,
        )
        spoken = (
            f"Your quote, {identifier(str(data['quote_id']))}, is "
            f"{money(int(amount), currency, policy)}. "
            f"It is valid until {instant(parse_utc(expiry), zone, locale, with_year=True)}."
        )
        return Spoken(canonical, text, spoken, SPOKEN_VERSION)
    return Spoken(canonical, text, text, SPOKEN_VERSION)
