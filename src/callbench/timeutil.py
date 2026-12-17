from __future__ import annotations

from datetime import datetime, timezone

UTC = timezone.utc
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def parse_utc(text: str) -> datetime:
    """Parse a strict `YYYY-MM-DDTHH:MM:SSZ` instant into an aware UTC datetime."""
    return datetime.strptime(text, UTC_FORMAT).replace(tzinfo=UTC)


def format_utc(moment: datetime) -> str:
    if moment.tzinfo is None:
        raise ValueError("naive datetime")
    return moment.astimezone(UTC).strftime(UTC_FORMAT)


def utc_now_iso() -> str:
    """Wall-clock audit timestamp. Never part of a logical digest."""
    return datetime.now(UTC).strftime(UTC_FORMAT)
