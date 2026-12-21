"""Measurements. Everything here is MEASURED on the machine that runs it; nothing is estimated or assumed.

RTF = processing seconds / audio seconds, per COMPONENT. It is not interactive conversation latency and
must never be reported as such: it excludes capture, endpointing, network, planning, tools and playback.

Memory: VmRSS and VmHWM from /proc/self/status. The high-water mark is reset before each model load with
/proc/self/clear_refs when the kernel allows it; otherwise the peak is process-lifetime and flagged.
CPU time: time.process_time() (user + system, all threads of this process).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any


def _status_kb(field: str) -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except (OSError, ValueError):
        return None
    return None


def rss_kb() -> int | None:
    return _status_kb("VmRSS")


def hwm_kb() -> int | None:
    return _status_kb("VmHWM")


def reset_hwm() -> bool:
    try:
        Path("/proc/self/clear_refs").write_text("5")
        return True
    except OSError:
        return False


@dataclass
class Span:
    wall_s: float = 0.0
    cpu_s: float = 0.0
    _w: float = 0.0
    _c: float = 0.0

    def __enter__(self) -> Span:
        self._w, self._c = time.perf_counter(), time.process_time()
        return self

    def __exit__(self, *exc: object) -> None:
        self.wall_s = time.perf_counter() - self._w
        self.cpu_s = time.process_time() - self._c


def rtf(wall_s: float, audio_s: float) -> float | None:
    return wall_s / audio_s if audio_s > 0 else None


def us(seconds: float) -> int:
    """Seconds -> integer microseconds (persisted evidence never contains floats)."""
    return int(round(seconds * 1_000_000))


def aggregate_rtf(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate FRESH executions only. RTF = sum(processing us) / sum(audio us), exact integers."""
    audio_us = round(sum(Fraction(i["samples"] * 1_000_000, i["rate"]) for i in items))
    return {
        "items": len(items),
        "audio_us": audio_us,
        "wall_us": sum(int(i["wall_us"]) for i in items),
        "cpu_us": sum(int(i["cpu_us"]) for i in items),
    }
