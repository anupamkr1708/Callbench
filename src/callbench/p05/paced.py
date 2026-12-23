"""Paced local playback with cancellation, on top of the P04 ``CausalSink`` ledger.

Definitions (all times are monotonic ns of the injected clock):

  queued               audio registered for a new generation. Proves nothing was delivered.
  first_frame_accepted the output accepted the first chunk (``write`` returned).
  chunk ack            the chunk's playback deadline elapsed; only then is it credited.
  cancel_requested     the application decided to stop. Samples whose playout time had elapsed
                       by then are credited (rounded down); the rest never are.
  cancel_acked         ``output.stop()`` returned. Every later report for the generation is stale.

Two chunks are queued ahead of the one playing; queued chunks are discarded on cancel and never
credited. A chunk cannot start playing before the output accepted it, so a late write (underrun)
shifts the schedule and is counted. Device buffering, speaker onset and audible stop are NOT observable from
application writes and are recorded as unavailable.

Cost: O(samples / chunk) time and memory per generation.
"""

from __future__ import annotations

import shlex
import subprocess
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Any, Protocol

from callbench.p05.clocks import NS, Clock
from callbench.p05.journal import Journal, P05Error, read_journal
from callbench.speech.audio import Pcm, pcm_sha256
from callbench.speech.sink import CausalSink

CHUNK_MS = 20
QUEUE_CHUNKS = 2  # chunks handed to the output ahead of the one now playing
POLL_NS = 5_000_000
UNOBSERVED = {
    "first_audible_ns": "unavailable: no physical loopback or device timestamp",
    "audible_stop_ns": "unavailable: no physical loopback or device timestamp",
    "device_buffer_ns": "unavailable: not reported by the output",
}


class Output(Protocol):
    name: str

    def write(self, frames: bytes) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


class NullOutput:
    """Accepts and discards. Paced by the player, audible to nobody."""

    name = "null"

    def write(self, frames: bytes) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


class PipeOutput:
    """Raw PCM16 to the stdin of a local player, e.g. ``pacat --raw --format=s16le``."""

    def __init__(self, command: str) -> None:
        argv = shlex.split(command)
        if not argv:
            raise P05Error("empty player command")
        self.name, self._argv = f"pipe:{Path(argv[0]).name}", argv
        self._process: subprocess.Popen[bytes] | None = None

    def write(self, frames: bytes) -> None:
        try:
            if self._process is None:
                self._process = subprocess.Popen(
                    self._argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            pipe: IO[bytes] | None = self._process.stdin
            assert pipe is not None
            pipe.write(frames)
            pipe.flush()
        except OSError as exc:
            raise P05Error(f"player failed: {type(exc).__name__}") from exc

    def stop(self) -> None:
        """Kill the player so buffered audio is dropped; the next write starts a new one."""
        if self._process is not None:
            self._process.kill()
            self._process.wait(timeout=10)
            self._process = None

    def close(self) -> None:
        if self._process is not None:
            try:
                assert self._process.stdin is not None
                self._process.stdin.close()
                code = self._process.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired) as exc:
                self.stop()
                raise P05Error("player failed to drain") from exc
            self._process = None
            if code:
                raise P05Error(f"player exited with status {code}")


@dataclass
class Playback:
    generation_id: str
    disclosure: str
    content_sha256: str
    audio_sha256: str
    total_samples: int
    rate: int
    output: str
    clock: str
    queued_ns: int
    first_frame_accepted_ns: int | None = None
    cancel_requested_ns: int | None = None
    cancel_acked_ns: int | None = None
    finished_ns: int | None = None
    accepted_samples: int = 0
    credited: list[list[int]] = field(default_factory=list)
    underruns: int = 0
    complete: bool = False
    error: str | None = None
    unobserved: dict[str, str] = field(default_factory=lambda: dict(UNOBSERVED))

    @property
    def credited_samples(self) -> int:
        return self.credited[-1][1] if self.credited else 0


class PacedPlayer:
    def __init__(
        self,
        session_id: str,
        approved: dict[str, str],
        clock: Clock,
        output: Output,
        journal: Journal,
        *,
        chunk_ms: int = CHUNK_MS,
    ) -> None:
        if not session_id.replace("-", "").isalnum() or chunk_ms <= 0:
            raise P05Error("session id must be alphanumeric/hyphen and chunk_ms positive")
        self.session_id, self.clock, self.output, self.journal = session_id, clock, output, journal
        self.sink = CausalSink(approved, clock.now_ns)
        self.chunk_ms = chunk_ms
        self._cancel = threading.Event()
        # Generation numbers continue after a restart, so an old id is never issued again.
        earlier = read_journal(journal.path) if journal.path.exists() else []
        self._issued = sum(
            r["kind"] == "queued" and r["data"]["session"] == session_id for r in earlier
        )
        self._pending: dict[str, tuple[Playback, Pcm]] = {}
        self.domain = "paced" if clock.kind == "monotonic" else "fixture"

    def queue(self, disclosure: str, content_sha256: str, pcm: Pcm) -> str:
        self._issued += 1
        gen = f"{self.session_id}:g{self._issued:04d}"
        self.sink.queue(gen, disclosure, content_sha256, pcm.n, pcm.rate)
        record = Playback(
            gen, disclosure, content_sha256, pcm_sha256(pcm), pcm.n, pcm.rate,
            self.output.name, self.clock.kind, self.clock.now_ns(),
        )  # fmt: skip
        self._pending[gen] = (record, pcm)
        self.journal.append(
            "queued", gen, self.domain, {"session": self.session_id, **asdict(record)}
        )
        return gen

    def cancel(self) -> None:
        """Thread-safe barge-in request for the generation now playing."""
        self._cancel.set()

    def play(self, gen: str, *, cancel_at_sample: int | None = None) -> Playback:
        """Play once. ``cancel_at_sample`` scripts a barge-in when that sample would be playing."""
        if gen not in self._pending:
            raise P05Error(f"unknown or already played generation {gen!r}")
        record, pcm = self._pending.pop(gen)
        if cancel_at_sample is not None and (
            type(cancel_at_sample) is not int or cancel_at_sample < 0
        ):
            raise P05Error("cancel_at_sample must be a non-negative integer")
        size = max(1, pcm.rate * self.chunk_ms // 1000)
        frames = pcm.samples.astype("<i2").tobytes()
        starts = range(0, pcm.n, size)
        schedule: list[tuple[int, int]] = []  # planned (begin_ns, end_ns) of each written chunk

        def write(index: int) -> None:
            first, last = starts[index], min(pcm.n, starts[index] + size)
            self.output.write(frames[2 * first : 2 * last])
            now = self.clock.now_ns()
            previous = schedule[-1][1] if schedule else now
            if record.first_frame_accepted_ns is None:
                record.first_frame_accepted_ns = now
                self.sink.start(gen)
            elif now > previous:
                record.underruns += 1
            begin = max(now, previous)
            schedule.append((begin, begin + ((last - first) * NS + pcm.rate - 1) // pcm.rate))
            record.accepted_samples = last

        try:
            for index, start in enumerate(starts):
                end = min(pcm.n, start + size)
                while len(schedule) < min(len(starts), index + 1 + QUEUE_CHUNKS):
                    if self._cancel.is_set():
                        break
                    write(len(schedule))
                if self._cancel.is_set():
                    elapsed = 0
                    if index < len(schedule):
                        elapsed = max(0, self.clock.now_ns() - schedule[index][0]) * pcm.rate // NS
                    self._stop(record, gen, start, min(elapsed, end - start))
                    break
                begin, finish = schedule[index]
                target = finish
                if cancel_at_sample is not None and start <= cancel_at_sample < end:
                    target = begin + ((cancel_at_sample - start) * NS + pcm.rate - 1) // pcm.rate
                while self.clock.now_ns() < target and not self._cancel.is_set():
                    self.clock.sleep_until_ns(min(target, self.clock.now_ns() + POLL_NS))
                if target != finish or self._cancel.is_set():
                    elapsed = max(0, self.clock.now_ns() - begin) * pcm.rate // NS
                    if target != finish:
                        # A scripted barge-in is credited up to its own sample, never past it.
                        elapsed = min(elapsed, cancel_at_sample - start)  # type: ignore[operator]
                    self._stop(record, gen, start, min(elapsed, end - start))
                    break
                self._credit(record, gen, start, end)
        except P05Error as exc:
            record.error = str(exc)
            self.sink.cancel(gen)
            self.sink.ack_cancel(gen)
        finally:
            self._cancel.clear()
        record.finished_ns = self.clock.now_ns()
        record.complete = self.sink.complete(gen)
        self.journal.append("playback", gen, self.domain, asdict(record))
        return record

    def _credit(self, record: Playback, gen: str, start: int, end: int) -> None:
        if end <= start:
            return
        outcome = self.sink.acknowledge(gen, record.content_sha256, start, end)
        if outcome != "credited":
            raise P05Error(f"sink refused [{start},{end}): {outcome}")
        if record.credited and record.credited[-1][1] == start:
            record.credited[-1][1] = end
        else:
            record.credited.append([start, end])

    def _stop(self, record: Playback, gen: str, start: int, played: int) -> None:
        record.cancel_requested_ns = self.clock.now_ns()
        # Credit first: audio heard before the request stays heard. A full credit means the
        # request came too late to interrupt anything.
        self._credit(record, gen, start, start + played)
        self.sink.cancel(gen)
        self.output.stop()
        self.sink.ack_cancel(gen)
        record.cancel_acked_ns = self.clock.now_ns()

    def late_report(self, gen: str, sha256: str, start: int, end: int) -> str:
        """Offer a report after the fact (late, duplicate or disordered); returns the verdict.

        After the cancel acknowledgement every report is stale and counted, even one that would
        also have been physically infeasible. The ledger never credits a stale report.
        """
        generation = self.sink.ledger.generations.get(gen)
        if generation is not None and generation.acked_at_ms is not None:
            return self.sink.ledger.report(gen, start, end, self.clock.now_ns() // 1_000_000)
        return self.sink.acknowledge(gen, sha256, start, end)


def timing_summary(record: Playback) -> dict[str, Any]:
    """Differences between application-side events only."""

    def delta(a: int | None, b: int | None) -> int | None:
        return None if a is None or b is None else b - a

    return {
        "queue_to_first_accept_ns": delta(record.queued_ns, record.first_frame_accepted_ns),
        "cancel_request_to_ack_ns": delta(record.cancel_requested_ns, record.cancel_acked_ns),
        "first_accept_to_finish_ns": delta(record.first_frame_accepted_ns, record.finished_ns),
        "audio_ns": record.total_samples * NS // record.rate,
    }
