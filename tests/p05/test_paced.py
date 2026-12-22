from __future__ import annotations

import threading
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from p05util import SHA, player, tone

from callbench.p05.clocks import NS, FakeClock, RealClock
from callbench.p05.journal import EvidenceError, Journal, P05Error, read_journal
from callbench.p05.paced import NullOutput, PipeOutput


def test_queueing_alone_is_not_delivery(tmp_path: Path) -> None:
    p, _ = player(tmp_path)
    gen = p.queue("d@1", SHA, tone(1600))
    assert not p.sink.complete(gen)
    assert p.sink.ledger.generations[gen].covered == 0


def test_full_play_completes_and_is_marked_as_fixture_time(tmp_path: Path) -> None:
    p, clock = player(tmp_path)
    r = p.play(p.queue("d@1", SHA, tone(16000)))
    assert r.complete and r.credited == [[0, 16000]] and r.underruns == 0
    assert r.finished_ns - r.first_frame_accepted_ns == NS
    assert r.unobserved["first_audible_ns"].startswith("unavailable")
    assert read_journal(tmp_path / "journal.jsonl")[-1]["domain"] == "fixture"


@settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    n=st.integers(1, 20000),
    rate=st.sampled_from([1, 7, 8000, 11025, 16000, 22050, 44100, 48001]),
    fraction=st.floats(0, 1.2),
)
def test_barge_in_never_credits_past_the_request(
    tmp_path_factory: pytest.TempPathFactory, n: int, rate: int, fraction: float
) -> None:
    n = min(n, rate * 4)
    at = int(n * fraction)
    p, _ = player(tmp_path_factory.mktemp("t"))
    r = p.play(p.queue("d@1", SHA, tone(n, rate)), cancel_at_sample=at)
    if at < n:
        assert r.credited_samples == at and not r.complete
        assert r.cancel_requested_ns is not None and r.cancel_acked_ns is not None
        assert p.late_report(r.generation_id, SHA, at, n) == "stale_after_ack"
        assert p.sink.ledger.generations[r.generation_id].covered == at
    else:
        assert r.complete and r.cancel_requested_ns is None


def test_stale_generation_cannot_complete_after_replay(tmp_path: Path) -> None:
    p, _ = player(tmp_path)
    pcm = tone(3200)
    first = p.play(p.queue("d@1", SHA, pcm), cancel_at_sample=1000)
    second = p.play(p.queue("d@1", SHA, pcm))
    assert second.complete and first.generation_id != second.generation_id
    assert p.late_report(first.generation_id, SHA, 0, 3200) == "stale_after_ack"
    assert not p.sink.complete(first.generation_id)
    assert p.sink.ledger.generations[first.generation_id].stale_frames == 1


def test_disordered_duplicate_wrong_hash_and_infeasible_reports(tmp_path: Path) -> None:
    p, clock = player(tmp_path)
    gen = p.queue("d@1", SHA, tone(16000))
    assert p.late_report(gen, SHA, 0, 10) == "not_started"
    p.sink.start(gen)
    clock.advance_ns(NS // 2)
    assert p.late_report(gen, SHA, 0, 16000) == "infeasible"
    assert p.late_report(gen, "b" * 64, 0, 10) == "wrong_hash"
    assert p.late_report(gen, SHA, 100, 200) == "credited"  # skips samples
    clock.advance_ns(NS)
    assert p.late_report(gen, SHA, 0, 16000) == "credited"
    assert not p.sink.complete(gen)  # out of order is permanent
    assert p.late_report("nope", SHA, 0, 1) == "unknown_generation"


def test_generation_ids_stay_unique_across_restart(tmp_path: Path) -> None:
    p, _ = player(tmp_path)
    first = p.queue("d@1", SHA, tone(100))
    again, _ = player(tmp_path)
    assert again.queue("d@1", SHA, tone(100)) != first
    assert again.late_report(first, SHA, 0, 1) == "unknown_generation"


def test_replaying_a_generation_is_refused(tmp_path: Path) -> None:
    p, _ = player(tmp_path)
    gen = p.queue("d@1", SHA, tone(320))
    p.play(gen)
    with pytest.raises(P05Error):
        p.play(gen)


class Stalling(NullOutput):
    def __init__(self, clock: FakeClock) -> None:
        self.clock, self.calls = clock, 0

    def write(self, frames: bytes) -> None:
        self.calls += 1
        if self.calls == 3:
            self.clock.advance_ns(NS)


def test_underrun_shifts_the_schedule_and_is_counted(tmp_path: Path) -> None:
    clock = FakeClock()
    p, _ = player(tmp_path, Stalling(clock), clock)
    r = p.play(p.queue("d@1", SHA, tone(1600)))
    assert r.underruns == 1 and r.complete
    assert r.finished_ns - r.first_frame_accepted_ns > NS


def test_dead_player_is_an_error_and_never_complete(tmp_path: Path) -> None:
    p, _ = player(tmp_path, PipeOutput("/nonexistent/player"))
    r = p.play(p.queue("d@1", SHA, tone(1600)))
    assert r.error and not r.complete and r.credited_samples == 0


def test_asynchronous_cancel_on_the_real_clock(tmp_path: Path) -> None:
    p, _ = player(tmp_path, clock=RealClock())
    pcm = tone(16000)
    gen = p.queue("d@1", SHA, pcm)
    timer = threading.Timer(0.2, p.cancel)
    timer.start()
    r = p.play(gen)
    timer.join()
    assert not r.complete and 0 < r.credited_samples < pcm.n
    elapsed = r.cancel_requested_ns - r.first_frame_accepted_ns
    assert r.credited_samples * NS // pcm.rate <= elapsed


def test_torn_or_edited_journal_is_invalid(tmp_path: Path) -> None:
    j = Journal(tmp_path / "j.jsonl")
    j.append("a", "1", "batch", {"x": 1})
    with pytest.raises(EvidenceError, match="duplicate"):
        j.append("a", "1", "batch", {"x": 2})
    text = (tmp_path / "j.jsonl").read_text()
    (tmp_path / "j.jsonl").write_text(text.replace('"x":1', '"x":9'))
    with pytest.raises(EvidenceError, match="modified"):
        read_journal(tmp_path / "j.jsonl")
    (tmp_path / "j.jsonl").write_text(text[:-5])
    with pytest.raises(EvidenceError, match="torn"):
        read_journal(tmp_path / "j.jsonl")


def test_queued_chunks_are_discarded_on_cancel(tmp_path: Path) -> None:
    p, _ = player(tmp_path)
    r = p.play(p.queue("d@1", SHA, tone(16000)), cancel_at_sample=1000)
    assert r.credited_samples == 1000 and r.accepted_samples == 6 * 320


def test_real_clock_has_no_accumulating_drift(tmp_path: Path) -> None:
    p, _ = player(tmp_path, clock=RealClock(), chunk_ms=50)
    r = p.play(p.queue("d@1", SHA, tone(16000)))
    assert r.complete and r.finished_ns - r.first_frame_accepted_ns < NS * 1.15


def test_pipe_output_delivers_every_byte_to_a_local_player(tmp_path: Path) -> None:
    sink = tmp_path / "raw.pcm"
    p, _ = player(tmp_path, PipeOutput(f"sh -c 'cat > {sink}'"))
    pcm = tone(1600)
    r = p.play(p.queue("d@1", SHA, pcm))
    p.output.close()
    assert r.complete and sink.read_bytes() == pcm.samples.astype("<i2").tobytes()
