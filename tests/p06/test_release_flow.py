"""End-to-end release verdicts on real P05 journals, and every way the evidence can be wrong."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from p06util import ROOT, Scenario, codes, rechain

from callbench.release import evaluate as evaluate_module
from callbench.release.errors import SignatureError, TrustError
from callbench.release.evaluate import publish, render_markdown
from callbench.release.fingerprint import fingerprints

Build = Callable[..., Scenario]


def test_sealed_improvement_passes_and_is_deterministic(scenario: Build) -> None:
    s = scenario().complete()
    first, second = s.evaluate(), s.evaluate()
    assert first["decision"] == "PASS" and first["exit_code"] == 0, first["findings"]
    assert first == second
    assert first["statistics"]["arms"]["candidate"]["passes"] == 24
    assert first["statistics"]["arms"]["baseline"]["passes"] == 12
    resources = first["statistics"]["resources"]
    assert set(resources["cold_load_us"][0]) == {"baseline", "candidate"}
    assert resources["peak_rss_kb"][0] > 0 and resources["swap"] == "not observed"
    assert first["subject"]["source"]["commit"] and first["digests"]["journals"]
    target = publish(first, s.home / "decisions" / "pilot-ab")
    assert publish(first, s.home / "decisions" / "pilot-ab") == target  # idempotent
    assert target.with_suffix(".md").read_text() == render_markdown(first)


def test_pilot_track_can_never_pass(scenario: Build) -> None:
    s = scenario(track="synthetic_pilot", split="pilot", units=24)
    for item in s.items:
        assert item.track == "evaluation"
    record = s.complete().evaluate()
    assert record["decision"] == "HOLD" and record["exit_code"] == 3
    assert codes(record) == {"TRACK_NOT_RELEASE_ELIGIBLE"}


def test_aggregate_pass_cannot_mask_a_mandatory_failure(scenario: Build) -> None:
    s = scenario(
        units=40,
        baseline_ok=lambda i: i % 2 == 0,
        candidate_ok=lambda i: i != 0,
        mandatory_units=["u000"],
    )
    record = s.complete().evaluate()
    assert record["statistics"]["success_difference"]["low_ppm"] > 50_000  # aggregate alone passes
    assert record["decision"] == "BLOCK" and record["exit_code"] == 1
    assert codes(record) == {"MANDATORY_CASE_FAILED", "MANDATORY_REGRESSION"}
    failed = [f for f in record["findings"] if f["code"] == "MANDATORY_REGRESSION"]
    assert failed[0]["subject"] == "u000" and len(failed[0]["evidence"]) == 2


def test_non_mandatory_regression_is_reported_not_gating(scenario: Build) -> None:
    record = scenario(units=40, candidate_ok=lambda i: i != 0).complete().evaluate()
    assert record["decision"] == "PASS"
    assert "UNIT_REGRESSION" in codes(record, ("INFO",))


# ---------------------------------------------------------------- evidence attacks
def test_historical_unpreregistered_journal_cannot_authorize(scenario: Build) -> None:
    s = scenario()
    s.approve()
    s.run("legacy", bound=False)
    s.compare()
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "EVIDENCE_UNSEALED" in codes(record)


def test_missing_and_interrupted_evidence(scenario: Build) -> None:
    s = scenario().complete()
    journal = s.home / "p05/exp-0/journal.jsonl"
    rechain(journal, lambda rows: rows[:-1])  # no completion record
    assert "EVIDENCE_MISSING" in codes(s.evaluate())
    journal.unlink()
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "EVIDENCE_MISSING" in codes(record)
    assert record["statistics"]["pairs"] == 0


def test_rechained_forgery_is_caught_by_the_external_anchor(scenario: Build) -> None:
    """A consistent rewrite passes the chain check, not the digest held in the trust ledger."""
    s = scenario().complete()
    journal = s.home / "p05/exp-0/journal.jsonl"

    def flatter(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for row in rows:
            if row["kind"] == "obs" and row["data"]["arm"] == "baseline":
                row["data"]["hypothesis"] = "nothing"
        return rows

    rechain(journal, flatter)
    record = s.evaluate()
    assert record["decision"] == "ERROR" and codes(record) == {"EVIDENCE_ALTERED"}
    assert record["statistics"]["success_difference"] is None


def test_edited_result_breaks_the_chain(scenario: Build) -> None:
    s = scenario().complete()
    journal = s.home / "p05/exp-0/journal.jsonl"
    journal.write_text(journal.read_text().replace("wrong words", "alpha1 bravo1", 1))
    assert "EVIDENCE_CORRUPT" in codes(s.evaluate())


def test_duplicate_key_json_is_refused(scenario: Build) -> None:
    s = scenario().complete()
    journal = s.home / "p05/exp-0/journal.jsonl"
    lines = journal.read_text().splitlines()
    lines[-1] = lines[-1].replace('"key":"complete"', '"key":"complete","key":"complete"')
    journal.write_text("\n".join(lines) + "\n")
    assert "EVIDENCE_CORRUPT" in codes(s.evaluate())


def _drop(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    return [r for r in rows if r["key"] != key]


def test_omitted_failure_extra_and_duplicate_units(scenario: Build) -> None:
    s = scenario().complete()
    journal = s.home / "p05/exp-0/journal.jsonl"
    original = journal.read_text()

    rechain(journal, lambda rows: _drop(rows, "baseline/u001"))  # drop one failed observation
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "UNIT_MISSING" in codes(record)
    assert record["statistics"]["success_difference"] is None  # no survivorship statistics

    def extra(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        row = json.loads(json.dumps(next(r for r in rows if r["kind"] == "obs")))
        row["data"]["item_id"], row["key"] = "u999", f"{row['data']['arm']}/u999"
        return [*rows[:-1], row, rows[-1]]

    journal.write_text(original)
    rechain(journal, extra)
    assert "UNIT_EXTRA" in codes(s.evaluate())

    def twice(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        row = json.loads(json.dumps(next(r for r in rows if r["kind"] == "obs")))
        return [*rows[:-1], row, rows[-1]]

    journal.write_text(original)
    rechain(journal, twice)
    assert "UNIT_DUPLICATE" in codes(s.evaluate())


def test_fixture_domain_is_rejected_and_cannot_be_preregistered(
    scenario: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CB_TEST_FIXTURES", "1")  # an env var must change nothing here
    s = scenario().complete()
    journal = s.home / "p05/exp-0/journal.jsonl"
    rechain(journal, lambda rows: [{**r, "domain": "fixture"} for r in rows])
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "FIXTURE_EVIDENCE" in codes(record)

    from p06util import StubAsr

    monkeypatch.setattr(StubAsr, "engine_kind", "test-double")
    s.approve("appr-2")
    from callbench.p05.journal import P05Error

    with pytest.raises(P05Error, match="fixture evidence cannot be preregistered"):
        s.run("exp-fixture")


def test_retry_is_refused_and_an_omitted_run_is_detected(scenario: Build) -> None:
    s = scenario()
    s.approve()
    s.run("first")
    with pytest.raises(TrustError, match="stale_retry"):
        s.prepare(0, "second")
    s.experiments = []
    s.run("shadow", bound=False)  # a quiet re-run outside the ledger
    s.compare()
    record = s.evaluate()
    assert {"OMITTED_RUN", "EVIDENCE_UNSEALED"} <= codes(record)


def test_repetitions_must_all_be_presented_once(scenario: Build) -> None:
    s = scenario(repetitions=2, min_repetitions=2).complete()
    assert s.evaluate()["decision"] == "PASS"
    s.experiments = ["p05/exp-0"]
    s.compare()
    assert {"REPETITION_MISMATCH", "OMITTED_RUN"} <= codes(s.evaluate())


# ---------------------------------------------------------------- trust and drift
def test_candidate_cannot_approve_itself(scenario: Build, tmp_path: Path) -> None:
    s = scenario().complete()
    inside_home = s.home / "approvals"
    shutil.copytree(s.trust.root / "approvals", inside_home)
    shutil.rmtree(s.trust.root / "approvals")
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "APPROVAL_MISSING" in codes(record)
    assert "TRUST_INVALID" in codes(s.evaluate(trust=s.home))
    assert "TRUST_INVALID" in codes(s.evaluate(trust=s.dev / "trust"))


def test_changed_policy_card_and_labels_are_rejected(scenario: Build) -> None:
    s = scenario().complete()
    original = s.policy_path.read_text()
    s.policy_path.write_text(original.replace("min_gain_ppm = 50000", "min_gain_ppm = 0"))
    assert "POLICY_NOT_APPROVED" in codes(s.evaluate())
    s.policy_path.write_text(original)

    card = s.home / "cards/pilot-ab.json"
    saved = card.read_text()
    card.write_text(saved.replace('"seed": 11', '"seed": 12'))
    assert "CARD_NOT_APPROVED" in codes(s.evaluate())
    card.write_text(saved)

    data = s.enrollment_path.read_text()
    s.enrollment_path.write_text(data.replace("alpha3 bravo3", "wrong words"))
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "LABEL_DRIFT" in codes(record)


def test_split_contamination_and_audio_drift(scenario: Build) -> None:
    s = scenario(family=lambda i: "shared" if i < 2 else f"fam{i:03d}").complete()
    manifest = json.loads((s.data / "split.json").read_text())
    manifest["items"][0]["split"] = "development"  # one variant of a family leaks out
    (s.data / "split.json").write_text(json.dumps(manifest))
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "SPLIT_CONTAMINATION" in codes(record)
    (s.data / "split.json").write_text(json.dumps(s.manifest))
    shutil.copyfile(s.data / "u001.wav", s.data / "u000.wav")
    record = s.evaluate()
    assert "DATASET_DRIFT" in codes(record) and "SPLIT_CONTAMINATION" not in codes(record)


def test_scorer_change_requires_a_new_run(scenario: Build, monkeypatch: pytest.MonkeyPatch) -> None:
    s = scenario().complete()

    def changed(read: Any) -> Any:
        real = fingerprints(read)
        return real.model_copy(update={"scorer": "f" * 64})

    monkeypatch.setattr(evaluate_module, "fingerprints", changed)
    record = s.evaluate(repo=None)
    assert record["decision"] == "ERROR" and "SCORER_MISMATCH" in codes(record)


def test_promotion_and_rollback_control_staleness(scenario: Build) -> None:
    s = scenario().complete()
    s.trust.append_baseline(
        subject="asr",
        action="promote",
        identity=s.card.arms.candidate,
        owner="owner",
        reason="adopt candidate",
    )
    assert "BASELINE_MISMATCH" in codes(s.evaluate())
    s.trust.rollback(subject="asr", to_seq=1, owner="owner", reason="regression seen")
    assert s.evaluate()["decision"] == "PASS"
    assert [e.action for e in s.trust.registry().entries] == ["init", "promote", "rollback"]


def test_approval_ids_are_never_reused(scenario: Build) -> None:
    s = scenario()
    s.approve()
    with pytest.raises(TrustError, match="never reused"):
        s.approve()


def test_sealed_set_cannot_be_reused(scenario: Build) -> None:
    s = scenario().complete()
    s.experiments = []
    s.approve("appr-2")
    s.run("exp-again")
    s.compare()
    record = s.evaluate()
    assert record["decision"] == "HOLD" and codes(record) == {"SEALED_SET_REUSED"}


@pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="OpenSSH is not installed")
def test_signed_approvals(scenario: Build, tmp_path: Path) -> None:
    key = tmp_path / "owner_key"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    s = scenario()
    public = key.with_suffix(".pub").read_text()
    (s.trust.root / "allowed_signers").write_text(f"owner {public}")
    with pytest.raises(SignatureError):
        s.approve("unsigned")
    s.approve("signed", sign_key=key)
    s.run("exp-0")
    s.compare()
    assert s.evaluate()["decision"] == "PASS"
    path = s.trust.root / "approvals/signed.json"
    original = path.read_text()
    path.write_text(original.replace("test approval", "other approval"))
    record = s.evaluate()
    assert record["decision"] == "ERROR" and "SIGNATURE_INVALID" in codes(record)
    path.write_text(original)
    path.with_name("signed.json.sig").unlink()
    assert "SIGNATURE_INVALID" in codes(s.evaluate())


# ---------------------------------------------------------------- the CLI contract
@pytest.mark.parametrize(
    ("kwargs", "tamper", "expected", "status"),
    [
        ({}, False, "PASS", 0),
        ({"mandatory_units": ["u000"], "candidate_ok": lambda i: i != 0}, False, "BLOCK", 1),
        ({"track": "development", "split": "development"}, False, "HOLD", 3),
        ({}, True, "ERROR", 2),
    ],
    ids=["pass", "block", "hold", "error"],
)
def test_cli_exit_codes(
    scenario: Build, kwargs: dict[str, Any], tamper: bool, expected: str, status: int
) -> None:
    s = scenario(units=40, **kwargs).complete()
    if tamper:
        (s.home / "p05/exp-0/journal.jsonl").write_text("{}\n")
    command = [sys.executable, "-m", "callbench", "gate", "--comparison", "pilot-ab"]
    command += ["--policy", str(s.policy_path), "--home", str(s.home)]
    command += ["--trust", str(s.trust.root), "--repo", str(s.dev)]
    done = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert done.returncode == status, done.stdout + done.stderr
    record = json.loads(done.stdout)
    assert record["decision"] == expected
    assert (s.home / "decisions/pilot-ab" / f"{record['record_sha256']}.json").is_file()


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--run", "x", "--comparison", "y"],
        ["--comparison", "y"],
        ["--comparison", "y", "--policy", "p", "--baseline", "b"],
        ["--run", "x", "--trust", "t"],
    ],
)
def test_cli_rejects_ambiguous_gate_arguments(extra: list[str]) -> None:
    from callbench.cli import main

    assert main(["gate", *extra]) == 2


@pytest.mark.parametrize(
    ("track", "error", "expected", "status", "outcomes"),
    [
        ("development", False, "BLOCK", 1, {"BLOCK", "HOLD"}),
        ("development", True, "ERROR", 2, {"ERROR", "BLOCK", "HOLD"}),
        ("sealed", True, "ERROR", 2, {"ERROR", "BLOCK"}),
    ],
    ids=["block+hold", "error+block+hold", "error+block"],
)
def test_cli_mixed_priorities_keep_every_reason(
    scenario: Build,
    track: str,
    error: bool,
    expected: str,
    status: int,
    outcomes: set[str],
) -> None:
    s = scenario(
        units=40,
        track=track,
        split=track,
        mandatory_units=["u000"],
        candidate_ok=lambda i: i != 0,
    ).complete()
    if error:  # a consistent rewrite: verified results remain readable, but it is an ERROR
        journal = s.home / "p05/exp-0/journal.jsonl"
        rechain(journal, lambda rows: rows)
        rechain(journal, lambda rows: [*rows[:-1], {**rows[-1], "utc": "2030-01-01T00:00:00Z"}])
    command = [sys.executable, "-m", "callbench", "gate", "--comparison", "pilot-ab"]
    command += ["--policy", str(s.policy_path), "--home", str(s.home)]
    command += ["--trust", str(s.trust.root), "--repo", str(s.dev)]
    done = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    record = json.loads(done.stdout)
    assert (done.returncode, record["decision"]) == (status, expected), record["findings"]
    assert {f["outcome"] for f in record["findings"]} - {"INFO"} == outcomes
    ranks = ["ERROR", "BLOCK", "HOLD", "INFO"]
    order = [ranks.index(f["outcome"]) for f in record["findings"]]
    assert order == sorted(order)


def test_unreviewed_near_duplicate_holds_until_a_person_records_it(
    scenario: Build,
) -> None:
    s = scenario(units=24)
    words = "please book the callback for nine thirty tomorrow morning thanks"
    raw = json.loads(s.enrollment_path.read_text())
    for row, tail in zip(raw["items"][:2], ("today", "again"), strict=True):
        row["reference"] = f"{words} {tail}"
    s.enrollment_path.write_text(json.dumps(raw))
    from callbench.p05 import enrollment

    s.items = enrollment.load_items(s.enrollment_path)
    manifest = enrollment.build_manifest(s.items, 3, ratios={"sealed": 1, "development": 1})
    split = {r["item_id"]: r["split"] for r in manifest["items"]}
    flags = enrollment.review_flags(s.items, manifest)
    if split["u000"] == split["u001"]:
        pytest.fail("fixture seed must separate the two variants")
    assert [f["items"] for f in flags] == [["u000", "u001"]]
    s.manifest = manifest
    (s.data / "split.json").write_text(json.dumps(manifest))
    s.texts["candidate"] = {k: v for k, v in s.texts["candidate"].items()}
    s.complete()
    record = s.evaluate()
    assert "NEAR_DUPLICATE_UNREVIEWED" in codes(record) and record["decision"] != "PASS"


def test_hardware_or_runtime_mismatch_is_refused_before_running(
    scenario: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    from callbench.release import binding
    from callbench.release.errors import ReleaseError

    s = scenario()
    s.approve()
    with monkeypatch.context() as patch:
        patch.setattr(binding, "runtime_info", lambda: {"python": "0"})
        with pytest.raises(ReleaseError, match="runtime versions"):
            s.prepare(0, "x")
    real = binding.hardware_identity
    with monkeypatch.context() as patch:
        patch.setattr(
            binding, "hardware_identity", lambda h: real(h).model_copy(update={"cpus": 99})
        )
        with pytest.raises(ReleaseError, match="hardware"):
            s.prepare(0, "x")
    assert s.trust.ledger() == []  # a refused run does not consume the slot
