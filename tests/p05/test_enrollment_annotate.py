from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from p05util import make_items

from callbench.p05 import annotate, enrollment
from callbench.p05.journal import P05Error, read_journal
from callbench.speech.audio import Pcm, pcm_sha256, write_wav

LONG = "please call me back on friday"


def test_transforms_and_paraphrases_share_a_split(tmp_path: Path) -> None:
    items = make_items(tmp_path, [(f"i{n}", f"f{n}", f"{LONG} number {n}", []) for n in range(12)])
    child = items[0].model_copy(update={"item_id": "child", "family_id": "other", "source_id": "z",
                                        "audio_sha256": "1" * 64, "reference": "quite different words here",
                                        "parent_item_id": "i0"})  # fmt: skip
    twin = items[1].model_copy(update={"item_id": "twin", "family_id": "else", "source_id": "y",
                                       "audio_sha256": "2" * 64})  # fmt: skip
    component = enrollment.links([*items, child, twin])
    assert component["child"] == component["i0"] and component["twin"] == component["i1"]
    manifest = enrollment.build_manifest([*items, child, twin], seed=5)
    split = {r["item_id"]: r["split"] for r in manifest["items"]}
    assert split["child"] == split["i0"] and split["twin"] == split["i1"]


def test_short_utterances_are_not_linked_across_families(tmp_path: Path) -> None:
    items = make_items(tmp_path, [("a", "fa", "yes", []), ("b", "fb", "yes", [])])
    component = enrollment.links(items)
    assert component["a"] != component["b"]


@settings(
    max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(seed=st.integers(0, 10**6), order=st.randoms(use_true_random=False))
def test_manifest_ignores_item_order_and_never_splits_a_family(
    tmp_path_factory: pytest.TempPathFactory, seed: int, order: object
) -> None:
    items = make_items(
        tmp_path_factory.mktemp("e"),
        [(f"i{n}", f"f{n % 4}", f"{LONG} variant {n}", []) for n in range(12)],
    )
    shuffled = list(items)
    order.shuffle(shuffled)  # type: ignore[attr-defined]
    a, b = enrollment.build_manifest(items, seed), enrollment.build_manifest(shuffled, seed)
    assert a == b
    per_family: dict[str, set[str]] = {}
    for row in a["items"]:
        per_family.setdefault(row["family_id"], set()).add(row["split"])
    assert all(len(v) == 1 for v in per_family.values())


def test_validation_catches_tampering_and_counts_exclusions(tmp_path: Path) -> None:
    items = make_items(tmp_path, [("a", "fa", LONG, []), ("b", "fb", None, [])])
    no_consent = items[0].model_copy(
        update={"item_id": "c", "consent": items[0].consent.model_copy(update={"granted": False})}
    )
    manifest = enrollment.build_manifest([*items, no_consent], 1)
    assert manifest["excluded"] == [{"item_id": "c", "reason": "no_consent"}]
    assert manifest["counts"]["enrolled"] == 3 and manifest["counts"]["assigned"] == 2
    assert LONG not in json.dumps(manifest)  # no answers in the manifest
    enrollment.validate([*items, no_consent], manifest, tmp_path)
    forged = json.loads(json.dumps(manifest))
    forged["items"][0]["split"] = "elsewhere"
    with pytest.raises(P05Error, match="digest"):
        enrollment.validate([*items, no_consent], forged, tmp_path)
    write_wav(tmp_path / "a.wav", Pcm(np.zeros(800, np.int16), 16000))
    with pytest.raises(P05Error, match="checksum"):
        enrollment.validate([*items, no_consent], manifest, tmp_path)


def test_clipped_audio_warns_and_silent_speech_fails(tmp_path: Path) -> None:
    items = make_items(tmp_path, [("a", "fa", LONG, [])])
    for samples, expect in (
        (np.full(800, 32767, np.int16), "clipped"),
        (np.zeros(800, np.int16), "zero"),
    ):
        pcm = Pcm(samples, 16000)
        write_wav(tmp_path / "a.wav", pcm)
        changed = [items[0].model_copy(update={"audio_sha256": pcm_sha256(pcm)})]
        manifest = enrollment.build_manifest(changed, 1)
        if expect == "clipped":
            assert (
                "clipped" in enrollment.validate(changed, manifest, tmp_path)["audio_warnings"][0]
            )
        else:
            with pytest.raises(P05Error, match="all-zero"):
                enrollment.validate(changed, manifest, tmp_path)


def test_paths_cannot_escape_the_data_root(tmp_path: Path) -> None:
    items = make_items(tmp_path, [("a", "fa", LONG, [])])
    with pytest.raises(ValueError):
        enrollment.Item.model_validate({**items[0].model_dump(), "audio": "../x.wav"})


def answers(*values: str):  # type: ignore[no-untyped-def]
    it = iter(values)
    return lambda prompt: next(it)


def test_typed_text_needs_acknowledgement_and_keeps_every_version() -> None:
    text, typed = annotate.confirmed_text(answers("yse", "n", "", "yes", "y"), "x")
    assert text == "yes" and typed == ["yse", "yes"]


def test_suspicious_answers_are_flagged_not_rewritten() -> None:
    assert annotate.flags("Verbatim transcription", "a b c", "Verbatim transcription") == [
        "equals_prompt_text"
    ]
    assert annotate.flags("yes", "please call me back", "p") == ["short_answer_to_long_reference"]
    assert annotate.flags("yes", "yes", "p") == []


def campaign(root: Path) -> Path:
    (root / "sheet").mkdir(parents=True)
    (root / "key").mkdir()
    trial = {"trial_id": "t01", "first_pass_clip": "a.wav", "pair": ["a.wav", "b.wav"]}
    (root / "sheet" / "sheet.json").write_text(json.dumps({"campaign": "c1", "trials": [trial]}))
    key = {"campaign": "c1", "factor": "voice", "trials": {"t01": {
        "first_arm": "A", "pair_arms": ["A", "B"], "reference": "call me on friday",
        "arms": {"A": {"text": "call me on friday"}}}}}  # fmt: skip
    (root / "key" / "key.json").write_text(json.dumps(key))
    return root


def session(root: Path, code: str) -> Path:
    script = answers("", "yes", "y", "3", "n", "unsure", "y", "y", "4", "y", "", "second")
    return annotate.review_session(root, "r1", code, script, lambda p: "test", lambda s: None)


def test_review_flow_exclusion_scopes_and_incomplete_sessions(tmp_path: Path) -> None:
    root = campaign(tmp_path / "c")
    done = session(root, "s1")
    assert read_journal(done)[-1]["key"] == "complete"
    with pytest.raises(StopIteration):
        annotate.review_session(root, "r1", "s2", answers(""), lambda p: "t", lambda s: None)
    summary = annotate.summarize_reviews(root)
    assert summary["incomplete"] == ["p05-review-r1-s2.jsonl"]
    assert summary["arms"]["A"]["first_pass"] == 1 and summary["preference"]["B"] == 1
    (root / "exclusions.json").write_text(
        json.dumps([{"file": done.name, "scope": "transcription", "reason": "typed prompt text"}])
    )
    summary = annotate.summarize_reviews(root)
    assert summary["arms"]["A"]["first_pass"] == 0 and summary["preference"]["B"] == 1
    assert done.is_file()
    with pytest.raises(P05Error, match="never overwritten"):
        session(root, "s1")
