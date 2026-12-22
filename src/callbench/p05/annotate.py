"""Typed human annotation with explicit confirmation. Append-only; one file per session.

Every typed transcription is echoed and must be confirmed. Each version typed is kept verbatim.
Nothing is corrected or reinterpreted: suspicious answers are only FLAGGED, and exclusion is a
separate, reasoned adjudication record that never deletes the raw session.

  label session   reference labelling of enrolled audio, before any recogniser output is seen
  review session  first pass, assisted pass, then wording / intelligibility / acceptance and,
                  for two-arm campaigns made by ``cb listen build``, preference
"""

from __future__ import annotations

import json
import shlex
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from callbench.p05.journal import Journal, P05Error, read_journal
from callbench.speech import wer

Ask = Callable[[str], str]
Play = Callable[[Path], str]
RATINGS = ("1", "2", "3", "4", "5", "unsure")


def player(command: str | None, ask: Ask) -> Play:
    def play(path: Path) -> str:
        if command is None:
            ask(f"Play {path} now, then press Enter")
            return "manual-unverified"
        argv = [p.replace("{path}", str(path)) for p in shlex.split(command)]
        if not argv:
            raise P05Error("empty audio player command")
        if "{path}" not in command:
            argv.append(str(path))
        try:
            subprocess.run(argv, check=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as exc:
            raise P05Error(f"playback failed with {argv[0]!r}; use a new session id") from exc
        return "player"

    return play


def choose(ask: Ask, prompt: str, allowed: tuple[str, ...]) -> str:
    while (value := ask(f"{prompt} [{'/'.join(allowed)}]: ").strip().lower()) not in allowed:
        pass
    return value


def confirmed_text(ask: Ask, prompt: str) -> tuple[str, list[str]]:
    """Return (confirmed verbatim text, every version typed). ``unsure`` is a valid answer."""
    typed: list[str] = []
    while True:
        value = ask(f"{prompt} (or 'unsure'): ")
        if not value.strip():
            continue
        typed.append(value)
        if choose(ask, f"You typed {value!r}. Keep exactly this?", ("y", "n")) == "y":
            return value, typed


def flags(text: str, reference: str | None, prompt: str) -> list[str]:
    out = []
    words = wer.normalize(text)
    if words and words == wer.normalize(prompt):
        out.append("equals_prompt_text")
    if words in (["y"], ["n"], ["yes"], ["no"]) and reference is not None:
        if len(wer.normalize(reference)) > 2:
            out.append("short_answer_to_long_reference")
    return out


def _codes(*labels: str) -> None:
    if not all(x.isascii() and x.isalnum() for x in labels):
        raise P05Error("reviewer and session must be alphanumeric codes, not names")


def label_session(
    trials: list[tuple[str, Path]],
    out_dir: Path,
    reviewer: str,
    session: str,
    ask: Ask,
    play: Play,
) -> Path:
    """Transcribe blind clips ``(blind_id, path)``. Resume is not offered: start a new session."""
    _codes(reviewer, session)
    out = out_dir / f"p05-label-{reviewer}-{session}.jsonl"
    if out.exists():
        raise P05Error(f"{out.name} exists; sessions are never overwritten")
    journal = Journal(out)
    journal.append("session", "start", "human", {"trials": [t for t, _ in trials]})
    prompt = "Verbatim transcription"
    for blind, path in trials:
        mode = play(path)
        text, typed = confirmed_text(ask, prompt)
        confidence = choose(ask, "Confidence", RATINGS)
        journal.append(
            "label",
            blind,
            "human",
            {
                "text": text,
                "typed": typed,
                "confidence": confidence,
                "playback": mode,
                "flags": flags(text, None, prompt),
            },
        )
    journal.append("session", "complete", "human", {})
    return out


def review_session(
    campaign: Path,
    reviewer: str,
    session: str,
    ask: Ask,
    play: Play,
    show: Callable[[str], None] = print,
) -> Path:
    _codes(reviewer, session)
    sheet = json.loads((campaign / "sheet" / "sheet.json").read_text(encoding="utf-8"))
    key = json.loads((campaign / "key" / "key.json").read_text(encoding="utf-8"))
    out = campaign / f"p05-review-{reviewer}-{session}.jsonl"
    if out.exists():
        raise P05Error(f"{out.name} exists; sessions are never overwritten")
    journal = Journal(out)
    ids = [t["trial_id"] for t in sheet["trials"]]
    journal.append("session", "start", "human", {"campaign": sheet["campaign"], "trials": ids})
    first_prompt, assisted_prompt = "Verbatim transcription", "Assisted transcription"
    for trial in sheet["trials"]:
        tid = trial["trial_id"]
        clip = campaign / "sheet" / trial["first_pass_clip"]
        show(f"{tid}: first pass, the clip plays once.")
        mode = play(clip)
        text, typed = confirmed_text(ask, first_prompt)
        reference = key["trials"][tid]["reference"]
        journal.append(
            "first_pass",
            tid,
            "human",
            {
                "text": text,
                "typed": typed,
                "confidence": choose(ask, "Confidence", RATINGS),
                "playback": mode,
                "flags": flags(text, reference, first_prompt),
            },
        )
    for trial in sheet["trials"]:
        tid = trial["trial_id"]
        clip = campaign / "sheet" / trial["first_pass_clip"]
        play(clip)
        replays = 1
        while choose(ask, f"{tid}: replay", ("y", "n")) == "y":
            play(clip)
            replays += 1
        text, typed = confirmed_text(ask, assisted_prompt)
        reference = key["trials"][tid]["reference"]
        journal.append(
            "assisted",
            tid,
            "human",
            {"text": text, "typed": typed, "replays": replays, "reference_visible": False},
        )
        show(f"Reference: {reference}")
        journal.append(
            "assessment",
            tid,
            "human",
            {
                "wording": choose(ask, "Wording matches", ("y", "n", "unsure")),
                "intelligibility": choose(ask, "Intelligibility", RATINGS),
                "acceptable": choose(ask, "Acceptable for a real call", ("y", "n", "unsure")),
                "notes": ask("Notes (optional): "),
            },
        )
    for trial in sheet["trials"]:
        tid = trial["trial_id"]
        show(f"{tid}: compare two versions of: {key['trials'][tid]['reference']}")
        for name in trial["pair"]:
            play(campaign / "sheet" / name)
        journal.append(
            "preference",
            tid,
            "human",
            {"choice": choose(ask, "Prefer", ("first", "second", "tie", "neither", "unsure"))},
        )
    journal.append("session", "complete", "human", {})
    return out


def summarize_reviews(campaign: Path) -> dict[str, Any]:
    """Raw counts, exploratory only. ``exclusions.json`` removes a session from a scope."""
    key = json.loads((campaign / "key" / "key.json").read_text(encoding="utf-8"))
    path = campaign / "exclusions.json"
    exclusions = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    for entry in exclusions:
        if entry.get("scope") not in ("transcription", "all") or not entry.get("reason"):
            raise P05Error("each exclusion needs file, scope (transcription|all) and a reason")
    scope = {e["file"]: e["scope"] for e in exclusions}
    arms = {
        a: dict.fromkeys(("first_pass", "unsure", "word_errors", "reference_words", "acceptable", "assessed"), 0)
        for a in ("A", "B")
    }  # fmt: skip
    preference = dict.fromkeys(("A", "B", "tie", "neither", "unsure"), 0)
    incomplete, used, flagged = [], [], []
    for file in sorted(campaign.glob("p05-review-*.jsonl")):
        rows = read_journal(file)
        if not rows or (rows[-1]["kind"], rows[-1]["key"]) != ("session", "complete"):
            incomplete.append(file.name)
            continue
        if rows[0]["data"]["campaign"] != key["campaign"]:
            raise P05Error(f"{file.name} belongs to another campaign")
        if scope.get(file.name) == "all":
            continue
        used.append(file.name)
        for row in rows:
            if row["kind"] == "session":
                continue
            trial, data = key["trials"][row["key"]], row["data"]
            bucket = arms[trial["first_arm"]]
            if row["kind"] == "preference":
                choice = data["choice"]
                if choice in ("first", "second"):
                    choice = trial["pair_arms"][choice == "second"]
                preference[choice] += 1
            elif scope.get(file.name) == "transcription":
                continue
            elif row["kind"] == "first_pass":
                bucket["first_pass"] += 1
                if data["flags"]:
                    flagged.append({"file": file.name, "trial": row["key"], "flags": data["flags"]})
                if data["text"].strip().lower() == "unsure":
                    bucket["unsure"] += 1
                else:
                    result = wer.score(trial["arms"][trial["first_arm"]]["text"], data["text"])
                    bucket["word_errors"] += result.errors
                    bucket["reference_words"] += result.reference_words
            elif row["kind"] == "assessment":
                bucket["assessed"] += 1
                bucket["acceptable"] += data["acceptable"] == "y"
    return {
        "campaign": key["campaign"],
        "factor": key["factor"],
        "status": "exploratory" if used else "no human data",
        "sessions_used": used,
        "incomplete": incomplete,
        "excluded": exclusions,
        "flagged_for_review": flagged,
        "arms": arms,
        "preference": preference,
    }
