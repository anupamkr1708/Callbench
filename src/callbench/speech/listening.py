"""Blinded listening protocol: first pass, assisted listen, then A/B comparison.

One factor differs between arms (renderer, voice OR rate). Each item gets its first-pass listen in one
randomly assigned arm only, because hearing the same sentence twice would prime the transcript. No
reference is shown before all first passes are complete. Ratings come only from typed input.

The key (arms and references) is stored apart from the sheet. One reviewer is exploratory only.

Provenance: new in P04; structured text goes through ``speech.spoken`` and ``workflow_policy``.
"""

from __future__ import annotations

import json
import random
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from callbench.canonical import sha256_hex
from callbench.controller.callback import format_slot
from callbench.errors import CallBenchError
from callbench.session_io import AgentActOut
from callbench.speech import spoken, wer
from callbench.speech.audio import pcm_sha256, stats, write_wav
from callbench.speech.voice import EspeakVoice
from callbench.timeutil import parse_utc, utc_now_iso
from callbench.workflow_policy import WorkflowPolicy, format_money

FACTORS = ("renderer", "voice", "rate")
RISKS = ("time", "amount", "currency", "confirmation", "handoff", "disclosure")


class ListeningError(CallBenchError):
    """Invalid listening campaign. Provenance: new in P04."""

    code = "listening"


@dataclass(frozen=True)
class Arm:
    """One rendering configuration. Provenance: new in P04."""

    renderer: str  # "display" | "spoken"
    voice: str
    speed: int


def differing_factor(a: Arm, b: Arm) -> str:
    """Require exactly one controlled difference. Provenance: new in P04."""
    diff = [
        name
        for name, x, y in zip(
            FACTORS, (a.renderer, a.voice, a.speed), (b.renderer, b.voice, b.speed), strict=True
        )
        if x != y
    ]
    if len(diff) != 1:
        raise ListeningError(f"arms must differ in exactly one factor, got {diff}")
    return diff[0]


def texts(item: dict[str, Any], policy: WorkflowPolicy, locale: str = "en-US") -> dict[str, str]:
    """Display (control) and spoken text for one item. Provenance: new in P04."""
    kind = item["kind"]
    if kind == "text":
        return {"display": item["text"], "spoken": item["text"]}
    if kind == "disclosure":
        notice = policy.notice(item["disclosure_id"], item["version"])
        if notice is None:
            raise ListeningError("disclosure is not approved")
        return {"display": notice.text, "spoken": notice.text}
    zone = ZoneInfo(item["timezone"])
    if kind == "slot":
        slot = item["slot_utc"]
        shown = f"Just to confirm: a callback on {format_slot(slot, zone)}. Is that correct?"
        act = AgentActOut("slot_readback", shown, {"slot_utc": slot})
        return {
            "display": shown,
            "spoken": spoken.render_act(act, policy, zone, locale).spoken,
        }
    if kind == "quote":
        money = format_money(item["amount_minor"], item["currency"], policy)
        expiry = parse_utc(item["expires_at_utc"]).astimezone(zone)
        shown = (
            f"Your quote {item['quote_id']} is {money}, valid until "
            f"{expiry:%d %B %Y at %H:%M} {expiry.tzname()}."
        )
        data = {k: item[k] for k in ("quote_id", "amount_minor", "currency")}
        act = AgentActOut("quote_amount", shown, data)
        rendered = spoken.render_act(act, policy, zone, locale, item)
        return {"display": shown, "spoken": rendered.spoken}
    raise ListeningError(f"unknown item kind {kind!r}")


def build(
    items_file: Path, out: Path, a: Arm, b: Arm, seed: int, policy: WorkflowPolicy
) -> dict[str, Any]:
    """Create ``out/sheet`` and ``out/key`` with original audio preserved. Provenance: P04."""
    factor = differing_factor(a, b)
    if out.exists():
        raise ListeningError(f"{out} already exists; campaigns are immutable")
    items = json.loads(items_file.read_text(encoding="utf-8"))["items"]
    rng = random.Random(seed)
    arms = {"A": a, "B": b}
    voices = {name: EspeakVoice(arm.voice, arm.speed) for name, arm in arms.items()}
    usable, skipped = [], []
    for item in items:
        if item["risk"] not in RISKS:
            raise ListeningError(f"unknown risk category {item['risk']!r}")
        rendered = {n: texts(item, policy)[arm.renderer] for n, arm in arms.items()}
        if factor == "renderer" and rendered["A"] == rendered["B"]:
            skipped.append(item["item_id"])  # nothing differs; a comparison would be noise
            continue
        usable.append((item, rendered))
    if not usable:
        raise ListeningError("no item differs between the arms")
    first = (["A", "B"] * len(usable))[: len(usable)]
    rng.shuffle(first)
    rng.shuffle(usable)
    (out / "sheet").mkdir(parents=True)
    (out / "key").mkdir()
    trials, key = [], {}
    for index, ((item, rendered), first_arm) in enumerate(zip(usable, first, strict=True), 1):
        order = ["A", "B"]
        rng.shuffle(order)
        trial_id = f"t{index:02d}"
        clips: dict[str, str] = {}
        detail: dict[str, Any] = {}
        for arm in ("A", "B"):
            pcm = voices[arm].say(rendered[arm])
            name = sha256_hex(f"{seed}:{item['item_id']}:{arm}")[:16] + ".wav"
            write_wav(out / "sheet" / name, pcm)
            measured = stats(pcm)
            clips[arm] = name
            detail[arm] = {
                "text": rendered[arm],
                "audio_sha256": pcm_sha256(pcm),
                "samples": pcm.n,
                "peak": measured["peak"],
                "rms": f"{measured['rms']:.2f}",
            }
        trials.append(
            {
                "trial_id": trial_id,
                "first_pass_clip": clips[first_arm],
                "pair": [clips[order[0]], clips[order[1]]],
            }
        )
        key[trial_id] = {
            "item_id": item["item_id"],
            "category": item["category"],
            "risk": item["risk"],
            "first_arm": first_arm,
            "pair_arms": order,
            "reference": texts(item, policy)["display"],
            "arms": detail,
        }
    campaign = sha256_hex(json.dumps(trials, sort_keys=True))[:16]
    (out / "sheet" / "sheet.json").write_text(
        json.dumps({"campaign": campaign, "trials": trials}, indent=2), encoding="utf-8"
    )
    (out / "key" / "key.json").write_text(
        json.dumps(
            {
                "campaign": campaign,
                "factor": factor,
                "seed": seed,
                "arms": {n: voices[n].config | {"renderer": v.renderer} for n, v in arms.items()},
                "skipped_identical": skipped,
                "trials": key,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"campaign": campaign, "factor": factor, "trials": len(trials), "skipped": skipped}


def _choose(ask: Callable[[str], str], prompt: str, allowed: tuple[str, ...]) -> str:
    """Repeat until a listed answer is typed; no defaults. Provenance: new in P04."""
    while (value := ask(f"{prompt} [{'/'.join(allowed)}]: ").strip().lower()) not in allowed:
        pass
    return value


def _required(ask: Callable[[str], str], prompt: str) -> str:
    """Repeat until non-empty. Provenance: new in P04."""
    while not (value := ask(f"{prompt}: ").strip()):
        pass
    return value


def run_session(
    campaign_dir: Path,
    reviewer: str,
    session: str,
    player: str | None,
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> Path:
    """Collect one reviewer session into a new JSONL file. Provenance: new in P04."""
    sheet = json.loads((campaign_dir / "sheet" / "sheet.json").read_text(encoding="utf-8"))
    key = json.loads((campaign_dir / "key" / "key.json").read_text(encoding="utf-8"))
    for label in (reviewer, session):
        if not label.isalnum():
            raise ListeningError("reviewer and session must be alphanumeric codes, not names")
    out = campaign_dir / f"responses-{reviewer}-{session}.jsonl"
    if out.exists():
        raise ListeningError(f"{out.name} exists; responses are never overwritten")

    def play(name: str) -> str:
        path = campaign_dir / "sheet" / name
        if player is None:
            ask(f"Play {path} now, then press Enter")
            return "manual-unverified"
        argv = [part.replace("{path}", str(path)) for part in shlex.split(player)]
        if not argv:
            raise ListeningError("empty audio player command")
        if "{path}" not in player:
            argv.append(str(path))
        try:
            subprocess.run(argv, check=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ListeningError(
                f"Playback failed with {argv[0]!r}. Test a separate WAV first, then use a new "
                "session ID. On WSLg try --player paplay."
            ) from exc
        return "player"

    with open(out, "x", encoding="utf-8") as fh:

        def write(stage: str, trial_id: str, **values: object) -> None:
            row = {
                "campaign": sheet["campaign"],
                "reviewer": reviewer,
                "session": session,
                "stage": stage,
                "trial_id": trial_id,
                "utc": utc_now_iso(),
                **values,
            }
            fh.write(json.dumps(row) + "\n")
            fh.flush()

        show("Stage 1: each clip plays ONCE. Type exactly what you heard, or 'unsure'.")
        for trial in sheet["trials"]:
            tid = trial["trial_id"]
            ask(f"{tid}: press Enter when ready")
            mode = play(trial["first_pass_clip"])
            text = _required(ask, "Verbatim transcription or 'unsure'")
            confidence = _choose(ask, "Confidence", ("1", "2", "3", "4", "5"))
            write("first_pass", tid, text=text, confidence=int(confidence), playback=mode)
        show(
            "Stage 2: assisted listen. Replays allowed; the reference stays hidden until you type."
        )
        for trial in sheet["trials"]:
            tid = trial["trial_id"]
            plays = 1
            play(trial["first_pass_clip"])
            while _choose(ask, f"{tid}: replay", ("y", "n")) == "y":
                play(trial["first_pass_clip"])
                plays += 1
            text = _required(ask, "Assisted transcription or 'unsure'")
            write("assisted", tid, text=text, replays=plays, reference_visible=False)
            show(f"Reference: {key['trials'][tid]['reference']}")
            write(
                "assessment",
                tid,
                reference_visible=True,
                wording=_choose(ask, "Wording matches", ("y", "n", "unsure")),
                intelligibility=int(_choose(ask, "Intelligibility 1-5", ("1", "2", "3", "4", "5"))),
                notes=ask("Pronunciation notes (optional): ").strip(),
                acceptable=_choose(ask, "Acceptable for a real call", ("y", "n")),
            )
        show("Stage 3: compare two versions.")
        for trial in sheet["trials"]:
            tid = trial["trial_id"]
            show(f"{tid} reference: {key['trials'][tid]['reference']}")
            for label, name in zip(("first", "second"), trial["pair"], strict=True):
                ask(f"Press Enter for the {label} version")
                play(name)
            write(
                "preference",
                tid,
                choice=_choose(ask, "Prefer", ("first", "second", "tie", "neither")),
                first_acceptable=_choose(ask, "First acceptable", ("y", "n")),
                second_acceptable=_choose(ask, "Second acceptable", ("y", "n")),
            )
    return out


def summarize(campaign_dir: Path) -> dict[str, Any]:
    """Raw counts per arm and risk category; no inference. Provenance: new in P04."""
    key = json.loads((campaign_dir / "key" / "key.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    incomplete: list[str] = []
    stages = ("first_pass", "assisted", "assessment", "preference")
    expected = {(tid, stage) for tid in key["trials"] for stage in stages}
    for path in sorted(campaign_dir.glob("responses-*.jsonl")):
        batch = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
        if any(r["campaign"] != key["campaign"] for r in batch):
            raise ListeningError("responses belong to a different campaign")
        if any(path.name != f"responses-{r['reviewer']}-{r['session']}.jsonl" for r in batch):
            raise ListeningError("response filename does not match session")
        observed = {(r["trial_id"], r["stage"]) for r in batch}
        if len(observed) != len(batch) or not observed <= expected:
            raise ListeningError("duplicate or unexpected response")
        if not batch or observed != expected:
            incomplete.append(path.name)
            continue
        rows.extend(batch)

    def empty() -> dict[str, int]:
        return dict.fromkeys(
            ("first_pass", "unsure", "word_errors", "reference_words", "assessed", "acceptable"), 0
        )

    arms = {a: empty() for a in ("A", "B")}
    risks: dict[str, dict[str, int]] = {}
    preference = dict.fromkeys(("A", "B", "tie", "neither"), 0)
    for row in rows:
        trial = key["trials"][row["trial_id"]]
        arm = trial["first_arm"]
        buckets = (arms[arm], risks.setdefault(f"{trial['risk']}/{arm}", empty()))
        if row["stage"] == "first_pass":
            unsure = row["text"].lower() == "unsure"
            alignment = None if unsure else wer.score(trial["arms"][arm]["text"], row["text"])
            for b in buckets:
                b["first_pass"] += 1
                b["unsure"] += unsure
                if alignment is not None and alignment.status == "ok":
                    b["word_errors"] += alignment.errors
                    b["reference_words"] += alignment.reference_words
        elif row["stage"] == "assessment":
            for b in buckets:
                b["assessed"] += 1
                b["acceptable"] += row["acceptable"] == "y"
        elif row["stage"] == "preference":
            choice = row["choice"]
            if choice in ("first", "second"):
                choice = trial["pair_arms"][choice == "second"]
            preference[choice] += 1
    reviewers = sorted({r["reviewer"] for r in rows})
    return {
        "campaign": key["campaign"],
        "factor": key["factor"],
        "excluded_incomplete": incomplete,
        "reviewers": len(reviewers),
        "sessions": len({(r["reviewer"], r["session"]) for r in rows}),
        "status": "no human data" if not rows else "exploratory" if len(reviewers) < 2 else "small",
        "arms": arms,
        "by_risk": risks,
        "preference": preference,
        "note": "word_errors compares typed text with that arm's spoken input; notation differences count.",
    }
