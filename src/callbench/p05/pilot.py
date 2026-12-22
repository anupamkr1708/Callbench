"""Synthetic pilot inputs and blank human templates. Synthetic audio is never human evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from callbench.p05 import enrollment
from callbench.p05.journal import P05Error
from callbench.speech import entities
from callbench.speech.audio import pcm_sha256, write_wav
from callbench.speech.degrade import digital_silence, telephone_band
from callbench.speech.voice import EspeakVoice


def build(spec_path: Path, root: Path) -> Path:
    """Synthesise the authored pilot spec and write ``root/enrollment.json``."""
    if (root / "enrollment.json").exists():
        raise P05Error(f"{root} already holds an enrollment; choose a new directory")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    voice = EspeakVoice(spec["voice"], spec["speed_wpm"])
    (root / "audio").mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for entry in spec["items"]:
        silent = entry.get("silent", False)
        slots = [tuple(s) for s in entry.get("slots", [])]
        if not silent:
            found = [(e.kind, e.value) for e in entities.extract(entry["reference"])]
            if sorted(found) != sorted(slots):
                raise P05Error(f"{entry['id']}: authored slots {slots} differ from grammar {found}")
        clean = digital_silence(16000) if silent else voice.say(entry["reference"])
        transforms = ["clean"] if silent else spec["transforms"]
        for transform in transforms:
            pcm = telephone_band(clean) if transform == "telephone" else clean
            item_id = f"{entry['id']}-{transform}"
            write_wav(root / "audio" / f"{item_id}.wav", pcm)
            items.append(
                {
                    "item_id": item_id,
                    "family_id": entry["family"],
                    "variant_id": transform,
                    "source_id": f"tts-{entry['id']}",
                    "speaker": "synthetic-espeak",
                    "session": "pilot-build",
                    "source_kind": "synthetic",
                    "track": "pilot",
                    "transform": transform,
                    "parent_item_id": None if transform == "clean" else f"{entry['id']}-clean",
                    "audio": f"audio/{item_id}.wav",
                    "audio_sha256": pcm_sha256(pcm),
                    "reference": None if silent else entry["reference"],
                    "silent": silent,
                    "slots": slots,
                    "consent": {
                        "granted": True,
                        "basis": "synthetic speech, no human subject",
                        "date": "n/a",
                        "redistribution": False,
                    },
                    "provenance": f"{voice.config['version']} {spec['voice']} {spec['speed_wpm']}wpm",
                }
            )
    out = root / "enrollment.json"
    out.write_text(
        json.dumps({"schema": enrollment.SCHEMA, "items": items}, indent=1), encoding="utf-8"
    )
    return out


def templates(out: Path) -> list[str]:
    """Blank forms. Consent defaults to false, so an unfilled template can never be scored."""
    out.mkdir(parents=True, exist_ok=True)
    item: dict[str, Any] = {
        "item_id": "REPLACE-rec-001",
        "family_id": "REPLACE-family",
        "variant_id": "clean",
        "source_id": "REPLACE-recording-001",
        "speaker": "spk1",
        "session": "s1",
        "source_kind": "human",
        "track": "evaluation",
        "transform": "clean",
        "parent_item_id": None,
        "related_families": [],
        "audio": "audio/REPLACE.wav",
        "audio_sha256": "0" * 64,
        "reference": None,
        "silent": False,
        "slots": [],
        "consent": {"granted": False, "basis": "", "date": "", "redistribution": False},
        "provenance": "REPLACE: device, place, original file",
    }
    files = {
        "enrollment.template.json": {"schema": enrollment.SCHEMA, "items": [item]},
        "exclusions.template.json": [
            {"file": "p05-review-CODE-SESSION.jsonl", "scope": "transcription", "reason": "REPLACE"}
        ],
    }
    for name, body in files.items():
        path = out / name
        if path.exists():
            raise P05Error(f"{path} exists")
        path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return sorted(files)
