# P04 audit

## Decision: NOT ACCEPTED

| Criterion | State |
|---|---|
| Real Qwen planner invoked | pending (Hugging Face unreachable in the build sandbox) |
| Real Faster-Whisper in the causal path | pending (same) |
| Real llama-server b13000 protocol | passed with a random-weight file |
| Real eSpeak NG audio through replay | passed; ASR and planner doubled |
| Blinded listening tool | built; no human responses yet |
| Interruption inside speech replay | not implemented (contract mode and sink unit tests only) |
| Crash resume and side-effect reconciliation for model runs | not implemented |
| Memory and co-residency on the target laptop | pending |
| Stage timestamps | ASR, planner, TTS wall times; no tool, endpoint or playback timestamps |
| User-risk breakdown | listening summary only, not agent replay reports |
| Python 3.10 | not run |

## Baseline

Archive checksums and tree `24bc7d32` matched. Python 3.11.15, Flite installed: 670 passed, 1 failed,
against the recorded 667 passed plus 4 deselected. The failure was a Hypothesis counterexample
(rejected `READ_QUOTE` stalls the call), fixed in the first patch.

## Behaviour changes to existing code

- `controller/session.py`: a silently rejected proposal now re-asks or ends the call.
- `replay/runner2.py`: seams `_make_agent`, `_heard`, `_observe_act`; `external_agent` flag.
- `tests/contract/test_baseline_integrity.py`: the exact trigger set includes `agent_events`.
- Migration `0004_agent.sql` adds one append-only table.

P03 evidence, scorer, WER and human ratings are unchanged.

## Listening review, investigated separately

Observed from eSpeak NG 1.51 phoneme output, not by listening.

| Factor | Finding |
|---|---|
| Text normalization | `USD`, `JPY`, `KWD` spelled as letters; final `A` of `Q-100-A` read as an article; `17:00` as "seventeen zero zero". `spoken-1` addresses these by type. |
| Phonemes | "book" and "schedule" are regular en-us forms. "book" heard as "woke" is unexplained. |
| Pacing | P03 had 14 ties of 15 between 150 and 175 WPM; rate is unlikely to be the main factor. |
| Audio transforms | Not established which transform, if any, the reviewed clips had. |
| Accent | Not tested. |

Whether `spoken-1` is easier to understand is unknown until a campaign is run.

## Resources measured (sandbox, not the target)

llama.cpp clone and build 329 MB. Harness peak RSS about 81 MB with real TTS and doubled ASR.
llama-server peak RSS about 135 MB with the 45 MB random file; this says nothing about Qwen.
