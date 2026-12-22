# P05 audit

**Verdict: implemented; NOT ACCEPTED.** The roadmap requires two real model configurations to be
compared on the same input. The build sandbox could not reach Hugging Face, so no Whisper or Qwen
model ran.

## Preflight

| check | result |
|---|---|
| source tree | `1a68cbaa44b26a389b99c2750fba13d94f4ec77e`, as expected |
| commit | `4af23b6`, equal to public `origin/review/p04`; `3110cbc` is in history |
| handoff SHA256SUMS | all OK |
| baseline tests (Linux x86_64, Python 3.11.15) | 752 passed, 1 skipped; ruff and mypy clean |

Divergences to know before relying on earlier evidence:

1. The handoff log says 749 passed, 4 deselected; here 752 passed, 1 skipped (753 either way).
2. The handoff **does** contain a completed voice summary (campaign `98b01de50de10df2`, one
   reviewer, one complete session, one incomplete session excluded). Each arm has 5 `unsure` of 6
   first passes. It is exploratory and was not used by P05.
3. `p043-audit.json` lists per-case outcomes and carries no overall verdict. Raw databases,
   audio and traces were not supplied, so the real P04 results could not be re-verified here.
   It shows `v2-q01` passing in `base-a`/`base-b`, failing in `tiny-a`; the other cases fail.

Tool requests, durable effects, retries and terminal state stay in the existing versioned
`events` and ledger tables; P05 reads them and does not duplicate them. The paced journal records
merged credited intervals, not one row per chunk.

## Acceptance against the original roadmap

| criterion (section 12, P05) | result |
|---|---|
| paced local playback sink | met (application-side); audible device run pending |
| interruption generation ids | met |
| split manifest | met |
| annotation workflow | met as tooling; no human data collected |
| all applicable metrics | implemented; turn latency NA (no observable first played sample) |
| paired experiment runner, family-clustered intervals | met; exercised with test doubles only |
| numeric golden tests, missing denominators | met |
| thermal order, cold versus warm | order and cold/warm recorded; temperature not measured |
| enrollment reconciliation | met |
| benchmark-pilot and report | targets present; `benchmark-pilot` not run (needs models) |
| no target values seeded into reports | met |
| templates for remaining human data | met |
| reproduce section 8 arithmetic | **met** (`tests/p05/test_golden.py`) |
| confirm cancellation with a trace | **met** on a real clock with a null output; WSL audio pending |
| compare two real model configurations, no leakage | **not met**; commands in `P05.md` |

Prompt leakage was checked with a recording test-double planner, so it covers what the harness
sends, not model behaviour.

## Evidence classes

- **Measured here:** paced trace (real monotonic clock, eSpeak NG audio, null output).
- **Contract (virtual):** metrics over the 41-case reference suite. The reference agent is not a model.
- **Protocol / fixture:** all paired-runner and bench command tests.
- **Live model evidence:** none.

## Gap register

| id | gap |
|---|---|
| G1 | No real base.en/tiny.en or planner run. |
| G2 | No integrated paced caller→agent loop, so no turn latency. |
| G3 | No physical or WSLg audio run; `pacat` path untested (pipe tested with a file sink). |
| G4 | No speech detector. Barge-in is triggered by the application; missed/false stops unavailable. |
| G5 | No human recordings, labels or ratings. No second reviewer, so no agreement figure. |
| G6 | Development, calibration and sealed cohorts are not enrolled. The pilot is synthetic, one voice. |
| G7 | Model-backed resume is not implemented; interrupted experiments are refused. No model-backed crash-after-commit reconciliation is claimed. |
| G8 | No process-tree or cgroup memory sampling, no swap observation during runs. |
| G9 | Only interleaved order; no one-model-at-a-time block mode. |
| G10 | `bench-e2e` uses synthetic caller audio only; imported recordings are not wired in. |
| G12 | llama.cpp build flags are not recorded separately; only the server binary hash (and `build_info` per planner call). |
| G13 | The ASR report has no per-workflow breakdown (items carry no workflow field). End to end does. |
| G14 | No input-endpoint timestamp (there is no endpointer). Error attribution is status plus exception type, not a cause taxonomy. |
| G15 | Paraphrases are kept together only if they share a family or `related_families`; detection is otherwise a manual review of flagged near duplicates. |
| G11 | Release gate enforcement, judge work and public release are P06 or later. |

## Changes to existing files

- `src/callbench/cli.py`: registers `cb p05` (three lines).
- `Makefile`: appends `paced-trace`, `benchmark-pilot`, `report`.
- `README.md`, `STATUS.md`: a P05 section added; earlier text unchanged.

Everything else is new. No existing test, policy, dataset, schema or migration was modified.

## Defects found and fixed during P05

- The restart counter read a journal before checking that it existed.
- A late frame after cancel acknowledgement was reported `infeasible` and not counted as stale
  (P05 layer now classifies it as stale; P04 sink unchanged).
- The first player wrote each chunk after the previous deadline and drifted about 100 ms over 8.9 s.
- An always-abstaining agent scored zero wrong refusals because its calls ended in dead ends.
