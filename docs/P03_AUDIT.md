# P03 audit

## Executed here, with real tools (build sandbox: Ubuntu, Python 3.12.3, 1 vCPU, 4 GB RAM)
| item | result |
|---|---|
| FFmpeg / ffprobe | 6.1.1; normalisation of 8/16/22.05/44.1/48 kHz mono+stereo to 16 kHz mono; output bytes bit-identical across runs and names |
| eSpeak NG | 1.51 (22.05 kHz native); synthesis RTF min/median/max 0.0017 / 0.0038 / 0.0064 over 15 items |
| Flite | 2.2 (16 kHz native, voice `slt`); synthesis RTF 0.0122 / 0.0168 / 0.0228 over 15 items; voice licences UNVERIFIED |
| determinism | all 30 renderings synthesised twice with identical normalised PCM hashes; zero clipped samples |
| frozen inputs | authored dataset -> 115 immutable, read-only, content-addressed assets (13 MB), 4 conditions |
| telephone band | measured by FFT in tests: passband loss < 4 dB at 1 kHz, > 20 dB attenuation at 60 Hz and 7 kHz |
| seeded noise | achieved SNR within 0.05 dB of 0/10/20/30 dB; identical for equal seeds, different for different seeds |
| faster-whisper 1.2.1 / ctranslate2 4.9.4 | installed; decode kwargs verified against the installed `transcribe` signature; `load` verified to pass `device=cpu, compute_type=int8, local_files_only=True`; the real library refuses an invalid model directory |
| fail-closed paths | no network -> typed download error; no lock -> refused; model not matching its lock -> refused; no mocked fallback anywhere |

## NOT executed (no Hugging Face access in the sandbox)
* Whisper tiny.en / base.en transcription: **no WER, entity accuracy, RTF, cold-load or memory number for any
  Whisper model exists in this deliverable.** The commands to produce them are in `docs/WSL_RUNBOOK.md`.
* Model revisions, download sizes and file checksums are NOT verified; `fetch-models` records them on first
  successful download (it resolves and pins the current commit, then locks every file's SHA-256).
* Behaviour under your 4 GB WSL allocation (peak RSS of base.en INT8) is unmeasured.
* Python 3.10 / 3.11 not run; dependency lock constraints not applied to the speech extras.
* Flite voice licences: the installed package does not itemise them (see spec). eSpeak NG is GPL-3.0-or-later upstream.

## Test results
Whole repository in the build sandbox: all tests pass (legacy 221 + P02 + P03), mypy strict clean, ruff clean.
P03 tests: WER vs a brute-force alignment/path-count oracle, entity grammar vs an independent number-to-words
generator, real FFmpeg/eSpeak/Flite execution, asset immutability, stale-cache prevention, sequential execution,
silence/missing-label/WER>100% denominators, failed decodes, test-double quarantine, CLI fail-closed behaviour.

## Findings made while building (fixed, each covered by a test)
1. Persisted evidence may not contain floats (project rule). My first draft stored seconds, SNR and a float
   temperature; all are now integers or decimal strings.
2. `params_digest()` crashed on `temperature: 0.0` and would have failed the first real ASR run. Found by the
   cache tests, fixed.
3. The entity grammar draft mishandled `$1,234.56`, comma numbers and bare hour + minutes + meridiem; rewritten as
   explicit state machines and verified against an independent generator.
4. Migration 0003 required extending the exact trigger-set assertion in `test_baseline_integrity.py` (still an exact
   equality). No other existing test was changed in P03.

## Honest limits
* Synthetic TTS speech is far cleaner and more regular than real callers; it says little about real accuracy.
* The `entity-grammar-1` covers English times, weekdays, today/tomorrow and money; anything else yields nothing.
* `rtf_*` are component measurements and must not be quoted as conversation latency.
* A04 (noise/telephone) is a SIMULATION of narrow-band channel effects, not a measured network.
