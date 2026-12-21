# CallBench P03: speech pipeline specification

Component-level evaluation of LOCAL speech programs on SYNTHETIC speech. Not accuracy on real callers, not
interactive latency, not end-to-end agent quality (P04+). The P02 contract controller and the P03 speech
components are separate; nothing here changes a P02 verdict.

## Stack (real, nothing mocked)
| role | component | how it is pinned |
|---|---|---|
| ASR baseline / candidate | Faster-Whisper `tiny.en` / `base.en` on CTranslate2, CPU, INT8 | model files re-hashed against `models/models.lock.json` before every load; library versions recorded |
| conversion | FFmpeg | argument list (no shell), `-fflags +bitexact -flags:a +bitexact -map_metadata -1`, 16 kHz mono s16 |
| inspection | `wave` + `ffprobe` | strict mono PCM16 only; anything else is a typed `AudioError` |
| DSP | NumPy / SciPy | band-pass 300-3400 Hz (ITU-T G.712 nominal), G.711 mu-law (mu=255), 8 kHz leg |
| TTS | eSpeak NG, Flite | text via stdin/file (never a shell); versions and licence status recorded per asset |
| persistence | SQLite (migration 0003, append-only) + read-only content-addressed WAV files | identity = SHA-256 of rate/channels/depth/PCM bytes |

## Pipeline
`items.json` (hand-authored) -> TTS -> FFmpeg normalise -> condition steps (telephone, seeded noise) ->
**frozen assets** (`audio_assets`, `speech_items`) -> ASR, one model resident at a time (`load`, items,
`unload`, then the next model) -> exact scoring -> report.

## Identity and staleness
Audio identity is content, never file name. A prediction cache key covers audio id, model asset digest (name,
revision, compute type, SHA-256 of every file), decode-parameter digest and runtime digest. Any change is a miss;
entries for the same audio under a different model asset are counted as `stale_cache_entries_not_reused`.
Cache hits are flagged and excluded from every timing metric. Frozen audio is re-hashed on every read.

## Metrics (all exact integers; `numerator/denominator`)
* **WER** `(S+D+I)/N`, literal after normalisation `norm-1`; Levenshtein with a fixed tie-break
  (diagonal > deletion > insertion); the number of optimal alignments is counted exactly. `N=0` -> status
  `undefined_empty_reference`, insertions reported as `silence_hallucinated_words`. Missing reference ->
  `unlabeled`, in no denominator. WER above 100% is kept, never clipped.
* **Critical entity accuracy** = correct required values / expected required values. Required values are
  authored literals (`weekday`, `relative_day`, `time` as `HH:MM` or `HH:MM?` when the meridiem is unsaid,
  `money` as `<minor units> <ISO>`). Hypothesis entities come from a formal grammar (`entity-grammar-1`). A
  failed decode counts every required entity as MISSING.
* **Failed decodes**, `multiple_optimal_alignments`, `wer_items_over_100pct`, `unlabeled_items`.
* **Timing** per scope: `rtf_all_fresh` and `rtf_warm` = sum(processing us)/sum(audio us) over fresh executions
  (first inference separated), CPU time, throughput; cold model load, RSS and peak RSS (VmHWM, reset before each
  load when the kernel permits), model bytes. Every timing carries the note "component RTF; NOT interactive latency".
* **TTS checks**: native rate, synthesis RTF, determinism (synthesised twice, hashes equal), peak, clipped samples.

## Evidence rules
No floats in persisted evidence (microseconds, centi-dB, decimal strings). Scores are persisted once;
recomputation must reproduce every exact count or the run is flagged. Test doubles (`testing/speech_doubles.py`)
are refused by real runs, tagged `test-double` in the database, never cached, and the report generator refuses
to render a real report from them.

## Licences (recorded, not legal advice)
eSpeak NG 1.51: package-level documentation present (upstream GPL-3.0-or-later). Flite 2.2: the installed
package's copyright file itemises CODE licences only; the licence of the compiled-in voice data (kal, kal16,
awb, rms, slt, ...) is NOT itemised, so Flite is `unverified` and needs `--accept-unverified-flite-license`.

## Cross-platform caveat
Audio hashes are exact for a given FFmpeg/eSpeak/Flite/NumPy/SciPy build. The seeded noise stream is
platform-independent (SHA-256 counter mode); the filter and resampler outputs can differ in the last bit
across library versions. Run `speech build` on your machine to freeze YOUR assets and compare within it.
