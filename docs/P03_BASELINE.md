# P03 synthetic speech baseline

The measured revision is `dbf05c4b27236a5110ecb335126f7869746673d7`. The review utility was added later.
The WSL verification run reported 633 passed and four Flite synthesis tests deselected.
The 41-case contract reference passed. The deliberate amount fabrication was blocked.
These decisions cover simulated workflows. They do not certify ASR or authorize real actions.

## Evaluation design

The CPU INT8 models ran sequentially with four threads. Each processed 115 fresh inputs with
zero failed decodes and zero cached predictions. The two eSpeak NG configurations used the
same en-us voice at 150 and 175 WPM. There were 14 labeled utterances across two rates and
four conditions, plus two unlabeled inputs and one digital silence control. These are repeated
measurements of synthetic content. No independent human speakers were evaluated here.

| Model | WER | Required entities matched | Warm RTF | Process peak RSS | Load wall time |
|---|---:|---:|---:|---:|---:|
| tiny.en | 682/992 | 39/128 | 0.3151 | 278780 KiB | 0.869 s |
| base.en | 493/992 | 44/128 | 0.6140 | 457220 KiB | 1.369 s |

| Condition | tiny.en word errors / words | base.en word errors / words | tiny.en entities | base.en entities |
|---|---:|---:|---:|---:|
| Clean | 94/248 | 78/248 | 13/32 | 16/32 |
| Noise 20 dB | 120/248 | 103/248 | 15/32 | 11/32 |
| Telephone simulation | 250/248 | 126/248 | 8/32 | 11/32 |
| Telephone plus noise 10 dB | 218/248 | 186/248 | 3/32 | 6/32 |

Both models generated one word on the single silence control. The false speech observation is
1/1 per model. More independent controls are needed to estimate a rate. WER can exceed one
because insertions add errors. Critical entity accuracy counts required values matched by
the versioned text grammar. Review recognition and parsing errors separately before tuning.

Use base.en as the initial quality comparison and tiny.en as the speed comparison.
Neither result establishes real caller quality, a safe release or interactive latency.
No cloud model was evaluated in this run.

## Local review

Use the same dataset and model names as the completed run. In the activated environment,
set RESULT to the private evidence directory containing runtime and reports.

```bash
umask 077
python -m callbench.speech.review --db "$RESULT/runtime/runs/callbench.db" \
  --run sp1 --models tiny.en base.en > "$RESULT/review.json"
```

The utility opens SQLite read-only and checks the frozen input binding, expected model
matrix and aggregate WER, entity and failure counts. It reuses the existing grammar and
aligner. It does not independently validate the gold labels or rehash the WAV files.
Run speech verify-assets separately. Keep review JSON, listening keys, audio and raw
transcripts outside Git. Review mismatched times, money, negations and silent clips.
Track any scoring revision separately and preserve this measurement unchanged.
