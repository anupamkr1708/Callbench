# WSL2 runbook (Ubuntu, 8 GB laptop, CPU only)

Everything below was written for your machine. The steps marked **[needs network]** or **[Whisper]** could not
be executed in the build sandbox (no Hugging Face access); their expected behaviour is described, not claimed.

## 0. One-time setup
```bash
sudo apt-get update
sudo apt-get install -y ffmpeg espeak-ng flite python3.11 python3.11-venv git
cd ~/callbench                      # your checkout of the accepted P01.2 tree
python3.11 -m venv .venv && . .venv/bin/activate
pip install -c locks/constraints-py311.txt -e ".[dev]"
pip install -e ".[speech]"          # numpy, scipy, faster-whisper (adds ctranslate2)
```

## 1. Apply the work (pick ONE)
```bash
git checkout -b p02-p03 8ee56fbe4e72b17f21f36d97b767480d1f26ef66
git apply --check callbench-p02-p03-combined.patch && git apply callbench-p02-p03-combined.patch
git add -A && git commit -m "P02 + P03"
git rev-parse HEAD^{tree}           # expect the tree id printed in AUDIT_P02_P03.md
```
Or stage it: `git apply callbench-p02.patch`, commit, `git apply callbench-p03-incremental.patch`, commit.

## 2. Verify the base is intact and P02 passes
```bash
python -m pytest                    # expect: 625+ passed (221 original + P02 + P03), 0 failed
python -m mypy && python -m ruff check src tests scripts && python -m ruff format --check src tests scripts
python -m callbench demo-core
python -m callbench digest --run <a legacy run id>   # logical d67fcd53..., receipt bdeed2d9... for the five-case run
python -m callbench run  --dataset datasets/contract2 --run-id p02-ref --agent reference
python -m callbench gate --dataset datasets/contract2 --run p02-ref     # expect PASS
python -m callbench matrix --dataset datasets/contract2                 # expect "complete": true
CB_TEST_FIXTURES=1 python -m callbench run --dataset datasets/contract2 --run-id p02-bad \
   --agent defect2:fabricated_amount && python -m callbench gate --dataset datasets/contract2 --run p02-bad  # expect BLOCK
```
Crash recovery by hand:
```bash
CB_TEST_FIXTURES=1 CB_CRASH_AT=book.after_commit python -m callbench run --dataset datasets/contract2 \
   --run-id crash --agent reference --cases v2-c01,v2-c02 ; echo "exit=$?"   # 137 (SIGKILL)
python -m callbench resume --dataset datasets/contract2 --run-id crash          # completes; one booking per case
python -m callbench resume --dataset datasets/contract2 --run-id crash          # no-op
python -m callbench backup --dest ~/cb-backup-1 && python -m callbench verify-artifacts --run crash
```

## 3. P03: tools and frozen inputs
```bash
python -m callbench speech doctor
python -m callbench speech build --run-id sp1 --accept-unverified-flite-license
```
Expect 115 assets, `all_tts_deterministic: true`. (Sandbox: 115 assets, 13 MB, ~8 s on 1 vCPU.)

## 4. P03: models **[needs network] [Whisper]**
```bash
python -m callbench speech fetch-models --names tiny.en,base.en    # pins the commit it resolved, writes models/models.lock.json
python -m callbench speech verify-models                           # re-hashes every file against the lock
python -m callbench speech asr   --run-id sp1 --models tiny.en,base.en --cpu-threads 4
python -m callbench speech score --run-id sp1
python -m callbench speech report --run-id sp1 --out-dir reports   # reports/sp1.md and sp1.json
```
* Models run ONE AT A TIME; the first is unloaded before the second loads. No second worker is started.
* Re-running `asr` with the same lock reuses cached predictions (flagged, excluded from timing); change a model
  file or the lock and every affected prediction is recomputed. `--no-cache` forces fresh timing.
* To get cold-load numbers, run `asr` in a fresh process (it is: each command is one process).
* If `fetch-models` is blocked, place the Systran/faster-whisper-{tiny,base}.en files under `models/<name>/`
  yourself, write the lock entry with their SHA-256s (format in `src/callbench/speech/assets.py`), then verify.

## 5. What to check in `reports/sp1.md`
`wer`, `critical_entity_accuracy`, `failed_decodes`, `silence_hallucinated_words`, `rtf_warm`, per condition.
Read the "What this does and does not show" section first: synthetic audio, component RTF, simulated channel.
