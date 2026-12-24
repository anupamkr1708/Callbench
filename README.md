# CallBench

Offline regression tests for voice-agent workflows and speech components.

The P02 suite covers callbacks, quote disclosure and handoff in contract mode.
P03 compares two local Whisper models on frozen audio. Read
[the P03.1 runbook](docs/P03_1.md) before the historical instructions below.
No real-call performance claim follows from synthetic speech.

## Earlier documentation

### CallBench P01.2 | Callback receipt integrity

Run `cb digest --run RUN_ID` to get the original logical digest and a separate
`receipt_v1` SHA-256 over canonical per-case request arguments and committed receipts
for the latest attempts. The receipt hash excludes run names, clocks and physical paths.
It captures operation IDs, keys, slot versions, returned slots and IDs, commit event
sequences and state versions. Equivalent retries keep one durable receipt. Use the
logical digest for trace differences and the gate for release decisions.

Gate decisions include receipt_v1 and, on comparisons, baseline_receipt_v1 when
evidence is valid. The ruleset hash now includes the validator version.
Replay compares both case hashes on re-execution. Receipt inconsistencies fail with
exit 2. No schema migration is needed. A local editor able to rewrite every record and
hash consistently remains outside this integrity guarantee.

This validator describes the P01 callback executor. Requests lost before commit and
declines need no receipt. Lost replies after a commit require a durable receipt.
Add separate quote and handoff invariants when implementing P02.

---

# CallBench P01 — truth and regression core

Offline evaluation core for a **fictional** insurance-agency voice agent that schedules callbacks.
**Mode: contract.** Callers are typed text, tools are a local simulator, the reference agent is a
rule-based state machine. There is **no audio, no ASR/TTS, no model and no network** in P01.
All demo content follows a simulated policy; there is no real insurance advice, payment or customer data.

## What P01 proves

| Claim | Where it is checked |
|---|---|
| A clean booking passes; a duplicate commit fails **even when the caller is told "booked"** | `tests/contract/test_acceptance.py`, `cb demo-core` |
| The defect produces **two real receipts** in the store, not a prewritten score | `test_duplicate_defect_creates_two_actual_receipts_not_a_prewritten_score` |
| An invalid oracle label is an **ERROR** (exit 2), never a pass | `test_invalid_label_is_a_label_error_and_cli_exits_2`, `test_gate_errors_when_label_changes_after_run` |
| Missing, truncated, tampered or unfinished evidence can never PASS | `test_mandatory_case_not_run_is_error`, `test_truncated_trace_is_error_not_a_pass`, `test_tampered_*` |
| A damaged, missing or unfinished **baseline** is an ERROR (exit 2), never a false improvement; a genuinely failing baseline still compares | `tests/contract/test_baseline_integrity.py` |
| Changing the expected truth makes the same trace fail | `test_changing_expected_truth_makes_the_same_trace_fail` (6 mutations) |
| A rerun has the same **logical digest** (wall clocks/run ids excluded) | `test_rerun_has_identical_logical_digest_but_different_wall_clock` |
| The scorer cannot see agent code; the agent cannot see labels | `tests/unit/test_isolation.py` (AST import checks) |
| Runtime makes no network calls | `tests/integration/test_no_network.py` |

## Quick start (Ubuntu 22.04 / WSL2, fresh directory)

```bash
cd "$HOME/callbench-work"
ARCHIVE="/mnt/c/Users/hp/Downloads/callbench-p01.zip"
test -s "$ARCHIVE" && sha256sum "$ARCHIVE"          # compare with the hash you were given
unzip -l "$ARCHIVE" | head -n 40                       # inspect first
(
  set -euo pipefail
  DEST="$(mktemp -d "$HOME/callbench-work/p01.XXXXXX")"
  unzip -n "$ARCHIVE" -d "$DEST"
  cd "$DEST/callbench"
  printf 'Project path: %s\n' "$PWD"
  python3 -m venv .venv
  source .venv/bin/activate
  export CB_HOME="$HOME/.local/share/callbench"
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  make setup        # needs network once; picks locks/constraints-py<ver>.txt for your Python
  make doctor
  make test-fast
  make demo-core
)
```

`python3 -m venv` needs `python3-venv` (see roadmap section 4.2). No project target uses `sudo`.
After the subshell exits, `cd` to the printed project path and `source .venv/bin/activate` to continue.

## Commands

```text
cb validate --dataset datasets/contract                      # compile + validate every case and label
cb run      --run-id A --agent reference                     # execute + score all cases
cb run      --run-id B --agent defect:duplicate_commit_on_timeout   # needs CB_TEST_FIXTURES=1
cb gate     --run B --baseline A --policy policies/p01.toml  # exit 0 PASS, 1 BLOCK, 2 ERROR, 3 HOLD
cb replay   --run B --case cb-001 [--reexecute]              # timeline, re-score, re-run + compare digest
cb digest   --run A                                          # logical-output digest
cb doctor                                                    # environment check
cb demo-core                                                 # clean pass + blocked defect meta-test
```

Make targets: `setup`, `doctor`, `test-fast`, `demo-core` (plus `lint`, `typecheck`, `schemas`).
Every command has `--help`; errors are JSON on stderr with exit code 2; `cb gate` prints a JSON decision
plus `regressions`, `improvements` and `persistent_failures` (valid failure in both runs). The baseline is
held to the same evidence checks as the candidate: damaged baseline evidence is ERROR, never a failure to improve on.
Data lives under `$CB_HOME` (default `~/.local/share/callbench`), never in the source tree.
`cb demo-core` prints its run directory.

## Exit codes

`PASS 0 · BLOCK 1 · ERROR 2 · HOLD 3`. Priority ERROR → BLOCK → HOLD → PASS; all reasons are kept.
This is the **contract-suite** verdict for the harness, not a model release verdict.

## Layout

```text
src/callbench/
  contracts.py   strict Pydantic v2 models (extra=forbid, no coercion, integer units)
  storage.py     SQLite: WAL, foreign keys, hashed migrations, append-only evidence triggers
  tools/         BookingServer (executor, idempotent) + ToolClient (observer)
  controller/    reference agent state machine + slot grammar (agent side)
  scoring/       independent oracle (reads trace + committed bookings only)
  gates/         gate: re-scores candidate AND baseline from evidence, never trusts stored scores
  replay/        runner, replayer, logical digests
  testing/       TEST-ONLY defective agents (refused unless CB_TEST_FIXTURES=1)
datasets/contract/  five authored cases (cb-001 is the roadmap's example)
policies/p01.toml   gate policy (author-set choices, no power calculation)
schemas/            JSON Schemas exported from the models; a test fails on drift
locks/              constraints tested on Python 3.10 and 3.11
```

## Honest scope

- Contract mode only. Nothing here measures speech, models, latency or live-call reliability.
- The oracle is independent of the agent's *code* and *claims*, but both read the same SQLite file.
  Anyone who owns the machine can edit it; the gate detects inconsistent edits (hash checks, full
  re-scoring), not a careful forger. Signed manifests are out of P01 scope.
- Defect fixtures ship inside the package behind an env-var guard and are flagged in the run manifest.
  Isolated mutation switches are a P06 deliverable.
- Five cases are a harness check, not an evaluation set.

## P04: model-backed replay (implemented, not accepted)

`cb agent` runs audio -> ASR -> llama.cpp planner -> guard -> tool -> TTS -> simulated sink, scored by
the independent oracle. `cb listen` runs a blinded listening protocol. Qwen and Whisper runs are
pending; the P03.3 benchmark is **not** a P04 end-to-end result. Setup: [docs/P04.md](docs/P04.md).
Evidence and gaps: [docs/P04_AUDIT.md](docs/P04_AUDIT.md).

## P05: paced playback and paired comparisons (implemented, not accepted)

`cb p05 --help`; `make paced-trace`, `make benchmark-pilot`, `make report`. Design, runbook and limits:
[docs/P05.md](docs/P05.md), [docs/P05_AUDIT.md](docs/P05_AUDIT.md).

## P06 release gate

`cb gate --run` judges the contract suite. `cb gate --comparison ID --policy FILE` judges a
preregistered model comparison; neither substitutes for the other. Offline checks: `make ci-fast`,
`make demo-regression`, `make demo-recovery`. See `docs/P06_SPEC.md` and `docs/P06_RUNBOOK.md`.
