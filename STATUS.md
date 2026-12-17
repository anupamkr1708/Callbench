# STATUS — CallBench P01 (truth and regression core)

**Phase:** P01 complete, stopped at its acceptance boundary. **Mode:** contract only.
**Next milestone:** P02 — all three workflows, full matrix (C01–H02), virtual scheduler, played-interval
accounting, kill-and-resume and backup-restore tests, per-invariant oracle mutation tests.

## What changed (new repository)

- Strict versioned contracts (ScenarioInput, OracleLabel, Event, Receipt, Score, RunManifest, Decision,
  GatePolicy, CaseFile) + exported JSON Schemas; unknown fields, floats, bad zones/instants rejected.
- SQLite store: WAL, foreign keys, hashed migrations (changed/unknown migration refused), append-only
  triggers on events, tool_operations, receipts, bookings, scores.
- Idempotent booking server: operation + receipt + booking in one transaction; lost responses
  (`commit_then_timeout`, `timeout_before_commit`); same key+args returns the original receipt; same key
  with different args fails closed; per-run/case/attempt tenant namespace.
- Reference callback controller (explicit state machine, versioned slot grammar `slot-grammar-1`);
  confirmation binds to the current readback version; recovery queries by key, never blind-commits.
- Independent oracle (`scoring/`): reads trace + committed bookings only; checks outcome, final state,
  ordered obligations, forbidden effects, terminal-claim consistency.
- Gate with exit codes PASS 0 / BLOCK 1 / ERROR 2 / HOLD 3; re-scores from evidence and compares to stored
  scores; baseline comparison refuses changed cohorts/labels; regressions listed.
- Three TEST-ONLY defects that create real receipts: duplicate commit on timeout (caller hears "booked"),
  fabricated success, stale-slot commit. Refused unless `CB_TEST_FIXTURES=1`; flagged in the manifest.
- Replay (`cb replay`, optional `--reexecute` compared by logical digest), logical digests, CLI, Makefile.

## Test commands

```bash
make doctor && make test-fast && make demo-core     # inside the activated venv
make lint && make typecheck && make schemas
```

## Executed results (real runs, this build)

Environment that ran everything: **Linux x86_64 cloud sandbox (2 vCPU, ~8 GB RAM), NOT your HP laptop and
NOT Ubuntu 22.04/WSL2.** SQLite 3.45.1 (system Python 3.11) and 3.53.1 (uv Python 3.10 build) were exercised; Ubuntu 22.04 ships
an older SQLite (about 3.37) that was **not** tested (see unexecuted).

| Check | Result |
|---|---|
| `pytest` on Python **3.10.20** (uv standalone build) | 134 passed |
| `pytest` on Python 3.11.18 (system) | 134 passed |
| `pytest` on Python 3.12.3 / 3.13.18 | all passed (no lock; unpinned deps) |
| `ruff check`, `mypy --strict` (31 source files) on 3.10 and 3.11 | clean |
| Test split | unit 62, contract 49, integration 12, property 3, mutation 8 |
| Line coverage (3.11) | 92% of 1,624 statements |
| `make test-fast` wall time, 3 warm runs (3.11) | 2.9 s, 3.1 s, 2.9 s (goal: under 60 s) |
| `cb demo-core` on 3.10 and 3.11 | every inner verdict matched; exit 0 |
| Runtime with sockets forbidden | `demo-core` passes (test_no_network.py) |

Bugs found and fixed by the tests during the build: malformed caller script raised a raw pydantic error
instead of a structured `ContractError`; two of my own tests were wrong (one had a no-op tamper — now
asserts the row count; one used a weekday equal to "tomorrow").

## Acceptance criteria (roadmap, P01)

| Criterion | Evidence |
|---|---|
| Clean run passes | `test_clean_run_passes_every_case`; demo step 1 (PASS, exit 0) |
| Deliberate duplicate fails | demo step 3 (BLOCK, exit 1, "HARD VIOLATION forbidden.duplicate_commit") |
| Invalid label yields ERROR | CLI exits 2 with code `contract_invalid`; gate ERROR on post-run label change |
| Missing evidence cannot pass | mandatory case absent → ERROR; truncated/tampered/unfinished → ERROR; small cohort → HOLD |
| Rerun gives the same logical digest | identical across two runs and across fresh databases |

## Unexecuted checks (do these yourself)

- Ubuntu 22.04 apt packages, WSL2, your SQLite version, your Python 3.10 build (the 3.10 I tested is a
  uv standalone build, not Ubuntu's `python3`).
- `make setup` on your machine (needs network once). Locks exist only for 3.10 and 3.11; on other
  versions `make setup` warns and installs unpinned.
- A fresh-directory install (`venv` → `make setup` → `doctor` → `test-fast` → `demo-core`) of the
  archive was run in the sandbox on Python 3.10.20 and 3.11.18 (134 passed each; demo OK). The archive's
  SHA-256 is in the delivery message (an archive cannot contain its own hash).
- No git repository was created, so `git_sha_if_present` is null in manifests.

## Limitations

- Contract mode only; no audio/ASR/TTS/model. The reference agent is rule-based; its slot grammar is
  small (relative days, weekdays, clock times, number words one–twelve). Ambiguous times are clarified.
- Gate policy values (`min_cases=5`, mandatory cases, hard-forbidden list) are author-set policy choices,
  not discovered truths; five cases is a harness check, not an evaluation set. No confidence intervals yet.
- Evidence lives in one SQLite file: a determined local editor can alter it consistently. The gate catches
  inconsistent edits only. Defect fixtures live in the package behind an env guard (isolation is P06).
- Kill-and-resume, backup/restore and timed/interruption behavior are not in P01.
- Single author/reviewer: no inter-rater agreement; labels are `authored`, not `adjudicated`.
