# CallBench P06 | gate and release enforcement (IMPLEMENTED, NOT ACCEPTED)

Base 961ba5a. Added: preregistered release gate (card, policy, external approval, baseline history,
run ledger, seals), attestation and pre-receive hook, mutation controls for all 12 hard invariants,
demo-regression, demo-recovery, `make ci-fast`. See docs/P06_SPEC.md, P06_AUDIT.md, P06_RUNBOOK.md.

Pending: the four `git push` hook tests on a machine whose git runs hooks (WSL); a preregistered
model run; any sealed cohort (none exists, so no model release can PASS); human data; turn latency.

Correction to the P05 note below: it lists the real paired model run and WSL trace as pending. Newer
owner evidence records both (synthetic pilot 50/50, four e2e workflows 8/8, two cancellation traces,
809 tests passed with 4 Flite deselections). Those runs are descriptive and were not preregistered.

---

# CallBench P05 | timing, datasets and comparisons (NOT ACCEPTED)

Base 4af23b6. Implemented: paced playback with cancellation, split enrollment, confirmed annotation,
section 8.2 metrics, paired runner with family-clustered intervals, reports. Pending: real paired
model run, audible WSL trace, human data, turn latency. See docs/P05_AUDIT.md.

---

# CallBench P04 | model-backed replay (NOT ACCEPTED)

Base 1179d43. Implemented: planner boundary, grounding guard, spoken-1, causal sink, speech replay,
listening tool. Pending: real Qwen and Whisper runs, listening data, interruption in speech replay,
model-run crash resume, target memory measurement. See docs/P04_AUDIT.md.

---

# CallBench P01.2 | Callback receipt integrity

Base commit c7ec33b. The previous status report below is historical.
P01.1 accepted a deleted receipt while its booking and scores survived.
The independent oracle now validates the booking ledger. Invalid evidence yields ERROR
on either side of a comparison. An intact duplicate remains BLOCK. See README for digest scope.
There are 31 new tests, bringing the expected full count to 221. Use the acceptance script
to measure your local results. No database migration or dependency change is required.
P02 starts with workflow-specific validation for quote and handoff operations.

---

# STATUS — CallBench P01.1 (baseline comparison integrity)

**Phase:** P01.1 correctness and hardening milestone, stopped at its boundary. **Mode:** contract only.
**Base:** git revision `9699fea` (archive supplied by the owner). No P02 work was started.
**Next milestone:** P02 — all three workflows, full matrix (C01–H02), virtual scheduler, played-interval
accounting, kill-and-resume and backup-restore tests, per-invariant oracle mutation tests.

## Original defect (P0)

Comparing a candidate against a baseline whose stored evidence was damaged could report a false
**improvement** and a **PASS**. Reproduced on a disposable temporary SQLite database:

| Step | Original code | P01.1 |
|---|---|---|
| Baseline evaluated alone, baseline scores for `cb-001` deleted | ERROR, exit 2 | ERROR, exit 2 |
| Clean candidate compared against that baseline | **PASS, exit 0, improvements `['cb-001']`** | **ERROR, exit 2, no improvements** |

## Root cause

`gates/gate.py` decided "the baseline failed this case" from the **absence of a stored passing
`task_success` score**. Missing, truncated or tampered baseline evidence was therefore indistinguishable
from a genuine failure. Related defects found in the same code path:

- The baseline was never re-validated: attempt existence/status, trace, hashes against the dataset, and
  stored-vs-recomputed scores were only checked for the candidate.
- A missing baseline attempt raised an uncaught `KeyError` (`base_latest[case_id]`).
- A candidate case with invalid evidence counted as "not passing", producing a false **regression**.
- Stored scores that could not be parsed (bad JSON, numerator above denominator) raised uncaught
  exceptions instead of ERROR.
- An attempt row with no case row reached an `assert` in the digest step (uncaught `AssertionError`).

## Files changed

| File | Change |
|---|---|
| `src/callbench/gates/gate.py` | shared evidence inspector; baseline held to the candidate standard; orphan-attempt guard |
| `tests/contract/test_baseline_integrity.py` | new, 56 tests |
| `README.md` | one table row and two clarifying sentences |
| `STATUS.md` | this file |

Unchanged: `pyproject.toml` (the tomli correction is preserved), `Makefile`, `locks/`, `schemas/`, `policies/`,
`datasets/`, migrations, the oracle, runner, replay, digest and controller code, CLI commands and exit codes.

## Implementation decisions

- **One validator, two callers.** `_inspect_case_evidence()` returns a frozen `_CaseEvidence` whose state is
  exactly one of `pass`, `fail` or `invalid`. The candidate loop and the baseline comparison both call it,
  so the two cannot drift. It only reads; it never writes decisions.
- **No recursion.** `evaluate()` is not called for the baseline. An ordinary comparison writes exactly one
  decision row (for the candidate run); the baseline run gets none.
- **Comparison table.** valid pass/pass unchanged; pass then fail is a regression (BLOCK reason as before);
  fail then pass is an improvement; fail/fail is a persistent failure; anything involving invalid evidence is
  ERROR and is never inferred to be a failure or an improvement.
- **Valid cases are still compared when another case is invalid.** Verdict is ERROR (ERROR > BLOCK > HOLD >
  PASS), and every reason is kept; a genuine regression on a valid case is still listed.
- **Messages.** Candidate reasons are unchanged (`cb-001: ...`). Baseline reasons are prefixed
  `baseline 'base': cb-001: ...`. Existing cohort/label refusal text is unchanged.
- **Additive public surface (the only one).** `GateResult.persistent_failures` and the matching
  `persistent_failures` key in `cb gate` JSON. No schema, exit code or command changed.
- **Scorer exceptions.** The pre-existing `except Exception` around `score_attempt` is kept: it fails closed
  and records the exception type in the reason. New handling of stored-score parsing is narrow
  (`ValueError`, `TypeError`, `KeyError`).
- **No migration, no new dependency, no new production path that can weaken append-only triggers.**

## Regression test coverage

All corruption is applied to disposable per-test databases (pytest `tmp_path`). Append-only triggers are
dropped only inside those temporary files; `test_corruption_fixtures_leave_fresh_databases_protected` shows a
fresh store still carries all ten. Evidence is real: runs come from the reference agent or the TEST-ONLY
defect agents, and damage is applied to persisted rows afterwards. Existing tests were not modified.

| Required item | Tests |
|---|---|
| Original P0 reproduction | `test_original_p0_missing_baseline_scores_is_not_a_false_improvement` |
| 1 missing baseline scores | `test_01_*` |
| 2 missing only `task_success` | `test_02_*` |
| 3 missing non-task metric | `test_03_*`, `test_03b_*` (extra score row) |
| 4 tampered baseline score | `test_04_*`, `test_04b_*`, `test_04c_*` (2 unreadable-row cases) |
| 5 missing baseline attempt | `test_05_*` |
| 6 incomplete attempt | `test_06_*` (incomplete, running, harness_error) |
| 7 truncated trace | `test_07_*` |
| 8 changed label hash | `test_08_*` |
| 9 changed case hash | `test_09_*`, `test_09b_*` |
| 10 missing baseline execution | `test_10_*` |
| 11 incomplete execution | `test_11_*` (2), `test_11b_*` (cohort mismatch) |
| 12 failing baseline corrected | `test_12_*` (3 defects), `test_12b_*` |
| 13 candidate regression | `test_13_*` (3 defects), `test_13b_*` persistent, `test_13c_*` mixed |
| 14 clean identical | `test_14_*` |
| 15 invalid candidate | `test_15_*` (truncated, missing scores, incomplete attempt) |
| 16 invalid baseline | `test_16_*`, `test_16b_*` |
| 17 no extra decision writes | `test_17_*`, `test_17b_*`, `test_17c_*` (evidence unchanged) |
| 18 CLI | `test_18_*` (damaged baseline, exit 2), `test_18b_*` (valid failing baseline) |
| Shared validation parity | `test_candidate_and_baseline_share_one_validation_path` (7 damage kinds) |
| Hardening paths | `test_19_*` forged evidence that breaks the scorer, `test_20_*` evidence recorded as invalid, `test_21_*` case outside dataset, `test_22_*` orphan attempt |
| Digest and protections | `test_digest_is_unchanged_by_p01_1`, `test_corruption_fixtures_leave_fresh_databases_protected` |

Existing tests already related to this area (`test_defects_are_blocked_with_real_evidence`,
`test_baseline_with_different_labels_is_refused`, `test_cli_pass_block_and_exit_codes`) were left as they are;
the new file adds stricter assertions on the same behaviour rather than editing them.

## Executed results (real runs, final code)

Environment: **Linux x86_64 cloud sandbox, NOT the owner's HP laptop and NOT WSL2.** Interpreters
Python 3.10.22, 3.11.18 and 3.12.3 (not 3.11.16); SQLite 3.53.1 (3.10), 3.55.0 (3.11), 3.45.1 (3.12).
Locks `constraints-py310.txt` / `constraints-py311.txt` were used for 3.10 / 3.11; 3.12 used the 3.11 lock.

| Check | Result |
|---|---|
| Sandbox reproduction of the original baseline (Python 3.12.3) | 134 passed; 1624 statements; 125 uncovered; 92.30295566502463% (identical to the owner's numbers) |
| `pytest`, final code | **190 passed** on 3.10.22, 3.11.18 and 3.12.3 (134 original + 56 new) |
| Original 134 tests alone | 134 passed |
| Test split | unit 62, contract 105, integration 12, property 3, mutation 8 |
| New tests against the original gate logic (plus an empty `persistent_failures` field, to isolate behaviour) | 36 failed, 20 passed; the 20 are guards that confirm preserved behaviour |
| Line coverage (3.11.18, `--source=src/callbench`) | 1655 statements, 112 uncovered, **93.23262839879155%**; `gates/gate.py` 186 statements, 7 uncovered |
| `make doctor`, `make lint`, `make typecheck`, `make demo-core` | passed on 3.10, 3.11 and 3.12 (mypy strict, 31 source files) |
| `make schemas` | 12 schemas, no drift on all three |
| `ruff format --check` | clean |
| Reference logical digest (`cb digest`, test, CLI) | `d67fcd538b371dfb74b52b94a20587afb32e6d5415fc1d393365b577bfb66809`, unchanged |
| Offline runtime integration (`test_no_network.py`) | passed |
| `make test-fast` wall time, one run per interpreter | 6.5 s (3.11), 7.2 s (3.10), 6.6 s (3.12) |
| CLI, original P0 scenario | ERROR, exit 2, improvements `[]`, regressions `[]` |
| CLI, failing baseline vs corrected candidate | PASS, exit 0, improvements `['cb-001']` |
| Mutation check of the fix | 7 re-introduced bug variants all caught by the new tests; 2 further variants were equivalent mutants (an earlier guard shadows them) |

## Remaining limitations

- Evidence lives in one SQLite file. The gate catches inconsistent edits, not a careful forger who rewrites
  events, payload references and scores consistently. P01.1 narrows this (the scorer failing on such
  evidence is now ERROR in both runs) but does not remove it. Signed manifests remain out of scope.
- The `except Exception` around the scorer stays broad (fail-closed, reason visible). Whether scorer
  programming errors should instead propagate is an open design choice.
- The digest step (`replay/digest.py`) still contains `assert`s. The gate now refuses the known way to reach
  them (an attempt with no case row); other manufactured inconsistencies were not enumerated.
- If one baseline case is invalid, other cases are still compared and reported next to the ERROR.
- The baseline is re-scored on every `cb gate` call that names it (trivial at five cases).
- Five cases are a harness check, not an evaluation set. Contract mode only; no audio, models or network.
- Defect fixtures still ship in the package behind an env guard (isolation is a P06 deliverable).

## Unexecuted verification steps (run these yourself, from WSL)

- The whole suite, `make doctor`, `make lint`, `make typecheck`, `make schemas`, `make demo-core` and coverage
  on **your** Python 3.11.16 / SQLite 3.53.1 / WSL2 environment.
- `git apply --check callbench-p01.1.patch` and `git apply` inside **your** repository (it was checked only
  against a scratch repository built from your `callbench-p01-9699fea.zip`).
- No git repository was shipped, so `git_sha_if_present` in manifests is null for runs made from the archive.

```bash
cd ~/path/to/your/callbench          # your existing repo, on 9699fea
git status --short                   # expect clean
git apply --check ../callbench-p01.1.patch && git apply ../callbench-p01.1.patch
source .venv/bin/activate
make doctor && make test-fast && make lint && make typecheck && make schemas && make demo-core
python -m coverage run --source=src/callbench -m pytest -q && python -m coverage report --precision=4
git status --short                   # schemas/ should show no changes
```

Expected: 190 passed, schemas unchanged, digest `d67fcd53...b66809`.

---

# Earlier milestone (P01) record, kept for history

The P01 acceptance table and limitations below are kept unchanged. The original P01 executed-results
tables (134 tests, 92% coverage) are superseded by the P01.1 results above and were removed.

## Acceptance criteria (roadmap, P01)

| Criterion | Evidence |
|---|---|
| Clean run passes | `test_clean_run_passes_every_case`; demo step 1 (PASS, exit 0) |
| Deliberate duplicate fails | demo step 3 (BLOCK, exit 1, "HARD VIOLATION forbidden.duplicate_commit") |
| Invalid label yields ERROR | CLI exits 2 with code `contract_invalid`; gate ERROR on post-run label change |
| Missing evidence cannot pass | mandatory case absent → ERROR; truncated/tampered/unfinished → ERROR; small cohort → HOLD |
| Rerun gives the same logical digest | identical across two runs and across fresh databases |

## Unexecuted checks, P01 wording (superseded by the P01.1 list above)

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

## P02 and P03 (added)
* P02: schema-2 workflows (callback, verified quote, handoff), virtual scheduler, typed ledger, independent
  oracle, crash recovery. See `docs/P02_SPEC.md`, `docs/P02_AUDIT.md`.
* P03: real speech pipeline code (FFmpeg, eSpeak NG, Flite, Faster-Whisper INT8), exact WER/entity scoring,
  frozen content-addressed assets, stale-cache protection. See `docs/P03_SPEC.md`, `docs/P03_AUDIT.md`,
  `docs/WSL_RUNBOOK.md`. Whisper accuracy/RTF/memory numbers are NOT produced in the build sandbox.
