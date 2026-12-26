# P06 audit

**Status: implemented; NOT accepted.** Four `git push` hook tests have not executed (below).

## Base

Archive `CallBench-P053-source.zip` reproduces tree `a8b768e77197323e3d4e9d22087d86fbeb07d1bb`; its
comment and the cloned repository give commit `961ba5a6793127a6707976a60a27dea6823c523a`.
Untouched baseline here: Ruff and format clean, Mypy strict clean (98 files), 812 passed and
1 skipped (813 collected, equal to the owner's 809 passed + 4 deselected).

## Gaps found in P05.3, and the test that now covers each

| Gap | Change | Test |
|---|---|---|
| Runs not bound to commit, approval or policy | binding block, ledger, preflight | `test_historical_unpreregistered_journal_cannot_authorize` |
| E2E report reads stored scores, never rescores | contract gate inspector reused per arm | `test_edited_score_is_detected` |
| Voice-timed workflow policy not recorded, so runs could not be re-verified | notice lengths in binding | `test_altered_notice_lengths_are_detected` |
| Database rows not anchored to the journal | per-unit seals | `test_edited_score_is_detected` |
| A re-chained journal is internally valid | finished digest in external ledger | `test_rechained_forgery_is_caught_by_the_external_anchor` |
| Float bootstrap makes threshold equality fragile | rational arithmetic | `test_quality_threshold_equality_is_exact` |
| Percentile bootstrap certifies all-tie data at [0, 0] | zero-discordance floor | `test_ties_cannot_prove_a_tight_margin` |

## Status discrepancies

`STATUS.md` (P05) lists the paired model run and WSL trace as pending. Newer owner evidence records
them (pilot 50/50, e2e 8/8, two traces, 809 passed + 4 Flite deselections). Those logs do not name
the four deselected tests. The likely four are the Flite cases in
`tests/p03/test_p03_audio_tts.py`, which need `flite` with `slt` and `kal16`; unconfirmed. All ran
and passed here.

## Measured model results (owner evidence, not re-run, not altered)

| Measure | base.en | tiny.en |
|---|---:|---:|
| Item passes (synthetic pilot, 25 items, 13 families) | 3/25 | 1/25 |
| Word errors | 87/174 | 98/174 |
| Four-workflow e2e task success | 1/4 | 0/4 |

`v2-q01` passed with base.en and failed with tiny.en. These support no upgrade. They were not
preregistered, so the P06 gate returns ERROR for those journals. `v2-q01` is a candidate for
`mandatory_units` in an e2e policy; the owner decides before the next run.

## Executed checks

Sandbox: Linux x86_64, 1 logical CPU, 3.9 GiB. Python 3.11.16, SQLite 3.55.0, Ruff 0.17.7,
Mypy 2.5.0, pytest 9.2.0, pydantic 2.14.4, git 2.43.0, OpenSSH 9.6p1, FFmpeg 6.1.1,
eSpeak NG 1.51, Flite 2.2.

`make ci-fast PY=python` on a fresh clone of the base with the patch series applied:

- Ruff lint and format: clean. Mypy strict: clean, 122 files. P06 schemas: 8 match.
- pytest: 963 passed, 5 skipped, 0 failed, 0 deselected, 148 s (183 s for the whole target).
  155 tests are new (151 passed, 4 skipped).
- Mutation controls: 12/12 caught, each with a passing clean control. Both demos passed.

Skipped:

- 1 llama.cpp protocol test: assets not set (also skipped at baseline).
- 4 `git push` tests: this sandbox's git ignores repository hooks. The same scenarios passed by
  running the installed hook script with git's stdin protocol. **git's own hook invocation and
  object quarantine are unverified.**

The roadmap goal of a fast suite under 60 s is **not met here**: 148 s on one CPU, against 72 s for
the untouched base, so P06 roughly doubles suite time (git and subprocess tests). It was not
measured with three warm runs.

No model, ASR, llama.cpp, WSL, device, latency or human check was run for P06.

## Adversarial cases added

| Test (`tests/p06/test_adversarial.py`) | Input and path | Required | Measured |
|---|---|---|---|
| `test_adv1_variant_flooding_cannot_manufacture_an_upgrade` | 40 variants of one family pad the pooled rate; statistics | not PASS | BLOCK |
| `test_adv2_symlinked_experiment_cannot_pull_evidence_from_outside` | experiment directory is a symlink; comparison to journal | ERROR | ERROR |
| `test_adv3_self_consistent_rebinding_to_another_commit` | re-chained journal names another commit; binding | ERROR | ERROR |
| `test_adv4_smuggled_override_in_the_comparison` | extra `decision`/`summary` keys; incoming manifest | ERROR | ERROR |
| `test_adv5_non_finite_or_float_threshold` | `nan`, `-inf`, `0.05`; policy loader | ERROR | ERROR |

## Requirement, code, test

| # | Requirement | Code (`src/callbench/`) | Tests (`tests/p06/`) |
|---|---|---|---|
| 1 | Separate release gate, records, exit codes | `release/{models,codes,evaluate}.py`, `cli.py` | `test_cli_exit_codes`, `test_cli_mixed_priorities_keep_every_reason`, `test_priority_over_every_combination` |
| 2 | Freeze, approve, baseline, no self-approval | `release/{trust,binding}.py` | `test_candidate_cannot_approve_itself`, `test_signed_approvals`, `test_promotion_and_rollback_control_staleness` |
| 3 | Reconciliation and verification | `release/evidence.py`, `evidence_db.py` | `test_omitted_failure_extra_and_duplicate_units`, `test_release_e2e.py` |
| 4 | Priorities, intervals, hard failures | `release/{decide,stats}.py` | `test_decide.py` |
| 5 | Cohorts and drift | `release/{decide,units}.py` | `test_sealed_set_cannot_be_reused`, `test_split_contamination_and_audio_drift`, `test_scorer_change_requires_a_new_run` |
| 6 | Mutation controls, no leakage | `controls/mutation_controls.py` | `test_mutations_and_demos.py` |
| 7 | Demos and offline CI | `controls/demos.py`, `Makefile` | `test_demo_*` |
| 8 | Git enforcement | `release/{attest,hook}.py` | `test_git_enforcement.py` |
| 9 | Typed, fail closed, atomic | `release/strictio.py` | `test_contracts.py` |

## Residual risks and limits

- Evidence is produced by the candidate's own harness. Transcripts and wall times are as that
  process recorded them; the verifier cannot prove a model ran or that timings are honest.
- The trust-directory owner can override everything. Enforcement is local only.
- Only ASR model and beam size can be compared. Prompt, TTS and tool changes have no paired
  producer and so cannot earn a PASS.
- The hook requires a release PASS for every main update, documentation included.
- A release PASS needs a sealed cohort; none exists.
- `cb gate` without `--repo` does not inspect the commit tree (reported as
  SOURCE_TREE_NOT_VERIFIED). P06.1 treats this as ERROR. With --repo, the CLI checks HEAD.
  Explicit replay and the receiving hook verify the specified commit. P06.1 also makes the
  Git push tests mandatory. The preceding measurements describe the original delivery.
- The hook uses the interpreter and site-packages that installed it.
- `policies/*.toml` are proposals. The synthetic pilot was already observed, so its thresholds are
  not blind.
- Paced turn latency and swap are not measured.

## Readiness

| | State |
|---|---|
| Implementation | Complete for the listed requirements; acceptance pending the 4 `git push` tests |
| Contract suite | Passing in the sandbox; WSL run pending |
| Model release | **Not ready.** No approved policy, preregistered run or sealed data |
