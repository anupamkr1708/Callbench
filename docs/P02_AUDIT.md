# P02 audit

Base: commit 8ee56fb / tree e6e623aa (verified from the supplied ZIP, SHA-256 dbe42137...). Build sandbox:
Python 3.12.3, current dependency versions (not the py311 constraints).

## Verified in the build sandbox
| check | result |
|---|---|
| baseline before changes | 221 passed, mypy strict clean, ruff clean, `demo-core` OK |
| after P02 | **506 passed** (221 legacy + 285 new), mypy strict clean (57 files), ruff check + format clean |
| coverage (in-process) | 93.24% total; real-subprocess crash tests exercise additional lines that `coverage` does not measure |
| legacy digests | `logical_output` d67fcd53...b66809 and `receipt_v1` bdeed2d9...6261 unchanged; legacy decision/ruleset/cohort hashes equal the values computed from the ORIGINAL tree |
| authored dataset | 41 schema-2 cases, all PASS under `reference`; 24 coverage families mapped (22 roadmap IDs + G01, G03); 23 negative controls executed |
| defect fixtures | 17 real defective agents; each hard invariant (12/12) has an executed fixture that the oracle catches on exactly that metric |
| real process kills | SIGKILL at 4 points (tx open, after commit, artifact tmp written, artifact renamed) + multi-crash + cross-stage crash/consent |

## Changes to existing files (additive unless stated)
* `tools/errors.py` (+ToolUnavailable), `errors.py` (+RecoveryError, BackupError), `pyproject.toml` (package-data),
  `cli.py` (schema-aware loading, new commands; legacy behaviour unchanged), `gates/gate.py` (scorer dispatch from
  PERSISTED schema, v2 digests, GatePolicyV2; legacy ruleset/hashes unchanged).
* Existing TESTS modified (3 assertions in 2 files), because migration 0002 legitimately adds tables:
  `test_baseline_integrity.py` (expected trigger set extended, still an exact equality) and
  `test_storage_and_tools.py` (migration count == number of shipped migration files, was literal 1).
  No gate, threshold or assertion was weakened.

## Findings made while building (all fixed, each now covered by a test)
1. Silent caller hung the agent: the greeting armed no silence timer.
2. Scheduler silently cancelled stale-generation frames; now delivered as audited discards.
3. Oracle compared arguments across different tools when checking idempotency (false positive on cancel).
4. Tool replies still in flight at terminal were discarded without being recorded as evidence.
5. Run finalisation counted historical interrupted attempts as open (found by the real-kill test).
6. My own matrix lacked a control for `effect_after_stop` (found by a meta-test).
Several failing tests were test-authoring errors (wrong `nth`, unsupported affirmation phrase) and were fixed in
the test, not by weakening the product.

## Honest limits
* Python 3.10/3.11 were NOT executed here (sandbox is 3.12); `tomli` fallback and 3.10 syntax are unexercised.
* Dependency lock files were not applied; newest releases were used.
* Contract mode only: typed text, scripted stimuli, simulated tools, virtual time. A04 (noise/telephone band)
  is a transcript-level analogue here; real degraded audio belongs to P03. Notice length is a declared fixture.
* The reference proposer is a bounded grammar, not an LLM (P04). Unsupported language yields clarification.
* A caller's *spoken* cancellation at the exact ms of a server resolution loses the race (documented tie rule).
* `idempotency_conflict_accepted` is detected from the trace; a correct server never produces it, so its negative
  control uses a purpose-built lenient server fixture.
* Fixed caller branches mean a defective agent that deviates from the script may yield `harness_error`
  (`caller_branch_missing`) instead of a verdict; tolerant-script cases exist where a verdict is needed.
* No wall-clock latency, RTF or accuracy numbers are claimed in P02.
