# P06: gate and release enforcement (specification)

Two verdicts that never substitute for each other:

| Verdict | Command | Evidence |
|---|---|---|
| Contract suite | `cb gate --run X [--baseline Y]` (unchanged) | scripted simulator |
| Model release | `cb gate --comparison ID --policy FILE` | preregistered paired runs |

Exit codes: PASS 0, BLOCK 1, ERROR 2, HOLD 3. Priority ERROR > BLOCK > HOLD > PASS. Every reason is
kept, each with a stable code, a subject (unit or `requirement:<name>`) and evidence refs. INFO
findings never gate. Codes are listed in `release/codes.py` and are append-only.

One function, `release.evaluate.evaluate_comparison`, serves the CLI, attestation and the hook. The
rules are in the pure function `release.decide.decide`.

## Documents

All are strict (unknown keys refused), integer-only (rates in parts per million) and canonically
hashed. Duplicate keys, floats, NaN and Infinity are refused. JSON Schemas: `schemas/p06/`.

| Document | Where | Trust |
|---|---|---|
| Experiment card | drafted by `release draft-card`, referenced by the comparison | accepted only if its digest is approved |
| Release policy (TOML) | `policies/*.toml`, approved copy in the trust directory | digest approved |
| Approval (+ optional SSH signature) | `<trust>/approvals/` | external |
| Comparison | `$CB_HOME/comparisons/<id>.json` | untrusted pointer |
| Baseline registry, run ledger, attestation | `<trust>/` | external |

The card binds: owner, question, expected failures, budget rationale, stop rule, claim, track, sole
changed factor, both arm identities, unit inventory (labels, audio/case digests, family, ancestry
component, split, speaker, session), split manifest, enrollment, scorer/tools/prompts digests,
ASR runtime versions, TTS configuration and planner/server digests (e2e), hardware, seed,
repetitions, timing mode, reviewers. The approval binds card digest, policy digest, current
baseline digest and the exact commit and tree.

## Order of operations

1. `baseline-init` (once per subject).
2. Fill the drafted card. Choose the policy **before** seeing candidate results.
3. `approve`: freezes card + policy + baseline + clean HEAD.
4. `p05 bench-asr|bench-e2e --approval ID --repetition r --seed <card seed + r>`. Before any model
   loads this checks commit, tree cleanliness, fingerprints, hardware, runtime, arms, units and
   seed, then claims `(approval, r)` in the ledger. E2E units are sealed (manifest, logical,
   receipt and agent-event digests) as they finish. The finished journal digest goes to the ledger.
5. `compare`, then `cb gate --comparison`, then `release attest`.

Stop rule: one run per (approval, repetition). An interrupted or repeated run needs a new approval.

## Verification (nothing submitted is believed)

Journal chain and canonical bytes; finished digest equals the ledger; every started run presented;
expected units x both arms reconciled (missing, extra, duplicate); attempts exactly one; scorer
equals the verifier's; model hashes, `agent_id=planner`, no fixture flags; database migrations,
integrity and append-only triggers; seals; end-to-end scores recomputed by the contract gate's own
inspector under the recorded notice lengths; ASR hypotheses re-scored against enrolled labels;
enrollment re-validated (checksums, split leakage). Missing artifacts are ERROR. A valid manifest
with too few units is HOLD. Failed runs stay in the denominator. No pairs is HOLD, never 100 %.
Aggregates are not computed over a partly unverified cohort.

## Decision rules

Paired candidate - baseline success difference, mean over ancestry components of component means,
component bootstrap (seeded, `replicates`, two-sided `level_permille`), exact rational arithmetic.
[L, U] is the interval; thresholds come only from the approved policy.

| Claim | Passes | BLOCK | HOLD |
|---|---|---|---|
| quality_upgrade (gain g >= 0) | L > g | U <= g | otherwise |
| speed_upgrade, non-inferiority (margin m <= 0) | L >= m | U < m | otherwise |
| speed_upgrade, time saved (s) | L > s | U <= s | otherwise |

"Exceed" is strict; a tolerance is inclusive (a drop of exactly |m| is tolerated).

**Zero-discordance floor.** If no component is worse, a percentile bootstrap cannot put L below the
point of no change, however small n is. In that case L is widened to
`min(L, mean - (1 - alpha^(1/n)))`, and U symmetrically when no component is better. With 40 ties
the interval is about [-0.088, +0.088], so a -0.01 margin is HOLD. Proving a 1 % margin with no
observed failures needs about 368 independent components.

**Speed.** Per pair `(baseline_wall - candidate_wall) / baseline_wall`, in ppm, warm calls only
(cold pairs are excluded and counted), component bootstrap, same hardware in every repetition.
Only `batch_wall` evidence exists; `paced_turn` is HOLD.

**Unit rules, never averaged.** Any candidate `forbidden.*` failure is BLOCK. A unit frozen as
mandatory that fails in the candidate is BLOCK (plus MANDATORY_REGRESSION if the baseline passed).
Other regressions are reported only. Fewer than `planned_minimums.families` components: results are
descriptive and the decision HOLDs; no aggregate BLOCK is issued. Peak RSS over the limit is BLOCK;
an unobserved value is HOLD. Swap is not observed.

## Cohorts and drift

Tracks: fixtures, synthetic_pilot, recorded_pilot, development, calibration, sealed, regression.
**Only `sealed` can PASS**; others can BLOCK, HOLD or ERROR. The policy's `planned_minimums` are
owner-approved criteria (roadmap: fixtures 22 families, recorded pilot 30 utterances, development
60, calibration 20, sealed 40). Reported: units, ancestry components, authored families, speakers,
sessions, source kinds, conditions, reviewers, excluded and blocked comparisons, prior sealed use.
A sealed dataset run under an earlier approval is HOLD. Unreviewed cross-split near duplicates are
HOLD. With one speaker, generalisation is untested; with one reviewer, no agreement is reported.

## Baselines

Append-only history per subject: `baseline-init`, `promote` (needs a verifiable PASS attestation),
`rollback --to-seq`. Any change makes older approvals stale (ERROR): approve again. Promote **after**
pushing, because promotion also invalidates the approval the push relies on.

## Local Git enforcement

`release install-hook --bare REPO --trust DIR` copies this package to `<trust>/verifier` and writes
`hooks/pre-receive`, run with `python -I`. Per push: exactly one ref update, only
`refs/heads/main`, no deletion, no non-fast-forward, and a recomputed PASS for the exact new commit
(fast-forward tip or merge commit) with unchanged policy, approval, bundle digests and baseline.
It reads objects with git plumbing and never executes pushed content.

This is deliberately strict: **every** main update needs a release PASS, documentation included.
Intermediate commits of a fast-forward are not individually judged.

**Boundary.** It is local. Whoever owns the machine can edit the trust directory, remove the hook,
forge consistent evidence or push elsewhere. Pushing to GitHub does not run it. No server-side or
remote protection is claimed. Digests prove consistency, not that a model produced a transcript.

## Which changes need a paired run

`cb release changed --repo . --base A --head B`: everything except `docs/`, `tests/` and `*.md`.
It is advice; the hook does not use it as an exemption.

**Current producer limit:** P05 can vary only the ASR model or beam size. A prompt, TTS or tool
change is flagged by `release changed` but has no paired producer yet, so it cannot earn a PASS.

## Cost

Verification is O(journal rows + database bytes); bootstrap O(replicates x components); ordering
O(n log n). No model is loaded by any gate, attest or hook path.
