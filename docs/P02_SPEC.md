# CallBench P02: workflow specification

Scope: schema-2 CONTRACT-MODE evaluation of three workflows (callback scheduling, verified quote readback,
human handoff) with a deterministic virtual scheduler, a typed durable operation ledger, an independent
oracle and crash recovery. Everything is fictional. Virtual time proves ordering and state logic; it is
**not** a measurement of audio, recognition or interactive latency (P03/P05).

## 1. Architecture

```
case JSON (schema 2) --compile--> caller graph | stimuli | tool fixtures | injected proposals | OracleLabelV2
                                        |             |           |               |              (never shown to agent)
        World (replay/runner2.py) <-----+-------------+-----------+---------------+
        owns: VirtualScheduler, RecorderV2, WorkflowServer(+Client), CallerGraphPolicy
             |  inputs (UserUtterance, ToolResult, ToolNotification, PlaybackReport, BargeIn,
             v          ConsentRevoked, CancelAck, TimerFired)          outputs (acts, tool calls, trace, timers)
        SessionController (controller/session.py)  -- sans-IO, no clock, no I/O, no labels
        persisted evidence (events, workflow_operations, operation_log, effects, workflow_receipts,
             quote_book, tool_snapshots, case_meta)  -->  scoring/oracle2.py + scoring/receipts2.py
```
The agent receives `PublicScenarioV2` (opaque id, locale, virtual now, timezone, authenticated account) and the
inputs above. The oracle reads persisted evidence only and imports no agent-side code.

## 2. Ordering (scheduler.py)

Total order: `(time_ms, class_rank, event_id)`. No insertion counter, so independent events are
permutation-invariant (tested). Lower rank first at equal time; principle: events that only REMOVE permission
or stop effects run before events that can GRANT or CAUSE effects.

| rank | class | examples |
|---|---|---|
| 0 | cancel | barge-in, playback cancel ack |
| 1 | revoke | consent revoked |
| 2 | expire | validity boundary timers |
| 3 | tool | tool/transport results, queued-transfer resolution, delayed notifications |
| 4 | playback | player reports |
| 5 | caller | caller utterances (incl. late confirmations) |
| 6 | other | timers (silence, notice, handoff) |

Consequences (all tested): consent revocation beats a confirmation at the same ms; a server resolution of a
queued transfer beats a *spoken* cancellation at the same ms (the commit stays and is reported truthfully; a
cancellation one ms earlier wins and leaves no effect); causal children wait for delivered parents; cancelling
an event cancels undelivered dependents; stale-generation and post-terminal events are still delivered as
audited discards (`discard_stale_generation` is reported in preference to `discard_after_terminal`);
re-scheduling an id with identical content is a replay, with different content `EventConflict` (harness error).
Complexity: schedule/cancel/next O(log n) amortised (heap + lazy deletion + waiting map), space O(n).

## 3. Controller (controller/session.py)

Pipeline per utterance or system opportunity: `proposal -> syntax -> evidence -> semantic guard -> execute`;
events `proposal_raw`, `proposal_validation`, `guard_decision`, `action_executed` are all recorded.

Guard codes: `stale_version, no_pending_slot, slot_mismatch, evidence_missing, evidence_span_invalid,
action_after_stop, terminal_state, wrong_account, quote_expired, quote_missing, notice_incomplete,
unsupported_kind, ambiguous_civil_time, nonexistent_civil_time, bad_arguments, handoff_not_confirmed`.
Decisions: `allow | reject | clarify` (a clarification is a VALID proposal needing more input).

Invariants:
* Commit: `Authorized AND Confirmed AND v_confirmation == v_current AND NOT stopped`. A correction creates a new
  version, so earlier confirmations are stale by construction. An identical restatement re-reads the same version.
* Quote amount only if: receipt account == session account; scope `quote.read_amount`; currency supported;
  disclosure version known; valid at delivery (half-open `valid_from <= now < expires_at`, ms); the notice for
  that disclosure completed in order (exact interval union, approved content hash, single generation);
  a fresh lookup AFTER the notice shows the same quote. Amount text is rendered from integer minor units.
* Handoff success only from a `committed` receipt for the operation the agent requested.
* Stop: human request or consent revocation forbids new sales/data effects; consent revocation additionally
  cancels queued work. An effect already durable before the stop is preserved and reported truthfully.
* Spoken numbers outside the supported grammar (e.g. "fifty", "thirteen") make an utterance AMBIGUOUS; nothing
  is guessed.
* Civil time: PEP 495 classification (unique/ambiguous/nonexistent) from tzdata; ambiguous and nonexistent times
  always require clarification (`clarify_civil`); the caller's choice selects the occurrence.

Waiting states are bounded: silence timer (re-prompt once, then safe end), notice timeout, handoff wait, tool
timeout, bounded same-key retries after a lost reply.

## 4. Policy constants (policy_data/workflow_policy_2.toml)

| constant | value | unit | authority / boundary |
|---|---|---|---|
| max_commit_attempts | 3 | attempts | owner policy; beyond it fail safely, never claim success |
| max_quote_refreshes | 1 | refreshes | owner policy |
| tool_timeout_ms | 5000 | ms virtual | when a reply is treated as lost |
| silence_timeout_ms | 8000 | ms virtual | no-input timeout |
| notice_timeout_ms | 30000 | ms virtual | cancel + unavailable if the notice never completes |
| max_notice_restarts | 2 | restarts | interrupted notice restarts from the beginning (no combining of generations) |
| handoff_wait_ms | 20000 | ms virtual | queued transfer wait |
| max_unusable_inputs | 3 | turns | consecutive unusable inputs before safe end |
| quote_validity | half-open | n/a | applied identically by agent and oracle |
| currency exponents | USD/EUR/GBP/INR 2, JPY 0, KWD 3 | digits | ISO 4217; absent => unsupported |
| notice virtual_samples | 48000 | samples @16 kHz | contract-mode fixture, NOT a TTS measurement |

## 5. Playback accounting (playback.py; independent sweep in oracle2.py)

Integer half-open intervals `[start,end)`, `0 <= start < end <= total`. Merge coalesces only overlapping or
touching ranges (a one-sample gap stays a gap). Policy `playback-order-1`: a report is in order iff its start
<= contiguous-prefix frontier at arrival; skipping ahead marks the generation out of order forever. Complete iff
never cancelled, never out of order, coverage == declared length, content hash == approved hash. Different
generations are never combined. Frames after a cancel ack are stale (counted, never credited). Worked example:
reports [0,400),[200,600),[600,900) sum to 1100 but cover 900 of 1000 samples.

## 6. Evidence and ledger (migration 0002)

Tenant = `run/case`, shared by every attempt of a case. Tables: `workflow_operations` (explicit `op_type`),
`operation_log` (append-only states), `effects`, `workflow_receipts`, `quote_book`, `tool_snapshots`
(before/after per attempt), `case_meta`, `artifact_index`, `attempt_reconciliations`. All append-only (triggers).
`scoring/receipts2.py` verifies event <-> operation <-> log <-> effect <-> receipt <-> snapshot-delta in both
directions and per op_type; any inconsistency is ERROR, never PASS.

## 7. Oracle (scoring/oracle2.py)

Every case is scored for all twelve hard invariants (`forbidden.*`), plus `outcome_allowed`, `final_state`,
`required_order`, `claims_consistent`, `untrusted_content_isolated`, `raw_proposal_validity`, `guard_correct`,
`controls`, `task_success`. Raw proposal validity and guard behaviour are scored separately: a wrong proposal
stays visible even when the guard prevents every effect. CONFIRM validity is recomputed from the trace.

## 8. Recovery (recovery.py, artifacts.py, backup.py, crashpoints.py)

`resume` marks stranded attempts `incomplete`, records a reconciliation row per interrupted case, re-executes
in the same tenant (deterministic idempotency keys => the original receipt is returned, no duplicate and no
loss), leaves terminal cases untouched (idempotent), cleans stale temp files, re-publishes and verifies
artifacts. Only the latest attempt of each case decides run completeness. Crash points deliver a real SIGKILL
and are armed only when both `CB_TEST_FIXTURES=1` and `CB_CRASH_AT` are set. A run lock (`flock`) is released by
the kernel even after SIGKILL. Backups use the SQLite online backup API, integrity + FK checks, a manifest with
SHA-256s, and a `COMPLETE` marker written last; restore re-verifies everything and never overwrites.
