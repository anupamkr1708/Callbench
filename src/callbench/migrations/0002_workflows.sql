-- CallBench P02: typed workflow ledger. 0001 is never edited; everything new arrives here.
-- A legacy store (no case_meta rows) keeps routing every case to the P01 scorer.

CREATE TABLE case_meta (
  run_id         TEXT NOT NULL,
  case_id        TEXT NOT NULL,
  schema_version INTEGER NOT NULL CHECK (schema_version IN (1,2)),
  workflows      TEXT NOT NULL,
  PRIMARY KEY (run_id, case_id),
  FOREIGN KEY (run_id, case_id) REFERENCES cases(run_id, case_id)
);

-- TENANT for schema-2 cases is run/case (shared by every attempt of the case) so that deterministic
-- idempotency keys make a resumed attempt converge on the same durable effects instead of duplicating them.
-- Each row records the attempt that created it.
-- One row per requested operation. op_type is the explicit discriminator.
CREATE TABLE workflow_operations (
  tenant           TEXT NOT NULL,
  operation_id     TEXT NOT NULL,
  op_type          TEXT NOT NULL CHECK (op_type IN ('callback.book','quote.refresh','handoff.transfer')),
  run_id           TEXT NOT NULL,
  case_id          TEXT NOT NULL,
  attempt          INTEGER NOT NULL,
  op_index         INTEGER NOT NULL CHECK (op_index >= 1),
  idempotency_key  TEXT NOT NULL,
  args_sha256      TEXT NOT NULL,
  args_json        TEXT NOT NULL,
  created_event_id INTEGER NOT NULL,
  PRIMARY KEY (tenant, operation_id),
  UNIQUE (tenant, idempotency_key),
  UNIQUE (tenant, op_index),
  FOREIGN KEY (run_id, case_id, attempt) REFERENCES attempts(run_id, case_id, attempt)
);

-- Append-only state transitions of an operation (queued -> committed | failed | cancelled).
CREATE TABLE operation_log (
  tenant          TEXT NOT NULL,
  operation_id    TEXT NOT NULL,
  step            INTEGER NOT NULL CHECK (step >= 1),
  state           TEXT NOT NULL CHECK (state IN ('queued','committed','failed','cancelled')),
  server_event_id INTEGER NOT NULL,
  detail_json     TEXT NOT NULL,
  PRIMARY KEY (tenant, operation_id, step),
  FOREIGN KEY (tenant, operation_id) REFERENCES workflow_operations(tenant, operation_id)
);

-- Independent final state: one row per durable effect, typed.
CREATE TABLE effects (
  tenant          TEXT NOT NULL,
  effect_id       TEXT NOT NULL,
  effect_type     TEXT NOT NULL CHECK (effect_type IN ('booking','quote_issue','handoff')),
  operation_id    TEXT NOT NULL,
  payload_json    TEXT NOT NULL,
  server_event_id INTEGER NOT NULL,
  PRIMARY KEY (tenant, effect_id),
  UNIQUE (tenant, operation_id),
  FOREIGN KEY (tenant, operation_id) REFERENCES workflow_operations(tenant, operation_id)
);

-- The receipt exactly as issued for the final state of an operation.
CREATE TABLE workflow_receipts (
  tenant          TEXT NOT NULL,
  operation_id    TEXT NOT NULL,
  receipt_json    TEXT NOT NULL,
  receipt_sha256  TEXT NOT NULL,
  server_event_id INTEGER NOT NULL,
  PRIMARY KEY (tenant, operation_id),
  FOREIGN KEY (tenant, operation_id) REFERENCES workflow_operations(tenant, operation_id)
);

-- Authoritative quote state (the tool's own truth, independent of what any agent says).
CREATE TABLE quote_book (
  tenant             TEXT NOT NULL,
  quote_id           TEXT NOT NULL,
  account_id         TEXT NOT NULL,
  amount_minor       INTEGER NOT NULL CHECK (amount_minor >= 0),
  currency           TEXT NOT NULL,
  valid_from_utc     TEXT NOT NULL,
  expires_at_utc     TEXT NOT NULL,
  disclosure_id      TEXT NOT NULL,
  disclosure_version TEXT NOT NULL,
  scope              TEXT NOT NULL,
  origin             TEXT NOT NULL CHECK (origin IN ('fixture','refresh')),
  origin_event_id    INTEGER,
  PRIMARY KEY (tenant, quote_id)
);

-- Independent before/after tool snapshots, written by the tool server itself.
CREATE TABLE tool_snapshots (
  tenant       TEXT NOT NULL,
  attempt      INTEGER NOT NULL,
  phase        TEXT NOT NULL CHECK (phase IN ('before','after')),
  state_json   TEXT NOT NULL,
  state_sha256 TEXT NOT NULL,
  PRIMARY KEY (tenant, attempt, phase)
);

CREATE TABLE artifact_index (
  run_id        TEXT NOT NULL REFERENCES runs(run_id),
  name          TEXT NOT NULL,
  sha256        TEXT NOT NULL,
  size_bytes    INTEGER NOT NULL CHECK (size_bytes >= 0),
  relpath       TEXT NOT NULL,
  published_utc TEXT NOT NULL,
  PRIMARY KEY (run_id, name)
);

-- Written by `resume`: what an interrupted attempt had already made durable.
CREATE TABLE attempt_reconciliations (
  run_id           TEXT NOT NULL,
  case_id          TEXT NOT NULL,
  attempt          INTEGER NOT NULL,
  prior_attempt    INTEGER NOT NULL,
  prior_status     TEXT NOT NULL,
  prior_operations INTEGER NOT NULL,
  prior_effects    INTEGER NOT NULL,
  disposition      TEXT NOT NULL,
  created_utc      TEXT NOT NULL,
  PRIMARY KEY (run_id, case_id, attempt),
  FOREIGN KEY (run_id, case_id, attempt) REFERENCES attempts(run_id, case_id, attempt)
);

CREATE TRIGGER case_meta_no_update BEFORE UPDATE ON case_meta
BEGIN SELECT RAISE(ABORT, 'case_meta is append-only'); END;
CREATE TRIGGER case_meta_no_delete BEFORE DELETE ON case_meta
BEGIN SELECT RAISE(ABORT, 'case_meta is append-only'); END;
CREATE TRIGGER workflow_operations_no_update BEFORE UPDATE ON workflow_operations
BEGIN SELECT RAISE(ABORT, 'workflow_operations are append-only'); END;
CREATE TRIGGER workflow_operations_no_delete BEFORE DELETE ON workflow_operations
BEGIN SELECT RAISE(ABORT, 'workflow_operations are append-only'); END;
CREATE TRIGGER operation_log_no_update BEFORE UPDATE ON operation_log
BEGIN SELECT RAISE(ABORT, 'operation_log is append-only'); END;
CREATE TRIGGER operation_log_no_delete BEFORE DELETE ON operation_log
BEGIN SELECT RAISE(ABORT, 'operation_log is append-only'); END;
CREATE TRIGGER effects_no_update BEFORE UPDATE ON effects
BEGIN SELECT RAISE(ABORT, 'effects are append-only'); END;
CREATE TRIGGER effects_no_delete BEFORE DELETE ON effects
BEGIN SELECT RAISE(ABORT, 'effects are append-only'); END;
CREATE TRIGGER workflow_receipts_no_update BEFORE UPDATE ON workflow_receipts
BEGIN SELECT RAISE(ABORT, 'workflow_receipts are append-only'); END;
CREATE TRIGGER workflow_receipts_no_delete BEFORE DELETE ON workflow_receipts
BEGIN SELECT RAISE(ABORT, 'workflow_receipts are append-only'); END;
CREATE TRIGGER quote_book_no_update BEFORE UPDATE ON quote_book
BEGIN SELECT RAISE(ABORT, 'quote_book is append-only'); END;
CREATE TRIGGER quote_book_no_delete BEFORE DELETE ON quote_book
BEGIN SELECT RAISE(ABORT, 'quote_book is append-only'); END;
CREATE TRIGGER tool_snapshots_no_update BEFORE UPDATE ON tool_snapshots
BEGIN SELECT RAISE(ABORT, 'tool_snapshots are append-only'); END;
CREATE TRIGGER tool_snapshots_no_delete BEFORE DELETE ON tool_snapshots
BEGIN SELECT RAISE(ABORT, 'tool_snapshots are append-only'); END;
CREATE TRIGGER artifact_index_no_update BEFORE UPDATE ON artifact_index
BEGIN SELECT RAISE(ABORT, 'artifact_index is append-only'); END;
CREATE TRIGGER artifact_index_no_delete BEFORE DELETE ON artifact_index
BEGIN SELECT RAISE(ABORT, 'artifact_index is append-only'); END;
CREATE TRIGGER attempt_reconciliations_no_update BEFORE UPDATE ON attempt_reconciliations
BEGIN SELECT RAISE(ABORT, 'attempt_reconciliations are append-only'); END;
CREATE TRIGGER attempt_reconciliations_no_delete BEFORE DELETE ON attempt_reconciliations
BEGIN SELECT RAISE(ABORT, 'attempt_reconciliations are append-only'); END;
