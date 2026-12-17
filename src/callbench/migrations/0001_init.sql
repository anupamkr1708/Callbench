-- CallBench P01 schema. Tool-state tables are namespaced by `tenant`
-- (= run_id/case_id/attempt) so baseline and candidate never share effects.

CREATE TABLE runs (
  run_id          TEXT PRIMARY KEY,
  created_utc     TEXT NOT NULL,
  mode            TEXT NOT NULL CHECK (mode IN ('contract','component','full_replay','timed_interactive')),
  agent_id        TEXT NOT NULL,
  cohort_hash     TEXT NOT NULL,
  manifest_json   TEXT NOT NULL,
  manifest_sha256 TEXT NOT NULL,
  status          TEXT NOT NULL CHECK (status IN ('running','complete','incomplete'))
);

CREATE TABLE cases (
  run_id       TEXT NOT NULL REFERENCES runs(run_id),
  case_id      TEXT NOT NULL,
  family_id    TEXT NOT NULL,
  split        TEXT NOT NULL,
  case_sha256  TEXT NOT NULL,
  label_sha256 TEXT NOT NULL,
  PRIMARY KEY (run_id, case_id)
);

CREATE TABLE attempts (
  run_id       TEXT NOT NULL,
  case_id      TEXT NOT NULL,
  attempt      INTEGER NOT NULL CHECK (attempt >= 0),
  status       TEXT NOT NULL CHECK (status IN ('running','complete','agent_error','harness_error','incomplete')),
  error_reason TEXT,
  started_utc  TEXT NOT NULL,
  finished_utc TEXT,
  PRIMARY KEY (run_id, case_id, attempt),
  FOREIGN KEY (run_id, case_id) REFERENCES cases(run_id, case_id)
);

CREATE TABLE events (
  run_id             TEXT NOT NULL,
  case_id            TEXT NOT NULL,
  attempt            INTEGER NOT NULL,
  seq                INTEGER NOT NULL CHECK (seq >= 0),
  turn_id            TEXT NOT NULL,
  event_type         TEXT NOT NULL,
  logical_time_ms    INTEGER NOT NULL CHECK (logical_time_ms >= 0),
  observed_ns        INTEGER NOT NULL CHECK (observed_ns >= 0),
  payload_schema     TEXT NOT NULL,
  payload_ref        TEXT NOT NULL,
  payload_json       TEXT NOT NULL,
  causal_parent_ids  TEXT NOT NULL,
  PRIMARY KEY (run_id, case_id, attempt, seq),
  FOREIGN KEY (run_id, case_id, attempt) REFERENCES attempts(run_id, case_id, attempt)
);

CREATE TABLE tool_operations (
  tenant           TEXT NOT NULL,
  operation_id     TEXT NOT NULL,
  run_id           TEXT NOT NULL,
  case_id          TEXT NOT NULL,
  attempt          INTEGER NOT NULL,
  op_index         INTEGER NOT NULL CHECK (op_index >= 1),
  idempotency_key  TEXT NOT NULL,
  args_sha256      TEXT NOT NULL,
  args_json        TEXT NOT NULL,
  committed        INTEGER NOT NULL CHECK (committed IN (0,1)),
  PRIMARY KEY (tenant, operation_id),
  UNIQUE (tenant, idempotency_key),
  UNIQUE (tenant, op_index),
  FOREIGN KEY (run_id, case_id, attempt) REFERENCES attempts(run_id, case_id, attempt)
);

CREATE TABLE receipts (
  tenant           TEXT NOT NULL,
  operation_id     TEXT NOT NULL,
  idempotency_key  TEXT NOT NULL,
  committed        INTEGER NOT NULL CHECK (committed IN (0,1)),
  state_version    INTEGER NOT NULL,
  tool_result_json TEXT NOT NULL,
  server_event_id  INTEGER NOT NULL,
  PRIMARY KEY (tenant, operation_id),
  FOREIGN KEY (tenant, operation_id) REFERENCES tool_operations(tenant, operation_id)
);

-- Independent final state: one row per committed booking.
CREATE TABLE bookings (
  tenant          TEXT NOT NULL,
  booking_id      TEXT NOT NULL,
  run_id          TEXT NOT NULL,
  case_id         TEXT NOT NULL,
  attempt         INTEGER NOT NULL,
  operation_id    TEXT NOT NULL,
  slot_utc        TEXT NOT NULL,
  slot_version    INTEGER NOT NULL,
  server_event_id INTEGER NOT NULL,
  PRIMARY KEY (tenant, booking_id),
  UNIQUE (tenant, operation_id),
  FOREIGN KEY (tenant, operation_id) REFERENCES tool_operations(tenant, operation_id),
  FOREIGN KEY (run_id, case_id, attempt) REFERENCES attempts(run_id, case_id, attempt)
);

CREATE TABLE scores (
  run_id             TEXT NOT NULL,
  case_id            TEXT NOT NULL,
  attempt            INTEGER NOT NULL,
  metric_id          TEXT NOT NULL,
  scope              TEXT NOT NULL,
  numerator          INTEGER NOT NULL,
  denominator        INTEGER NOT NULL,
  unit               TEXT NOT NULL,
  scorer_version     TEXT NOT NULL,
  evidence_event_ids TEXT NOT NULL,
  status             TEXT NOT NULL CHECK (status IN ('pass','fail','na','error')),
  reason             TEXT NOT NULL,
  PRIMARY KEY (run_id, case_id, attempt, metric_id),
  FOREIGN KEY (run_id, case_id, attempt) REFERENCES attempts(run_id, case_id, attempt)
);

CREATE TABLE decisions (
  decision_id     INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id          TEXT NOT NULL REFERENCES runs(run_id),
  baseline_id     TEXT,
  created_utc     TEXT NOT NULL,
  decision        TEXT NOT NULL CHECK (decision IN ('PASS','BLOCK','ERROR','HOLD')),
  exit_code       INTEGER NOT NULL,
  decision_json   TEXT NOT NULL,
  decision_sha256 TEXT NOT NULL
);

-- Append-only history: evidence rows can be inserted but never changed or removed.
CREATE TRIGGER events_no_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
CREATE TRIGGER events_no_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
CREATE TRIGGER tool_operations_no_update BEFORE UPDATE ON tool_operations
BEGIN SELECT RAISE(ABORT, 'tool_operations are append-only'); END;
CREATE TRIGGER tool_operations_no_delete BEFORE DELETE ON tool_operations
BEGIN SELECT RAISE(ABORT, 'tool_operations are append-only'); END;
CREATE TRIGGER receipts_no_update BEFORE UPDATE ON receipts
BEGIN SELECT RAISE(ABORT, 'receipts are append-only'); END;
CREATE TRIGGER receipts_no_delete BEFORE DELETE ON receipts
BEGIN SELECT RAISE(ABORT, 'receipts are append-only'); END;
CREATE TRIGGER bookings_no_update BEFORE UPDATE ON bookings
BEGIN SELECT RAISE(ABORT, 'bookings are append-only'); END;
CREATE TRIGGER bookings_no_delete BEFORE DELETE ON bookings
BEGIN SELECT RAISE(ABORT, 'bookings are append-only'); END;
CREATE TRIGGER scores_no_update BEFORE UPDATE ON scores
BEGIN SELECT RAISE(ABORT, 'scores are append-only'); END;
CREATE TRIGGER scores_no_delete BEFORE DELETE ON scores
BEGIN SELECT RAISE(ABORT, 'scores are append-only'); END;
