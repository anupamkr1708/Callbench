-- P04 append-only evidence for model-backed runs. Earlier tables are not modified.
CREATE TABLE agent_events (
  run_id TEXT NOT NULL,
  case_id TEXT NOT NULL,
  attempt INTEGER NOT NULL,
  seq INTEGER NOT NULL,
  kind TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  payload_sha256 TEXT NOT NULL,
  created_utc TEXT NOT NULL,
  PRIMARY KEY (run_id, case_id, attempt, seq),
  FOREIGN KEY (run_id) REFERENCES runs(run_id)
);
CREATE TRIGGER agent_events_no_update BEFORE UPDATE ON agent_events BEGIN SELECT RAISE(ABORT, 'agent_events are append-only'); END;
CREATE TRIGGER agent_events_no_delete BEFORE DELETE ON agent_events BEGIN SELECT RAISE(ABORT, 'agent_events are append-only'); END;
