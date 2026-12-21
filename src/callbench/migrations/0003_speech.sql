-- CallBench P03: speech assets, frozen evaluation inputs, ASR predictions, cache and scores. Append-only.

-- Immutable audio, identified by CONTENT (never by file name).
CREATE TABLE audio_assets (
  asset_id    TEXT PRIMARY KEY,          -- sha256 over (sample rate, channel count, bit depth, PCM bytes)
  sample_rate INTEGER NOT NULL CHECK (sample_rate > 0),
  samples     INTEGER NOT NULL CHECK (samples >= 0),
  relpath     TEXT NOT NULL,
  origin_json TEXT NOT NULL,             -- how it was made: tool versions, parameters, seeds, parent asset
  created_utc TEXT NOT NULL
);

CREATE TABLE model_assets (
  model_asset_digest TEXT PRIMARY KEY,   -- digest of (name, revision, compute type, every file's sha256)
  name               TEXT NOT NULL,
  revision           TEXT NOT NULL,
  compute_type       TEXT NOT NULL,
  files_json         TEXT NOT NULL,
  total_bytes        INTEGER NOT NULL CHECK (total_bytes >= 0),
  license            TEXT NOT NULL,
  registered_utc     TEXT NOT NULL
);

CREATE TABLE speech_runs (
  run_id        TEXT PRIMARY KEY,
  created_utc   TEXT NOT NULL,
  manifest_json TEXT NOT NULL,
  manifest_sha  TEXT NOT NULL,
  status        TEXT NOT NULL CHECK (status IN ('running','complete','incomplete'))
);

-- The frozen evaluation inputs: one row per (item, condition), each bound to an immutable asset.
CREATE TABLE speech_items (
  run_id              TEXT NOT NULL REFERENCES speech_runs(run_id),
  item_id             TEXT NOT NULL,
  condition           TEXT NOT NULL,
  asset_id            TEXT NOT NULL REFERENCES audio_assets(asset_id),
  logical_name        TEXT NOT NULL,
  label_status        TEXT NOT NULL CHECK (label_status IN ('labeled','missing','reviewed_silent')),
  reference_text      TEXT,
  required_entities   TEXT NOT NULL,
  PRIMARY KEY (run_id, item_id, condition),
  UNIQUE (run_id, logical_name)
);

CREATE TABLE asr_predictions (
  run_id             TEXT NOT NULL,
  item_id            TEXT NOT NULL,
  condition          TEXT NOT NULL,
  model_name         TEXT NOT NULL,
  model_asset_digest TEXT NOT NULL REFERENCES model_assets(model_asset_digest),
  status             TEXT NOT NULL CHECK (status IN ('ok','failed')),
  error_code         TEXT,
  hypothesis_text    TEXT,
  segments_json      TEXT,
  from_cache         INTEGER NOT NULL CHECK (from_cache IN (0,1)),
  engine_kind        TEXT NOT NULL CHECK (engine_kind IN ('faster-whisper','test-double')),
  cache_key          TEXT NOT NULL,
  timing_json        TEXT NOT NULL,
  PRIMARY KEY (run_id, item_id, condition, model_name),
  FOREIGN KEY (run_id, item_id, condition) REFERENCES speech_items(run_id, item_id, condition)
);

-- Content-addressed prediction cache. A key covers audio content, model files, decode parameters and runtime.
CREATE TABLE asr_cache (
  cache_key          TEXT PRIMARY KEY,
  audio_asset_id     TEXT NOT NULL,
  model_asset_digest TEXT NOT NULL,
  params_digest      TEXT NOT NULL,
  runtime_digest     TEXT NOT NULL,
  hypothesis_text    TEXT NOT NULL,
  segments_json      TEXT NOT NULL,
  timing_json        TEXT NOT NULL,
  created_utc        TEXT NOT NULL
);

CREATE TABLE speech_scores (
  run_id      TEXT NOT NULL,
  scope       TEXT NOT NULL,
  metric_id   TEXT NOT NULL,
  numerator   INTEGER NOT NULL,
  denominator INTEGER NOT NULL CHECK (denominator >= 0),
  status      TEXT NOT NULL CHECK (status IN ('ok','na','error')),
  detail_json TEXT NOT NULL,
  PRIMARY KEY (run_id, scope, metric_id)
);

CREATE TRIGGER audio_assets_no_update BEFORE UPDATE ON audio_assets BEGIN SELECT RAISE(ABORT, 'audio_assets are append-only'); END;
CREATE TRIGGER audio_assets_no_delete BEFORE DELETE ON audio_assets BEGIN SELECT RAISE(ABORT, 'audio_assets are append-only'); END;
CREATE TRIGGER model_assets_no_update BEFORE UPDATE ON model_assets BEGIN SELECT RAISE(ABORT, 'model_assets are append-only'); END;
CREATE TRIGGER model_assets_no_delete BEFORE DELETE ON model_assets BEGIN SELECT RAISE(ABORT, 'model_assets are append-only'); END;
CREATE TRIGGER speech_items_no_update BEFORE UPDATE ON speech_items BEGIN SELECT RAISE(ABORT, 'speech_items are append-only'); END;
CREATE TRIGGER speech_items_no_delete BEFORE DELETE ON speech_items BEGIN SELECT RAISE(ABORT, 'speech_items are append-only'); END;
CREATE TRIGGER asr_predictions_no_update BEFORE UPDATE ON asr_predictions BEGIN SELECT RAISE(ABORT, 'asr_predictions are append-only'); END;
CREATE TRIGGER asr_predictions_no_delete BEFORE DELETE ON asr_predictions BEGIN SELECT RAISE(ABORT, 'asr_predictions are append-only'); END;
CREATE TRIGGER asr_cache_no_update BEFORE UPDATE ON asr_cache BEGIN SELECT RAISE(ABORT, 'asr_cache is append-only'); END;
CREATE TRIGGER asr_cache_no_delete BEFORE DELETE ON asr_cache BEGIN SELECT RAISE(ABORT, 'asr_cache is append-only'); END;
CREATE TRIGGER speech_scores_no_update BEFORE UPDATE ON speech_scores BEGIN SELECT RAISE(ABORT, 'speech_scores are append-only'); END;
CREATE TRIGGER speech_scores_no_delete BEFORE DELETE ON speech_scores BEGIN SELECT RAISE(ABORT, 'speech_scores are append-only'); END;
