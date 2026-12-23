CREATE TABLE experiences (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  experience_id TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL,
  task_id TEXT NOT NULL,
  task_signature TEXT NOT NULL,
  policy_version INTEGER NOT NULL,
  secondary_version INTEGER,
  secondary_share REAL NOT NULL,
  arm_id TEXT NOT NULL,
  arm_sha256 TEXT NOT NULL,
  propensity REAL NOT NULL CHECK (propensity > 0 AND propensity <= 1),
  explored INTEGER NOT NULL,
  eligible_json TEXT NOT NULL,
  features_json TEXT NOT NULL,
  feature_version TEXT NOT NULL,
  quality_signal TEXT NOT NULL CHECK (quality_signal IN ('semantic', 'structural', 'none')),
  quality REAL CHECK (quality IS NULL OR (quality >= 0 AND quality <= 1)),
  passed INTEGER NOT NULL,
  error_class TEXT,
  reward REAL CHECK (reward IS NULL OR (reward >= 0 AND reward <= 1)),
  metrics_json TEXT NOT NULL,
  trajectory_json TEXT NOT NULL,
  prev_hash TEXT NOT NULL,
  record_hash TEXT NOT NULL
);
CREATE INDEX experiences_by_pair ON experiences (policy_version, secondary_version, seq);

CREATE TABLE chain_anchor (
  anchor_id INTEGER PRIMARY KEY CHECK (anchor_id = 1),
  seq INTEGER NOT NULL,
  record_hash TEXT NOT NULL
);

CREATE TABLE feedback (
  experience_id TEXT NOT NULL REFERENCES experiences(experience_id) ON DELETE CASCADE,
  source TEXT NOT NULL,
  value REAL NOT NULL CHECK (value >= 0 AND value <= 1),
  created_at TEXT NOT NULL,
  PRIMARY KEY (experience_id, source)
);

CREATE TABLE policies (
  version INTEGER PRIMARY KEY,
  parent_version INTEGER REFERENCES policies(version),
  comparator_version INTEGER REFERENCES policies(version),
  window_start INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL CHECK (status IN ('active', 'canary', 'retired', 'rejected', 'rolled_back', 'incompatible')),
  confirmed INTEGER NOT NULL CHECK (confirmed IN (0, 1)),
  looks_done INTEGER NOT NULL DEFAULT 0,
  quality_offset REAL NOT NULL DEFAULT 0,
  body_json TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  reason TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX one_active_policy ON policies (status) WHERE status = 'active';
CREATE UNIQUE INDEX one_canary_policy ON policies (status) WHERE status = 'canary';

CREATE TABLE policy_events (
  event_id INTEGER PRIMARY KEY AUTOINCREMENT,
  version INTEGER NOT NULL REFERENCES policies(version),
  event TEXT NOT NULL,
  detail_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE lessons (
  lesson_id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_signature TEXT NOT NULL,
  text TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE (task_signature, text)
);

CREATE TABLE recovery_stats (
  error_class TEXT NOT NULL,
  arm_id TEXT NOT NULL,
  pulls INTEGER NOT NULL,
  reward_sum REAL NOT NULL,
  PRIMARY KEY (error_class, arm_id)
);

CREATE TABLE tool_stats (
  capability TEXT NOT NULL,
  tool TEXT NOT NULL,
  successes INTEGER NOT NULL,
  failures INTEGER NOT NULL,
  PRIMARY KEY (capability, tool)
);
