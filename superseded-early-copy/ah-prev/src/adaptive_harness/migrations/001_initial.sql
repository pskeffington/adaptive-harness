CREATE TABLE IF NOT EXISTS experiences (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  experience_id TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL,
  task_id TEXT NOT NULL,
  task_signature TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('decision', 'recovery')),
  policy_version INTEGER NOT NULL,
  arm_id TEXT NOT NULL,
  propensity REAL CHECK (propensity IS NULL OR (propensity > 0 AND propensity <= 1)),
  explored INTEGER NOT NULL,
  eligible_json TEXT NOT NULL,
  features_json TEXT NOT NULL,
  feature_version TEXT NOT NULL,
  verifier_score REAL,
  success INTEGER NOT NULL,
  passed INTEGER NOT NULL,
  verified INTEGER NOT NULL,
  error_class TEXT,
  quality REAL NOT NULL,
  reward REAL NOT NULL CHECK (reward >= 0 AND reward <= 1),
  metrics_json TEXT NOT NULL,
  trajectory_json TEXT NOT NULL,
  prev_hash TEXT NOT NULL,
  record_hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS experiences_by_policy ON experiences (policy_version, kind, seq);
CREATE INDEX IF NOT EXISTS experiences_by_signature ON experiences (task_signature, seq);

CREATE TABLE IF NOT EXISTS feedback (
  feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
  experience_id TEXT NOT NULL REFERENCES experiences(experience_id),
  source TEXT NOT NULL,
  value REAL NOT NULL CHECK (value >= 0 AND value <= 1),
  created_at TEXT NOT NULL,
  UNIQUE (experience_id, source)
);

CREATE TABLE IF NOT EXISTS policies (
  version INTEGER PRIMARY KEY,
  parent_version INTEGER REFERENCES policies(version),
  status TEXT NOT NULL CHECK (status IN ('active', 'retired', 'rolled_back')),
  body_json TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  reason TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_policy ON policies (status) WHERE status = 'active';

CREATE TABLE IF NOT EXISTS policy_events (
  event_id INTEGER PRIMARY KEY AUTOINCREMENT,
  version INTEGER NOT NULL,
  event TEXT NOT NULL,
  detail_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reflections (
  reflection_id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_signature TEXT NOT NULL,
  text TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reflections_by_signature ON reflections (task_signature, reflection_id);

CREATE TABLE IF NOT EXISTS recovery_stats (
  error_class TEXT NOT NULL,
  arm_id TEXT NOT NULL,
  successes INTEGER NOT NULL DEFAULT 0,
  failures INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (error_class, arm_id)
);

CREATE TABLE IF NOT EXISTS tool_stats (
  capability TEXT NOT NULL,
  tool TEXT NOT NULL,
  successes INTEGER NOT NULL DEFAULT 0,
  failures INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (capability, tool)
);
