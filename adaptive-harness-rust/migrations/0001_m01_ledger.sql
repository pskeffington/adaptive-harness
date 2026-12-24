PRAGMA journal_mode = WAL;
PRAGMA synchronous = FULL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS policy_snapshots (
    version INTEGER PRIMARY KEY CHECK (version >= 1),
    parent_version INTEGER,
    stage TEXT NOT NULL CHECK (stage IN ('draft', 'shadow', 'canary', 'active', 'quarantined', 'rolled_back')),
    spec_sha256 TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    created_seq INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS posteriors (
    arm_id TEXT PRIMARY KEY,
    arm_sha256 TEXT NOT NULL DEFAULT '',
    dim INTEGER NOT NULL CHECK (dim >= 1),
    prior_lambda REAL NOT NULL CHECK (prior_lambda > 0.0),
    prior_mean_bias REAL NOT NULL,
    obs_precision REAL NOT NULL CHECK (obs_precision > 0.0),
    n_eff REAL NOT NULL CHECK (n_eff >= 0.0),
    precision_json TEXT NOT NULL,
    rhs_json TEXT NOT NULL,
    updated_seq INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL UNIQUE CHECK (seq >= 1),
    task_id TEXT NOT NULL,
    workload_class TEXT NOT NULL CHECK (workload_class IN ('standard', 'critical')),
    purpose TEXT NOT NULL CHECK (purpose IN ('policy', 'protected', 'exploration', 'canary', 'static')),
    policy_version INTEGER NOT NULL,
    arm_id TEXT NOT NULL,
    arm_sha256 TEXT NOT NULL,
    eligible_json TEXT NOT NULL,
    features_json TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    behavior_prob_raw REAL NOT NULL CHECK (behavior_prob_raw > 0.0 AND behavior_prob_raw <= 1.0),
    target_probs_json TEXT NOT NULL,
    feedback_state TEXT NOT NULL CHECK (
        feedback_state IN ('pending', 'unknown', 'verified_success', 'verified_failure', 'reconciled', 'rejected', 'expired')
    ),
    applied_weight REAL NOT NULL CHECK (applied_weight >= 0.0 AND applied_weight <= 1.0),
    applied_reward REAL NOT NULL CHECK (applied_reward >= 0.0 AND applied_reward <= 1.0),
    observed_reward REAL,
    quality_signal TEXT NOT NULL CHECK (quality_signal IN ('semantic', 'structural', 'none')),
    metrics_json TEXT NOT NULL,
    trajectory_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS feedback_events (
    feedback_id TEXT PRIMARY KEY,
    episode_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    trusted INTEGER NOT NULL CHECK (trusted IN (0, 1)),
    new_state TEXT NOT NULL CHECK (
        new_state IN ('pending', 'unknown', 'verified_success', 'verified_failure', 'reconciled', 'rejected', 'expired')
    ),
    quality_value REAL,
    status TEXT NOT NULL CHECK (status IN ('pending_episode', 'applied', 'duplicate_ignored', 'rejected_untrusted')),
    seq INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_chain (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL,
    event_kind TEXT NOT NULL,
    canonical_payload TEXT NOT NULL
);
