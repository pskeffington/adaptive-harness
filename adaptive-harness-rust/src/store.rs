use crate::canonical::{canonicalize_value, sha256_hex};
use crate::math::LinearPosterior;
use crate::types::{ExecutionMetrics, FeedbackState, ObjectiveSpec, PolicyStage};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use thiserror::Error;

const MIGRATION_0001: &str = include_str!("../migrations/0001_m01_ledger.sql");
pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("canonical json error: {0}")]
    Canonical(#[from] crate::canonical::CanonicalError),
    #[error("math error: {0}")]
    Math(#[from] crate::math::MathError),
    #[error("contract error: {0}")]
    Contract(#[from] crate::types::ContractError),
    #[error("audit chain integrity failure at seq {0}")]
    AuditTamper(i64),
    #[error("missing posterior for arm `{0}`")]
    MissingPosterior(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedbackSubmission {
    pub feedback_id: String,
    pub episode_id: String,
    pub source_id: String,
    pub trusted: bool,
    pub new_state: FeedbackState,
    pub quality_value: Option<f64>,
    pub untrusted_weight: f64,
}

pub struct HarnessStore {
    conn: Connection,
    objective: ObjectiveSpec,
}

impl HarnessStore {
    pub fn open<P: AsRef<Path>>(path: P, objective: ObjectiveSpec) -> Result<Self, StoreError> {
        let conn = Connection::open(path)?;
        conn.execute_batch(MIGRATION_0001)?;
        Ok(Self { conn, objective })
    }

    pub fn open_in_memory(objective: ObjectiveSpec) -> Result<Self, StoreError> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(MIGRATION_0001)?;
        Ok(Self { conn, objective })
    }

    fn append_audit_tx(
        tx: &rusqlite::Transaction<'_>,
        event_kind: &str,
        payload: &serde_json::Value,
    ) -> Result<i64, StoreError> {
        let canonical = canonicalize_value(payload)?;
        let prev_hash: String = tx
            .query_row(
                "SELECT entry_hash FROM audit_chain ORDER BY seq DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or_else(|| GENESIS_HASH.to_string());
        let material = format!("{prev_hash}:{event_kind}:{canonical}");
        let entry_hash = sha256_hex(material.as_bytes());
        tx.execute(
            "INSERT INTO audit_chain (prev_hash, entry_hash, event_kind, canonical_payload) VALUES (?1, ?2, ?3, ?4)",
            params![prev_hash, entry_hash, event_kind, canonical],
        )?;
        Ok(tx.last_insert_rowid())
    }

    pub fn verify_audit_chain(&self) -> Result<bool, StoreError> {
        let mut stmt = self.conn.prepare(
            "SELECT seq, prev_hash, entry_hash, event_kind, canonical_payload FROM audit_chain ORDER BY seq ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut expected_prev = GENESIS_HASH.to_string();
        while let Some(row) = rows.next()? {
            let seq: i64 = row.get(0)?;
            let prev: String = row.get(1)?;
            let hash: String = row.get(2)?;
            let kind: String = row.get(3)?;
            let payload: String = row.get(4)?;
            let recomputed = sha256_hex(format!("{expected_prev}:{kind}:{payload}").as_bytes());
            if prev != expected_prev || hash != recomputed {
                return Err(StoreError::AuditTamper(seq));
            }
            expected_prev = hash;
        }
        Ok(true)
    }

    pub fn tamper_audit_payload_for_test(&mut self, seq: i64, forged: &str) -> Result<(), StoreError> {
        self.conn.execute(
            "UPDATE audit_chain SET canonical_payload = ?1 WHERE seq = ?2",
            params![forged, seq],
        )?;
        Ok(())
    }

    fn load_posterior_tx(
        tx: &rusqlite::Transaction<'_>,
        arm_id: &str,
    ) -> Result<LinearPosterior, StoreError> {
        tx.query_row(
            "SELECT dim, prior_lambda, prior_mean_bias, obs_precision, n_eff, precision_json, rhs_json
             FROM posteriors WHERE arm_id = ?1",
            params![arm_id],
            |row| {
                Ok((
                    row.get::<_, i64>(0)? as usize,
                    row.get::<_, f64>(1)?,
                    row.get::<_, f64>(2)?,
                    row.get::<_, f64>(3)?,
                    row.get::<_, f64>(4)?,
                    row.get::<_, String>(5)?,
                    row.get::<_, String>(6)?,
                ))
            },
        )
        .optional()?
        .ok_or_else(|| StoreError::MissingPosterior(arm_id.to_string()))
        .and_then(|(dim, prior_lambda, prior_mean_bias, obs_precision, n_eff, p_str, r_str)| {
            Ok(LinearPosterior {
                dim,
                prior_lambda,
                prior_mean_bias,
                obs_precision,
                n_eff,
                precision: serde_json::from_str(&p_str)?,
                rhs: serde_json::from_str(&r_str)?,
            })
        })
    }

    fn save_posterior_tx(
        tx: &rusqlite::Transaction<'_>,
        arm_id: &str,
        post: &LinearPosterior,
        seq: i64,
    ) -> Result<(), StoreError> {
        tx.execute(
            "UPDATE posteriors SET n_eff = ?1, precision_json = ?2, rhs_json = ?3, updated_seq = ?4 WHERE arm_id = ?5",
            params![
                post.n_eff,
                serde_json::to_string(&post.precision)?,
                serde_json::to_string(&post.rhs)?,
                seq,
                arm_id
            ],
        )?;
        Ok(())
    }

    pub fn load_all_posteriors(&self) -> Result<BTreeMap<String, LinearPosterior>, StoreError> {
        let mut stmt = self.conn.prepare(
            "SELECT arm_id, dim, prior_lambda, prior_mean_bias, obs_precision, n_eff, precision_json, rhs_json
             FROM posteriors ORDER BY arm_id ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut map = BTreeMap::new();
        while let Some(row) = rows.next()? {
            let arm_id: String = row.get(0)?;
            let dim = row.get::<_, i64>(1)? as usize;
            let prior_lambda: f64 = row.get(2)?;
            let prior_mean_bias: f64 = row.get(3)?;
            let obs_precision: f64 = row.get(4)?;
            let n_eff: f64 = row.get(5)?;
            let p_str: String = row.get(6)?;
            let r_str: String = row.get(7)?;
            map.insert(
                arm_id,
                LinearPosterior {
                    dim,
                    prior_lambda,
                    prior_mean_bias,
                    obs_precision,
                    n_eff,
                    precision: serde_json::from_str(&p_str)?,
                    rhs: serde_json::from_str(&r_str)?,
                },
            );
        }
        Ok(map)
    }

    fn compute_effective_observation(
        &self,
        state: FeedbackState,
        quality: Option<f64>,
        weight: f64,
        metrics: &ExecutionMetrics,
    ) -> Result<(f64, f64, Option<f64>), StoreError> {
        match state {
            FeedbackState::Pending
            | FeedbackState::Unknown
            | FeedbackState::Rejected
            | FeedbackState::Expired => Ok((0.0, 0.0, None)),
            FeedbackState::VerifiedSuccess => {
                let r = self.objective.reward(quality.unwrap_or(1.0), metrics)?;
                Ok((weight.clamp(0.0, 1.0), r, Some(r)))
            }
            FeedbackState::VerifiedFailure => {
                let r = self.objective.reward(0.0, metrics)?;
                Ok((weight.clamp(0.0, 1.0), r, Some(r)))
            }
            FeedbackState::Reconciled => {
                if let Some(q) = quality {
                    let r = self.objective.reward(q, metrics)?;
                    Ok((weight.clamp(0.0, 1.0), r, Some(r)))
                } else {
                    Ok((0.0, 0.0, None))
                }
            }
        }
    }

    pub fn upsert_policy_snapshot(
        &mut self,
        version: u32,
        parent_version: Option<u32>,
        stage: PolicyStage,
        spec: &serde_json::Value,
    ) -> Result<String, StoreError> {
        let tx = self.conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let canonical = canonicalize_value(spec)?;
        let digest = sha256_hex(canonical.as_bytes());
        if stage == PolicyStage::Active {
            tx.execute(
                "UPDATE policy_snapshots SET stage = 'rolled_back' WHERE stage = 'active' AND version != ?1",
                params![version],
            )?;
        }
        let seq = Self::append_audit_tx(
            &tx,
            "policy_snapshot",
            &json!({"version": version, "stage": stage.as_str(), "sha256": digest}),
        )?;
        tx.execute(
            "INSERT OR REPLACE INTO policy_snapshots (version, parent_version, stage, spec_sha256, spec_json, created_seq)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![version, parent_version, stage.as_str(), digest, canonical, seq],
        )?;
        tx.commit()?;
        Ok(digest)
    }
}

use crate::ope::is_valid_sha256_hex;
use crate::types::{TrajectoryAttempt, FEATURE_VERSION};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeIngest {
    pub episode_id: String,
    pub task_id: String,
    pub workload_class: String,
    pub purpose: String,
    pub policy_version: u32,
    pub arm_id: String,
    pub arm_sha256: String,
    pub eligible_arms: Vec<String>,
    pub features: Vec<f64>,
    pub feature_version: String,
    pub behavior_prob_raw: f64,
    pub target_probs: BTreeMap<String, f64>,
    pub initial_state: FeedbackState,
    pub initial_quality: Option<f64>,
    pub initial_weight: f64,
    pub quality_signal: String,
    pub metrics: ExecutionMetrics,
    #[serde(default)]
    pub trajectory: Vec<TrajectoryAttempt>,
}

impl HarnessStore {
    pub fn init_arm_posterior(&mut self, arm_id: &str, post: &LinearPosterior) -> Result<(), StoreError> {
        let default_sha = sha256_hex(format!("legacy-default-arm:{arm_id}").as_bytes());
        self.init_arm_posterior_with_sha256(arm_id, &default_sha, post)
    }

    pub fn init_arm_posterior_with_sha256(
        &mut self,
        arm_id: &str,
        arm_sha256: &str,
        post: &LinearPosterior,
    ) -> Result<(), StoreError> {
        if !is_valid_sha256_hex(arm_sha256) {
            return Err(StoreError::Contract(
                crate::types::ContractError::InvalidDistribution(format!(
                    "invalid arm_sha256 for `{arm_id}`"
                )),
            ));
        }
        let tx = self.conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let seq = Self::append_audit_tx(
            &tx,
            "init_posterior",
            &json!({
                "arm_id": arm_id,
                "arm_sha256": arm_sha256,
                "dim": post.dim,
                "prior_lambda": post.prior_lambda
            }),
        )?;
        tx.execute(
            "INSERT OR REPLACE INTO posteriors
             (arm_id, arm_sha256, dim, prior_lambda, prior_mean_bias, obs_precision, n_eff, precision_json, rhs_json, updated_seq)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                arm_id,
                arm_sha256,
                post.dim as i64,
                post.prior_lambda,
                post.prior_mean_bias,
                post.obs_precision,
                post.n_eff,
                serde_json::to_string(&post.precision)?,
                serde_json::to_string(&post.rhs)?,
                seq,
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn active_arm_sha256_tx(
        tx: &rusqlite::Transaction<'_>,
        arm_id: &str,
    ) -> Result<Option<String>, StoreError> {
        Ok(tx
            .query_row(
                "SELECT arm_sha256 FROM posteriors WHERE arm_id = ?1",
                params![arm_id],
                |r| r.get(0),
            )
            .optional()?)
    }

    /// Persists immutable historical episode + trajectory evidence, while updating active
    /// posteriors ONLY for the primary arm and retry attempts whose `arm_sha256` and
    /// `feature_version` match the currently registered strategy configuration.
    pub fn record_episode(&mut self, ep: &EpisodeIngest) -> Result<(), StoreError> {
        if !is_valid_sha256_hex(&ep.arm_sha256) {
            return Err(StoreError::Contract(
                crate::types::ContractError::InvalidDistribution("invalid episode arm_sha256".into()),
            ));
        }
        let tx = self.conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let (mut w_curr, mut y_curr, mut obs_r) = self.compute_effective_observation(
            ep.initial_state,
            ep.initial_quality,
            ep.initial_weight,
            &ep.metrics,
        )?;
        let seq = Self::append_audit_tx(
            &tx,
            "record_episode",
            &json!({
                "episode_id": ep.episode_id,
                "task_id": ep.task_id,
                "arm_id": ep.arm_id,
                "arm_sha256": ep.arm_sha256,
                "state": ep.initial_state.as_str(),
            }),
        )?;

        let active_sha = Self::active_arm_sha256_tx(&tx, &ep.arm_id)?
            .ok_or_else(|| StoreError::MissingPosterior(ep.arm_id.clone()))?;
        let primary_compatible =
            ep.feature_version == FEATURE_VERSION && active_sha == ep.arm_sha256;

        let mut post = Self::load_posterior_tx(&tx, &ep.arm_id)?;
        if primary_compatible {
            post.transition_observation(&ep.features, 0.0, 0.0, w_curr, y_curr)?;
        }

        let mut final_state = ep.initial_state;
        let early: Vec<(String, i64, String, Option<f64>)> = {
            let mut stmt = tx.prepare(
                "SELECT feedback_id, trusted, new_state, quality_value
                 FROM feedback_events WHERE episode_id = ?1 AND status = 'pending_episode' ORDER BY seq ASC",
            )?;
            let mapped = stmt.query_map(params![ep.episode_id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })?;
            mapped.collect::<Result<Vec<_>, _>>()?
        };

        for (fid, trusted_int, st_str, q_val) in early {
            let st = FeedbackState::from_db_str(&st_str).unwrap_or(FeedbackState::Unknown);
            let w_cand = if trusted_int == 1 { 1.0 } else { 0.25 };
            let (w_new, y_new, new_obs) =
                self.compute_effective_observation(st, q_val, w_cand, &ep.metrics)?;
            if primary_compatible {
                post.transition_observation(&ep.features, w_curr, y_curr, w_new, y_new)?;
            }
            w_curr = w_new;
            y_curr = y_new;
            obs_r = new_obs;
            final_state = st;
            tx.execute(
                "UPDATE feedback_events SET status = 'applied' WHERE feedback_id = ?1",
                params![fid],
            )?;
        }

        if primary_compatible {
            Self::save_posterior_tx(&tx, &ep.arm_id, &post, seq)?;
        }

        // Validate and apply individual non-primary trajectory attempts only when their arm_sha256 matches
        if ep.feature_version == FEATURE_VERSION {
            let mut seen_attempt_arms = std::collections::BTreeSet::new();
            seen_attempt_arms.insert(ep.arm_id.clone());
            for att in &ep.trajectory {
                if !seen_attempt_arms.insert(att.arm_id.clone()) || !is_valid_sha256_hex(&att.arm_sha256) {
                    continue;
                }
                if let Some(cur_att_sha) = Self::active_arm_sha256_tx(&tx, &att.arm_id)? {
                    if cur_att_sha == att.arm_sha256 && att.weight > 0.0 {
                        let q = att.quality.unwrap_or(if att.passed { 1.0 } else { 0.0 });
                        let r = self.objective.reward(q, &att.metrics)?;
                        let mut att_post = Self::load_posterior_tx(&tx, &att.arm_id)?;
                        att_post.transition_observation(
                            &ep.features,
                            0.0,
                            0.0,
                            att.weight.clamp(0.0, 1.0),
                            r,
                        )?;
                        Self::save_posterior_tx(&tx, &att.arm_id, &att_post, seq)?;
                    }
                }
            }
        }

        let stored_weight = if primary_compatible { w_curr } else { 0.0 };
        tx.execute(
            "INSERT INTO episodes
             (episode_id, seq, task_id, workload_class, purpose, policy_version, arm_id, arm_sha256, eligible_json,
              features_json, feature_version, behavior_prob_raw, target_probs_json, feedback_state,
              applied_weight, applied_reward, observed_reward, quality_signal, metrics_json, trajectory_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20)",
            params![
                ep.episode_id,
                seq,
                ep.task_id,
                ep.workload_class,
                ep.purpose,
                ep.policy_version,
                ep.arm_id,
                ep.arm_sha256,
                serde_json::to_string(&ep.eligible_arms)?,
                serde_json::to_string(&ep.features)?,
                ep.feature_version,
                ep.behavior_prob_raw,
                serde_json::to_string(&ep.target_probs)?,
                final_state.as_str(),
                stored_weight,
                y_curr,
                obs_r,
                ep.quality_signal,
                serde_json::to_string(&ep.metrics)?,
                serde_json::to_string(&ep.trajectory)?,
            ],
        )?;

        tx.commit()?;
        Ok(())
    }

    /// Updates durable episode feedback state and applies posterior delta ONLY if the episode's
    /// recorded `arm_sha256` and `feature_version` match the active strategy registry.
    pub fn submit_feedback(&mut self, fb: &FeedbackSubmission) -> Result<&'static str, StoreError> {
        let tx = self.conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let existing: Option<String> = tx
            .query_row(
                "SELECT status FROM feedback_events WHERE feedback_id = ?1",
                params![fb.feedback_id],
                |r| r.get(0),
            )
            .optional()?;
        if existing.is_some() {
            return Ok("duplicate_ignored");
        }

        let seq = Self::append_audit_tx(
            &tx,
            "submit_feedback",
            &json!({
                "feedback_id": fb.feedback_id,
                "episode_id": fb.episode_id,
                "state": fb.new_state.as_str(),
                "trusted": fb.trusted,
            }),
        )?;

        let ep_row: Option<(String, String, String, String, f64, f64, String)> = tx
            .query_row(
                "SELECT arm_id, arm_sha256, feature_version, features_json, applied_weight, applied_reward, metrics_json
                 FROM episodes WHERE episode_id = ?1",
                params![fb.episode_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?)),
            )
            .optional()?;

        match ep_row {
            None => {
                tx.execute(
                    "INSERT INTO feedback_events
                     (feedback_id, episode_id, source_id, trusted, new_state, quality_value, status, seq)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'pending_episode', ?7)",
                    params![
                        fb.feedback_id,
                        fb.episode_id,
                        fb.source_id,
                        if fb.trusted { 1 } else { 0 },
                        fb.new_state.as_str(),
                        fb.quality_value,
                        seq
                    ],
                )?;
                tx.commit()?;
                Ok("pending_episode")
            }
            Some((arm_id, ep_sha, feat_ver, feat_str, w_old, y_old, metrics_str)) => {
                let features: Vec<f64> = serde_json::from_str(&feat_str)?;
                let metrics: ExecutionMetrics = serde_json::from_str(&metrics_str)?;
                let eff_weight = if fb.trusted {
                    1.0
                } else {
                    fb.untrusted_weight.clamp(0.0, 0.25)
                };
                let (w_cand, y_new, obs_r) = self.compute_effective_observation(
                    fb.new_state,
                    fb.quality_value,
                    eff_weight,
                    &metrics,
                )?;
                let active_sha = Self::active_arm_sha256_tx(&tx, &arm_id)?;
                let compatible =
                    feat_ver == FEATURE_VERSION && active_sha.as_deref() == Some(ep_sha.as_str());

                let w_applied = if compatible {
                    let mut post = Self::load_posterior_tx(&tx, &arm_id)?;
                    post.transition_observation(&features, w_old, y_old, w_cand, y_new)?;
                    Self::save_posterior_tx(&tx, &arm_id, &post, seq)?;
                    w_cand
                } else {
                    0.0
                };

                tx.execute(
                    "UPDATE episodes SET feedback_state = ?1, applied_weight = ?2, applied_reward = ?3, observed_reward = ?4
                     WHERE episode_id = ?5",
                    params![fb.new_state.as_str(), w_applied, y_new, obs_r, fb.episode_id],
                )?;
                tx.execute(
                    "INSERT INTO feedback_events
                     (feedback_id, episode_id, source_id, trusted, new_state, quality_value, status, seq)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'applied', ?7)",
                    params![
                        fb.feedback_id,
                        fb.episode_id,
                        fb.source_id,
                        if fb.trusted { 1 } else { 0 },
                        fb.new_state.as_str(),
                        fb.quality_value,
                        seq
                    ],
                )?;
                tx.commit()?;
                Ok(if compatible {
                    "applied"
                } else {
                    "recorded_stale_strategy_excluded"
                })
            }
        }
    }

    /// Rebuilds posteriors for `active_registry` (`arm_id -> arm_sha256`) strictly from
    /// compatible historical episodes and compatible per-attempt trajectory observations,
    /// leaving immutable historical `episodes` rows untouched.
    pub fn reconcile_strategy_registry_on_restart(
        &mut self,
        active_registry: &BTreeMap<String, String>,
        dim: usize,
        prior_lambda: f64,
        prior_mean_bias: f64,
        obs_precision: f64,
    ) -> Result<BTreeMap<String, LinearPosterior>, StoreError> {
        for (aid, sha) in active_registry {
            if !is_valid_sha256_hex(sha) {
                return Err(StoreError::Contract(
                    crate::types::ContractError::InvalidDistribution(format!(
                        "invalid registry sha256 for `{aid}`"
                    )),
                ));
            }
        }

        let tx = self.conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let mut rebuilt: BTreeMap<String, LinearPosterior> = active_registry
            .keys()
            .map(|aid| {
                (
                    aid.clone(),
                    LinearPosterior::new(dim, prior_lambda, prior_mean_bias, obs_precision),
                )
            })
            .collect();

        {
            let mut stmt = tx.prepare(
                "SELECT arm_id, arm_sha256, feature_version, features_json, feedback_state,
                        applied_weight, applied_reward, observed_reward, trajectory_json
                 FROM episodes ORDER BY seq ASC",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let arm_id: String = row.get(0)?;
                let arm_sha: String = row.get(1)?;
                let feat_ver: String = row.get(2)?;
                if feat_ver != FEATURE_VERSION {
                    continue;
                }
                let x: Vec<f64> = serde_json::from_str(&row.get::<_, String>(3)?)?;
                let fb_state_str: String = row.get(4)?;
                let w_stored: f64 = row.get(5)?;
                let y_stored: f64 = row.get(6)?;
                let obs_r: Option<f64> = row.get(7)?;
                let traj_str: String = row.get(8)?;
                let trajectory: Vec<TrajectoryAttempt> = serde_json::from_str(&traj_str)?;

                if active_registry.get(&arm_id).map(String::as_str) == Some(arm_sha.as_str()) {
                    let w_eff = if w_stored > 0.0 {
                        w_stored
                    } else if matches!(
                        FeedbackState::from_db_str(&fb_state_str),
                        Some(
                            FeedbackState::VerifiedSuccess
                                | FeedbackState::VerifiedFailure
                                | FeedbackState::Reconciled
                        )
                    ) && obs_r.is_some()
                    {
                        1.0
                    } else {
                        0.0
                    };
                    if w_eff > 0.0 {
                        let y_eff = obs_r.unwrap_or(y_stored);
                        rebuilt
                            .get_mut(&arm_id)
                            .unwrap()
                            .transition_observation(&x, 0.0, 0.0, w_eff, y_eff)?;
                    }
                }

                let mut seen_attempt_arms = std::collections::BTreeSet::new();
                seen_attempt_arms.insert(arm_id);
                for att in &trajectory {
                    if !seen_attempt_arms.insert(att.arm_id.clone()) || att.weight <= 0.0 {
                        continue;
                    }
                    if active_registry.get(&att.arm_id).map(String::as_str)
                        == Some(att.arm_sha256.as_str())
                    {
                        let q = att.quality.unwrap_or(if att.passed { 1.0 } else { 0.0 });
                        let r = self.objective.reward(q, &att.metrics)?;
                        rebuilt.get_mut(&att.arm_id).unwrap().transition_observation(
                            &x,
                            0.0,
                            0.0,
                            att.weight.clamp(0.0, 1.0),
                            r,
                        )?;
                    }
                }
            }
        }

        let seq = Self::append_audit_tx(
            &tx,
            "reconcile_strategy_registry",
            &json!({ "active_arms": active_registry }),
        )?;
        tx.execute("DELETE FROM posteriors", [])?;
        for (aid, post) in &rebuilt {
            tx.execute(
                "INSERT INTO posteriors
                 (arm_id, arm_sha256, dim, prior_lambda, prior_mean_bias, obs_precision, n_eff, precision_json, rhs_json, updated_seq)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    aid,
                    &active_registry[aid],
                    post.dim as i64,
                    post.prior_lambda,
                    post.prior_mean_bias,
                    post.obs_precision,
                    post.n_eff,
                    serde_json::to_string(&post.precision)?,
                    serde_json::to_string(&post.rhs)?,
                    seq,
                ],
            )?;
        }
        tx.commit()?;
        Ok(rebuilt)
    }

    pub fn rebuild_posteriors_from_episodes(&self) -> Result<BTreeMap<String, LinearPosterior>, StoreError> {
        let mut active_registry = BTreeMap::new();
        let mut stmt = self
            .conn
            .prepare("SELECT arm_id, arm_sha256 FROM posteriors ORDER BY arm_id ASC")?;
        let mut rows = stmt.query([])?;
        while let Some(r) = rows.next()? {
            active_registry.insert(r.get::<_, String>(0)?, r.get::<_, String>(1)?);
        }
        let mut base = self.load_all_posteriors()?;
        for post in base.values_mut() {
            *post = LinearPosterior::new(
                post.dim,
                post.prior_lambda,
                post.prior_mean_bias,
                post.obs_precision,
            );
        }
        let mut ep_stmt = self.conn.prepare(
            "SELECT arm_id, arm_sha256, feature_version, features_json, applied_weight, applied_reward, trajectory_json
             FROM episodes ORDER BY seq ASC",
        )?;
        let mut ep_rows = ep_stmt.query([])?;
        while let Some(row) = ep_rows.next()? {
            let arm_id: String = row.get(0)?;
            let arm_sha: String = row.get(1)?;
            let feat_ver: String = row.get(2)?;
            if feat_ver != FEATURE_VERSION {
                continue;
            }
            let x: Vec<f64> = serde_json::from_str(&row.get::<_, String>(3)?)?;
            let w: f64 = row.get(4)?;
            let y: f64 = row.get(5)?;
            let traj: Vec<TrajectoryAttempt> = serde_json::from_str(&row.get::<_, String>(6)?)?;
            if w > 0.0 && active_registry.get(&arm_id) == Some(&arm_sha) {
                if let Some(post) = base.get_mut(&arm_id) {
                    post.transition_observation(&x, 0.0, 0.0, w, y)?;
                }
            }
            let mut seen = std::collections::BTreeSet::from([arm_id]);
            for att in &traj {
                if seen.insert(att.arm_id.clone())
                    && att.weight > 0.0
                    && active_registry.get(&att.arm_id) == Some(&att.arm_sha256)
                {
                    if let Some(post) = base.get_mut(&att.arm_id) {
                        let q = att.quality.unwrap_or(if att.passed { 1.0 } else { 0.0 });
                        let r = self.objective.reward(q, &att.metrics)?;
                        post.transition_observation(&x, 0.0, 0.0, att.weight.clamp(0.0, 1.0), r)?;
                    }
                }
            }
        }
        Ok(base)
    }

    pub fn episode_count(&self) -> Result<usize, StoreError> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM episodes", [], |r| r.get(0))?;
        Ok(count as usize)
    }
}
