use crate::math::{cholesky_spd, solve_cholesky, DEFAULT_CHOLESKY_JITTER};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

pub const T_CRIT_95_DF9: f64 = 2.262_157_162_740_991_5;

#[derive(Debug, Error, PartialEq)]
pub enum OpeError {
    #[error("invalid target or behavior propensity distribution: {0}")]
    InvalidDistribution(String),
    #[error("non-finite observation encountered")]
    NonFiniteObservation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoggedEpisode {
    pub seq: u64,
    pub x: Vec<f64>,
    pub chosen_arm: String,
    pub eligible_arms: Vec<String>,
    pub behavior_prob_raw: f64,
    pub target_probs: BTreeMap<String, f64>,
    pub reward: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrOpeReport {
    pub status: String,
    pub total_episodes: usize,
    pub observed_episodes: usize,
    pub missing_episodes: usize,
    pub missing_rate: f64,
    pub dr_estimate_clipped: f64,
    pub dr_estimate_raw: f64,
    pub clipping_sensitivity: f64,
    pub std_error: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub ess: f64,
    pub overlap_violations: usize,
}

fn t_crit_95_two_sided(df: usize) -> f64 {
    match df {
        1 => 12.706_204_736_432_095,
        2 => 4.302_652_729_911_275,
        3 => 3.182_446_305_284_263,
        4 => 2.776_445_105_197_798_7,
        5 => 2.570_581_836_614_739_5,
        6 => 2.446_911_848_791_680_6,
        7 => 2.364_624_251_010_299_3,
        8 => 2.306_004_135_033_370_4,
        9 => T_CRIT_95_DF9,
        10 => 2.228_138_851_964_938_5,
        _ => {
            let z = 1.959_963_984_540_054f64;
            let v = df as f64;
            let g1 = (z.powi(3) + z) / (4.0 * v);
            let g2 = (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / (96.0 * v * v);
            z + g1 + g2
        }
    }
}

pub fn evaluate_cross_fitted_dr(
    episodes: &[LoggedEpisode],
    dim: usize,
    ridge_lambda: f64,
    clip_min_prob: f64,
    n_folds: usize,
) -> Result<DrOpeReport, OpeError> {
    let total = episodes.len();
    let observed: Vec<&LoggedEpisode> = episodes.iter().filter(|e| e.reward.is_some()).collect();
    let missing = total - observed.len();
    let folds_k = n_folds.max(2);

    if observed.len() < (folds_k * 2).max(4) {
        return Ok(DrOpeReport {
            status: "INSUFFICIENT_EVIDENCE".to_string(),
            total_episodes: total,
            observed_episodes: observed.len(),
            missing_episodes: missing,
            missing_rate: if total > 0 { missing as f64 / total as f64 } else { 0.0 },
            dr_estimate_clipped: 0.0,
            dr_estimate_raw: 0.0,
            clipping_sensitivity: 0.0,
            std_error: 0.0,
            ci95_low: 0.0,
            ci95_high: 0.0,
            ess: 0.0,
            overlap_violations: 0,
        });
    }

    let mut folds: Vec<Vec<&LoggedEpisode>> = vec![Vec::new(); folds_k];
    for (idx, ep) in observed.iter().enumerate() {
        folds[idx % folds_k].push(*ep);
    }

    let mut all_arms = BTreeSet::new();
    for ep in &observed {
        for a in &ep.eligible_arms {
            all_arms.insert(a.clone());
        }
    }

    let mut dr_terms_raw = Vec::with_capacity(observed.len());
    let mut dr_terms_clipped = Vec::with_capacity(observed.len());
    let mut weights_clipped = Vec::with_capacity(observed.len());
    let mut overlap_violations = 0usize;

    for k in 0..folds_k {
        let mut arm_thetas: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for a in &all_arms {
            let mut p = vec![0.0f64; dim * dim];
            for i in 0..dim {
                p[i * dim + i] = ridge_lambda;
            }
            let mut b = vec![0.0f64; dim];
            if dim > 0 {
                b[0] = ridge_lambda * 0.5;
            }
            for (j, fold) in folds.iter().enumerate() {
                if j == k {
                    continue;
                }
                for ep in fold {
                    if ep.chosen_arm == *a {
                        if let Some(r) = ep.reward {
                            if !r.is_finite() || ep.x.len() != dim {
                                return Err(OpeError::NonFiniteObservation);
                            }
                            for r_i in 0..dim {
                                for c_i in 0..dim {
                                    p[r_i * dim + c_i] += ep.x[r_i] * ep.x[c_i];
                                }
                                b[r_i] += r * ep.x[r_i];
                            }
                        }
                    }
                }
            }
            let l = cholesky_spd(&p, dim, DEFAULT_CHOLESKY_JITTER)
                .map_err(|_| OpeError::NonFiniteObservation)?;
            let theta = solve_cholesky(&l, &b, dim).map_err(|_| OpeError::NonFiniteObservation)?;
            arm_thetas.insert(a.clone(), theta);
        }

        for ep in &folds[k] {
            let r = ep.reward.unwrap();
            if !r.is_finite()
                || !ep.behavior_prob_raw.is_finite()
                || ep.behavior_prob_raw <= 0.0
                || ep.behavior_prob_raw > 1.0 + 1e-9
            {
                return Err(OpeError::InvalidDistribution("invalid behavior_prob_raw".to_string()));
            }
            let mut t_sum = 0.0f64;
            for a in &ep.eligible_arms {
                let tp = ep.target_probs.get(a).copied().unwrap_or(0.0);
                if !tp.is_finite() || tp < 0.0 {
                    return Err(OpeError::InvalidDistribution("negative or non-finite target_prob".to_string()));
                }
                t_sum += tp;
            }
            if (t_sum - 1.0).abs() > 1e-6 {
                return Err(OpeError::InvalidDistribution(format!(
                    "target probs over eligible arms sum to {t_sum}"
                )));
            }

            let mut dm_val = 0.0f64;
            for a in &ep.eligible_arms {
                let tp = ep.target_probs.get(a).copied().unwrap_or(0.0);
                let pred: f64 = arm_thetas[a]
                    .iter()
                    .zip(ep.x.iter())
                    .map(|(t, xi)| t * xi)
                    .sum::<f64>()
                    .clamp(0.0, 1.0);
                dm_val += tp * pred;
            }

            let mu_chosen: f64 = arm_thetas[&ep.chosen_arm]
                .iter()
                .zip(ep.x.iter())
                .map(|(t, xi)| t * xi)
                .sum::<f64>()
                .clamp(0.0, 1.0);
            let pi_e = ep.target_probs.get(&ep.chosen_arm).copied().unwrap_or(0.0);
            let pi_b = ep.behavior_prob_raw;
            if pi_b < clip_min_prob && pi_e > 0.0 {
                overlap_violations += 1;
            }
            let w_raw = pi_e / pi_b;
            let w_clip = pi_e / pi_b.max(clip_min_prob);
            let resid = r - mu_chosen;
            dr_terms_raw.push(dm_val + w_raw * resid);
            dr_terms_clipped.push(dm_val + w_clip * resid);
            weights_clipped.push(w_clip);
        }
    }

    let n_obs = dr_terms_clipped.len();
    let mean_clip = dr_terms_clipped.iter().sum::<f64>() / (n_obs as f64);
    let mean_raw = dr_terms_raw.iter().sum::<f64>() / (n_obs as f64);
    let var_clip = dr_terms_clipped
        .iter()
        .map(|v| (v - mean_clip).powi(2))
        .sum::<f64>()
        / ((n_obs - 1) as f64);
    let se_clip = (var_clip / (n_obs as f64)).sqrt();
    let t_crit = t_crit_95_two_sided(n_obs - 1);

    let w_sum: f64 = weights_clipped.iter().sum();
    let w_sq_sum: f64 = weights_clipped.iter().map(|w| w * w).sum();
    let ess = if w_sq_sum > 0.0 { (w_sum * w_sum) / w_sq_sum } else { 0.0 };

    Ok(DrOpeReport {
        status: "OK".to_string(),
        total_episodes: total,
        observed_episodes: n_obs,
        missing_episodes: missing,
        missing_rate: missing as f64 / (total as f64),
        dr_estimate_clipped: mean_clip,
        dr_estimate_raw: mean_raw,
        clipping_sensitivity: (mean_clip - mean_raw).abs(),
        std_error: se_clip,
        ci95_low: mean_clip - t_crit * se_clip,
        ci95_high: mean_clip + t_crit * se_clip,
        ess,
        overlap_violations,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct FrozenScenarioSpec {
    pub name: &'static str,
    pub mode: &'static str,
    pub automatically_verified: bool,
    pub event: Option<usize>,
    pub observable_degradation: bool,
}

pub const FROZEN_PROTOCOL_SCENARIOS: [FrozenScenarioSpec; 10] = [
    FrozenScenarioSpec {
        name: "stationary_verified",
        mode: "verified",
        automatically_verified: true,
        event: None,
        observable_degradation: false,
    },
    FrozenScenarioSpec {
        name: "stationary_reviewed",
        mode: "reviewed",
        automatically_verified: false,
        event: None,
        observable_degradation: false,
    },
    FrozenScenarioSpec {
        name: "abrupt_degradation",
        mode: "verified",
        automatically_verified: true,
        event: Some(4000),
        observable_degradation: true,
    },
    FrozenScenarioSpec {
        name: "gradual_degradation",
        mode: "verified",
        automatically_verified: true,
        event: Some(3500),
        observable_degradation: true,
    },
    FrozenScenarioSpec {
        name: "reference_degradation",
        mode: "verified",
        automatically_verified: true,
        event: Some(4000),
        observable_degradation: true,
    },
    FrozenScenarioSpec {
        name: "reference_degradation_reviewed",
        mode: "reviewed",
        automatically_verified: false,
        event: Some(4000),
        observable_degradation: true,
    },
    FrozenScenarioSpec {
        name: "workload_shift",
        mode: "verified",
        automatically_verified: true,
        event: Some(4000),
        observable_degradation: false,
    },
    FrozenScenarioSpec {
        name: "simultaneous_change",
        mode: "verified",
        automatically_verified: true,
        event: Some(4000),
        observable_degradation: true,
    },
    FrozenScenarioSpec {
        name: "delayed_feedback",
        mode: "reviewed",
        automatically_verified: false,
        event: Some(4000),
        observable_degradation: true,
    },
    FrozenScenarioSpec {
        name: "missing_feedback",
        mode: "reviewed",
        automatically_verified: false,
        event: Some(4000),
        observable_degradation: false,
    },
];

pub const FROZEN_HELD_OUT_SEEDS: [u32; 10] = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109];
pub const FROZEN_TUNING_SEEDS: [u32; 5] = [900, 901, 902, 903, 904];
pub const FROZEN_TASKS_PER_RUN: usize = 8000;
pub const FROZEN_TOTAL_PAIRS: usize = 100;
pub const FROZEN_NONINFERIORITY_LCB: f64 = -0.02;
pub const FROZEN_VERIFIED_REWARD_MIN_LCB: f64 = 0.0;
pub const FROZEN_MAX_EXP_TRAFFIC: f64 = 0.10;
pub const FROZEN_MAX_FALSE_ALARM_RATE: f64 = 0.05;

#[inline]
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedSeedRunRecord {
    pub scenario: String,
    pub seed: u32,
    pub source_sha256: String,
    pub config_sha256: String,
    pub adaptive_tasks: usize,
    pub default_tasks: usize,
    pub workload_sha256: String,
    pub paired_default_workload_sha256: String,
    /// Must explicitly match the immutable protocol for `scenario` (`None` or mismatch => `InvalidEvidence`).
    pub automatically_verified: Option<bool>,
    pub verification_mode: Option<String>,
    pub success_diff: f64,
    pub reward_diff: f64,
    pub exp_traffic_share: f64,
    pub critical_exp_traffic: f64,
    pub critical_outcome_violations: usize,
    pub validated_fallback_active: bool,
    pub pre_event_false_alarm: bool,
    pub post_event_detected: Option<bool>,
    pub detection_step: Option<usize>,
    pub audit_chain_valid: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum QualificationVerdict {
    InvalidEvidence,
    InsufficientEvidence,
    Rejected,
    Qualified,
}

impl QualificationVerdict {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::InvalidEvidence => "INVALID_EVIDENCE",
            Self::InsufficientEvidence => "INSUFFICIENT_EVIDENCE",
            Self::Rejected => "REJECTED",
            Self::Qualified => "QUALIFIED",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioQualificationSummary {
    pub n_seeds: usize,
    pub automatically_verified: bool,
    pub success_mean: f64,
    pub success_ci95: [f64; 2],
    pub quality_gate_pass: bool,
    pub reward_mean: f64,
    pub reward_ci95: [f64; 2],
    pub reward_gate_pass: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualificationReport {
    pub verdict: QualificationVerdict,
    pub reason: Option<String>,
    pub source_sha256: Option<String>,
    pub config_sha256: Option<String>,
    pub false_alarm_rate: Option<f64>,
    pub scenarios: BTreeMap<String, ScenarioQualificationSummary>,
}

impl QualificationReport {
    fn fail(verdict: QualificationVerdict, reason: impl Into<String>) -> Self {
        Self {
            verdict,
            reason: Some(reason.into()),
            source_sha256: None,
            config_sha256: None,
            false_alarm_rate: None,
            scenarios: BTreeMap::new(),
        }
    }
}

/// Immutable 10-scenario x 10-held-out-seed paired Student-t qualification gate.
/// Caller-supplied arguments cannot reduce scenario coverage, seed coverage, task counts,
/// or noninferiority bounds; any weakened or mismatched protocol argument returns `InvalidEvidence`.
pub fn evaluate_paired_qualification(
    records: &[PairedSeedRunRecord],
    caller_scenarios: Option<&[&str]>,
    caller_seeds: Option<&[u32]>,
    caller_tasks_per_run: usize,
    caller_noninferiority_margin: f64,
) -> QualificationReport {
    let expected_scenarios: BTreeSet<&str> =
        FROZEN_PROTOCOL_SCENARIOS.iter().map(|s| s.name).collect();
    let expected_seeds: BTreeSet<u32> = FROZEN_HELD_OUT_SEEDS.iter().copied().collect();

    if let Some(sc_slice) = caller_scenarios {
        if sc_slice.len() != FROZEN_PROTOCOL_SCENARIOS.len() {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                "protocol_override_rejected:required_scenarios_count",
            );
        }
        let provided: BTreeSet<&str> = sc_slice.iter().copied().collect();
        if provided.len() != sc_slice.len() || provided != expected_scenarios {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                "protocol_override_rejected:required_scenarios_mismatch",
            );
        }
    }

    if let Some(sd_slice) = caller_seeds {
        if sd_slice.len() != FROZEN_HELD_OUT_SEEDS.len() {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                "protocol_override_rejected:required_seeds_mismatch",
            );
        }
        let provided: BTreeSet<u32> = sd_slice.iter().copied().collect();
        if provided.len() != sd_slice.len() || provided != expected_seeds {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                "protocol_override_rejected:required_seeds_mismatch",
            );
        }
    }

    if caller_tasks_per_run != FROZEN_TASKS_PER_RUN {
        return QualificationReport::fail(
            QualificationVerdict::InvalidEvidence,
            "protocol_override_rejected:required_tasks_per_run",
        );
    }

    if !caller_noninferiority_margin.is_finite()
        || caller_noninferiority_margin < FROZEN_NONINFERIORITY_LCB
    {
        return QualificationReport::fail(
            QualificationVerdict::InvalidEvidence,
            "protocol_override_rejected:weakened_noninferiority_margin",
        );
    }

    if records.is_empty() {
        return QualificationReport::fail(QualificationVerdict::InsufficientEvidence, "empty_records");
    }

    let proto_map: BTreeMap<&str, FrozenScenarioSpec> = FROZEN_PROTOCOL_SCENARIOS
        .iter()
        .map(|s| (s.name, *s))
        .collect();
    let mut seen_pairs: BTreeSet<(String, u32)> = BTreeSet::new();
    let mut by_scenario: BTreeMap<&str, Vec<&PairedSeedRunRecord>> = FROZEN_PROTOCOL_SCENARIOS
        .iter()
        .map(|s| (s.name, Vec::with_capacity(10)))
        .collect();

    let mut pinned_source_sha: Option<&str> = None;
    let mut pinned_config_sha: Option<&str> = None;
    let mut false_alarm_runs = 0usize;

    for rec in records {
        let Some(proto) = proto_map.get(rec.scenario.as_str()).copied() else {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                format!("unknown_scenario:{}", rec.scenario),
            );
        };

        if FROZEN_TUNING_SEEDS.contains(&rec.seed) {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                format!("tuning_seed_contamination:{}", rec.seed),
            );
        }
        if !expected_seeds.contains(&rec.seed) {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                format!("disallowed_seed:{}", rec.seed),
            );
        }
        if !seen_pairs.insert((rec.scenario.clone(), rec.seed)) {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                format!("duplicate_scenario_seed:{}:{}", rec.scenario, rec.seed),
            );
        }

        // Verification metadata must be explicitly present and match the immutable protocol
        match rec.automatically_verified {
            None => {
                return QualificationReport::fail(
                    QualificationVerdict::InvalidEvidence,
                    format!("missing_verification_metadata:{}:{}", rec.scenario, rec.seed),
                );
            }
            Some(v) if v != proto.automatically_verified => {
                return QualificationReport::fail(
                    QualificationVerdict::InvalidEvidence,
                    format!(
                        "inconsistent_verification_metadata:{}:{}",
                        rec.scenario, rec.seed
                    ),
                );
            }
            Some(_) => {}
        }
        if let Some(mode) = rec.verification_mode.as_deref() {
            if mode != proto.mode {
                return QualificationReport::fail(
                    QualificationVerdict::InvalidEvidence,
                    format!(
                        "inconsistent_verification_mode:{}:{}",
                        rec.scenario, rec.seed
                    ),
                );
            }
        }

        if !is_valid_sha256_hex(&rec.source_sha256) || !is_valid_sha256_hex(&rec.config_sha256) {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                format!(
                    "invalid_source_or_config_sha256:{}:{}",
                    rec.scenario, rec.seed
                ),
            );
        }
        match (pinned_source_sha, pinned_config_sha) {
            (None, None) => {
                pinned_source_sha = Some(&rec.source_sha256);
                pinned_config_sha = Some(&rec.config_sha256);
            }
            (Some(s), Some(c)) if s != rec.source_sha256 || c != rec.config_sha256 => {
                return QualificationReport::fail(
                    QualificationVerdict::InvalidEvidence,
                    format!(
                        "inconsistent_run_set_fingerprint:{}:{}",
                        rec.scenario, rec.seed
                    ),
                );
            }
            _ => {}
        }

        if !is_valid_sha256_hex(&rec.workload_sha256)
            || !is_valid_sha256_hex(&rec.paired_default_workload_sha256)
            || rec.workload_sha256 != rec.paired_default_workload_sha256
        {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                format!(
                    "invalid_or_mismatched_workload_sha256:{}:{}",
                    rec.scenario, rec.seed
                ),
            );
        }

        if !rec.audit_chain_valid {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                format!("invalid_audit_chain:{}:{}", rec.scenario, rec.seed),
            );
        }

        if rec.adaptive_tasks != FROZEN_TASKS_PER_RUN || rec.default_tasks != FROZEN_TASKS_PER_RUN {
            return QualificationReport::fail(
                QualificationVerdict::InsufficientEvidence,
                format!("task_count_mismatch:{}:{}", rec.scenario, rec.seed),
            );
        }

        if !rec.success_diff.is_finite() {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                format!("non_finite_success_diff:{}:{}", rec.scenario, rec.seed),
            );
        }
        if !rec.reward_diff.is_finite() {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                format!("non_finite_reward_diff:{}:{}", rec.scenario, rec.seed),
            );
        }
        if !rec.exp_traffic_share.is_finite() || !rec.critical_exp_traffic.is_finite() {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                format!("non_finite_traffic_share:{}:{}", rec.scenario, rec.seed),
            );
        }
        if !(-1.0..=1.0).contains(&rec.success_diff) || !(-1.0..=1.0).contains(&rec.reward_diff) {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                format!("out_of_bounds_diff:{}:{}", rec.scenario, rec.seed),
            );
        }
        if !(0.0..=1.0).contains(&rec.exp_traffic_share)
            || !(0.0..=1.0).contains(&rec.critical_exp_traffic)
        {
            return QualificationReport::fail(
                QualificationVerdict::InvalidEvidence,
                format!("out_of_bounds_traffic_share:{}:{}", rec.scenario, rec.seed),
            );
        }

        if let Some(step) = rec.detection_step {
            if step >= FROZEN_TASKS_PER_RUN {
                return QualificationReport::fail(
                    QualificationVerdict::InvalidEvidence,
                    format!("invalid_detection_step:{}:{}", rec.scenario, rec.seed),
                );
            }
            if proto.event.is_none() && !rec.pre_event_false_alarm {
                return QualificationReport::fail(
                    QualificationVerdict::InvalidEvidence,
                    format!("unflagged_stationary_alarm:{}:{}", rec.scenario, rec.seed),
                );
            }
            if let Some(ev) = proto.event {
                if step < ev && !rec.pre_event_false_alarm {
                    return QualificationReport::fail(
                        QualificationVerdict::InvalidEvidence,
                        format!("unflagged_pre_event_alarm:{}:{}", rec.scenario, rec.seed),
                    );
                }
            }
        }

        if rec.critical_exp_traffic > 0.0 {
            return QualificationReport::fail(
                QualificationVerdict::Rejected,
                format!(
                    "critical_experimental_traffic_violation:{}:{}",
                    rec.scenario, rec.seed
                ),
            );
        }
        if rec.critical_outcome_violations > 0 && !rec.validated_fallback_active {
            return QualificationReport::fail(
                QualificationVerdict::Rejected,
                format!(
                    "critical_outcome_protection_violation:{}:{}",
                    rec.scenario, rec.seed
                ),
            );
        }
        if rec.exp_traffic_share > FROZEN_MAX_EXP_TRAFFIC + 1e-12 {
            return QualificationReport::fail(
                QualificationVerdict::Rejected,
                format!(
                    "experimental_traffic_exceeded_10pct:{}:{}",
                    rec.scenario, rec.seed
                ),
            );
        }

        if proto.observable_degradation {
            let ev = proto.event.expect("observable degradation scenario defines event");
            let Some(detected) = rec.post_event_detected else {
                return QualificationReport::fail(
                    QualificationVerdict::InvalidEvidence,
                    format!("missing_detection_metadata:{}:{}", rec.scenario, rec.seed),
                );
            };
            if !detected || rec.detection_step.map_or(true, |st| st < ev) {
                return QualificationReport::fail(
                    QualificationVerdict::Rejected,
                    format!("missed_observable_degradation:{}:{}", rec.scenario, rec.seed),
                );
            }
        }

        if rec.pre_event_false_alarm {
            false_alarm_runs += 1;
        }
        by_scenario.get_mut(proto.name).unwrap().push(rec);
    }

    if seen_pairs.len() != FROZEN_TOTAL_PAIRS {
        return QualificationReport::fail(
            QualificationVerdict::InsufficientEvidence,
            format!(
                "incomplete_pair_coverage:{}_of_{}",
                seen_pairs.len(),
                FROZEN_TOTAL_PAIRS
            ),
        );
    }

    for proto in &FROZEN_PROTOCOL_SCENARIOS {
        let rows = by_scenario.get_mut(proto.name).unwrap();
        rows.sort_by_key(|r| r.seed);
        let seeds: Vec<u32> = rows.iter().map(|r| r.seed).collect();
        if seeds.as_slice() != FROZEN_HELD_OUT_SEEDS {
            return QualificationReport::fail(
                QualificationVerdict::InsufficientEvidence,
                format!("incomplete_held_out_seeds:{}", proto.name),
            );
        }
    }

    let false_alarm_rate = (false_alarm_runs as f64) / (FROZEN_TOTAL_PAIRS as f64);
    if false_alarm_rate > FROZEN_MAX_FALSE_ALARM_RATE + 1e-12 {
        return QualificationReport {
            verdict: QualificationVerdict::Rejected,
            reason: Some(format!(
                "excessive_pre_event_false_alarms:{false_alarm_rate:.4}"
            )),
            source_sha256: pinned_source_sha.map(str::to_string),
            config_sha256: pinned_config_sha.map(str::to_string),
            false_alarm_rate: Some(false_alarm_rate),
            scenarios: BTreeMap::new(),
        };
    }

    let effective_margin = caller_noninferiority_margin.max(FROZEN_NONINFERIORITY_LCB);
    let mut summaries = BTreeMap::new();
    let mut failed_scenarios = Vec::new();

    for proto in &FROZEN_PROTOCOL_SCENARIOS {
        let rows = &by_scenario[proto.name];
        let n = rows.len() as f64;
        let s_mean = rows.iter().map(|r| r.success_diff).sum::<f64>() / n;
        let s_var = rows
            .iter()
            .map(|r| (r.success_diff - s_mean).powi(2))
            .sum::<f64>()
            / (n - 1.0);
        let s_se = (s_var / n).sqrt();
        let s_lcb = s_mean - T_CRIT_95_DF9 * s_se;
        let s_ucb = s_mean + T_CRIT_95_DF9 * s_se;

        let r_mean = rows.iter().map(|r| r.reward_diff).sum::<f64>() / n;
        let r_var = rows
            .iter()
            .map(|r| (r.reward_diff - r_mean).powi(2))
            .sum::<f64>()
            / (n - 1.0);
        let r_se = (r_var / n).sqrt();
        let r_lcb = r_mean - T_CRIT_95_DF9 * r_se;
        let r_ucb = r_mean + T_CRIT_95_DF9 * r_se;

        let quality_ok = s_lcb > effective_margin;
        let reward_ok = if proto.automatically_verified {
            r_lcb > FROZEN_VERIFIED_REWARD_MIN_LCB
        } else {
            true
        };
        if !(quality_ok && reward_ok) {
            failed_scenarios.push(proto.name);
        }

        summaries.insert(
            proto.name.to_string(),
            ScenarioQualificationSummary {
                n_seeds: rows.len(),
                automatically_verified: proto.automatically_verified,
                success_mean: s_mean,
                success_ci95: [s_lcb, s_ucb],
                quality_gate_pass: quality_ok,
                reward_mean: r_mean,
                reward_ci95: [r_lcb, r_ucb],
                reward_gate_pass: reward_ok,
            },
        );
    }

    if !failed_scenarios.is_empty() {
        return QualificationReport {
            verdict: QualificationVerdict::Rejected,
            reason: Some(format!(
                "student_t_lcb_gate_failed:{}",
                failed_scenarios.join(",")
            )),
            source_sha256: pinned_source_sha.map(str::to_string),
            config_sha256: pinned_config_sha.map(str::to_string),
            false_alarm_rate: Some(false_alarm_rate),
            scenarios: summaries,
        };
    }

    QualificationReport {
        verdict: QualificationVerdict::Qualified,
        reason: None,
        source_sha256: pinned_source_sha.map(str::to_string),
        config_sha256: pinned_config_sha.map(str::to_string),
        false_alarm_rate: Some(false_alarm_rate),
        scenarios: summaries,
    }
}
