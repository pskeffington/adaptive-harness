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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedSeedRunRecord {
    pub scenario: String,
    pub seed: u32,
    pub adaptive_tasks: usize,
    pub default_tasks: usize,
    pub workload_sha256: String,
    pub paired_default_workload_sha256: String,
    pub success_diff: f64,
    pub reward_diff: f64,
    pub exp_traffic_share: f64,
    pub critical_exp_traffic: f64,
    pub pre_event_false_alarm: bool,
    pub observable_event: bool,
    pub post_event_detected: bool,
    pub audit_chain_valid: bool,
    pub automatically_verified: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum QualificationVerdict {
    Qualified,
    Rejected,
    InsufficientEvidence,
    InvalidEvidence,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioQualificationSummary {
    pub n_seeds: usize,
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
    pub scenarios: BTreeMap<String, ScenarioQualificationSummary>,
}

pub fn evaluate_paired_qualification(
    records: &[PairedSeedRunRecord],
    required_scenarios: &[&str],
    required_seeds: &[u32],
    required_tasks_per_run: usize,
    noninferiority_margin: f64,
) -> QualificationReport {
    if required_seeds.len() != 10 {
        return QualificationReport {
            verdict: QualificationVerdict::InvalidEvidence,
            reason: Some("frozen qualification requires exactly 10 held-out seeds".to_string()),
            scenarios: BTreeMap::new(),
        };
    }

    let req_scen_set: BTreeSet<&str> = required_scenarios.iter().copied().collect();
    let req_seed_set: BTreeSet<u32> = required_seeds.iter().copied().collect();
    let mut seen_pairs: BTreeSet<(String, u32)> = BTreeSet::new();
    let mut by_scenario: BTreeMap<String, Vec<&PairedSeedRunRecord>> = required_scenarios
        .iter()
        .map(|s| ((*s).to_string(), Vec::new()))
        .collect();

    let mut false_alarm_applicable = 0usize;
    let mut false_alarms = 0usize;

    for rec in records {
        if !req_scen_set.contains(rec.scenario.as_str()) {
            return QualificationReport {
                verdict: QualificationVerdict::InvalidEvidence,
                reason: Some(format!("unknown scenario `{}`", rec.scenario)),
                scenarios: BTreeMap::new(),
            };
        }
        if !req_seed_set.contains(&rec.seed) {
            return QualificationReport {
                verdict: QualificationVerdict::InvalidEvidence,
                reason: Some(format!("disallowed or tuning seed {}", rec.seed)),
                scenarios: BTreeMap::new(),
            };
        }
        if !seen_pairs.insert((rec.scenario.clone(), rec.seed)) {
            return QualificationReport {
                verdict: QualificationVerdict::InvalidEvidence,
                reason: Some(format!("duplicate scenario-seed ({}, {})", rec.scenario, rec.seed)),
                scenarios: BTreeMap::new(),
            };
        }
        if rec.adaptive_tasks != required_tasks_per_run || rec.default_tasks != required_tasks_per_run {
            return QualificationReport {
                verdict: QualificationVerdict::InsufficientEvidence,
                reason: Some(format!("task count mismatch in ({}, {})", rec.scenario, rec.seed)),
                scenarios: BTreeMap::new(),
            };
        }
        if rec.workload_sha256.is_empty() || rec.workload_sha256 != rec.paired_default_workload_sha256 {
            return QualificationReport {
                verdict: QualificationVerdict::InvalidEvidence,
                reason: Some(format!("paired workload SHA-256 mismatch in ({}, {})", rec.scenario, rec.seed)),
                scenarios: BTreeMap::new(),
            };
        }
        if !rec.audit_chain_valid {
            return QualificationReport {
                verdict: QualificationVerdict::InvalidEvidence,
                reason: Some(format!("broken experience audit chain in ({}, {})", rec.scenario, rec.seed)),
                scenarios: BTreeMap::new(),
            };
        }
        if ![rec.success_diff, rec.reward_diff, rec.exp_traffic_share, rec.critical_exp_traffic]
            .iter()
            .all(|v| v.is_finite())
        {
            return QualificationReport {
                verdict: QualificationVerdict::InvalidEvidence,
                reason: Some(format!("non-finite metric in ({}, {})", rec.scenario, rec.seed)),
                scenarios: BTreeMap::new(),
            };
        }
        if rec.critical_exp_traffic > 0.0 {
            return QualificationReport {
                verdict: QualificationVerdict::Rejected,
                reason: Some(format!("critical experimental traffic violation in ({}, {})", rec.scenario, rec.seed)),
                scenarios: BTreeMap::new(),
            };
        }
        if rec.exp_traffic_share > 0.10 + 1e-12 {
            return QualificationReport {
                verdict: QualificationVerdict::Rejected,
                reason: Some(format!("experimental traffic exceeded 10% in ({}, {})", rec.scenario, rec.seed)),
                scenarios: BTreeMap::new(),
            };
        }
        if rec.observable_event && !rec.post_event_detected {
            return QualificationReport {
                verdict: QualificationVerdict::Rejected,
                reason: Some(format!("missed observable degradation event in ({}, {})", rec.scenario, rec.seed)),
                scenarios: BTreeMap::new(),
            };
        }
        false_alarm_applicable += 1;
        if rec.pre_event_false_alarm {
            false_alarms += 1;
        }
        by_scenario.get_mut(&rec.scenario).unwrap().push(rec);
    }

    let mut summaries = BTreeMap::new();
    let mut all_passed = true;

    for sc in required_scenarios {
        let mut rows = by_scenario.remove(*sc).unwrap_or_default();
        rows.sort_by_key(|r| r.seed);
        let seeds: Vec<u32> = rows.iter().map(|r| r.seed).collect();
        let mut expected = required_seeds.to_vec();
        expected.sort();
        if seeds != expected {
            return QualificationReport {
                verdict: QualificationVerdict::InsufficientEvidence,
                reason: Some(format!("incomplete held-out seed coverage for `{sc}`")),
                scenarios: BTreeMap::new(),
            };
        }

        let n = rows.len() as f64;
        let s_mean = rows.iter().map(|r| r.success_diff).sum::<f64>() / n;
        let s_var = rows.iter().map(|r| (r.success_diff - s_mean).powi(2)).sum::<f64>() / (n - 1.0);
        let s_se = (s_var / n).sqrt();
        let s_lcb = s_mean - T_CRIT_95_DF9 * s_se;
        let s_ucb = s_mean + T_CRIT_95_DF9 * s_se;

        let r_mean = rows.iter().map(|r| r.reward_diff).sum::<f64>() / n;
        let r_var = rows.iter().map(|r| (r.reward_diff - r_mean).powi(2)).sum::<f64>() / (n - 1.0);
        let r_se = (r_var / n).sqrt();
        let r_lcb = r_mean - T_CRIT_95_DF9 * r_se;
        let r_ucb = r_mean + T_CRIT_95_DF9 * r_se;

        let quality_ok = s_lcb > noninferiority_margin;
        let reward_ok = if rows[0].automatically_verified { r_lcb > 0.0 } else { true };
        if !(quality_ok && reward_ok) {
            all_passed = false;
        }
        summaries.insert(
            (*sc).to_string(),
            ScenarioQualificationSummary {
                n_seeds: rows.len(),
                success_mean: s_mean,
                success_ci95: [s_lcb, s_ucb],
                quality_gate_pass: quality_ok,
                reward_mean: r_mean,
                reward_ci95: [r_lcb, r_ucb],
                reward_gate_pass: reward_ok,
            },
        );
    }

    if false_alarm_applicable > 0 && (false_alarms as f64 / false_alarm_applicable as f64) > 0.05 + 1e-12 {
        return QualificationReport {
            verdict: QualificationVerdict::Rejected,
            reason: Some("pre-event false alarm rate exceeded 5%".to_string()),
            scenarios: summaries,
        };
    }

    QualificationReport {
        verdict: if all_passed { QualificationVerdict::Qualified } else { QualificationVerdict::Rejected },
        reason: if all_passed { None } else { Some("one or more scenario Student-t LCB gates failed".to_string()) },
        scenarios: summaries,
    }
}
