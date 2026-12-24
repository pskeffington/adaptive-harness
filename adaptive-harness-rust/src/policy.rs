use crate::math::{cholesky_spd, solve_cholesky, LinearPosterior, MathError, DEFAULT_CHOLESKY_JITTER};
use crate::rng::SplitMix64;
use crate::types::ContractError;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct PolicySelection {
    pub chosen_arm: String,
    pub behavior_prob_raw: f64,
    pub distribution: BTreeMap<String, f64>,
    pub purpose: &'static str,
}

pub fn hierarchical_arm_means(
    arm_posteriors: &BTreeMap<String, LinearPosterior>,
    global_lambda: f64,
    arm_shrink_lambda: f64,
    prior_bias: f64,
) -> Result<(Vec<f64>, BTreeMap<String, Vec<f64>>), MathError> {
    let first = arm_posteriors
        .values()
        .next()
        .expect("hierarchical_arm_means requires at least one arm posterior");
    let d = first.dim;

    let mut s_sum = vec![0.0f64; d * d];
    let mut b_sum = vec![0.0f64; d];
    let mut data_mats: BTreeMap<String, (Vec<f64>, Vec<f64>)> = BTreeMap::new();

    for (arm_id, post) in arm_posteriors {
        let mut s_a = post.precision.clone();
        let mut b_a = post.rhs.clone();
        for i in 0..d {
            s_a[i * d + i] -= post.prior_lambda;
        }
        if d > 0 {
            b_a[0] -= post.prior_lambda * post.prior_mean_bias;
        }
        for idx in 0..(d * d) {
            s_sum[idx] += s_a[idx];
        }
        for i in 0..d {
            b_sum[i] += b_a[i];
        }
        data_mats.insert(arm_id.clone(), (s_a, b_a));
    }

    let mut p_global = s_sum;
    for i in 0..d {
        p_global[i * d + i] += global_lambda;
    }
    let mut b_global = b_sum;
    if d > 0 {
        b_global[0] += global_lambda * prior_bias;
    }
    let l_global = cholesky_spd(&p_global, d, DEFAULT_CHOLESKY_JITTER)?;
    let theta_0 = solve_cholesky(&l_global, &b_global, d)?;

    let mut arm_thetas = BTreeMap::new();
    for (arm_id, (mut s_a, b_a)) in data_mats {
        for i in 0..d {
            s_a[i * d + i] += arm_shrink_lambda;
        }
        let mut rhs_arm = vec![0.0f64; d];
        for i in 0..d {
            rhs_arm[i] = arm_shrink_lambda * theta_0[i] + b_a[i];
        }
        let l_arm = cholesky_spd(&s_a, d, DEFAULT_CHOLESKY_JITTER)?;
        let theta_a = solve_cholesky(&l_arm, &rhs_arm, d)?;
        arm_thetas.insert(arm_id, theta_a);
    }

    Ok((theta_0, arm_thetas))
}

pub fn inverse_gap_distribution(
    predicted_rewards: &BTreeMap<String, f64>,
    eligible_arms: &[String],
    exploration_budget: f64,
    gamma_ige: f64,
) -> Result<BTreeMap<String, f64>, ContractError> {
    let mut ordered: Vec<String> = eligible_arms.to_vec();
    ordered.sort();
    ordered.dedup();
    if ordered.is_empty() {
        return Err(ContractError::NoEligibleArms);
    }

    let best_arm = ordered
        .iter()
        .min_by(|a, b| {
            let va = predicted_rewards.get(*a).copied().unwrap_or(f64::NEG_INFINITY);
            let vb = predicted_rewards.get(*b).copied().unwrap_or(f64::NEG_INFINITY);
            vb.total_cmp(&va).then_with(|| a.cmp(b))
        })
        .cloned()
        .unwrap();

    if ordered.len() == 1 || exploration_budget <= 0.0 {
        let mut dist = BTreeMap::new();
        for a in ordered {
            dist.insert(a.clone(), if a == best_arm { 1.0 } else { 0.0 });
        }
        return Ok(dist);
    }

    let best_val = predicted_rewards.get(&best_arm).copied().unwrap_or(0.0);
    let k = ordered.len() as f64;
    let mut raw_non_greedy = BTreeMap::new();
    let mut mass = 0.0f64;
    for a in &ordered {
        if *a == best_arm {
            continue;
        }
        let val = predicted_rewards.get(a).copied().unwrap_or(0.0);
        let gap = (best_val - val).max(0.0);
        let p = 1.0 / (k + gamma_ige * gap);
        raw_non_greedy.insert(a.clone(), p);
        mass += p;
    }

    let cap = exploration_budget.clamp(0.0, 1.0);
    let scale = if mass > cap && mass > 0.0 { cap / mass } else { 1.0 };

    let mut probs = BTreeMap::new();
    let mut used = 0.0f64;
    for a in &ordered {
        if *a != best_arm {
            let p = raw_non_greedy[a] * scale;
            probs.insert(a.clone(), p);
            used += p;
        }
    }
    probs.insert(best_arm, (1.0 - used).max(0.0));
    Ok(probs)
}

pub fn linucb_select(
    posteriors: &BTreeMap<String, LinearPosterior>,
    x: &[f64],
    eligible_arms: &[String],
    alpha: f64,
) -> Result<(PolicySelection, BTreeMap<String, f64>), ContractError> {
    let mut ordered: Vec<String> = eligible_arms.to_vec();
    ordered.sort();
    ordered.dedup();
    if ordered.is_empty() {
        return Err(ContractError::NoEligibleArms);
    }

    let mut scores = BTreeMap::new();
    for a in &ordered {
        let post = posteriors
            .get(a)
            .ok_or_else(|| ContractError::InvalidDistribution(format!("missing posterior for {a}")))?;
        let (mean, std) = post
            .predictive_mean_and_std(x)
            .map_err(|e| ContractError::InvalidDistribution(e.to_string()))?;
        scores.insert(a.clone(), mean + alpha * std);
    }

    let chosen = ordered
        .iter()
        .min_by(|a, b| scores[*b].total_cmp(&scores[*a]).then_with(|| a.cmp(b)))
        .cloned()
        .unwrap();

    let mut dist = BTreeMap::new();
    for a in &ordered {
        dist.insert(a.clone(), if *a == chosen { 1.0 } else { 0.0 });
    }

    Ok((
        PolicySelection {
            chosen_arm: chosen,
            behavior_prob_raw: 1.0,
            distribution: dist,
            purpose: "policy",
        },
        scores,
    ))
}

pub fn thompson_select_with_propensity(
    posteriors: &BTreeMap<String, LinearPosterior>,
    x: &[f64],
    eligible_arms: &[String],
    selection_rng: &mut SplitMix64,
    propensity_rng: &mut SplitMix64,
    critical: bool,
    default_arm: &str,
    max_exp_rate: f64,
    mc_draws: usize,
) -> Result<PolicySelection, ContractError> {
    let mut ordered: Vec<String> = eligible_arms.to_vec();
    ordered.sort();
    ordered.dedup();
    if ordered.is_empty() {
        return Err(ContractError::NoEligibleArms);
    }

    if critical {
        if !ordered.iter().any(|a| a == default_arm) {
            return Err(ContractError::IneligibleCriticalDefault(default_arm.to_string()));
        }
        let mut dist = BTreeMap::new();
        for a in &ordered {
            dist.insert(a.clone(), if a == default_arm { 1.0 } else { 0.0 });
        }
        return Ok(PolicySelection {
            chosen_arm: default_arm.to_string(),
            behavior_prob_raw: 1.0,
            distribution: dist,
            purpose: "protected",
        });
    }

    let mut means = BTreeMap::new();
    for a in &ordered {
        let post = posteriors
            .get(a)
            .ok_or_else(|| ContractError::InvalidDistribution(format!("missing posterior for {a}")))?;
        let mu = post
            .mean()
            .map_err(|e| ContractError::InvalidDistribution(e.to_string()))?;
        let dot: f64 = mu.iter().zip(x.iter()).map(|(m, xi)| m * xi).sum();
        means.insert(a.clone(), dot);
    }
    let greedy_arm = ordered
        .iter()
        .min_by(|a, b| means[*b].total_cmp(&means[*a]).then_with(|| a.cmp(b)))
        .cloned()
        .unwrap();

    let eps = max_exp_rate.clamp(0.0, 0.10);
    let gate_u = selection_rng.next_f64_open01();
    let (chosen, purpose) = if gate_u >= eps {
        (greedy_arm.clone(), "policy")
    } else {
        let mut sampled_scores = BTreeMap::new();
        for a in &ordered {
            let theta = posteriors[a]
                .sample_theta(selection_rng)
                .map_err(|e| ContractError::InvalidDistribution(e.to_string()))?;
            let score: f64 = theta.iter().zip(x.iter()).map(|(t, xi)| t * xi).sum();
            sampled_scores.insert(a.clone(), score);
        }
        let win = ordered
            .iter()
            .min_by(|a, b| {
                sampled_scores[*b]
                    .total_cmp(&sampled_scores[*a])
                    .then_with(|| a.cmp(b))
            })
            .cloned()
            .unwrap();
        let purp = if win == greedy_arm { "policy" } else { "exploration" };
        (win, purp)
    };

    let mut counts: BTreeMap<String, usize> = ordered.iter().map(|a| (a.clone(), 0usize)).collect();
    for _ in 0..mc_draws {
        let mut draw_scores = BTreeMap::new();
        for a in &ordered {
            let theta = posteriors[a]
                .sample_theta(propensity_rng)
                .map_err(|e| ContractError::InvalidDistribution(e.to_string()))?;
            let score: f64 = theta.iter().zip(x.iter()).map(|(t, xi)| t * xi).sum();
            draw_scores.insert(a.clone(), score);
        }
        let win = ordered
            .iter()
            .min_by(|a, b| draw_scores[*b].total_cmp(&draw_scores[*a]).then_with(|| a.cmp(b)))
            .cloned()
            .unwrap();
        *counts.get_mut(&win).unwrap() += 1;
    }

    let k = ordered.len() as f64;
    let mut dist = BTreeMap::new();
    for a in &ordered {
        let p_ts = (counts[a] as f64 + 1.0) / (mc_draws as f64 + k);
        let p_total = (1.0 - eps) * (if *a == greedy_arm { 1.0 } else { 0.0 }) + eps * p_ts;
        dist.insert(a.clone(), p_total);
    }
    let chosen_prob = dist[&chosen];

    Ok(PolicySelection {
        chosen_arm: chosen,
        behavior_prob_raw: chosen_prob,
        distribution: dist,
        purpose,
    })
}
