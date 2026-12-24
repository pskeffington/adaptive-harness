use adaptive_harness_rust::canonical::{canonical_sha256, canonicalize_value};
use adaptive_harness_rust::math::LinearPosterior;
use adaptive_harness_rust::policy::{
    hierarchical_arm_means, inverse_gap_distribution, linucb_select, thompson_select_with_propensity,
};
use adaptive_harness_rust::rng::SplitMix64;
use adaptive_harness_rust::types::{
    featurize_f2, Criticality, ExecutionMetrics, ObjectiveSpec, TaskSpec, DIMENSION,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label} mismatch: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn main() {
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("m01_numerical_fixtures.json");
    let text = fs::read_to_string(&fixture_path).expect("read m01_numerical_fixtures.json");
    let root: Value = serde_json::from_str(&text).expect("parse fixture JSON");

    // 1. SplitMix64 & Box-Muller
    let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0);
    let expected_u64 = root["splitmix64"]["u64_sequence_str"].as_array().unwrap();
    for (idx, item) in expected_u64.iter().enumerate() {
        let exp: u64 = item.as_str().unwrap().parse().unwrap();
        assert_eq!(rng.next_u64(), exp, "SplitMix64 u64 step {idx}");
    }
    let mut rng_norm = SplitMix64::from_domain(&["adaptive-harness-rust", "m01", "seed-100"]);
    for (idx, item) in root["splitmix64"]["box_muller_normals"].as_array().unwrap().iter().enumerate() {
        assert_close(rng_norm.next_standard_normal(), item.as_f64().unwrap(), 1e-14, &format!("normal[{idx}]"));
    }

    // 2. Canonical JSON
    for case in root["canonical_json"].as_array().unwrap() {
        let c = canonicalize_value(&case["input"]).unwrap();
        let h = canonical_sha256(&case["input"]).unwrap();
        assert_eq!(c, case["canonical"].as_str().unwrap());
        assert_eq!(h, case["sha256"].as_str().unwrap());
    }

    // 3. f2 Featurizer & Reward
    let t_json = &root["featurizer_and_reward"]["task"];
    let task = TaskSpec {
        task_id: t_json["task_id"].as_str().unwrap().to_string(),
        objective: t_json["objective"].as_str().unwrap().to_string(),
        category: t_json["category"].as_str().unwrap().to_string(),
        domain: t_json["domain"].as_str().unwrap().to_string(),
        criticality: Criticality::Standard,
        instructions: t_json["instructions"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect(),
        constraints: t_json["constraints"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect(),
        context: t_json["context"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect(),
        has_output_schema: t_json["has_output_schema"].as_bool().unwrap(),
        has_acceptance: t_json["has_acceptance"].as_bool().unwrap(),
        required_tools: t_json["required_tools"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect(),
        required_capabilities: Vec::new(),
        difficulty_hint: t_json["difficulty_hint"].as_f64(),
    };
    let f2 = featurize_f2(&task, t_json["system_load"].as_f64().unwrap());
    for (i, exp) in root["featurizer_and_reward"]["expected_f2_features"].as_array().unwrap().iter().enumerate() {
        assert_close(f2[i], exp.as_f64().unwrap(), 1e-14, &format!("f2[{i}]"));
    }
    let m_json = &root["featurizer_and_reward"]["metrics"];
    let metrics = ExecutionMetrics {
        tokens_in: m_json["tokens_in"].as_f64().unwrap() as u64,
        tokens_out: m_json["tokens_out"].as_f64().unwrap() as u64,
        latency_ms: m_json["latency_ms"].as_f64().unwrap(),
        cost_usd: m_json["cost_usd"].as_f64().unwrap(),
        tool_calls: m_json["tool_calls"].as_f64().unwrap() as u32,
        memory_mib_s: Some(0.0),
    };
    let obj = ObjectiveSpec::default();
    assert_close(
        obj.reward(1.0, &metrics).unwrap(),
        root["featurizer_and_reward"]["expected_reward_quality_1"].as_f64().unwrap(),
        1e-14,
        "reward_pass",
    );

    // 4. Posterior Reconciliation & Cholesky Sampling
    let pr = &root["posterior_reconciliation"];
    let x_a: Vec<f64> = pr["x_a"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let x_b: Vec<f64> = pr["x_b"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let mut post = LinearPosterior::new(DIMENSION, 2.0, 0.5, 4.0);
    post.transition_observation(&x_a, 0.0, 0.0, 1.0, 0.25).unwrap();
    post.transition_observation(&x_a, 1.0, 0.25, 1.0, 0.82).unwrap();
    post.transition_observation(&x_b, 0.0, 0.0, 0.0, 0.0).unwrap();
    post.transition_observation(&x_b, 0.0, 0.0, 0.75, 0.34).unwrap();
    assert_close(post.n_eff, pr["expected_n_eff"].as_f64().unwrap(), 1e-13, "n_eff");
    let mean = post.mean().unwrap();
    for (i, exp) in pr["expected_mean"].as_array().unwrap().iter().enumerate() {
        assert_close(mean[i], exp.as_f64().unwrap(), 1e-12, &format!("posterior_mean[{i}]"));
    }
    let mut sample_rng = SplitMix64::new(0xCAFE_BABE_0000_0001);
    let draw = post.sample_theta(&mut sample_rng).unwrap();
    for (i, exp) in pr["expected_theta_draw"].as_array().unwrap().iter().enumerate() {
        assert_close(draw[i], exp.as_f64().unwrap(), 1e-11, &format!("theta_draw[{i}]"));
    }

    // 5. Hierarchical Ridge, IGE, LinUCB & Propensity-Separated Thompson
    let mut arm_posts = BTreeMap::new();
    for a in ["a0", "a2", "a4"] {
        arm_posts.insert(a.to_string(), LinearPosterior::new(DIMENSION, 2.0, 0.5, 4.0));
    }
    arm_posts.get_mut("a0").unwrap().transition_observation(&x_a, 0.0, 0.0, 1.0, 0.45).unwrap();
    arm_posts.get_mut("a2").unwrap().transition_observation(&x_a, 0.0, 0.0, 1.0, 0.68).unwrap();
    arm_posts.get_mut("a4").unwrap().transition_observation(&x_a, 0.0, 0.0, 1.0, 0.79).unwrap();
    arm_posts.get_mut("a4").unwrap().transition_observation(&x_b, 0.0, 0.0, 1.0, 0.84).unwrap();

    let (theta_0, shrunk) = hierarchical_arm_means(&arm_posts, 1.0, 10.0, 0.5).unwrap();
    let ps = &root["policy_selection"];
    for (i, exp) in ps["hierarchical_theta_0"].as_array().unwrap().iter().enumerate() {
        assert_close(theta_0[i], exp.as_f64().unwrap(), 1e-12, &format!("theta_0[{i}]"));
    }
    let mut preds = BTreeMap::new();
    for (a, th) in &shrunk {
        preds.insert(a.clone(), th.iter().zip(x_a.iter()).map(|(t, xi)| t * xi).sum::<f64>());
    }
    let elig = vec!["a0".to_string(), "a2".to_string(), "a4".to_string()];
    let ige = inverse_gap_distribution(&preds, &elig, 0.10, 25.0).unwrap();
    for a in &elig {
        assert_close(ige[a], ps["ige_probs_budget_0_10"][a].as_f64().unwrap(), 1e-12, &format!("ige[{a}]"));
    }
    let (ucb_sel, _) = linucb_select(&arm_posts, &x_a, &elig, 0.5).unwrap();
    assert_eq!(ucb_sel.chosen_arm, ps["linucb_alpha_0_5"]["chosen_arm"].as_str().unwrap());

    let mut s_rng = SplitMix64::new(1001);
    let mut p_rng = SplitMix64::new(2002);
    let ts_sel = thompson_select_with_propensity(&arm_posts, &x_a, &elig, &mut s_rng, &mut p_rng, false, "a4", 0.10, 128).unwrap();
    assert_eq!(ts_sel.chosen_arm, ps["thompson_mc128"]["chosen_arm"].as_str().unwrap());
    assert_close(ts_sel.behavior_prob_raw, ps["thompson_mc128"]["chosen_propensity"].as_f64().unwrap(), 1e-12, "ts_propensity");

    println!("M01 cross-language numerical parity verified against m01_numerical_fixtures.json.");
}
