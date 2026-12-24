use adaptive_harness_rust::canonical::{canonical_sha256, canonicalize_value, CanonicalError};
use adaptive_harness_rust::drift::PageHinkleyDetector;
use adaptive_harness_rust::math::LinearPosterior;
use adaptive_harness_rust::ope::{
    evaluate_cross_fitted_dr, evaluate_paired_qualification, LoggedEpisode, PairedSeedRunRecord,
    QualificationVerdict,
};
use adaptive_harness_rust::policy::{
    hierarchical_arm_means, inverse_gap_distribution, linucb_select, thompson_select_with_propensity,
};
use adaptive_harness_rust::rng::SplitMix64;
use adaptive_harness_rust::store::{EpisodeIngest, FeedbackSubmission, HarnessStore, StoreError};
use adaptive_harness_rust::types::{
    featurize_f2, filter_eligible_arms, ArmSpec, ContractError, Criticality, ExecutionMetrics,
    FeedbackState, ObjectiveSpec, PolicyStage, TaskSpec, DIMENSION, FEATURE_VERSION,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

const FROZEN_SCENARIOS: [&str; 10] = [
    "stationary_verified",
    "stationary_reviewed",
    "abrupt_degradation",
    "gradual_degradation",
    "reference_degradation",
    "reference_degradation_reviewed",
    "workload_shift",
    "simultaneous_change",
    "delayed_feedback",
    "missing_feedback",
];
const HELD_OUT_SEEDS: [u32; 10] = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109];

fn load_fixture() -> Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("m01_numerical_fixtures.json");
    serde_json::from_str(&fs::read_to_string(p).unwrap()).unwrap()
}

fn sample_metrics() -> ExecutionMetrics {
    ExecutionMetrics {
        tokens_in: 420,
        tokens_out: 180,
        latency_ms: 960.0,
        cost_usd: 0.0012,
        tool_calls: 1,
        memory_mib_s: Some(0.0),
    }
}

#[test]
fn m01_t01_splitmix64_and_box_muller_match_shared_fixture() {
    let fx = load_fixture();
    let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0);
    for item in fx["splitmix64"]["u64_sequence_str"].as_array().unwrap() {
        let expected: u64 = item.as_str().unwrap().parse().unwrap();
        assert_eq!(rng.next_u64(), expected);
    }
    let mut nrng = SplitMix64::from_domain(&["adaptive-harness-rust", "m01", "seed-100"]);
    for item in fx["splitmix64"]["box_muller_normals"].as_array().unwrap() {
        assert!((nrng.next_standard_normal() - item.as_f64().unwrap()).abs() <= 1e-14);
    }
}

#[test]
fn m01_t02_canonical_json_matches_shared_fixture_and_rejects_non_finite() {
    let fx = load_fixture();
    for case in fx["canonical_json"].as_array().unwrap() {
        assert_eq!(canonicalize_value(&case["input"]).unwrap(), case["canonical"].as_str().unwrap());
        assert_eq!(canonical_sha256(&case["input"]).unwrap(), case["sha256"].as_str().unwrap());
    }
    let over = json!({ "big": (1i64 << 53) + 7 });
    assert!(matches!(canonicalize_value(&over), Err(CanonicalError::UnsafeInteger(_))));
}

#[test]
fn m01_t03_featurizer_f2_and_reward_match_shared_fixture() {
    let fx = load_fixture();
    let tj = &fx["featurizer_and_reward"]["task"];
    let task = TaskSpec {
        task_id: tj["task_id"].as_str().unwrap().into(),
        objective: tj["objective"].as_str().unwrap().into(),
        category: tj["category"].as_str().unwrap().into(),
        domain: tj["domain"].as_str().unwrap().into(),
        criticality: Criticality::Standard,
        instructions: vec!["Check calibration markers carefully.".into()],
        constraints: vec![
            "Return the result code exactly as issued.".into(),
            "Do not omit units.".into(),
        ],
        context: vec![
            "The telemetry pipeline relies on the windowed procedure. Calibrated threshold is 412 units.".into(),
        ],
        has_output_schema: true,
        has_acceptance: true,
        required_tools: vec!["metrics.read".into()],
        required_capabilities: vec![],
        difficulty_hint: Some(0.625),
    };
    let f2 = featurize_f2(&task, 0.25);
    for (a, b) in f2.iter().zip(fx["featurizer_and_reward"]["expected_f2_features"].as_array().unwrap()) {
        assert!((a - b.as_f64().unwrap()).abs() <= 1e-14);
    }
    let obj = ObjectiveSpec::default();
    let r1 = obj.reward(1.0, &sample_metrics()).unwrap();
    let r0 = obj.reward(0.0, &sample_metrics()).unwrap();
    assert!((r1 - fx["featurizer_and_reward"]["expected_reward_quality_1"].as_f64().unwrap()).abs() <= 1e-14);
    assert_eq!(r0, 0.0);
}

#[test]
fn m01_t04_fail_closed_capability_and_quarantine_filtering() {
    let task = TaskSpec {
        task_id: "t-cap".into(),
        objective: "Inspect vision artifact".into(),
        category: "verify".into(),
        domain: "general".into(),
        criticality: Criticality::Standard,
        instructions: vec![],
        constraints: vec![],
        context: vec![],
        has_output_schema: false,
        has_acceptance: true,
        required_tools: vec!["fs.read".into()],
        required_capabilities: vec!["vision".into()],
        difficulty_hint: None,
    };
    let arms = vec![
        ArmSpec {
            arm_id: "a0".into(),
            model_id: "small".into(),
            template: "direct".into(),
            compression: "none".into(),
            max_output_tokens: 512,
            capabilities: BTreeSet::new(),
            allowed_tools: BTreeSet::from(["fs.read".into()]),
            quarantined: false,
        },
        ArmSpec {
            arm_id: "a4".into(),
            model_id: "large".into(),
            template: "structured".into(),
            compression: "none".into(),
            max_output_tokens: 2048,
            capabilities: BTreeSet::from(["vision".into()]),
            allowed_tools: BTreeSet::from(["fs.read".into()]),
            quarantined: true,
        },
    ];
    assert_eq!(filter_eligible_arms(&task, &arms), Err(ContractError::NoEligibleArms));
}

#[test]
fn m01_t05_posterior_reconciliation_no_duplicate_precision_and_fixture_parity() {
    let fx = load_fixture();
    let pr = &fx["posterior_reconciliation"];
    let x_a: Vec<f64> = pr["x_a"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let x_b: Vec<f64> = pr["x_b"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();

    let mut direct = LinearPosterior::new(DIMENSION, 2.0, 0.5, 4.0);
    direct.transition_observation(&x_a, 0.0, 0.0, 1.0, 0.82).unwrap();
    direct.transition_observation(&x_b, 0.0, 0.0, 0.75, 0.34).unwrap();

    let mut recon = LinearPosterior::new(DIMENSION, 2.0, 0.5, 4.0);
    recon.transition_observation(&x_a, 0.0, 0.0, 1.0, 0.25).unwrap();
    recon.transition_observation(&x_a, 1.0, 0.25, 1.0, 0.82).unwrap();
    recon.transition_observation(&x_b, 0.0, 0.0, 0.0, 0.0).unwrap();
    recon.transition_observation(&x_b, 0.0, 0.0, 0.75, 0.34).unwrap();
    recon.transition_observation(&x_a, 0.0, 0.0, 0.5, 0.99).unwrap();
    recon.transition_observation(&x_a, 0.5, 0.99, 0.0, 0.0).unwrap();

    assert!((direct.n_eff - recon.n_eff).abs() <= 1e-13);
    for (p1, p2) in direct.precision.iter().zip(recon.precision.iter()) {
        assert!((p1 - p2).abs() <= 1e-12);
    }
    let m1 = direct.mean().unwrap();
    let m2 = recon.mean().unwrap();
    for i in 0..DIMENSION {
        assert!((m1[i] - m2[i]).abs() <= 1e-12);
        assert!((m1[i] - pr["expected_mean"][i].as_f64().unwrap()).abs() <= 1e-12);
    }
}

#[test]
fn m01_t06_collinear_rank_deficient_cholesky_stability() {
    let mut post = LinearPosterior::new(DIMENSION, 1e-6, 0.5, 4.0);
    let x = vec![1.0; DIMENSION];
    for _ in 0..250 {
        post.transition_observation(&x, 0.0, 0.0, 1.0, 0.9).unwrap();
    }
    let (mean, std) = post.predictive_mean_and_std(&x).unwrap();
    assert!(mean.is_finite() && std.is_finite() && std > 0.0);
}

#[test]
fn m01_t07_hierarchical_ridge_ige_linucb_and_thompson_fixture_parity() {
    let fx = load_fixture();
    let pr = &fx["posterior_reconciliation"];
    let ps = &fx["policy_selection"];
    let x_a: Vec<f64> = pr["x_a"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let x_b: Vec<f64> = pr["x_b"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();

    let mut posts = BTreeMap::new();
    for a in ["a0", "a2", "a4"] {
        posts.insert(a.to_string(), LinearPosterior::new(DIMENSION, 2.0, 0.5, 4.0));
    }
    posts.get_mut("a0").unwrap().transition_observation(&x_a, 0.0, 0.0, 1.0, 0.45).unwrap();
    posts.get_mut("a2").unwrap().transition_observation(&x_a, 0.0, 0.0, 1.0, 0.68).unwrap();
    posts.get_mut("a4").unwrap().transition_observation(&x_a, 0.0, 0.0, 1.0, 0.79).unwrap();
    posts.get_mut("a4").unwrap().transition_observation(&x_b, 0.0, 0.0, 1.0, 0.84).unwrap();

    let (_, shrunk) = hierarchical_arm_means(&posts, 1.0, 10.0, 0.5).unwrap();
    let mut preds = BTreeMap::new();
    for (a, th) in &shrunk {
        preds.insert(a.clone(), th.iter().zip(x_a.iter()).map(|(t, xi)| t * xi).sum::<f64>());
    }
    let elig = vec!["a0".to_string(), "a2".to_string(), "a4".to_string()];
    let ige = inverse_gap_distribution(&preds, &elig, 0.10, 25.0).unwrap();
    assert!((ige.values().sum::<f64>() - 1.0).abs() <= 1e-12);
    assert!(ige["a0"] + ige["a2"] <= 0.10 + 1e-12);

    let (ucb, _) = linucb_select(&posts, &x_a, &elig, 0.5).unwrap();
    assert_eq!(ucb.chosen_arm, ps["linucb_alpha_0_5"]["chosen_arm"].as_str().unwrap());

    let mut s_rng = SplitMix64::new(1001);
    let mut p_rng = SplitMix64::new(2002);
    let ts = thompson_select_with_propensity(&posts, &x_a, &elig, &mut s_rng, &mut p_rng, false, "a4", 0.10, 128).unwrap();
    assert_eq!(ts.chosen_arm, ps["thompson_mc128"]["chosen_arm"].as_str().unwrap());
    assert!((ts.behavior_prob_raw - ps["thompson_mc128"]["chosen_propensity"].as_f64().unwrap()).abs() <= 1e-12);
}

#[test]
fn m01_t08_critical_task_zero_exploration_and_ineligible_default_fail_closed() {
    let mut posts = BTreeMap::new();
    for a in ["a0", "a4"] {
        posts.insert(a.to_string(), LinearPosterior::new(DIMENSION, 2.0, 0.5, 4.0));
    }
    let x = vec![1.0; DIMENSION];
    let mut s_rng = SplitMix64::new(7);
    let mut p_rng = SplitMix64::new(8);
    let sel = thompson_select_with_propensity(
        &posts,
        &x,
        &["a0".into(), "a4".into()],
        &mut s_rng,
        &mut p_rng,
        true,
        "a4",
        0.10,
        64,
    )
    .unwrap();
    assert_eq!(sel.chosen_arm, "a4");
    assert_eq!(sel.behavior_prob_raw, 1.0);
    assert_eq!(sel.purpose, "protected");

    let err = thompson_select_with_propensity(
        &posts,
        &x,
        &["a0".into()],
        &mut s_rng,
        &mut p_rng,
        true,
        "a4",
        0.10,
        64,
    )
    .unwrap_err();
    assert_eq!(err, ContractError::IneligibleCriticalDefault("a4".into()));
}

#[test]
fn m01_t09_sqlite_early_feedback_before_episode_and_duplicate_idempotency() {
    let mut store = HarnessStore::open_in_memory(ObjectiveSpec::default()).unwrap();
    store
        .init_arm_posterior("a4", &LinearPosterior::new(DIMENSION, 2.0, 0.5, 4.0))
        .unwrap();

    // Feedback arrives BEFORE episode creation
    let fb = FeedbackSubmission {
        feedback_id: "fb-early-1".into(),
        episode_id: "ep-100".into(),
        source_id: "independent-review".into(),
        trusted: true,
        new_state: FeedbackState::Reconciled,
        quality_value: Some(1.0),
        untrusted_weight: 0.25,
    };
    assert_eq!(store.submit_feedback(&fb).unwrap(), "pending_episode");
    assert_eq!(store.submit_feedback(&fb).unwrap(), "duplicate_ignored");

    let mut x = vec![0.0; DIMENSION];
    x[0] = 1.0;
    x[4] = 1.0;
    let ep = EpisodeIngest {
        episode_id: "ep-100".into(),
        task_id: "task-100".into(),
        workload_class: "standard".into(),
        purpose: "policy".into(),
        policy_version: 1,
        arm_id: "a4".into(),
        eligible_arms: vec!["a4".into()],
        features: x,
        feature_version: FEATURE_VERSION.into(),
        behavior_prob_raw: 1.0,
        target_probs: BTreeMap::from([("a4".into(), 1.0)]),
        initial_state: FeedbackState::Pending,
        initial_quality: None,
        initial_weight: 0.0,
        quality_signal: "structural".into(),
        metrics: sample_metrics(),
    };
    store.record_episode(&ep).unwrap();

    let posts = store.load_all_posteriors().unwrap();
    assert!((posts["a4"].n_eff - 1.0).abs() <= 1e-12);

    // Revised reward must NOT inflate n_eff above 1.0
    let fb_rev = FeedbackSubmission {
        feedback_id: "fb-rev-2".into(),
        episode_id: "ep-100".into(),
        source_id: "independent-review".into(),
        trusted: true,
        new_state: FeedbackState::Reconciled,
        quality_value: Some(0.5),
        untrusted_weight: 0.25,
    };
    assert_eq!(store.submit_feedback(&fb_rev).unwrap(), "applied");
    let posts_after = store.load_all_posteriors().unwrap();
    assert!((posts_after["a4"].n_eff - 1.0).abs() <= 1e-12);
}

#[test]
fn m01_t10_sqlite_restart_posterior_rebuild_equivalence() {
    let mut store = HarnessStore::open_in_memory(ObjectiveSpec::default()).unwrap();
    store
        .init_arm_posterior("a2", &LinearPosterior::new(DIMENSION, 2.0, 0.5, 4.0))
        .unwrap();
    store
        .upsert_policy_snapshot(1, None, PolicyStage::Active, &json!({"default_arm": "a2"}))
        .unwrap();

    for idx in 0..10 {
        let mut x = vec![0.0; DIMENSION];
        x[0] = 1.0;
        x[1 + (idx % 5)] = 1.0;
        let ep = EpisodeIngest {
            episode_id: format!("ep-{idx}"),
            task_id: format!("task-{idx}"),
            workload_class: "standard".into(),
            purpose: "policy".into(),
            policy_version: 1,
            arm_id: "a2".into(),
            eligible_arms: vec!["a2".into()],
            features: x,
            feature_version: FEATURE_VERSION.into(),
            behavior_prob_raw: 1.0,
            target_probs: BTreeMap::from([("a2".into(), 1.0)]),
            initial_state: if idx % 3 == 0 {
                FeedbackState::Unknown
            } else {
                FeedbackState::VerifiedSuccess
            },
            initial_quality: if idx % 3 == 0 { None } else { Some(0.8) },
            initial_weight: 1.0,
            quality_signal: "semantic".into(),
            metrics: sample_metrics(),
        };
        store.record_episode(&ep).unwrap();
    }

    let live = store.load_all_posteriors().unwrap();
    let rebuilt = store.rebuild_posteriors_from_episodes().unwrap();
    assert!((live["a2"].n_eff - rebuilt["a2"].n_eff).abs() <= 1e-12);
    for (a, b) in live["a2"].mean().unwrap().iter().zip(rebuilt["a2"].mean().unwrap()) {
        assert!((a - b).abs() <= 1e-12);
    }
}

#[test]
fn m01_t11_audit_chain_tamper_detection() {
    let mut store = HarnessStore::open_in_memory(ObjectiveSpec::default()).unwrap();
    store
        .init_arm_posterior("a0", &LinearPosterior::new(DIMENSION, 2.0, 0.5, 4.0))
        .unwrap();
    assert!(store.verify_audit_chain().unwrap());
    store.tamper_audit_payload_for_test(1, "{\"forged\":true}").unwrap();
    assert!(matches!(store.verify_audit_chain(), Err(StoreError::AuditTamper(1))));
}

#[test]
fn m01_t12_cross_fitted_dr_preserves_missing_feedback_and_rejects_bad_probs() {
    let mut episodes = Vec::new();
    for i in 0..40 {
        let mut x = vec![0.0; DIMENSION];
        x[0] = 1.0;
        episodes.push(LoggedEpisode {
            seq: (i + 1) as u64,
            x,
            chosen_arm: if i % 2 == 0 { "a0".into() } else { "a4".into() },
            eligible_arms: vec!["a0".into(), "a4".into()],
            behavior_prob_raw: 0.5,
            target_probs: BTreeMap::from([("a0".into(), 0.25), ("a4".into(), 0.75)]),
            reward: if i % 5 == 0 { None } else { Some(0.8) },
        });
    }
    let rep = evaluate_cross_fitted_dr(&episodes, DIMENSION, 1.0, 0.01, 2).unwrap();
    assert_eq!(rep.status, "OK");
    assert_eq!(rep.missing_episodes, 8);
    assert!((rep.dr_estimate_clipped - 0.8).abs() < 0.05);

    episodes[1].target_probs.insert("a4".into(), 0.95); // sum = 1.20 -> invalid
    assert!(evaluate_cross_fitted_dr(&episodes, DIMENSION, 1.0, 0.01, 2).is_err());
}

#[test]
fn m01_t13_qualification_rejects_single_seed_duplicate_seed_and_tuning_seed() {
    let single: Vec<PairedSeedRunRecord> = FROZEN_SCENARIOS
        .iter()
        .map(|s| PairedSeedRunRecord {
            scenario: (*s).to_string(),
            seed: 100,
            adaptive_tasks: 8000,
            default_tasks: 8000,
            workload_sha256: "sha-ok".into(),
            paired_default_workload_sha256: "sha-ok".into(),
            success_diff: 0.0,
            reward_diff: 0.01,
            exp_traffic_share: 0.05,
            critical_exp_traffic: 0.0,
            pre_event_false_alarm: false,
            observable_event: false,
            post_event_detected: false,
            audit_chain_valid: true,
            automatically_verified: true,
        })
        .collect();
    let r1 = evaluate_paired_qualification(&single, &FROZEN_SCENARIOS, &HELD_OUT_SEEDS, 8000, -0.02);
    assert_eq!(r1.verdict, QualificationVerdict::InsufficientEvidence);

    let mut tuning = single.clone();
    tuning[0].seed = 900;
    let r2 = evaluate_paired_qualification(&tuning, &FROZEN_SCENARIOS, &HELD_OUT_SEEDS, 8000, -0.02);
    assert_eq!(r2.verdict, QualificationVerdict::InvalidEvidence);
}

#[test]
fn m01_t14_page_hinkley_abrupt_drop_detection() {
    let mut ph = PageHinkleyDetector::new(0.02, 6.0, 30);
    let mut rng = SplitMix64::new(777);
    let mut pre_alarm = false;
    let mut detected_at = None;
    for step in 0..200 {
        let base = if step < 100 { 0.78 } else { 0.38 };
        let val = (base + 0.03 * rng.next_standard_normal()).clamp(0.0, 1.0);
        let (alarmed, _) = ph.observe_drop(val);
        if step < 100 && alarmed {
            pre_alarm = true;
        }
        if step >= 100 && alarmed && detected_at.is_none() {
            detected_at = Some(step);
        }
    }
    assert!(!pre_alarm);
    assert!(detected_at.unwrap() - 100 <= 35);
}
