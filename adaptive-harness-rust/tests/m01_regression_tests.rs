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
        arm_sha256: sha256_hex(b"legacy-default-arm:a4"), trajectory: vec![],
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
            arm_sha256: sha256_hex(b"legacy-default-arm:a2"), trajectory: vec![],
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

use adaptive_harness_rust::canonical::sha256_hex;
use adaptive_harness_rust::ope::{
    FROZEN_HELD_OUT_SEEDS, FROZEN_NONINFERIORITY_LCB, FROZEN_PROTOCOL_SCENARIOS,
    FROZEN_TASKS_PER_RUN,
};
use adaptive_harness_rust::types::TrajectoryAttempt;

fn make_valid_100_rust_records() -> Vec<PairedSeedRunRecord> {
    let src_sha = sha256_hex(b"adaptive-harness-rust:m01.1:source");
    let cfg_sha = sha256_hex(b"adaptive-harness-rust:m01.1:config");
    let mut out = Vec::with_capacity(100);
    for proto in &FROZEN_PROTOCOL_SCENARIOS {
        for &seed in &FROZEN_HELD_OUT_SEEDS {
            let wl = sha256_hex(format!("workload:{}:{seed}", proto.name).as_bytes());
            out.push(PairedSeedRunRecord {
                scenario: proto.name.to_string(),
                seed,
                source_sha256: src_sha.clone(),
                config_sha256: cfg_sha.clone(),
                adaptive_tasks: FROZEN_TASKS_PER_RUN,
                default_tasks: FROZEN_TASKS_PER_RUN,
                workload_sha256: wl.clone(),
                paired_default_workload_sha256: wl,
                automatically_verified: Some(proto.automatically_verified),
                verification_mode: Some(proto.mode.to_string()),
                success_diff: 0.008 + 0.001 * (((seed - 100) % 3) as f64),
                reward_diff: 0.032 + 0.002 * (((seed - 100) % 4) as f64),
                exp_traffic_share: 0.06,
                critical_exp_traffic: 0.0,
                critical_outcome_violations: 0,
                validated_fallback_active: false,
                pre_event_false_alarm: false,
                post_event_detected: Some(proto.observable_degradation),
                detection_step: proto
                    .event
                    .filter(|_| proto.observable_degradation)
                    .map(|ev| ev + 120),
                audit_chain_valid: true,
            });
        }
    }
    out
}

#[test]
fn m01_t13_qualification_positive_control_and_protocol_override_rejections() {
    let valid = make_valid_100_rust_records();
    let pos = evaluate_paired_qualification(&valid, None, None, FROZEN_TASKS_PER_RUN, FROZEN_NONINFERIORITY_LCB);
    assert_eq!(pos.verdict, QualificationVerdict::Qualified);
    assert!(pos.reason.is_none());

    // Defect 1: empty records + empty caller scenario slice -> INVALID_EVIDENCE
    let empty_override = evaluate_paired_qualification(&[], Some(&[]), None, FROZEN_TASKS_PER_RUN, FROZEN_NONINFERIORITY_LCB);
    assert_eq!(empty_override.verdict, QualificationVerdict::InvalidEvidence);
    assert!(empty_override.reason.unwrap().contains("protocol_override_rejected:required_scenarios_count"));

    let empty_records = evaluate_paired_qualification(&[], None, None, FROZEN_TASKS_PER_RUN, FROZEN_NONINFERIORITY_LCB);
    assert_eq!(empty_records.verdict, QualificationVerdict::InsufficientEvidence);
    assert_eq!(empty_records.reason.as_deref(), Some("empty_records"));

    // Defect 2: 1 scenario x 10 seeds + reduced caller requirement -> INVALID_EVIDENCE
    let one_sc: Vec<_> = valid.iter().filter(|r| r.scenario == "stationary_verified").cloned().collect();
    let reduced = evaluate_paired_qualification(&one_sc, Some(&["stationary_verified"]), None, FROZEN_TASKS_PER_RUN, FROZEN_NONINFERIORITY_LCB);
    assert_eq!(reduced.verdict, QualificationVerdict::InvalidEvidence);
    assert!(reduced.reason.unwrap().contains("protocol_override_rejected:required_scenarios_count"));
}

#[test]
fn m01_t15_qualification_defect3_and_isolated_negative_controls_fail_for_exact_reason() {
    let base = make_valid_100_rust_records();

    // Missing & inconsistent verification metadata
    let mut missing_ver = base.clone();
    missing_ver[0].automatically_verified = None;
    let r = evaluate_paired_qualification(&missing_ver, None, None, 8000, -0.02);
    assert_eq!(r.verdict, QualificationVerdict::InvalidEvidence);
    assert!(r.reason.unwrap().contains("missing_verification_metadata"));

    let mut spoof_ver = base.clone();
    spoof_ver[0].automatically_verified = Some(false); // stationary_verified must be true
    let r = evaluate_paired_qualification(&spoof_ver, None, None, 8000, -0.02);
    assert_eq!(r.verdict, QualificationVerdict::InvalidEvidence);
    assert!(r.reason.unwrap().contains("inconsistent_verification_metadata"));

    // Negative -0.50 verified reward -> REJECTED
    let mut neg_rew = base.clone();
    for rec in &mut neg_rew {
        if rec.scenario == "stationary_verified" {
            rec.reward_diff = -0.50;
        }
    }
    let r = evaluate_paired_qualification(&neg_rew, None, None, 8000, -0.02);
    assert_eq!(r.verdict, QualificationVerdict::Rejected);
    assert!(r.reason.unwrap().contains("student_t_lcb_gate_failed:stationary_verified"));

    // Excessive false alarms (6% > 5%) -> REJECTED
    let mut high_fa = base.clone();
    for rec in high_fa.iter_mut().take(6) {
        rec.pre_event_false_alarm = true;
    }
    let r = evaluate_paired_qualification(&high_fa, None, None, 8000, -0.02);
    assert_eq!(r.verdict, QualificationVerdict::Rejected);
    assert!(r.reason.unwrap().contains("excessive_pre_event_false_alarms"));

    // Invalid workload digest -> INVALID_EVIDENCE
    let mut bad_wl = base.clone();
    bad_wl[0].workload_sha256 = "not-64-hex".into();
    bad_wl[0].paired_default_workload_sha256 = "not-64-hex".into();
    let r = evaluate_paired_qualification(&bad_wl, None, None, 8000, -0.02);
    assert_eq!(r.verdict, QualificationVerdict::InvalidEvidence);
    assert!(r.reason.unwrap().contains("invalid_or_mismatched_workload_sha256"));
}

#[test]
fn m01_t16_qualification_coverage_tuning_taskcount_audit_traffic_detection_and_nan() {
    let base = make_valid_100_rust_records();

    let r_miss = evaluate_paired_qualification(&base[..99], None, None, 8000, -0.02);
    assert_eq!(r_miss.verdict, QualificationVerdict::InsufficientEvidence);
    assert!(r_miss.reason.unwrap().contains("incomplete_pair_coverage:99_of_100"));

    let mut dup = base.clone();
    dup[99] = dup[0].clone();
    let r_dup = evaluate_paired_qualification(&dup, None, None, 8000, -0.02);
    assert_eq!(r_dup.verdict, QualificationVerdict::InvalidEvidence);
    assert!(r_dup.reason.unwrap().contains("duplicate_scenario_seed"));

    let mut tuning = base.clone();
    tuning[0].seed = 900;
    let r_tun = evaluate_paired_qualification(&tuning, None, None, 8000, -0.02);
    assert_eq!(r_tun.verdict, QualificationVerdict::InvalidEvidence);
    assert!(r_tun.reason.unwrap().contains("tuning_seed_contamination"));

    let mut bad_tc = base.clone();
    bad_tc[0].adaptive_tasks = 7999;
    let r_tc = evaluate_paired_qualification(&bad_tc, None, None, 8000, -0.02);
    assert_eq!(r_tc.verdict, QualificationVerdict::InsufficientEvidence);
    assert!(r_tc.reason.unwrap().contains("task_count_mismatch"));

    let mut bad_aud = base.clone();
    bad_aud[0].audit_chain_valid = false;
    let r_aud = evaluate_paired_qualification(&bad_aud, None, None, 8000, -0.02);
    assert_eq!(r_aud.verdict, QualificationVerdict::InvalidEvidence);
    assert!(r_aud.reason.unwrap().contains("invalid_audit_chain"));

    let mut missed_deg = base.clone();
    let deg_row = missed_deg.iter_mut().find(|r| r.scenario == "abrupt_degradation").unwrap();
    deg_row.detection_step = Some(3999);
    deg_row.pre_event_false_alarm = true;
    let r_deg = evaluate_paired_qualification(&missed_deg, None, None, 8000, -0.02);
    assert_eq!(r_deg.verdict, QualificationVerdict::Rejected);
    assert!(r_deg.reason.unwrap().contains("missed_observable_degradation"));

    let mut bad_crit = base.clone();
    bad_crit[0].critical_exp_traffic = 0.01;
    let r_crit = evaluate_paired_qualification(&bad_crit, None, None, 8000, -0.02);
    assert_eq!(r_crit.verdict, QualificationVerdict::Rejected);
    assert!(r_crit.reason.unwrap().contains("critical_experimental_traffic_violation"));

    let mut bad_exp = base.clone();
    bad_exp[0].exp_traffic_share = 0.11;
    let r_exp = evaluate_paired_qualification(&bad_exp, None, None, 8000, -0.02);
    assert_eq!(r_exp.verdict, QualificationVerdict::Rejected);
    assert!(r_exp.reason.unwrap().contains("experimental_traffic_exceeded_10pct"));

    let mut bad_nan = base;
    bad_nan[0].reward_diff = f64::NAN;
    let r_nan = evaluate_paired_qualification(&bad_nan, None, None, 8000, -0.02);
    assert_eq!(r_nan.verdict, QualificationVerdict::InvalidEvidence);
    assert!(r_nan.reason.unwrap().contains("non_finite_reward_diff"));
}

#[test]
fn m01_t17_changed_strategy_fingerprint_and_incompatible_trajectory_attempts_excluded_on_restart() {
    let mut store = HarnessStore::open_in_memory(ObjectiveSpec::default()).unwrap();
    let mut arm_a2 = ArmSpec {
        arm_id: "a2".into(),
        model_id: "medium".into(),
        template: "direct".into(),
        compression: "light".into(),
        max_output_tokens: 1024,
        capabilities: BTreeSet::new(),
        allowed_tools: BTreeSet::new(),
        quarantined: false,
    };
    let arm_a4 = ArmSpec {
        arm_id: "a4".into(),
        model_id: "large".into(),
        template: "structured".into(),
        compression: "none".into(),
        max_output_tokens: 2048,
        capabilities: BTreeSet::new(),
        allowed_tools: BTreeSet::new(),
        quarantined: false,
    };
    let sha_a2_v1 = arm_a2.strategy_sha256();
    let sha_a4_v1 = arm_a4.strategy_sha256();

    store.init_arm_posterior_with_sha256("a2", &sha_a2_v1, &LinearPosterior::new(DIMENSION, 2.0, 0.5, 4.0)).unwrap();
    store.init_arm_posterior_with_sha256("a4", &sha_a4_v1, &LinearPosterior::new(DIMENSION, 2.0, 0.5, 4.0)).unwrap();

    let mut x = vec![0.0; DIMENSION];
    x[0] = 1.0;
    x[4] = 1.0;

    // Episode 1: direct execution on a2(v1)
    store.record_episode(&EpisodeIngest {
        episode_id: "ep-a2-v1".into(),
        task_id: "t-1".into(),
        workload_class: "standard".into(),
        purpose: "policy".into(),
        policy_version: 1,
        arm_id: "a2".into(),
        arm_sha256: sha_a2_v1.clone(),
        eligible_arms: vec!["a2".into(), "a4".into()],
        features: x.clone(),
        feature_version: FEATURE_VERSION.into(),
        behavior_prob_raw: 0.5,
        target_probs: BTreeMap::from([("a2".into(), 0.5), ("a4".into(), 0.5)]),
        initial_state: FeedbackState::VerifiedSuccess,
        initial_quality: Some(0.8),
        initial_weight: 1.0,
        quality_signal: "semantic".into(),
        metrics: sample_metrics(),
        trajectory: vec![],
    }).unwrap();

    // Episode 2: failed attempt on a2(v1), recovered on a4(v1)
    store.record_episode(&EpisodeIngest {
        episode_id: "ep-retry".into(),
        task_id: "t-2".into(),
        workload_class: "standard".into(),
        purpose: "policy".into(),
        policy_version: 1,
        arm_id: "a4".into(),
        arm_sha256: sha_a4_v1.clone(),
        eligible_arms: vec!["a2".into(), "a4".into()],
        features: x,
        feature_version: FEATURE_VERSION.into(),
        behavior_prob_raw: 0.5,
        target_probs: BTreeMap::from([("a2".into(), 0.5), ("a4".into(), 0.5)]),
        initial_state: FeedbackState::VerifiedSuccess,
        initial_quality: Some(0.95),
        initial_weight: 1.0,
        quality_signal: "semantic".into(),
        metrics: sample_metrics(),
        trajectory: vec![
            TrajectoryAttempt {
                arm_id: "a2".into(),
                arm_sha256: sha_a2_v1.clone(),
                passed: false,
                quality: Some(0.0),
                weight: 1.0,
                error_class: Some("verification_failed".into()),
                metrics: sample_metrics(),
            },
            TrajectoryAttempt {
                arm_id: "a4".into(),
                arm_sha256: sha_a4_v1.clone(),
                passed: true,
                quality: Some(0.95),
                weight: 1.0,
                error_class: None,
                metrics: sample_metrics(),
            },
        ],
    }).unwrap();

    assert!((store.load_all_posteriors().unwrap()["a2"].n_eff - 2.0).abs() <= 1e-12);
    assert!((store.load_all_posteriors().unwrap()["a4"].n_eff - 1.0).abs() <= 1e-12);

    // Mutate strategy a2 (max_output_tokens 1024 -> 900) and simulate restart reconciliation
    arm_a2.max_output_tokens = 900;
    let sha_a2_v2 = arm_a2.strategy_sha256();
    assert_ne!(sha_a2_v1, sha_a2_v2);

    let active_registry = BTreeMap::from([
        ("a2".to_string(), sha_a2_v2),
        ("a4".to_string(), sha_a4_v1),
    ]);
    let reconciled = store
        .reconcile_strategy_registry_on_restart(&active_registry, DIMENSION, 2.0, 0.5, 4.0)
        .unwrap();

    assert_eq!(store.episode_count().unwrap(), 2); // Historical ledger preserved
    assert_eq!(reconciled["a2"].n_eff, 0.0); // Stale primary & retry attempts on a2(v1) excluded
    assert!((reconciled["a4"].n_eff - 1.0).abs() <= 1e-12); // Unchanged a4(v1) preserved

    // Delayed feedback arriving for stale ep-a2-v1 is recorded without polluting a2(v2)
    let fb_stale = FeedbackSubmission {
        feedback_id: "fb-stale-a2".into(),
        episode_id: "ep-a2-v1".into(),
        source_id: "independent-review".into(),
        trusted: true,
        new_state: FeedbackState::Reconciled,
        quality_value: Some(0.2),
        untrusted_weight: 0.25,
    };
    assert_eq!(store.submit_feedback(&fb_stale).unwrap(), "recorded_stale_strategy_excluded");
    assert_eq!(store.load_all_posteriors().unwrap()["a2"].n_eff, 0.0);
    assert!(store.verify_audit_chain().unwrap());
}
