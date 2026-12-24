"""
Deterministic Shared Numerical Fixture Generator & Reference Verification Suite
for adaptive-harness-rust Milestone M01.
"""
from __future__ import annotations

import json
import math
import time
import unittest
from pathlib import Path
from typing import Dict, List

import numpy as np

import reference_math as rm

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "m01_numerical_fixtures.json"

FROZEN_SCENARIOS = (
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
)


def build_fixtures() -> Dict:
    # 1. SplitMix64 & Box-Muller fixtures
    rng = rm.SplitMix64(0x1234_5678_9ABC_DEF0)
    u64_seq = [rng.next_u64() for _ in range(8)]
    rng2 = rm.SplitMix64.from_domain("adaptive-harness-rust", "m01", "seed-100")
    normals = [rng2.next_standard_normal() for _ in range(8)]

    # 2. Canonical JSON fixtures
    canon_cases = [
        {"input": {"b": 1, "a": [0.0, -0.0, 1.25, 1e-7, 42]}, "canonical": "", "sha256": ""},
        {"input": {"task_id": "sim-100-0", "critical": False, "null_field": None}, "canonical": "", "sha256": ""},
    ]
    for c in canon_cases:
        c["canonical"] = rm.canonicalize(c["input"])
        c["sha256"] = rm.canonical_sha256(c["input"])

    # 3. f2 Featurizer & Constrained Multi-Objective Reward fixtures
    sample_task = rm.TaskSpec(
        task_id="sim-100-7",
        objective="Analyze the telemetry pipeline and return its result code.",
        category="analyze",
        domain="general",
        criticality="standard",
        instructions=("Check calibration markers carefully.",),
        constraints=("Return the result code exactly as issued.", "Do not omit units."),
        context=("The telemetry pipeline relies on the windowed procedure. Calibrated threshold is 412 units.",),
        has_output_schema=True,
        has_acceptance=True,
        required_tools=("metrics.read",),
        difficulty_hint=0.625,
    )
    f2_vec = rm.featurize_f2(sample_task, system_load=0.25)
    sample_metrics = {
        "tokens_in": 420.0,
        "tokens_out": 180.0,
        "latency_ms": 960.0,
        "cost_usd": 0.0012,
        "tool_calls": 1.0,
        "memory_mib_s": 0.0,
    }
    reward_pass = rm.DEFAULT_OBJECTIVE.reward(1.0, sample_metrics)
    reward_fail = rm.DEFAULT_OBJECTIVE.reward(0.0, sample_metrics)

    # 4. Exact Single-Observation Posterior Reconciliation Equivalence fixture
    x_a = f2_vec
    task_b = rm.TaskSpec(
        task_id="sim-100-8",
        objective="Implement the routing registry validator.",
        category="implement",
        constraints=("Return JSON.",),
        context=("Background material on the routing program is attached.",),
        has_output_schema=False,
        has_acceptance=True,
        difficulty_hint=0.40,
    )
    x_b = rm.featurize_f2(task_b, system_load=0.10)

    # Path 1: Direct final observations
    post_direct = rm.LinearPosterior(dim=rm.DIMENSION, prior_lambda=2.0, prior_mean_bias=0.5, obs_precision=4.0)
    post_direct.transition_observation(x_a, 0.0, 0.0, 1.0, 0.82)
    post_direct.transition_observation(x_b, 0.0, 0.0, 0.75, 0.34)

    # Path 2: Provisional reward -> revised reward -> pending -> reconciled -> retracted spurious episode
    post_reconciled = rm.LinearPosterior(dim=rm.DIMENSION, prior_lambda=2.0, prior_mean_bias=0.5, obs_precision=4.0)
    post_reconciled.transition_observation(x_a, 0.0, 0.0, 1.0, 0.25)   # provisional
    post_reconciled.transition_observation(x_a, 1.0, 0.25, 1.0, 0.82)  # revised (no precision inflation!)
    post_reconciled.transition_observation(x_b, 0.0, 0.0, 0.0, 0.0)    # pending/unknown
    post_reconciled.transition_observation(x_b, 0.0, 0.0, 0.75, 0.34)  # delayed feedback arrives
    # Spurious episode added then rejected/retracted
    post_reconciled.transition_observation(x_a, 0.0, 0.0, 0.5, 0.99)
    post_reconciled.transition_observation(x_a, 0.5, 0.99, 0.0, 0.0)

    max_prec_diff = float(np.max(np.abs(post_direct.precision - post_reconciled.precision)))
    max_rhs_diff = float(np.max(np.abs(post_direct.rhs - post_reconciled.rhs)))
    max_mean_diff = float(np.max(np.abs(post_direct.mean() - post_reconciled.mean())))

    pred_mean, pred_std = post_direct.predictive_mean_and_std(x_a)
    sample_rng = rm.SplitMix64(0xCAFE_BABE_0000_0001)
    theta_draw = post_direct.sample_theta(sample_rng).tolist()

    # 5. Hierarchical Ridge + IGE + LinUCB + Thompson Propensity fixtures
    arm_posts = {
        "a0": rm.LinearPosterior(dim=rm.DIMENSION, prior_lambda=2.0, prior_mean_bias=0.5, obs_precision=4.0),
        "a2": rm.LinearPosterior(dim=rm.DIMENSION, prior_lambda=2.0, prior_mean_bias=0.5, obs_precision=4.0),
        "a4": rm.LinearPosterior(dim=rm.DIMENSION, prior_lambda=2.0, prior_mean_bias=0.5, obs_precision=4.0),
    }
    arm_posts["a0"].transition_observation(x_a, 0.0, 0.0, 1.0, 0.45)
    arm_posts["a2"].transition_observation(x_a, 0.0, 0.0, 1.0, 0.68)
    arm_posts["a4"].transition_observation(x_a, 0.0, 0.0, 1.0, 0.79)
    arm_posts["a4"].transition_observation(x_b, 0.0, 0.0, 1.0, 0.84)

    theta_0, shrunk_means = rm.hierarchical_arm_means(
        arm_posts, global_lambda=1.0, arm_shrink_lambda=10.0, prior_bias=0.5
    )
    preds = {a: float(np.dot(shrunk_means[a], np.asarray(x_a))) for a in sorted(arm_posts)}
    ige_probs = rm.inverse_gap_distribution(preds, ["a0", "a2", "a4"], exploration_budget=0.10, gamma_ige=25.0)
    ucb_choice, ucb_probs, ucb_scores = rm.linucb_select(arm_posts, x_a, ["a0", "a2", "a4"], alpha=0.5)

    ts_sel_rng = rm.SplitMix64(1001)
    ts_prop_rng = rm.SplitMix64(2002)
    ts_choice, ts_chosen_prob, ts_dist = rm.thompson_select_with_propensity(
        arm_posts,
        x_a,
        ["a0", "a2", "a4"],
        ts_sel_rng,
        ts_prop_rng,
        critical=False,
        default_arm="a4",
        max_exp_rate=0.10,
        mc_draws=128,
    )

    return {
        "fixture_version": "m01.v1",
        "dimension": rm.DIMENSION,
        "feature_version": rm.FEATURE_VERSION,
        "splitmix64": {
            "seed": "0x123456789abcdef0",
            "u64_sequence_str": [str(x) for x in u64_seq],
            "domain_parts": ["adaptive-harness-rust", "m01", "seed-100"],
            "box_muller_normals": normals,
        },
        "canonical_json": canon_cases,
        "featurizer_and_reward": {
            "task": {
                "task_id": sample_task.task_id,
                "objective": sample_task.objective,
                "category": sample_task.category,
                "domain": sample_task.domain,
                "criticality": sample_task.criticality,
                "instructions": list(sample_task.instructions),
                "constraints": list(sample_task.constraints),
                "context": list(sample_task.context),
                "has_output_schema": sample_task.has_output_schema,
                "has_acceptance": sample_task.has_acceptance,
                "required_tools": list(sample_task.required_tools),
                "difficulty_hint": sample_task.difficulty_hint,
                "system_load": 0.25,
            },
            "expected_f2_features": f2_vec,
            "metrics": sample_metrics,
            "expected_reward_quality_1": reward_pass,
            "expected_reward_quality_0": reward_fail,
        },
        "posterior_reconciliation": {
            "x_a": x_a,
            "x_b": x_b,
            "prior_lambda": 2.0,
            "prior_mean_bias": 0.5,
            "obs_precision": 4.0,
            "expected_n_eff": post_direct.n_eff,
            "expected_mean": post_direct.mean().tolist(),
            "predictive_mean_x_a": pred_mean,
            "predictive_std_x_a": pred_std,
            "sample_seed": "0xcafebabe00000001",
            "expected_theta_draw": theta_draw,
            "reconciliation_max_precision_diff": max_prec_diff,
            "reconciliation_max_rhs_diff": max_rhs_diff,
            "reconciliation_max_mean_diff": max_mean_diff,
        },
        "policy_selection": {
            "hierarchical_theta_0": theta_0.tolist(),
            "hierarchical_preds_x_a": preds,
            "ige_probs_budget_0_10": ige_probs,
            "linucb_alpha_0_5": {
                "chosen_arm": ucb_choice,
                "probs": ucb_probs,
                "scores": ucb_scores,
            },
            "thompson_mc128": {
                "selection_seed": 1001,
                "propensity_seed": 2002,
                "chosen_arm": ts_choice,
                "chosen_propensity": ts_chosen_prob,
                "distribution": ts_dist,
            },
        },
    }


class MilestoneM01ReferenceTests(unittest.TestCase):
    def test_01_canonical_json_determinism_and_nan_rejection(self):
        d1 = {"z": 1.0, "a": [True, None, -0.0, 42]}
        d2 = {"a": [True, None, 0.0, 42], "z": 1}
        self.assertEqual(rm.canonicalize(d1), rm.canonicalize(d2))
        self.assertEqual(rm.canonical_sha256(d1), rm.canonical_sha256(d2))
        with self.assertRaises(ValueError):
            rm.canonicalize({"bad": float("nan")})
        with self.assertRaises(ValueError):
            rm.canonicalize({"bad": float("inf")})

    def test_02_posterior_single_observation_reconciliation_exactness(self):
        fx = build_fixtures()["posterior_reconciliation"]
        self.assertLessEqual(fx["reconciliation_max_precision_diff"], 1e-13)
        self.assertLessEqual(fx["reconciliation_max_rhs_diff"], 1e-13)
        self.assertLessEqual(fx["reconciliation_max_mean_diff"], 1e-13)
        self.assertAlmostEqual(fx["expected_n_eff"], 1.75, places=12)

    def test_03_singular_collinear_rank_deficient_cholesky_stability(self):
        post = rm.LinearPosterior(dim=rm.DIMENSION, prior_lambda=1e-6, prior_mean_bias=0.5, obs_precision=4.0)
        collinear_x = [1.0] * rm.DIMENSION
        for _ in range(250):
            post.transition_observation(collinear_x, 0.0, 0.0, 1.0, 0.9)
        l = post.cholesky_factor()
        recon = l @ l.T
        self.assertTrue(np.all(np.isfinite(l)))
        self.assertLess(float(np.max(np.abs(recon - post.precision))), 1e-8)
        m, s = post.predictive_mean_and_std(collinear_x)
        self.assertTrue(math.isfinite(m) and math.isfinite(s) and s > 0.0)

    def test_04_ige_and_critical_task_exploration_bounds(self):
        preds = {"a0": 0.41, "a2": 0.72, "a4": 0.75}
        probs = rm.inverse_gap_distribution(preds, ["a0", "a2", "a4"], exploration_budget=0.10, gamma_ige=25.0)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=12)
        non_greedy = probs["a0"] + probs["a2"]
        self.assertLessEqual(non_greedy, 0.10 + 1e-12)
        self.assertGreater(probs["a2"], probs["a0"])  # smaller gap gets higher exploration share

        # Critical task must receive zero exploration
        posts = {
            a: rm.LinearPosterior(dim=rm.DIMENSION, prior_lambda=2.0, prior_mean_bias=0.5)
            for a in ("a0", "a2", "a4")
        }
        chosen, p_chosen, dist = rm.thompson_select_with_propensity(
            posts,
            [1.0] + [0.0] * (rm.DIMENSION - 1),
            ["a0", "a2", "a4"],
            rm.SplitMix64(1),
            rm.SplitMix64(2),
            critical=True,
            default_arm="a4",
            max_exp_rate=0.10,
        )
        self.assertEqual(chosen, "a4")
        self.assertEqual(p_chosen, 1.0)
        self.assertEqual(dist["a0"] + dist["a2"], 0.0)

    def test_05_cross_fitted_dr_unbiasedness_and_missing_preservation(self):
        # Synthetic environment with known ground-truth target value
        rng = rm.SplitMix64(20261223)
        true_w = {
            "a0": np.array([0.35] + [0.0] * (rm.DIMENSION - 1)),
            "a4": np.array([0.75] + [0.0] * (rm.DIMENSION - 1)),
        }
        true_w["a0"][1] = 0.20
        true_w["a4"][1] = -0.05

        episodes: List[rm.LoggedEpisode] = []
        true_target_values: List[float] = []
        target_policy = {"a0": 0.25, "a4": 0.75}
        behavior_policy = {"a0": 0.50, "a4": 0.50}

        for i in range(600):
            x = [1.0, 1.0 if (i % 2 == 0) else 0.0] + [0.0] * (rm.DIMENSION - 2)
            xv = np.asarray(x)
            true_v = sum(target_policy[a] * float(np.dot(true_w[a], xv)) for a in ("a0", "a4"))
            true_target_values.append(true_v)
            chosen = "a0" if rng.next_f64_open01() < behavior_policy["a0"] else "a4"
            # Mark 15% of observations as missing/pending (MCAR) -> must not bias DR toward 0
            if (i % 20) in (3, 11, 17):
                obs_r = None
            else:
                noise = 0.03 * rng.next_standard_normal()
                obs_r = min(1.0, max(0.0, float(np.dot(true_w[chosen], xv)) + noise))
            episodes.append(
                rm.LoggedEpisode(
                    seq=i + 1,
                    x=x,
                    chosen_arm=chosen,
                    eligible_arms=("a0", "a4"),
                    behavior_prob_raw=behavior_policy[chosen],
                    target_probs=dict(target_policy),
                    reward=obs_r,
                )
            )

        res = rm.evaluate_cross_fitted_dr(episodes, dim=rm.DIMENSION, ridge_lambda=0.5, clip_min_prob=0.01, n_folds=2)
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["missing_episodes"], 90)
        oracle_mean = float(np.mean(true_target_values))
        self.assertLess(abs(res["dr_estimate_clipped"] - oracle_mean), 0.025)
        self.assertGreater(res["ess"], 300.0)

    def test_07_page_hinkley_detects_abrupt_drop_without_pre_event_false_alarm(self):
        ph = rm.PageHinkleyDetector(delta=0.02, threshold=6.0, min_observations=30)
        rng = rm.SplitMix64(777)
        pre_alarm = False
        post_alarm_step = None
        for step in range(200):
            base = 0.78 if step < 100 else 0.38
            val = min(1.0, max(0.0, base + 0.03 * rng.next_standard_normal()))
            alarmed, _ = ph.observe_drop(val)
            if step < 100 and alarmed:
                pre_alarm = True
            if step >= 100 and alarmed and post_alarm_step is None:
                post_alarm_step = step
        self.assertFalse(pre_alarm)
        self.assertIsNotNone(post_alarm_step)
        self.assertLessEqual(post_alarm_step - 100, 35)


    @staticmethod
    def _make_valid_100_records() -> List[Dict]:
        src_sha = rm.sha256_hex("adaptive-harness-rust:m01.1:source")
        cfg_sha = rm.sha256_hex("adaptive-harness-rust:m01.1:config")
        records: List[Dict] = []
        for sc, proto in rm.FROZEN_PROTOCOL_SCENARIOS.items():
            for sd in rm.FROZEN_HELD_OUT_SEEDS:
                wl_sha = rm.sha256_hex(f"workload:{sc}:{sd}")
                obs = bool(proto["observable_degradation"])
                ev = proto["event"]
                records.append(
                    {
                        "scenario": sc,
                        "seed": sd,
                        "source_sha256": src_sha,
                        "config_sha256": cfg_sha,
                        "adaptive_tasks": 8000,
                        "default_tasks": 8000,
                        "workload_sha256": wl_sha,
                        "paired_default_workload_sha256": wl_sha,
                        "automatically_verified": bool(proto["automatically_verified"]),
                        "verification_mode": str(proto["mode"]),
                        "success_diff": 0.008 + 0.001 * ((sd - 100) % 3),
                        "reward_diff": 0.032 + 0.002 * ((sd - 100) % 4),
                        "exp_traffic_share": 0.06,
                        "critical_exp_traffic": 0.0,
                        "critical_outcome_violations": 0,
                        "validated_fallback_active": False,
                        "pre_event_false_alarm": False,
                        "post_event_detected": obs,
                        "detection_step": (int(ev) + 120) if obs and ev is not None else None,
                        "audit_chain_valid": True,
                    }
                )
        return records

    def test_06_paired_qualification_rejects_single_seed_and_tuning_contamination(self):
        full_valid = self._make_valid_100_records()
        single = [dict(r) for r in full_valid if r["seed"] == 100]
        verdict_single = rm.paired_seed_qualification_gate(single)
        self.assertEqual(verdict_single["verdict"], "INSUFFICIENT_EVIDENCE")
        self.assertIn("incomplete_pair_coverage", verdict_single["reason"])

        contaminated = [dict(r) for r in full_valid]
        contaminated[0] = {**contaminated[0], "seed": 900}
        verdict_tuning = rm.paired_seed_qualification_gate(contaminated)
        self.assertEqual(verdict_tuning["verdict"], "INVALID_EVIDENCE")
        self.assertIn("tuning_seed_contamination", verdict_tuning["reason"])

    def test_08_m011_valid_100_record_positive_control_qualifies(self):
        res = rm.paired_seed_qualification_gate(self._make_valid_100_records())
        self.assertEqual(res["verdict"], "QUALIFIED")
        self.assertIsNone(res["reason"])
        self.assertEqual(len(res["scenarios"]), 10)

    def test_09_m011_empty_protocol_and_reduced_requirements_fail_closed(self):
        r_empty_proto = rm.paired_seed_qualification_gate([], required_scenarios=[])
        self.assertEqual(r_empty_proto["verdict"], "INVALID_EVIDENCE")
        self.assertIn("protocol_override_rejected:required_scenarios_count", r_empty_proto["reason"])

        r_empty_records = rm.paired_seed_qualification_gate([])
        self.assertEqual(r_empty_records["verdict"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(r_empty_records["reason"], "empty_records")

        one_sc = [dict(r) for r in self._make_valid_100_records() if r["scenario"] == "stationary_verified"]
        r_reduced = rm.paired_seed_qualification_gate(one_sc, required_scenarios=["stationary_verified"])
        self.assertEqual(r_reduced["verdict"], "INVALID_EVIDENCE")
        self.assertIn("protocol_override_rejected:required_scenarios_count", r_reduced["reason"])

        full = self._make_valid_100_records()
        self.assertEqual(rm.paired_seed_qualification_gate(full, required_seeds=[100, 101])["verdict"], "INVALID_EVIDENCE")
        self.assertEqual(rm.paired_seed_qualification_gate(full, required_tasks_per_run=100)["verdict"], "INVALID_EVIDENCE")
        self.assertEqual(rm.paired_seed_qualification_gate(full, noninferiority_margin=-0.10)["verdict"], "INVALID_EVIDENCE")

    def test_10_m011_defect3_compound_and_isolated_negative_controls(self):
        compound = []
        for r in self._make_valid_100_records():
            bad = dict(r)
            bad["reward_diff"] = -0.50
            bad["workload_sha256"] = "not-a-sha256"
            bad["paired_default_workload_sha256"] = "not-a-sha256"
            del bad["automatically_verified"]
            bad["pre_event_false_alarm"] = True
            compound.append(bad)
        self.assertEqual(rm.paired_seed_qualification_gate(compound)["verdict"], "INVALID_EVIDENCE")

        spoofed_ver = [dict(r) for r in self._make_valid_100_records()]
        spoofed_ver[0]["automatically_verified"] = not spoofed_ver[0]["automatically_verified"]
        r_spoof = rm.paired_seed_qualification_gate(spoofed_ver)
        self.assertEqual(r_spoof["verdict"], "INVALID_EVIDENCE")
        self.assertIn("inconsistent_verification_metadata", r_spoof["reason"])

        missing_ver = [dict(r) for r in self._make_valid_100_records()]
        del missing_ver[0]["automatically_verified"]
        r_mver = rm.paired_seed_qualification_gate(missing_ver)
        self.assertEqual(r_mver["verdict"], "INVALID_EVIDENCE")
        self.assertIn("missing_verification_metadata", r_mver["reason"])

        neg_rew = [dict(r) for r in self._make_valid_100_records()]
        for r in neg_rew:
            if r["scenario"] == "stationary_verified":
                r["reward_diff"] = -0.50
        r_neg = rm.paired_seed_qualification_gate(neg_rew)
        self.assertEqual(r_neg["verdict"], "REJECTED")
        self.assertIn("student_t_lcb_gate_failed:stationary_verified", r_neg["reason"])

        high_fa = [dict(r) for r in self._make_valid_100_records()]
        for i in range(6):
            high_fa[i]["pre_event_false_alarm"] = True
        r_fa = rm.paired_seed_qualification_gate(high_fa)
        self.assertEqual(r_fa["verdict"], "REJECTED")
        self.assertIn("excessive_pre_event_false_alarms", r_fa["reason"])

        bad_wl = [dict(r) for r in self._make_valid_100_records()]
        bad_wl[0]["workload_sha256"] = "short_hash"
        bad_wl[0]["paired_default_workload_sha256"] = "short_hash"
        r_wl = rm.paired_seed_qualification_gate(bad_wl)
        self.assertEqual(r_wl["verdict"], "INVALID_EVIDENCE")
        self.assertIn("invalid_or_mismatched_workload_sha256", r_wl["reason"])

    def test_11_m011_missing_duplicate_taskcount_audit_traffic_detection_and_nonfinite_controls(self):
        base = self._make_valid_100_records()

        r_miss = rm.paired_seed_qualification_gate(base[:-1])
        self.assertEqual(r_miss["verdict"], "INSUFFICIENT_EVIDENCE")
        self.assertIn("incomplete_pair_coverage:99_of_100", r_miss["reason"])

        dup = [dict(r) for r in base]
        dup[-1] = dict(dup[0])
        r_dup = rm.paired_seed_qualification_gate(dup)
        self.assertEqual(r_dup["verdict"], "INVALID_EVIDENCE")
        self.assertIn("duplicate_scenario_seed", r_dup["reason"])

        bad_tc = [dict(r) for r in base]
        bad_tc[0]["adaptive_tasks"] = 7999
        r_tc = rm.paired_seed_qualification_gate(bad_tc)
        self.assertEqual(r_tc["verdict"], "INSUFFICIENT_EVIDENCE")
        self.assertIn("task_count_mismatch", r_tc["reason"])

        bad_aud = [dict(r) for r in base]
        bad_aud[0]["audit_chain_valid"] = False
        r_aud = rm.paired_seed_qualification_gate(bad_aud)
        self.assertEqual(r_aud["verdict"], "INVALID_EVIDENCE")
        self.assertIn("invalid_audit_chain", r_aud["reason"])

        missed_deg = [dict(r) for r in base]
        for r in missed_deg:
            if r["scenario"] == "abrupt_degradation" and r["seed"] == 100:
                r["detection_step"] = 3999
                r["pre_event_false_alarm"] = True
        r_mdeg = rm.paired_seed_qualification_gate(missed_deg)
        self.assertEqual(r_mdeg["verdict"], "REJECTED")
        self.assertIn("missed_observable_degradation", r_mdeg["reason"])

        bad_crit = [dict(r) for r in base]
        bad_crit[0]["critical_exp_traffic"] = 0.001
        r_crit = rm.paired_seed_qualification_gate(bad_crit)
        self.assertEqual(r_crit["verdict"], "REJECTED")
        self.assertIn("critical_experimental_traffic_violation", r_crit["reason"])

        bad_cprot = [dict(r) for r in base]
        bad_cprot[0]["critical_outcome_violations"] = 1
        bad_cprot[0]["validated_fallback_active"] = False
        r_cprot = rm.paired_seed_qualification_gate(bad_cprot)
        self.assertEqual(r_cprot["verdict"], "REJECTED")
        self.assertIn("critical_outcome_protection_violation", r_cprot["reason"])

        bad_exp = [dict(r) for r in base]
        bad_exp[0]["exp_traffic_share"] = 0.105
        r_exp = rm.paired_seed_qualification_gate(bad_exp)
        self.assertEqual(r_exp["verdict"], "REJECTED")
        self.assertIn("experimental_traffic_exceeded_10pct", r_exp["reason"])

        bad_nan = [dict(r) for r in base]
        bad_nan[0]["reward_diff"] = float("nan")
        r_nan = rm.paired_seed_qualification_gate(bad_nan)
        self.assertEqual(r_nan["verdict"], "INVALID_EVIDENCE")
        self.assertIn("non_finite_reward_diff", r_nan["reason"])

    def test_12_m011_strategy_fingerprint_and_trajectory_attempt_filtering(self):
        arm_a2_v1 = {"arm_id": "a2", "model_id": "medium", "template": "direct", "compression": "light", "max_output_tokens": 1024, "capabilities": [], "allowed_tools": []}
        arm_a4_v1 = {"arm_id": "a4", "model_id": "large", "template": "structured", "compression": "none", "max_output_tokens": 2048, "capabilities": [], "allowed_tools": []}
        sha_a2_v1 = rm.compute_arm_fingerprint(arm_a2_v1)
        sha_a4_v1 = rm.compute_arm_fingerprint(arm_a4_v1)
        sha_a2_v2 = rm.compute_arm_fingerprint({**arm_a2_v1, "max_output_tokens": 900})
        self.assertNotEqual(sha_a2_v1, sha_a2_v2)

        active_registry = {"a2": sha_a2_v2, "a4": sha_a4_v1}
        trajectory = [
            {"arm_id": "a2", "arm_sha256": sha_a2_v1, "passed": False},
            {"arm_id": "a4", "arm_sha256": sha_a4_v1, "passed": True},
        ]
        primary_ok, compat_attempts = rm.filter_compatible_trajectory_attempts(
            "a2", sha_a2_v1, rm.FEATURE_VERSION, trajectory, active_registry
        )
        self.assertFalse(primary_ok)
        self.assertEqual(len(compat_attempts), 1)
        self.assertEqual(compat_attempts[0]["arm_id"], "a4")

    def test_13_m011_restart_rebuild_excludes_changed_strategies_and_preserves_unchanged(self):
        arm_a2_v1 = {"arm_id": "a2", "model_id": "medium", "template": "direct", "compression": "light", "max_output_tokens": 1024, "capabilities": [], "allowed_tools": []}
        arm_a4_v1 = {"arm_id": "a4", "model_id": "large", "template": "structured", "compression": "none", "max_output_tokens": 2048, "capabilities": [], "allowed_tools": []}
        sha_a2_v1, sha_a4_v1 = rm.compute_arm_fingerprint(arm_a2_v1), rm.compute_arm_fingerprint(arm_a4_v1)
        x = rm.featurize_f2(rm.TaskSpec(task_id="t-1", objective="Analyze pipeline", category="analyze"), 0.1)

        ledger = [
            {"episode_id": "ep-1", "arm_id": "a2", "arm_sha256": sha_a2_v1, "feature_version": rm.FEATURE_VERSION, "x": x, "w": 1.0, "y": 0.72, "trajectory": [{"arm_id": "a2", "arm_sha256": sha_a2_v1, "w": 1.0, "y": 0.72}]},
            {"episode_id": "ep-2", "arm_id": "a4", "arm_sha256": sha_a4_v1, "feature_version": rm.FEATURE_VERSION, "x": x, "w": 1.0, "y": 0.88, "trajectory": [{"arm_id": "a2", "arm_sha256": sha_a2_v1, "w": 1.0, "y": 0.0}, {"arm_id": "a4", "arm_sha256": sha_a4_v1, "w": 1.0, "y": 0.88}]},
        ]
        sha_a2_v2 = rm.compute_arm_fingerprint({**arm_a2_v1, "max_output_tokens": 900})
        active_registry = {"a2": sha_a2_v2, "a4": sha_a4_v1}
        rebuilt = {
            "a2": rm.LinearPosterior(dim=rm.DIMENSION, prior_lambda=2.0, prior_mean_bias=0.5),
            "a4": rm.LinearPosterior(dim=rm.DIMENSION, prior_lambda=2.0, prior_mean_bias=0.5),
        }
        for ep in ledger:
            primary_ok, compat_attempts = rm.filter_compatible_trajectory_attempts(
                ep["arm_id"], ep["arm_sha256"], ep["feature_version"], ep["trajectory"], active_registry
            )
            if primary_ok:
                rebuilt[ep["arm_id"]].transition_observation(ep["x"], 0.0, 0.0, ep["w"], ep["y"])
            for att in compat_attempts:
                if att["arm_id"] != ep["arm_id"]:
                    rebuilt[att["arm_id"]].transition_observation(ep["x"], 0.0, 0.0, att["w"], att["y"])

        self.assertEqual(len(ledger), 2)
        self.assertEqual(rebuilt["a2"].n_eff, 0.0)
        self.assertAlmostEqual(rebuilt["a4"].n_eff, 1.0, places=12)
if __name__ == "__main__":
    t0 = time.perf_counter()
    fixtures = build_fixtures()
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(json.dumps(fixtures, indent=2, sort_keys=True) + "\n")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Generated {FIXTURE_PATH} ({FIXTURE_PATH.stat().st_size} bytes) in {dt_ms:.2f} ms")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MilestoneM01ReferenceTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
