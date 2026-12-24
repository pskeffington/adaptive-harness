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

    def test_06_paired_qualification_rejects_single_seed_and_tuning_contamination(self):
        # Single-seed defect reproduction must be rejected
        single = [
            {
                "scenario": s,
                "seed": 100,
                "adaptive_tasks": 8000,
                "default_tasks": 8000,
                "workload_sha256": "abc",
                "paired_default_workload_sha256": "abc",
                "success_diff": 0.0,
                "reward_diff": 0.0,
                "exp_traffic_share": 0.05,
                "critical_exp_traffic": 0.0,
                "automatically_verified": True,
            }
            for s in FROZEN_SCENARIOS
        ]
        verdict_single = rm.paired_seed_qualification_gate(single, FROZEN_SCENARIOS)
        self.assertEqual(verdict_single["verdict"], "INSUFFICIENT_EVIDENCE")

        # Tuning seed 900 contamination must be rejected as INVALID_EVIDENCE
        contaminated = list(single)
        contaminated[0] = {**contaminated[0], "seed": 900}
        verdict_tuning = rm.paired_seed_qualification_gate(contaminated, FROZEN_SCENARIOS)
        self.assertEqual(verdict_tuning["verdict"], "INVALID_EVIDENCE")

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
