> Historical M01 record. See [README.md](README.md) and CHECKPOINT.json for M01.1 status.

# TEST_RESULTS.md — Milestone M01

## 1. Executed Python Reference Verification (Measured Live in Container)
Command executed: `python3 adaptive-harness-rust/python_ref/generate_fixtures_and_verify.py`
Environment: `Python 3.10.16`, `numpy 1.26.3`, `scipy 1.12.0` on `Linux-4.19.0-gvisor-x86_64`
Exit Code: `0` | Fixture Generation Time: `236.02 ms` | Suite Runtime: `0.265 s`

| Test Case | Status | Verified Invariant |
| :--- | :--- | :--- |
| `test_01_canonical_json_determinism_and_nan_rejection` | **PASS** | RFC-8785 key order, `-0.0 -> "0"`, `NaN`/`Inf` rejection |
| `test_02_posterior_single_observation_reconciliation_exactness` | **PASS** | Direct vs. provisional/revised/delayed/retracted diff $\le 10^{-13}$, $n_{\text{eff}} = 1.75$ |
| `test_03_singular_collinear_rank_deficient_cholesky_stability` | **PASS** | 250 collinear updates factorize cleanly with finite predictive variance |
| `test_04_ige_and_critical_task_exploration_bounds` | **PASS** | $\sum_{a \ne a^*} p_a \le 0.10$; critical tasks enforce `chosen = a4`, `p = 1.0`, zero exploration |
| `test_05_cross_fitted_dr_unbiasedness_and_missing_preservation` | **PASS** | 600-episode synthetic ground truth (`15%` missing preserved as `None`), $|\hat{V}_{\text{DR}} - V^*| < 0.025$, $\text{ESS} > 300$ |
| `test_06_paired_qualification_rejects_single_seed_and_tuning_contamination` | **PASS** | `n_seeds=1 -> INSUFFICIENT_EVIDENCE`; seed `900 -> INVALID_EVIDENCE` |
| `test_07_page_hinkley_detects_abrupt_drop_without_pre_event_false_alarm` | **PASS** | `0` pre-event false alarms; post-event abrupt drop (`0.78 -> 0.38`) detected in $\le 35$ steps |

## 2. Unexecuted Rust Compilation & Regression Suite (Requires `rustc` / `cargo` >= 1.80)
`rustc` and `cargo` are not installed in this container. Once unpacked on a Rust host, run:
```bash
cargo generate-lockfile
cargo check --all-targets
cargo test --all-targets -- --nocapture
cargo run --bin verify_m01_fixtures
cargo clippy --all-targets -- -D warnings
```
Unverified Rust tests authored in `tests/m01_regression_tests.rs`:
1. `m01_t01_splitmix64_and_box_muller_match_shared_fixture`
2. `m01_t02_canonical_json_matches_shared_fixture_and_rejects_non_finite`
3. `m01_t03_featurizer_f2_and_reward_match_shared_fixture`
4. `m01_t04_fail_closed_capability_and_quarantine_filtering`
5. `m01_t05_posterior_reconciliation_no_duplicate_precision_and_fixture_parity`
6. `m01_t06_collinear_rank_deficient_cholesky_stability`
7. `m01_t07_hierarchical_ridge_ige_linucb_and_thompson_fixture_parity`
8. `m01_t08_critical_task_zero_exploration_and_ineligible_default_fail_closed`
9. `m01_t09_sqlite_early_feedback_before_episode_and_duplicate_idempotency`
10. `m01_t10_sqlite_restart_posterior_rebuild_equivalence`
11. `m01_t11_audit_chain_tamper_detection`
12. `m01_t12_cross_fitted_dr_preserves_missing_feedback_and_rejects_bad_probs`
13. `m01_t13_qualification_rejects_single_seed_duplicate_seed_and_tuning_seed`
14. `m01_t14_page_hinkley_abrupt_drop_detection`
