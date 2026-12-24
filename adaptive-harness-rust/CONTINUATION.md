> Historical M01 record. See [README.md](README.md) and CHECKPOINT.json for M01.1 status.

# CONTINUATION.md — Independent Rust Adaptive Harness

- **Completed Milestone:** `M01` — Mathematical, Statistical & Transactional Core (`v0.1.0-m01`)
- **Date:** `2026-12-23`
- **Protocol Crosswalk Base:** `cae1890096f4c3864f87af162353224c6b8f7d59` (shared schemas/freeze specification only; zero Python runtime coupling)

## Completed in M01
1. Implemented deterministic cross-language `SplitMix64` + Box-Muller sampler (`src/rng.rs`), RFC-8785 canonical JSON + SHA-256 (`src/canonical.rs`), and shared 19-dimensional `f2` featurization + budget-penalized reward (`src/types.rs`).
2. Implemented $19 \times 19$ SPD Cholesky posterior (`src/math.rs`) with single-effective-observation transitions `(w_old, y_old) -> (w_new, y_new)` eliminating duplicate precision inflation under revised or delayed feedback.
3. Implemented two-level hierarchical ridge shrinkage, Inverse-Gap Exploration (`IGE`), `LinUCB`, and propensity-separated constrained Thompson Sampling (`src/policy.rs`).
4. Implemented per-model `PageHinkleyDetector` (`src/drift.rs`), cross-fitted Doubly Robust OPE, and the 10-scenario x 10-seed Student-$t$ ($\text{df}=9$) qualification gate (`src/ope.rs`).
5. Implemented `BEGIN IMMEDIATE` SQLite WAL store (`src/store.rs`) with out-of-order feedback reconciliation, duplicate feedback suppression, snapshot transitions, and SHA-256 audit-chain verification.
6. Executed Python reference mathematics and generated `tests/fixtures/m01_numerical_fixtures.json` (7/7 reference tests passed).

## Remaining Unverified Items & Known Limitations
- **Uncompiled Rust crate:** `rustc`/`cargo` unavailable in container; `Cargo.lock` generation and `cargo test` must execute on a Rust toolchain host before claiming Rust qualification.
- **Canonical float edge formatting:** `src/canonical.rs` matches RFC-8785 on standard `[1e-4, 1e16)` and scientific ranges tested in fixtures; full Ryū/ECMA-262 edge-case parity across subnormal `f64` boundary values should be fuzz-tested when `cargo test` runs.
- **Caching optimization deferred:** `thompson_select_with_propensity` currently calls `sample_theta` per MC draw; caching $L_a$ once per selection step will reduce MC propensity overhead from $O(M K d^3)$ to $O(K d^3 + M K d^2)$ in `M02`.

## Next Milestone (`M02`)
**Bounded Milestone M02 — Deterministic Paired Simulator, Prompt Compiler & End-to-End Learning Controller:**
1. Port the exogenous paired task/environment simulator (`10` frozen scenarios, `VirtualClock`, prompt compression with key-fact protection, bounded retry trajectories, and review-delay queues) into Rust (`src/compiler.rs`, `src/simulator.rs`, `src/controller.rs`).
2. Cache Cholesky factors across MC propensity draws and wire stage lifecycle (`Shadow -> Qualify -> Canary -> Active -> Examine/Rollback`), fixing the qualification/requalification missing-feedback blind-window tracking noted in upstream `CONTINUATION.md`.
3. Run paired `400`-task tuning-seed (`900..=902`) ablations in Python reference + Rust parity harness before any held-out (`100..=109`) evaluation.
