> Historical M01 record. See [README.md](README.md) and CHECKPOINT.json for M01.1 status.

# SOURCE_INVENTORY.md — Milestone M01

Base Revision: `greenfield-m01` (protocol crosswalk pinned to `cae1890096f4c3864f87af162353224c6b8f7d59`)

## 1. Complete Workspace File Inventory

| # | Relative Path | Role | Verification Status |
| :--- | :--- | :--- | :--- |
| 01 | `MATHEMATICAL_CONTRACTS.md` | Formulations, complexity, invariants, limitations | Reviewed |
| 02 | `SOURCE_INVENTORY.md` | File manifest & Cargo dependency crosswalk | Reviewed |
| 03 | `TEST_RESULTS.md` | Measured Python reference logs vs. unexecuted Rust tests | Measured (Py) / Pending `cargo` (Rs) |
| 04 | `CONTINUATION.md` | Milestone handoff, defects/limits, M02 plan | Reviewed |
| 05 | `CHECKPOINT.json` | Machine-readable checkpoint state | Validated JSON |
| 06 | `Cargo.toml` | Rust package & dependency manifest (`0.1.0-m01`) | Pending `cargo check` |
| 07 | `config/freeze_protocol.json` | Frozen 10x10 benchmark & Student-t gate parameters | Validated JSON |
| 08 | `migrations/0001_m01_ledger.sql` | SQLite WAL schema (snapshots, posteriors, episodes, feedback, audit) | Reviewed SQL |
| 09 | `src/lib.rs` | Crate module root (zero unresolved modules) | Pending `rustc` |
| 10 | `src/rng.rs` | Bit-exact `SplitMix64` & Box-Muller normal sampler | Parity-matched to Python |
| 11 | `src/canonical.rs` | RFC-8785 canonical JSON & SHA-256 | Parity-matched to Python |
| 12 | `src/types.rs` | `f2` featurizer, fail-closed arm filter, multi-objective reward | Parity-matched to Python |
| 13 | `src/math.rs` | SPD Cholesky, triangular solvers, `LinearPosterior` delta transitions | Parity-matched to Python |
| 14 | `src/policy.rs` | Hierarchical ridge, IGE, LinUCB, propensity-separated Thompson | Parity-matched to Python |
| 15 | `src/drift.rs` | Per-model downward `PageHinkleyDetector` | Parity-matched to Python |
| 16 | `src/ope.rs` | Cross-fitted DR-OPE & 10x10 Student-t qualification validator | Parity-matched to Python |
| 17 | `src/store.rs` | Transactional SQLite WAL ledger, out-of-order feedback, audit chain | Pending `cargo test` |
| 18 | `src/bin/verify_m01_fixtures.rs` | CLI binary verifying Rust outputs against `m01_numerical_fixtures.json` | Pending `cargo run` |
| 19 | `tests/m01_regression_tests.rs` | 14 deterministic Rust unit/statistical/transactional regression tests | Pending `cargo test` |
| 20 | `tests/fixtures/m01_numerical_fixtures.json` | Executed shared cross-language numerical test vectors (5,882 bytes) | Generated & Verified |
| 21 | `python_ref/reference_math.py` | Executable Python reference mathematics | Executed (`OK`) |
| 22 | `python_ref/generate_fixtures_and_verify.py` | Fixture generator & 7-test reference verification suite | Executed (`EXIT CODE: 0`) |

## 2. Cargo Dependency Crosswalk (No Invented Versions)

| Crate | Declared Version | Features | Modules Using Crate |
| :--- | :--- | :--- | :--- |
| `rusqlite` | `0.32.1` | `["bundled"]` | `src/store.rs`, `tests/m01_regression_tests.rs` |
| `serde` | `1.0.210` | `["derive"]` | `src/types.rs`, `src/math.rs`, `src/drift.rs`, `src/ope.rs`, `src/store.rs` |
| `serde_json` | `1.0.128` | `["preserve_order"]` | `src/canonical.rs`, `src/store.rs`, `src/bin/verify_m01_fixtures.rs` |
| `sha2` | `0.10.8` | default | `src/rng.rs`, `src/canonical.rs` |
| `thiserror` | `1.0.64` | default | `src/canonical.rs`, `src/types.rs`, `src/math.rs`, `src/ope.rs`, `src/store.rs` |
