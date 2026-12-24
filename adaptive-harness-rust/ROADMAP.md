# Adaptive Harness Rust — Development Roadmap

Reviewed 2026-12-23 against M01.1 commit 59815d81ca9d299b95bdcf928bd09c62992b8839.
Branch: gemini/rust-harness. Shared protocol reference: cae1890096f4c3864f87af162353224c6b8f7d59.
This roadmap supersedes the next-pass sequence in historical CONTINUATION.md; it does not supersede the frozen protocol.

## Objective and status

Deliver an independently implemented Rust adaptive inference harness with reproducible mathematical, transactional and experimental evidence, then reconcile with Claude's Python implementation. No promotion, merge or deployment is authorized by this roadmap.

| Milestone | Status | Acceptance |
|---|---|---|
| M01 mathematical/transactional core | REVIEW | Native compilation and regression evidence |
| M01.1 corrective implementation | REVIEW | Commit exists; 13 Python tests and fresh SQLite initialization reported; 17 Rust tests authored, unexecuted |
| M01.2 corrective validation | READY | All passes below accepted |
| M02 simulator/compiler/controller | BLOCKED | M01.2 accepted; deterministic paired simulation and tuning parity |
| M03 frozen qualification | BLOCKED | M02 accepted; complete held-out evidence |
| M04 independent reconciliation | NOT STARTED | Shared contracts and cross-language evidence reconciled |
| M05 integration | NOT STARTED | Qwen, AQC, AegisMesh and multimodal router contract tests |
| M06 performance and operational qualification | NOT STARTED | Measured quality, latency, throughput, resource and recovery gates |
| M07 controlled release | NOT STARTED | Independent approval, reproducible build, rollback and deployment authorization |

M04–M07 are proposed extensions, not previously accepted commitments.

## Active milestone M01.2

One active pass at a time. Gemini implements Rust and reference changes; native toolchain operator executes checks; independent reviewer verifies evidence; repository owner authorizes promotion. These are proposed responsibilities, not claims of delegated execution.

| Pass | Scope and deliverables | Acceptance |
|---|---|---|
| M01.2-P01 | src/ope.rs, python_ref/reference_math.py, regression suites: require explicit verification mode; bound critical counts; prohibit fallback Boolean from masking violations; require critical metadata | Positive control still passes; null/missing modes, impossible counts and unverified fallback rejected in both languages |
| M01.2-P02 | config/freeze_protocol.json and qualification code: reconcile tuning seed discrepancy against shared protocol; bind source/config/workload digests and audit evidence to verified artifacts | Strict shared schema; malformed and fabricated evidence rejected; no held-out tuning |
| M01.2-P03 | migrations and src/store.rs: preserve original migration, add forward migration, immutable policy content and separate lifecycle state | Existing M01 DB upgrades without data loss; conflicting snapshot replacement rejected; transaction rollback tests |
| M01.2-P04 | src/store.rs, src/types.rs and reference: deterministic trajectory attribution, stale feedback, strategy reactivation, posterior rebuild equivalence | Mixed-version retries, delayed feedback, restart and replay tests; no stale contamination or duplicate precision |
| M01.2-P05 | Cargo and regression suites: native compilation, formatting, Clippy, tests, canonical float edge cases and cross-language fixtures | cargo check --all-targets; cargo fmt --all -- --check; cargo clippy --all-targets -- -D warnings; cargo test --all-targets; Python suite; lockfile and reproducible logs; parity tolerances recorded before evaluation |
| M01.2-P06 | CHECKPOINT.json, SOURCE_INVENTORY.md, TEST_RESULTS.md, README.md | Complete changed-file inventory, exact commits, test logs, blockers and independent acceptance decision |

P01 READY; P02–P06 NOT STARTED. P03 can be prepared independently after schema contract is fixed. Preserve historical ledger and prior commits on failure; do not weaken tests. Record exact failed checks and return pass to REVIEW.

## M02–M03 existing continuation

M02: implement compiler.rs, simulator.rs and controller.rs; paired exogenous workload, virtual clock, key-fact-preserving compression, bounded retries, review-delay queues, cached Cholesky factors, shadow/qualify/canary/active/examine/rollback lifecycle, missing-feedback blind-window tracking. Execute 400-task tuning ablations on seeds 900–902 per historical continuation, subject to P02 protocol reconciliation. Freeze before held-out evaluation.

M03: 10 scenarios × 10 held-out seeds (100–109) × 8,000 tasks per arm = 1,600,000 combined adaptive/default task executions. Require paired workload identity, verified provenance, 95% Student-t intervals (df=9), quality lower bound > -0.02, verified reward lower bound > 0, experimental traffic <=10%, critical experimental traffic zero, false-alarm rate <=5%, and observable degradation detection. No fabricated or synthetic positive-control results may substitute for executed qualification. Preserve reviewed-mode reward reporting even where not a promotion gate.

## Proposed downstream gates

M04: compare exact Claude and Gemini refs, shared schema, objective, feature versions, RNG, posterior, propensity, OPE, drift, replay and lifecycle semantics. Record discrepancies and resolve before integration; no Python runtime coupling imposed on Rust.
M05: implement adapters against verified AQC, AegisMesh, Qwen and multimodal router contracts; test timeouts, retries, authorization, cancellation and telemetry. No assumed cluster access.
M06: benchmark on actual target hardware against frozen baseline; measure quality, token usage, latency, throughput, memory, recovery and security. Set hardware-specific thresholds before runs.
M07: independent security/test review, signed artifact manifest, dependency audit, rollback rehearsal and explicit release authorization.

## Execution handoff

Gemini returns only changed files or patches, exact base ref, test evidence and manifest; do not regenerate entire repository. Claude remains independent on its own branch/workstream; exchange bounded contracts and evidence, not unverified implementation claims. Native Rust validation is currently outstanding. Do not merge main or deploy.

## Review evidence

M01.1 changed 14 files. Static review confirmed null verification mode acceptance, fallback bypass, unbound evidence assertions, modified initial migration, replaceable policy snapshots, order-dependent trajectory deduplication, Python/Rust missing-field mismatch and tuning seed inconsistency. Runtime reproduction remains pending. The existing checkpoint reports 13 Python tests; this roadmap review did not rerun them.
