# Adaptive Harness Rust — M01.1 development checkpoint

This directory contains Gemini’s M01 source and the reconstructed M01.1 patch. M01.2 is pending. The Python harness and its qualification results are separate.

Run `python3 python_ref/generate_fixtures_and_verify.py` from this directory with NumPy and SciPy installed. This regenerates the shared numerical fixtures.

The import check passed 13 Python reference tests and initialized a fresh SQLite database. Rust compilation and the 17 Rust tests remain unverified because Cargo was unavailable. Run `cargo check --all-targets` and `cargo test --all-targets` before accepting the Rust implementation.

## Open findings

- A fallback flag can mask impossible critical violation counts.
- A null verification mode can pass qualification.
- The initial SQLite schema changed. Use a fresh database until a forward migration is implemented.

Do not use these gates for promotion. The M01 inventory and test notes are historical.
