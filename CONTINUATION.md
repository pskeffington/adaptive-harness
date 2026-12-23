# Continuation notes

Checkpoint exported 2026-12-23. All performance results come from a simulator. Nothing here is a finished release.

## Contents

| Path | What it is |
|---|---|
| `frozen-revision/adaptive-harness` | Code under frozen evaluation, with 82 results in `bench/results/evaluation` and the command log in `evidence/frozen/evaluation-run.log` |
| `post-freeze-revision/adaptive-harness` | Unfinished revision addressing the independent review; two tests fail |
| `earlier-archives` | Three source ZIPs saved earlier in the session, with checksums |
| `superseded-early-copy/ah-prev` | An early copy of the first design |
| `session-evidence` | Test results transcribed from the session and a per-file inventory of the 82 results |
| `working-files/tmp` | Tuning results (`q1`, `q2`, `tune`), experiment scripts, a demo database, a log and saved tables from the first design |
| `SHA256SUMS` | SHA-256 of every file except itself, including modules outside the learning fingerprint |

Left out: Python bytecode caches, and `/tmp/frozencheck`, which was only an unpacked copy of the frozen ZIP. The `.pkl` files are Python pickles; load them only if you trust this archive.

## Revisions

| | Frozen | Post-freeze |
|---|---|---|
| Package version string | 0.1.0 | 0.3.0 |
| Configuration contract | 3.0.0 | 4.0.0 |
| Protocol file | `bench/FREEZE.json` matches this code | `bench/FREEZE.json` is a copy and does **not** match this code; `bench/REQUALIFICATION.json` does not exist yet |

Frozen fingerprints:
- configuration `43bcd7ddd1d6253717874228c8fc13afcf147a3e708a6abfaff1faf69177b3ce`
- source `2f2818c21a9c88f6f2338f0a10b613d6609775e3b13333293d9f213e2042073b`

The source fingerprint covers the learning core and excludes `api.py`, `cli.py`, `aqc.py`, `__main__.py`, `mcp.py` and `openapi.py`. `LICENSE`, `Dockerfile`, `.dockerignore`, `.gitignore` and the Kubernetes files were added after the freeze and are outside it too. The Kubernetes image tag says 0.2.0, which matches neither version string.

The reviewed GitHub commit `2bfb9badcaf706e185302dfc7df6fc86bbf214db` could not be opened from this environment, so it has not been compared with the frozen tree. Compare `source_sha256` in its `bench/FREEZE.json` with the value above. Nothing has been pushed.

## 1. Finish the frozen evaluation

82 of 100 runs are complete, and all 82 match both frozen fingerprints. No statistical analysis exists and no acceptance criterion has been evaluated.

Missing:
- seed 108: every scenario except `stationary_verified` and `stationary_reviewed`
- seed 109: all ten scenarios

The frozen script skips any result file that exists without checking it. First compare the files with `session-evidence/frozen-result-inventory.json`, then run this until it prints `complete`:

```bash
cd frozen-revision/adaptive-harness/bench
python3 qualification.py --phase evaluation --seeds 100 101 102 103 104 105 106 107 108 109 --out results/evaluation --time-limit 280
```

It refuses to run if the learning code or configuration has changed. Then report paired differences, 95% t intervals over the ten seeds, cumulative regret, quality violations, detection and recovery times and overhead, and judge each criterion in `bench/FREEZE.json` separately without changing thresholds.

## 2. Finish the post-freeze revision

| Finding | State |
|---|---|
| Affirmative noninferiority before promotion | Written; 5 of 6 tests pass |
| Circuit breaker bypass | Written; tests pass |
| Durable recovery and graceful shutdown | Written; tests pass |
| Zero-variance workload drift | Written; tests pass |
| Benchmark resumption and atomic results | Written; tests pass |
| Delayed feedback | Written; its test passes |
| Missing feedback | Written; its test fails |
| Gradual degradation | Not investigated |

Known failures:
1. `test_canary_with_affirmative_evidence_is_promoted` stops with "matrix is not positive definite". Unconfirmed suspicion: the test gives its groups sequence numbers near one million while the controller is at a few thousand, so the age discount becomes an enormous weight.
2. `test_output_disagreement_reveals_a_change_when_reviews_stop` raises no alarm within 2,500 tasks. Not diagnosed. Unconfirmed suspicion: the monitor needs tasks on which every strategy ran, and sampling stops producing those while a candidate is in the shadow stage.

Likely follow-up: the degradation test in `tests/recovery/test_lifecycle.py` expects at least 200 examined groups, but examinations can now end earlier.

Then rerun the whole suite, study gradual degradation, freeze a new `bench/REQUALIFICATION.json` with unused seeds, and keep its results apart from the frozen ones.

## 3. Internal learning improvements

Not started. Ideas only, nothing implemented or measured:
- evaluate whole retry sequences from single-attempt evidence, then learn a retry order that lowers tokens per successful task
- search prompt template, compression and model combinations offline within a budget, then requalify the chosen set
- reuse verified strategies for recurring task types

## 4. Release engineering

Missing: README.md, AGENTS.md, methodology, architecture, integration, security and operations documents, dependency manifest, release manifest, statistical report and release ZIP. No document describes the AegisMesh integration contract.

The Dockerfile copies `README.md`, which does not exist yet, so an image build will fail until it is written. The Dockerfile and Kubernetes files have never been built or validated.

Keep four separate records: frozen qualification, post-freeze remediation, simulated performance, and live validation.

## 5. Running the tests

Python 3.12 with no third-party packages. The TLS test needs `openssl`. The optional AQC check needs Node 22 and a copy of the AQC `validator.ts`; one is in `working-files/tmp/aqcv`.

```bash
cd post-freeze-revision/adaptive-harness
python3 -m unittest discover -s tests -t .
AQC_VALIDATOR=/absolute/path/to/validator.ts python3 -m unittest tests.integration.test_aqc
```

Last used here: Python 3.12.3, Node 22.24.0, Linux x86_64, one CPU.

## Not validated

- Live Qwen or other model endpoints; the adapter has only been tested against local stub servers
- Live MCP servers; the client has only been tested against a local fixture
- Docker, Kubernetes and Rust; no tools for them are available in this environment
- Compatibility with the separate Gemini Rust implementation
