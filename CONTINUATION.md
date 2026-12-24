# Continuation notes

Development checkpoint exported 2026-12-23. This is not a release: v0.4.0 has failing tests, and its learning features have not been shown to help. All performance figures come from a simulator.

## Contents

| Path | What it is |
|---|---|
| `revision-a-frozen-v0.1.0` | Frozen source with all 100 evaluation results and the command log |
| `revision-b-post-freeze-v0.3.0` | Remediation baseline, exactly as in the previous checkpoint |
| `revision-c-development-v0.4.0` | Current development source and tests |
| `frozen-qualification/report` | Statistical report, `statistics.json`, figure and gradual-degradation analysis |
| `frozen-qualification/replays` | 37 replays of frozen runs, with latency distributions and critical-task checks |
| `research-scripts` | Scripts behind the report, replays and offline study |
| `session-evidence` | Output of the offline strategy study |
| `earlier-archives` | The previous complete checkpoint |
| `SHA256SUMS` | SHA-256 of every file except itself |

Python bytecode caches are left out.

## Frozen evaluation: complete

100 of 100 runs, all matching source `2f2818c21a9c88f6f2338f0a10b613d6609775e3b13333293d9f213e2042073b` and configuration `43bcd7ddd1d6253717874228c8fc13afcf147a3e708a6abfaff1faf69177b3ce`. All seven frozen criteria passed. Read the limits in the report as well: missing feedback was never detected, experiments cost more than they saved in six of ten scenarios, and tokens per success rose in five.

Do not use these results to tune v0.4.0.

## v0.4.0: state of the four findings

| Finding | State |
|---|---|
| P0-01 Missing feedback | Partly fixed. Detection fails during qualification and requalification. |
| P0-02 Numerical instability | Fixed. Dedicated tests for future positions, extreme ages, duplicates, singular features and restart are not written. |
| P1-03 Early examination | Fixed: the 200-group minimum is restored. Early suspension of the learned policy has no dedicated test. |
| P1-04 Lost feedback | Fixed. |

Last full run: 120 tests, 114 passed, 3 failed, 2 errors, 1 skipped.

- `test_detection_works_in_every_stage_without_reviews`, qualification case: no alarm. Not diagnosed.
- `test_detection_works_during_requalification`: no alarm. Not diagnosed.
- `test_delayed_feedback_suspends_exploration_until_it_catches_up`: exploration stays at zero after feedback catches up. Not diagnosed; may be a real regression.
- `test_untrusted_ratings_cannot_authorize_or_unlock_anything` and `test_changed_strategies_invalidate_learned_state`: they read `Group.items`, which was replaced by `Group.singles`. Update the tests.

The new missing-feedback tests lower the simulated model skill by 0.40. The test they replaced used 0.35. Restore 0.35.

## v0.4.0: internal learning

Written: learned retry order (`planning.py`), execution memory compiled into policies (`consolidate` in `model.py`), limited tuning of the ridge strength, failure classes (`failures.py`) and attempt-level evidence (`evidence.py`). Each can be switched off under `learning.capabilities`.

They have run together in one short simulation and the test suite. There has been no paired comparison, so there is no evidence of benefit.

Not written: the offline strategy search, which looked most promising for tokens per success in the offline study.

## Remaining work, in order

1. Fix the five tests above, restore the 0.35 degradation and add the missing tests.
2. Run `bench/qualification.py` on v0.4.0. It has not been run on this revision.
3. Build the strategy search, then compare variants A to G on development seeds.
4. Freeze `bench/REQUALIFICATION.json` with unused seeds and qualify v0.4.0. Seeds 100-109 and 900-904 are already used.
5. Write README, AGENTS, CHANGELOG, everything under `docs/` and the release manifest.
6. Reconcile versions: the package says 0.4.0-dev and the Kubernetes image tag says 0.2.0. The Dockerfile copies `README.md`, which does not exist yet, so an image build will fail.

## Running the tests

Python 3.12 with no third-party packages; `openssl` for the TLS test. The optional AQC check needs Node 22 and the AQC `validator.ts`.

```bash
cd revision-c-development-v0.4.0
python3 -m unittest discover -s tests -t .
```

`bench/report.py` also needs matplotlib for its figure.

## Not validated

Live Qwen or other model services, live MCP servers, Docker, Kubernetes, Rust, and compatibility with the Gemini Rust implementation. Nothing has been pushed to GitHub from this session.
