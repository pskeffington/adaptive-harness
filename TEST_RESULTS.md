# Test results

Milestone 1 of v0.5.0. Python 3.12.3, Node 22.24.0, OpenSSL 3.0.13, Linux x86_64, one CPU.

## Automated tests

| Where | Tests | Passed | Failed or errored | Skipped | Exit code |
|---|---|---|---|---|---|
| Working tree | 141 | 141 | 0 | 0 | 0 |
| Clean extraction of the milestone ZIP | 141 | 141 | 0 | 0 | 0 |

Logs are in `evidence/milestone-1`. The AQC check ran against a copy of the AQC `validator.ts`; without `AQC_VALIDATOR` set, that one test is skipped.

The v0.4.0 checkpoint had five tests that did not pass. All five now pass. Two were updated to read the current evidence format, keeping their assertions. The exploration test was rewritten to check recovery, eligibility, the canary restriction and resumption separately. The missing-feedback tests use the original 0.35 degradation again.

## Missing-feedback monitoring, simulated

Declared in `adaptive-harness/bench/MONITORING_PROTOCOL.json` before the run, on seeds 920–924, which had not been used before. Reviews stop, or arrive 300 tasks late in the delayed stage; the large model then degrades by 0.35. Each run has a control without degradation. The limit is 3,000 tasks.

| Stage | Detected | Tasks to alarm, median (range) | False alarms | Extra inference cost while reviews are missing |
|---|---|---|---|---|
| normal | 5 of 5 | 583 (550–703) | 0 of 5 | 26% |
| qualification | 5 of 5 | 579 (508–760) | 0 of 5 | 25% |
| canary | 5 of 5 | 544 (437–651) | 0 of 5 | 26% |
| after promotion | 5 of 5 | 568 (467–619) | 0 of 5 | 56% |
| requalification | 5 of 5 | 842 (418–1956) | 0 of 5 | 22% |
| delayed reviews | 5 of 5 | 208 (80–259) | 0 of 5 | 23% |
| after retirement | 5 of 5 | 258 (157–382) | 0 of 5 | 42% |

| Declared criterion | Verdict |
|---|---|
| Every degraded run raises an alarm in time | PASS (35 of 35) |
| At most 5% of controls raise an alarm | PASS (0 of 35) |
| No live experiments on critical tasks | PASS |
| Valid hash chain in every run | PASS |

These are small samples. With 95% confidence, 35 of 35 supports a detection rate above about 92% across stages, and 5 of 5 supports only about 55% within one stage. No false alarm in 35 controls supports a rate below about 8%, not 5%.

Earlier rounds are kept in `evidence/milestone-1`, including the ones that failed: `monitoring-before-corroboration`, `monitoring-corroboration-unadjusted`, `monitoring-acceptance-feature-defect`, and `monitoring-fresh-seeds`, where one of 30 degraded runs was missed.
