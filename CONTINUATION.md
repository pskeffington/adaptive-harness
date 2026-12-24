# Continuation notes

Checkpoint for v0.5.0-dev, milestone 1, written 2026-12-24T01:21:29+00:00. Development work, not a release. All performance evidence is simulated.

## Status

| Item | Status |
|---|---|
| Frozen v0.1.0 evaluation | QUALIFIED in simulation; complete, do not repeat |
| P0-01 Stale evidence after a strategy changes | IMPLEMENTED, TESTED |
| P0-02 Missing-feedback detection | IMPLEMENTED, TESTED, VALIDATED in simulation |
| P1-03 Exploration recovery after delayed feedback | IMPLEMENTED, TESTED |
| P2-04 Security test migration | IMPLEMENTED, TESTED |
| Learned retries, execution memory, bounded tuning | IMPLEMENTED, TESTED; no evidence of benefit |
| Milestone 2: learning comparison A–I | INCOMPLETE, not started |
| Computational optimization | INCOMPLETE, not started |
| README, AGENTS, architecture and other documents, release manifest | INCOMPLETE, not started |
| Live Qwen, live MCP, Docker, Kubernetes, Rust | BLOCKED: no services or tools here |

## Contents

| Path | What it is |
|---|---|
| `adaptive-harness` | Current source, tests, configuration and deployment files |
| `evidence/milestone-1` | Test logs, every monitoring round, and the diff left by an interrupted session |
| `frozen-v0.1.0` | Frozen source with all 100 results, report and replays |
| `baselines` | v0.3.0 and v0.4.0 as previously exported |
| `research-scripts` | Analysis scripts and a copy of the AQC validator |
| `earlier-archives` | The first complete checkpoint |

`CHECKPOINT.json` lists every file changed since v0.4.0.

## Resume

```bash
sha256sum -c --quiet SHA256SUMS
cd adaptive-harness
AQC_VALIDATOR="$PWD/../research-scripts/aqc-validator.ts" python3 -m unittest discover -s tests -t .
```

To repeat the validation, choose a new output folder; finished runs are skipped if the source is unchanged:

```bash
python3 bench/monitoring_study.py --seeds 920 921 922 923 924 --out /path/to/results --time-limit 280
```

## Known limits

- **Exact matching.** The missing-feedback monitor compares normalized answers for equality. It suits short or structured answers. Free-form text from real models will rarely match, so it would need a different comparison.
- **Slow in requalification.** The alarm took up to 1,956 tasks there, because the comparison reference is still small.
- **Cost.** While reviews are missing, comparisons use about twice the delivered tokens again, until the shadow budget runs out. After that, about 10% of standard tasks are still compared.
- **Exploration can start below 5%.** The quality limit lowers it when little is known about the alternatives.
- **Versions.** The package says 0.5.0-dev; the Kubernetes image tag still says 0.2.0. The Dockerfile copies `README.md`, which does not exist, so an image build will fail.

## Next milestone: the A–I learning comparison

1. Run `bench/qualification.py --phase tuning` on one development seed. It has not been run on any revision after the frozen one, so check that first.
2. Build the offline strategy search (F). In an offline study it cut tokens per success by about 16%.
3. Add selective, prior-preserving forgetting for degraded models only (H and I).
4. Build one runner for A–I that counts offline, retry, verification and shadow use, and records the break-even point.
5. Compare on development seeds, freeze a protocol, then evaluate on unused seeds.

Seeds already used: 100–109 (frozen), 900–904 and 910–914 (development), 920–924 (this validation). Seeds 300–309 are free.

Do not tune on the frozen results.
