Every figure comes from the deterministic simulator in this repository. None describes a live model.

- Protocol: `FREEZE.json`, frozen 2026-12-23T19:59:02Z before any evaluation seed was run. Tuning seeds were 900–902; evaluation seeds are 100–109.
- Size: 100 paired runs of 8,000 tasks per policy, 1,600,000 task executions. Adaptive and default runs process the same tasks and events; their sequence hashes match in every run.
- Learning runs also use up to 400 offline tasks and shadow inference, which the default does not. Their cost is listed separately.
- Reward combines correctness with token, latency and cost penalties. Cumulative regret is measured against the best strategy for each task in expectation.
- The default strategy is the strongest single strategy for correctness in this simulator, so reviewed workloads leave little room for cheaper routing within the 2-point limit.
- Shadow-stage and offline evidence are not independent across tasks from the same seed; intervals therefore use seeds, not tasks, as the unit of replication.
