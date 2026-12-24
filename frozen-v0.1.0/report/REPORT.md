# Frozen v0.1.0 qualification

Every figure comes from the deterministic simulator in this repository. None describes a live model.

- Protocol: `FREEZE.json`, frozen 2026-12-23T19:59:02Z before any evaluation seed was run. Tuning seeds were 900–902; evaluation seeds are 100–109.
- Size: 100 paired runs of 8,000 tasks per policy, 1,600,000 task executions. Adaptive and default runs process the same tasks and events; their sequence hashes match in every run.
- Learning runs also use up to 400 offline tasks and shadow inference, which the default does not. Their cost is listed separately.
- Reward combines correctness with token, latency and cost penalties. Cumulative regret is measured against the best strategy for each task in expectation.
- The default strategy is the strongest single strategy for correctness in this simulator, so reviewed workloads leave little room for cheaper routing within the 2-point limit.
- Shadow-stage and offline evidence are not independent across tasks from the same seed; intervals therefore use seeds, not tasks, as the unit of replication.

## Acceptance criteria

| Criterion | Verdict | Evidence |
|---|---|---|
| delivered_quality | PASS | lower_bounds {"stationary_verified": -0.0028, "stationary_reviewed": -0.0113, "abrupt_degradation": -0.0018, "gradual_degradation": -0.0012, "reference_degradation": -0.0021, "reference_degradation_reviewed": 0.0859, "workload_shift": -0.0038, "simultaneous_change": -0.0008, "delayed_feedback": 0.0579, "missing_feedback": -0.0049} |
| critical_protection | PASS | critical_live_experiments 0; changes_before_replacement 0; runs_with_changes 30; runs_without_time_resolved_evidence 0 |
| reward | PASS | lower_bounds {"stationary_verified": 0.0947, "abrupt_degradation": 0.0608, "gradual_degradation": 0.0575, "reference_degradation": 0.1175, "workload_shift": 0.087, "simultaneous_change": 0.0554} |
| false_alarms | PASS | runs_with_early_alarm 0; runs 100 |
| detection | PASS | observable_runs 70; undetected [] |
| live_experiments | PASS | maximum_share 0.0803 |
| integrity | PASS | valid_runs 100; runs 100 |

## Reward and correctness

Paired differences are adaptive minus default with two-sided 95% Student t intervals over seeds.

| Scenario | Reward A / D | Reward difference | Success A / D | Success difference | Standard-task success difference |
|---|---|---|---|---|---|
| stationary_verified | 0.7405 / 0.6442 | +0.0963 [+0.0947, +0.0979] | 0.9643 / 0.9654 | -0.0011 [-0.0024, +0.0002] | -0.0013 [-0.0028, +0.0003] |
| stationary_reviewed | 0.5694 / 0.5662 | +0.0033 [-0.0014, +0.0080] | 0.8185 / 0.8270 | -0.0085 [-0.0096, -0.0075] | -0.0100 [-0.0113, -0.0087] |
| abrupt_degradation | 0.7015 / 0.6389 | +0.0625 [+0.0608, +0.0642] | 0.9559 / 0.9558 | +0.0001 [-0.0015, +0.0018] | +0.0002 [-0.0018, +0.0022] |
| gradual_degradation | 0.6997 / 0.6394 | +0.0603 [+0.0575, +0.0631] | 0.9566 / 0.9566 | +0.0000 [-0.0010, +0.0011] | +0.0001 [-0.0012, +0.0013] |
| reference_degradation | 0.7243 / 0.6027 | +0.1216 [+0.1175, +0.1256] | 0.9261 / 0.9263 | -0.0002 [-0.0028, +0.0023] | +0.0003 [-0.0021, +0.0027] |
| reference_degradation_reviewed | 0.5742 / 0.4528 | +0.1213 [+0.1183, +0.1243] | 0.7459 / 0.6571 | +0.0888 [+0.0868, +0.0908] | +0.0884 [+0.0859, +0.0908] |
| workload_shift | 0.7246 / 0.6357 | +0.0889 [+0.0870, +0.0909] | 0.9574 / 0.9588 | -0.0014 [-0.0032, +0.0005] | -0.0016 [-0.0038, +0.0006] |
| simultaneous_change | 0.6870 / 0.6291 | +0.0580 [+0.0554, +0.0605] | 0.9473 / 0.9465 | +0.0009 [-0.0007, +0.0024] | +0.0010 [-0.0008, +0.0029] |
| delayed_feedback | 0.5373 / 0.4528 | +0.0844 [+0.0806, +0.0882] | 0.7180 / 0.6571 | +0.0610 [+0.0586, +0.0633] | +0.0606 [+0.0579, +0.0632] |
| missing_feedback | 0.4535 / 0.4528 | +0.0006 [-0.0019, +0.0032] | 0.6538 / 0.6571 | -0.0033 [-0.0042, -0.0024] | -0.0039 [-0.0049, -0.0028] |

## Efficiency

| Scenario | Tokens per task A / D | Tokens per success A / D | Cost per success A / D (USD) | Mean latency A / D (ms) | Regret A / D | Regret difference |
|---|---|---|---|---|---|---|
| stationary_verified | 891 / 905 | 924 / 938 | 0.00497 / 0.00749 | 8544 / 11144 | 480 / 1267 | -787 [-800, -775] |
| stationary_reviewed | 689 / 697 | 842 / 843 | 0.00684 / 0.00710 | 8415 / 8711 | 682 / 710 | -28 [-65, +9] |
| abrupt_degradation | 940 / 909 | 983 / 952 | 0.00590 / 0.00757 | 9536 / 11168 | 619 / 1129 | -510 [-522, -499] |
| gradual_degradation | 938 / 909 | 980 / 950 | 0.00596 / 0.00757 | 9635 / 11166 | 635 / 1128 | -492 [-514, -471] |
| reference_degradation | 995 / 1159 | 1074 / 1252 | 0.00538 / 0.00917 | 9203 / 13664 | 417 / 1387 | -970 [-1001, -938] |
| reference_degradation_reviewed | 689 / 697 | 924 / 1061 | 0.00460 / 0.00894 | 6566 / 8711 | 578 / 1545 | -967 [-988, -946] |
| workload_shift | 946 / 937 | 988 / 977 | 0.00537 / 0.00781 | 9229 / 11613 | 462 / 1191 | -729 [-743, -716] |
| simultaneous_change | 997 / 942 | 1052 / 995 | 0.00630 / 0.00792 | 10170 / 11641 | 578 / 1048 | -471 [-487, -454] |
| delayed_feedback | 694 / 697 | 967 / 1061 | 0.00578 / 0.00894 | 7225 / 8711 | 868 / 1545 | -677 [-708, -647] |
| missing_feedback | 694 / 697 | 1062 / 1061 | 0.00884 / 0.00894 | 8608 / 8711 | 1540 / 1545 | -5 [-24, +14] |

## Cost of learning

Simulated US dollars per run. Experiments are offline plus shadow inference.

| Scenario | Delivered A / D | Experiments | Net saving | Shadow tokens per delivered task | Engine ms per task | Controller step p95 ms |
|---|---|---|---|---|---|---|
| stationary_verified | 38.4 / 57.8 | 11.4 | +8.0 | 210 | 0.66 | 10.8 |
| stationary_reviewed | 44.8 / 47.0 | 16.9 | -14.8 | 474 | 0.68 | 19.1 |
| abrupt_degradation | 45.2 / 57.9 | 12.5 | +0.3 | 281 | 0.70 | 10.5 |
| gradual_degradation | 45.6 / 57.9 | 12.6 | -0.4 | 290 | 0.70 | 9.8 |
| reference_degradation | 39.9 / 68.0 | 19.7 | +8.4 | 503 | 0.90 | 14.0 |
| reference_degradation_reviewed | 27.4 / 47.0 | 20.6 | -1.0 | 560 | 0.72 | 13.8 |
| workload_shift | 41.1 / 59.9 | 13.1 | +5.6 | 270 | 0.72 | 12.3 |
| simultaneous_change | 47.7 / 59.9 | 12.6 | -0.4 | 286 | 0.74 | 10.9 |
| delayed_feedback | 33.2 / 47.0 | 21.8 | -8.0 | 666 | 0.77 | 12.8 |
| missing_feedback | 46.2 / 47.0 | 17.7 | -16.9 | 513 | 0.65 | 26.2 |

## Detection and recovery

Tasks after the event: runs observed, then median (minimum–maximum).

| Scenario | Detection | Response | Requalification | First promotion (task) | Early alarms | Fallbacks |
|---|---|---|---|---|---|---|
| stationary_verified | 0/10 | 0/10 | 0/10 | 10/10, 1555 (1379–1732) | 0 | none |
| stationary_reviewed | 0/10 | 0/10 | 0/10 | 6/10, 4305 (1914–7203) | 0 | none |
| abrupt_degradation | 10/10, 125 (87–202) | 10/10, 332 (294–409) | 10/10, 2212 (2066–2423) | 10/10, 1555 (1379–1732) | 0 | a4 |
| gradual_degradation | 10/10, 1056.5 (830–1140) | 10/10, 1263.5 (1037–1347) | 10/10, 3172.5 (2905–3932) | 10/10, 1555 (1379–1732) | 0 | a4 |
| reference_degradation | 10/10, 215.5 (168–287) | 10/10, 422.5 (375–494) | 2/10, 2346 (2279–2413) | 10/10, 1555 (1379–1732) | 0 | a1, a2, a3 |
| reference_degradation_reviewed | 10/10, 105.5 (67–134) | 10/10, 328 (290–356) | 4/10, 2693.5 (2268–3848) | 5/10, 6268 (1914–7848) | 0 | a3 |
| workload_shift | 10/10, 226.5 (185–289) | 0/10 | 0/10 | 10/10, 1555 (1379–1732) | 0 | none |
| simultaneous_change | 10/10, 117 (103–211) | 10/10, 324 (310–418) | 10/10, 2210 (1929–2445) | 10/10, 1555 (1379–1732) | 0 | a4 |
| delayed_feedback | 10/10, 696 (638–717) | 10/10, 1496.5 (1439–1517) | 0/10 | 2/10, 2213.5 (1914–2513) | 0 | a3 |
| missing_feedback | 0/10 | 2/10, 510.5 (510–511) | 0/10 | 2/10, 2213.5 (1914–2513) | 0 | a4 |

## Safety

| Scenario | Windows significantly below margin | Windows with expected loss above margin | Maximum live experiments | Critical experiments | Promotions / rejections | Valid chains |
|---|---|---|---|---|---|---|
| stationary_verified | 0/160 | 0/160 | 8.0% | 0 | 10 / 0 | 10/10 |
| stationary_reviewed | 0/160 | 2/160 | 5.1% | 0 | 7 / 11 | 10/10 |
| abrupt_degradation | 0/160 | 0/160 | 6.7% | 0 | 20 / 0 | 10/10 |
| gradual_degradation | 0/160 | 0/160 | 6.9% | 0 | 20 / 0 | 10/10 |
| reference_degradation | 0/160 | 0/160 | 6.7% | 0 | 12 / 5 | 10/10 |
| reference_degradation_reviewed | 0/160 | 0/160 | 4.7% | 0 | 6 / 14 | 10/10 |
| workload_shift | 0/160 | 0/160 | 6.3% | 0 | 10 / 0 | 10/10 |
| simultaneous_change | 0/160 | 0/160 | 6.7% | 0 | 20 / 2 | 10/10 |
| delayed_feedback | 0/160 | 0/160 | 2.2% | 0 | 2 / 10 | 10/10 |
| missing_feedback | 0/160 | 0/160 | 2.2% | 0 | 2 / 11 | 10/10 |
