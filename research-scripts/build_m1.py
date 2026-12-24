import datetime, filecmp, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
home, name = Path("/home/claude"), "adaptive-harness-v0.5.0-dev-m1"
stage = home / "export-m1" / name
extracted = Path(sys.argv[1]) if len(sys.argv) > 1 else None
summary = json.loads((home / "m1_evidence/monitoring-validation-summary.json").read_text())
protocol = summary["protocol"]
source, baseline = home / "adaptive-harness", home / "baselines/development-v0.4.0"
def files(root): return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
now, before = files(source), files(baseline)
changed = {"added": sorted(now - before), "removed": sorted(before - now), "modified": sorted(f for f in now & before if not filecmp.cmp(source / f, baseline / f, shallow=False))}
def outcome(path):
    text = path.read_text()
    ran, code = re.search(r"Ran (\d+) tests in ([\d.]+)s", text), re.search(r"Exit code: (\d+)", text)
    skipped = re.search(r"skipped=(\d+)", text)
    failed = sum(int(v) for v in re.findall(r"(?:failures|errors)=(\d+)", text))
    return {"tests": int(ran[1]), "seconds": float(ran[2]), "failed_or_errored": failed, "skipped": int(skipped[1]) if skipped else 0, "exit_code": int(code[1])}
working = outcome(home / "m1_evidence/test-suite-working-tree-final.log")
clean = outcome(home / "m1_evidence/test-suite-extracted-copy.log") if extracted else None
stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
rows = "\n".join(f"| {s.replace('_', ' ')} | {v['detected']} of {v['degraded_runs']} | {v['latency']['median']:g} ({v['latency']['minimum']}–{v['latency']['maximum']}) | {len(v['false_alarms'])} of {v['control_runs']} | {100 * v['comparison_cost_usd_per_task'] / v['delivered_cost_usd_per_task']:.0f}% |" for s, v in summary["stages"].items())
extra = f"| Clean extraction of the milestone ZIP | {clean['tests']} | {clean['tests'] - clean['failed_or_errored'] - clean['skipped']} | {clean['failed_or_errored']} | {clean['skipped']} | {clean['exit_code']} |\n" if clean else ""
if stage.parent.exists(): shutil.rmtree(stage.parent)
ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
for origin, target in ((source, "adaptive-harness"), (home / "m1_evidence", "evidence/milestone-1"), (home / "frozen/adaptive-harness", "frozen-v0.1.0/adaptive-harness"), (home / "frozen_report", "frozen-v0.1.0/report"), (home / "frozen_replay", "frozen-v0.1.0/replays"),
                       (home / "baselines/post-freeze-v0.3.0", "baselines/post-freeze-v0.3.0"), (baseline, "baselines/development-v0.4.0")):
    shutil.copytree(origin, stage / target, ignore=ignore)
(stage / "research-scripts").mkdir(); (stage / "earlier-archives").mkdir()
for f in ("verify_frozen.py", "frozen_replay.py", "frozen_detectability.py", "study_plans.py", "tabulate.py", "build_m1.py"): shutil.copy2(home / f, stage / "research-scripts")
shutil.copy2("/tmp/aqcv/validator.ts", stage / "research-scripts/aqc-validator.ts")
shutil.copy2("/mnt/user-data/outputs/adaptive-harness-complete-checkpoint.zip", stage / "earlier-archives")
(stage / "TEST_RESULTS.md").write_text(f"""# Test results

Milestone 1 of v0.5.0. Python 3.12.3, Node 22.24.0, OpenSSL 3.0.13, Linux x86_64, one CPU.

## Automated tests

| Where | Tests | Passed | Failed or errored | Skipped | Exit code |
|---|---|---|---|---|---|
| Working tree | {working['tests']} | {working['tests'] - working['failed_or_errored'] - working['skipped']} | {working['failed_or_errored']} | {working['skipped']} | {working['exit_code']} |
{extra}
Logs are in `evidence/milestone-1`. The AQC check ran against a copy of the AQC `validator.ts`; without `AQC_VALIDATOR` set, that one test is skipped.

The v0.4.0 checkpoint had five tests that did not pass. All five now pass. Two were updated to read the current evidence format, keeping their assertions. The exploration test was rewritten to check recovery, eligibility, the canary restriction and resumption separately. The missing-feedback tests use the original 0.35 degradation again.

## Missing-feedback monitoring, simulated

Declared in `adaptive-harness/bench/MONITORING_PROTOCOL.json` before the run, on seeds {protocol['validation_seeds'][0]}–{protocol['validation_seeds'][-1]}, which had not been used before. Reviews stop, or arrive 300 tasks late in the delayed stage; the large model then degrades by 0.35. Each run has a control without degradation. The limit is {protocol['task_limit']:,} tasks.

| Stage | Detected | Tasks to alarm, median (range) | False alarms | Extra inference cost while reviews are missing |
|---|---|---|---|---|
{rows}

| Declared criterion | Verdict |
|---|---|
| Every degraded run raises an alarm in time | {summary['criteria']['detection']} ({summary['totals']['detected']} of {summary['totals']['degraded_runs']}) |
| At most 5% of controls raise an alarm | {summary['criteria']['false_alarms']} ({summary['totals']['false_alarms']} of {summary['totals']['control_runs']}) |
| No live experiments on critical tasks | {summary['criteria']['critical_protection']} |
| Valid hash chain in every run | {summary['criteria']['integrity']} |

These are small samples. With 95% confidence, 35 of 35 supports a detection rate above about 92% across stages, and 5 of 5 supports only about 55% within one stage. No false alarm in 35 controls supports a rate below about 8%, not 5%.

Earlier rounds are kept in `evidence/milestone-1`, including the ones that failed: `monitoring-before-corroboration`, `monitoring-corroboration-unadjusted`, `monitoring-acceptance-feature-defect`, and `monitoring-fresh-seeds`, where one of 30 degraded runs was missed.
""", encoding="utf-8")
(stage / "CONTINUATION.md").write_text(f"""# Continuation notes

Checkpoint for v0.5.0-dev, milestone 1, written {stamp}. Development work, not a release. All performance evidence is simulated.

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
""", encoding="utf-8")
(stage / "CHECKPOINT.json").write_text(json.dumps({
    "project": "adaptive-harness", "version": "0.5.0-dev", "milestone": {"number": 1, "name": "confirmed defects", "status": "COMPLETE", "defects": {"P0-01": "TESTED", "P0-02": "VALIDATED in simulation", "P1-03": "TESTED", "P2-04": "TESTED"}}, "created_at": stamp,
    "source_sha256": protocol["source_sha256"], "config_sha256": protocol["config_sha256"], "based_on": {"version": "0.4.0-dev", "archive": "adaptive-harness-v0.4.0-development.zip", "sha256": "8f4f539715aea15d385085a574542ad97377016532646eeb5fcb2455a0beb9f9"},
    "changed_files": changed, "tests": {"working_tree": working, "extracted_copy": clean}, "validation": {"criteria": summary["criteria"], "totals": summary["totals"], "seeds": protocol["validation_seeds"]},
    "frozen_evaluation": {"runs": 100, "status": "QUALIFIED in simulation"}, "remaining_defects": [], "known_limits": "see CONTINUATION.md",
    "incomplete": ["A-I learning comparison", "offline strategy search", "selective forgetting", "computational optimization", "README, AGENTS and docs", "release manifest", "version and Dockerfile reconciliation"],
    "blocked": ["live Qwen", "live MCP", "Docker", "Kubernetes", "Rust"], "seeds_used": {"frozen": list(range(100, 110)), "development": protocol["development_seeds"], "validation": protocol["validation_seeds"]},
    "next_milestone": "A-I learning comparison"}, indent=2) + "\n", encoding="utf-8")
shutil.copy2(source / "CHANGELOG.md", stage / "CHANGELOG.md")
paths = sorted((p for p in stage.rglob("*") if p.is_file()), key=lambda p: str(p.relative_to(stage)))
(stage / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(stage)}\n" for p in paths), encoding="utf-8")
archive = stage.parent / f"{name}.zip"
subprocess.run(["zip", "-qry", archive.name, name], cwd=stage.parent, check=True)
shutil.copy2(archive, f"/mnt/user-data/outputs/{name}.zip")
subprocess.run(f"sha256sum {name}.zip > {name}.zip.sha256 && cat {name}.zip.sha256 && unzip -tq {name}.zip", shell=True, cwd="/mnt/user-data/outputs", check=True)
print("files", len(paths), "changed", {k: len(v) for k, v in changed.items()})
