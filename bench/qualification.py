import argparse
import collections
import datetime
import fcntl
import hashlib
import json
import math
import os
import random
import statistics
import tempfile
import time
from pathlib import Path

from scenarios import ROOT, SCENARIOS, TASKS, Environment

from adaptive_harness.canonical import canonical_sha256
from adaptive_harness.config import load_config
from adaptive_harness.offline import run_offline
from adaptive_harness.reward import Objective
from adaptive_harness.runtime import build_runtime
from adaptive_harness.telemetry import JsonLogger
from adaptive_harness.text import stable_seed

CONFIG_PATH = ROOT / "config" / "simulation.json"
WINDOW = 500
RECOVERY_WINDOW = 300
REVIEW_NOISE = 0.05
ONE_SIDED_Z = 1.645


class Reviewer:
    def __init__(self, runtime, environment, seed):
        self.runtime, self.environment, self.seed = runtime, environment, seed
        self.pending, self.index = [], 0

    def submit(self, record, task, output) -> None:
        delay = self.environment.review_delay(self.index)
        if delay is None:
            return
        accurate = self.runtime.world.is_correct(task.task_id, output)
        rng = random.Random(stable_seed(self.seed, "review", record["experience_id"]))
        self.pending.append((self.index + delay, record["experience_id"], accurate if rng.random() >= REVIEW_NOISE else not accurate))

    def deliver(self) -> None:
        ready = [item for item in self.pending if item[0] <= self.index]
        if ready:
            self.pending = [item for item in self.pending if item[0] > self.index]
            for _, experience_id, value in ready:
                self.runtime.feedback.submit(experience_id, "independent-review", float(value))


def run(config, name, seed, static_arm=None, tasks=TASKS) -> dict:
    environment, clock, counter = Environment(name, seed), [0.0], iter(range(10**9))
    runtime = build_runtime(config, seed=seed, world=environment.world, static_arm=static_arm, logger=JsonLogger(enabled=False), connect_tools=False,
                            id_factory=lambda: f"e{next(counter):07d}", now=lambda: f"t{int(clock[0]):07d}", wall_clock=lambda: clock[0], breaker_clock=lambda: clock[0])
    runtime.feedback.clock = lambda: clock[0]
    reviewer, objective = Reviewer(runtime, environment, seed), Objective.from_config(config)
    offline = run_offline(runtime, environment.offline_tasks(), labels_only=not environment.verified).to_dict() if static_arm is None else None
    if not environment.verified and static_arm is None:
        runtime.engine.review_sink = reviewer.submit
    outcomes, events, step_ms, overhead = [], [], [], 0.0
    for index in range(tasks):
        clock[0], reviewer.index = float(index), index
        reviewer.deliver()
        task = environment.task(index)
        started = time.perf_counter()
        result = runtime.engine.execute(task)
        overhead += time.perf_counter() - started
        record, metrics = result.record, result.record["metrics"]
        correct = environment.world.is_correct(task.task_id, result.output)
        outcomes.append((correct, objective.reward(float(correct), metrics), metrics["latency_ms"], metrics["cost_usd"], metrics["tokens_in"] + metrics["tokens_out"],
                         record["workload_class"], record["arm_id"], record["purpose"]))
        if static_arm is None and len(runtime.controller.inbox) >= config.learning["interval_experiences"]:
            started = time.perf_counter()
            outcome = runtime.controller.step()
            step_ms.append(1000.0 * (time.perf_counter() - started))
            if outcome["action"] not in ("steady", "examining"):
                events.append({"at": index, **{key: value for key, value in outcome.items() if key not in ("drained", "live")}})
    totals = {name: runtime.metrics.total(name) for name in ("ah_shadow_tokens_total", "ah_shadow_cost_usd_total", "ah_shadow_runs_total")}
    chain = runtime.store.verify_chain()["valid"]
    policies = [{key: row[key] for key in ("version", "kind", "status", "reason")} for row in runtime.store.policy_history(50)]
    runtime.close()
    return {
        "outcomes": outcomes, "events": events, "offline": offline, "shadow": {"tokens": totals["ah_shadow_tokens_total"], "cost_usd": totals["ah_shadow_cost_usd_total"], "episodes": totals["ah_shadow_runs_total"]}, "chain_valid": chain,
        "sequence_sha256": hashlib.sha256("".join(environment.digests).encode()).hexdigest(), "policies": policies,
        "engine_ms_per_task": 1000.0 * overhead / tasks, "controller_step_p95_ms": sorted(step_ms)[int(0.95 * len(step_ms))] if step_ms else None,
    }


def expected_values(config, name, seed, tasks=TASKS) -> list:
    environment, objective = Environment(name, seed), Objective.from_config(config)
    return [environment.world.episode_values(environment.task(index), config, objective) for index in range(tasks)]


def mean(values) -> float:
    return math.fsum(values) / len(values)


def segment(rows, start, stop, workload_class=None) -> dict:
    chosen = [row for row in rows[start:stop] if workload_class is None or row[5] == workload_class]
    if not chosen:
        return {}
    successes = sum(row[0] for row in chosen)
    return {"tasks": len(chosen), "success": successes / len(chosen), "reward": mean([row[1] for row in chosen]), "latency_ms": mean([row[2] for row in chosen]),
            "cost_usd": mean([row[3] for row in chosen]), "tokens": mean([row[4] for row in chosen]), "cost_per_success_usd": sum(row[3] for row in chosen) / successes if successes else None}


def paired_window(adaptive, default, start, stop) -> tuple:
    differences = [float(a[0]) - float(d[0]) for a, d in zip(adaptive[start:stop], default[start:stop])]
    return mean(differences), statistics.stdev(differences) / math.sqrt(len(differences))


def expected_shortfall(expected, rows, reference) -> list:
    return [values[target][1] - values[row[6]][1] for values, row, target in zip(expected, rows, reference)]


def recovery_time(shortfall, event, margin):
    if event is None:
        return None
    window, limit = 100, len(shortfall) - RECOVERY_WINDOW
    exceeded = [mean(shortfall[start:start + window]) > margin for start in range(event, limit + 1, 25)]
    if not any(exceeded[: RECOVERY_WINDOW // 25]):
        return 0
    last = max(index for index, value in enumerate(exceeded) if value)
    return None if last == len(exceeded) - 1 else 25 * (last + 1)


def analyse(config, name, seed, adaptive, default, expected) -> dict:
    spec, margin = SCENARIOS[name], config.quality["classes"]["standard"]["margin"]
    event, rows, base = spec.get("event"), adaptive["outcomes"], default["outcomes"]
    assert adaptive["sequence_sha256"] == default["sequence_sha256"] and len(rows) == len(base)
    regret = {"adaptive": 0.0, "default": 0.0}
    for values, row, reference in zip(expected, rows, base):
        best = max(value[0] for value in values.values())
        regret["adaptive"] += best - values[row[6]][0]
        regret["default"] += best - values[reference[6]][0]
    fixed = {arm: mean([values[arm][0] for values in expected]) for arm in config.arms}
    windows = [paired_window(rows, base, start, start + WINDOW) for start in range(0, len(rows), WINDOW)]
    against_default = expected_shortfall(expected, rows, [row[6] for row in base])
    standard = [value for value, row in zip(against_default, rows) if row[5] == "standard"]
    protected = [value for value, row in zip(against_default, rows) if row[5] == "critical"]
    expected_windows = [mean(against_default[start:start + WINDOW]) for start in range(0, len(rows), WINDOW)]
    if event is not None:
        settled = event + spec.get("ramp", 0)
        strongest = max(config.arms, key=lambda arm: mean([values[arm][1] for values in expected[settled:]]))
        shortfalls = {key: expected_shortfall(expected, items, [strongest] * len(items)) for key, items in (("adaptive", rows), ("default", base))}
    critical = [(a, d) for a, d in zip(rows, base) if a[5] == "critical"]
    suspected = [item["at"] for item in adaptive["events"] if item["action"] == "degradation_suspected"]
    changes = [item for item in adaptive["events"] if item["action"] in ("fallback", "degradation_isolated")]
    unresolved = [item["at"] for item in adaptive["events"] if item["action"] == "degradation_unresolved"]
    promotions = [item["at"] for item in adaptive["events"] if item["action"] == "promoted"]
    after = lambda items: next((at - event for at in items if at >= event), None) if event is not None else None
    segments = {"all": (0, len(rows)), "final_quarter": (3 * len(rows) // 4, len(rows))}
    if event is not None:
        segments.update(before=(0, event), after=(event, len(rows)))
    return {
        "scenario": name, "seed": seed, "tasks": len(rows), "sequence_sha256": adaptive["sequence_sha256"], "event": event,
        "segments": {key: {"adaptive": segment(rows, *bounds), "default": segment(base, *bounds)} for key, bounds in segments.items()},
        "classes": {key: {"adaptive": segment(rows, 0, len(rows), key), "default": segment(base, 0, len(base), key)} for key in ("standard", "critical")},
        "critical_success_changes": sum(a[0] != d[0] for a, d in critical), "critical_live_experiments": sum(a[7] in ("exploration", "canary") for a, _ in critical),
        "success_difference_windows": [round(item[0], 4) for item in windows], "windows_below_margin": sum(item[0] < -margin for item in windows),
        "windows_significantly_below_margin": sum(item[0] + ONE_SIDED_Z * item[1] < -margin for item in windows),
        "cumulative_regret": {**regret, "difference": regret["adaptive"] - regret["default"]}, "best_fixed_arm": max(fixed, key=fixed.get), "fixed_arm_expected_reward": fixed,
        "oracle_expected_reward": mean([max(value[0] for value in values.values()) for values in expected]),
        "expected_quality_shortfall": {"standard": mean(standard), "critical": mean(protected), "windows": [round(value, 5) for value in expected_windows],
                                       "windows_above_margin": sum(value > margin for value in expected_windows)},
        "best_quality_arm_after_event": strongest if event is not None else None,
        "alarms_before_event": sum(event is None or at < event for at in suspected), "detection_latency": after(suspected), "response_latency": after([item["at"] for item in changes]),
        "first_alarm": next((item.get("reason") for item in adaptive["events"] if item["action"] == "degradation_suspected" and (event is None or item["at"] >= event)), None),
        "unresolved_latency": after(unresolved),
        "fallback_arms": [item.get("arm") for item in changes if item["action"] == "fallback"], "quality_recovery_tasks": {key: recovery_time(values, event, margin) for key, values in shortfalls.items()} if event is not None else None,
        "requalification_latency": after(promotions), "first_promotion": promotions[0] if promotions else None, "promotions": len(promotions),
        "rejections": sum(item["action"] == "rejected" for item in adaptive["events"]), "purposes": dict(collections.Counter(row[7] for row in rows)),
        "live_experiment_share": sum(row[7] in ("exploration", "canary") for row in rows) / len(rows), "events": adaptive["events"], "policies": adaptive["policies"],
        "offline": adaptive["offline"], "shadow": adaptive["shadow"], "chain_valid": adaptive["chain_valid"], "engine_ms_per_task": adaptive["engine_ms_per_task"],
        "controller_step_p95_ms": adaptive["controller_step_p95_ms"],
    }


class ResultError(ValueError):
    pass


def content_digest(result: dict) -> str:
    return canonical_sha256({key: value for key, value in result.items() if key != "result_sha256"})


def check_result(path: Path, expected: dict) -> dict:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise ResultError(f"{path.name} is not complete JSON") from None
    for key, value in expected.items():
        if not isinstance(result, dict) or result.get(key) != value:
            raise ResultError(f"{path.name} was produced with a different {key}")
    if result.get("result_sha256") != content_digest(result):
        raise ResultError(f"{path.name} does not match its recorded digest")
    return result


def write_result(path: Path, result: dict) -> str:
    result = {**result, "result_sha256": content_digest(result)}
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".partial")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(result, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return result["result_sha256"]


def journal(out: Path, entry: dict) -> None:
    with open(out / "journal.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), **entry}, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def pending(out: Path, seeds, scenarios, expected: dict, replace_invalid: bool) -> list:
    work = []
    for seed in seeds:
        for name in scenarios:
            target = out / f"{name}-{seed}.json"
            if target.exists():
                try:
                    check_result(target, {**expected, "scenario": name, "seed": seed})
                    continue
                except ResultError as error:
                    if not replace_invalid:
                        raise
                    aside = target.with_suffix(f".invalid-{hashlib.sha256(target.read_bytes()).hexdigest()[:12]}")
                    os.replace(target, aside)
                    journal(out, {"event": "invalid_result_set_aside", "file": aside.name, "reason": str(error)})
            work.append((name, seed, target))
    return work


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("tuning", "requalification"), required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "bench" / "REQUALIFICATION.json")
    parser.add_argument("--scenarios", nargs="*", choices=list(SCENARIOS), default=list(SCENARIOS))
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--time-limit", type=float, default=280.0)
    parser.add_argument("--replace-invalid", action="store_true")
    arguments = parser.parse_args()
    config, started, out = load_config(arguments.config), time.monotonic(), arguments.out
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = {"config_sha256": canonical_sha256(config.raw), "source_sha256": source_digest()}
    if arguments.phase == "requalification":
        frozen = json.loads(arguments.protocol.read_text(encoding="utf-8"))
        for key, value in fingerprint.items():
            if frozen[key] != value:
                raise SystemExit(f"{key} differs from the frozen protocol")
        if not set(arguments.seeds) <= set(frozen["evaluation_seeds"]) or not set(arguments.scenarios) <= set(frozen["scenarios"]):
            raise SystemExit("the requested seeds or scenarios are outside the frozen protocol")
    with open(out / ".lock", "w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another run holds this result directory") from None
        try:
            work = pending(out, arguments.seeds, arguments.scenarios, {"phase": arguments.phase, "tasks": TASKS, **fingerprint}, arguments.replace_invalid)
        except ResultError as error:
            raise SystemExit(f"refusing to resume: {error}") from None
        longest = 0.0
        for name, seed, target in work:
            if time.monotonic() - started + longest > arguments.time_limit:
                print("time limit reached; rerun to continue")
                return
            begun = time.monotonic()
            adaptive, default = run(config, name, seed), run(config, name, seed, config.default_arm)
            result = analyse(config, name, seed, adaptive, default, expected_values(config, name, seed))
            digest = write_result(target, {"phase": arguments.phase, **fingerprint, **result})
            seconds = time.monotonic() - begun
            journal(out, {"event": "completed", "scenario": name, "seed": seed, "seconds": round(seconds, 1), "result_sha256": digest})
            longest, overall = max(longest, seconds), result["segments"]["all"]
            print(f"{name:30s} {seed} reward {overall['adaptive']['reward']:.4f}/{overall['default']['reward']:.4f} success {overall['adaptive']['success']:.4f}/{overall['default']['success']:.4f} "
                  f"first {result['first_promotion']} detect {result['detection_latency']} {result['first_alarm']} respond {result['response_latency']} unresolved {result['unresolved_latency']} "
                  f"requalify {result['requalification_latency']} false {result['alarms_before_event']} fallback {result['fallback_arms']} viol {result['windows_significantly_below_margin']}/{result['expected_quality_shortfall']['windows_above_margin']} "
                  f"loss {result['expected_quality_shortfall']['standard']:.4f}/{result['expected_quality_shortfall']['critical']:.4f} {seconds:.0f}s", flush=True)
    print("complete")


def source_digest() -> str:
    files = [*sorted((ROOT / "src" / "adaptive_harness").rglob("*.py")), *sorted((ROOT / "src" / "adaptive_harness").rglob("*.json")), *sorted((ROOT / "src" / "adaptive_harness").rglob("*.sql")),
             ROOT / "bench" / "scenarios.py", ROOT / "bench" / "qualification.py"]
    learning_core = [path for path in files if path.name not in ("api.py", "cli.py", "aqc.py", "__main__.py", "mcp.py", "openapi.py", "openapi.json")]
    return hashlib.sha256("".join(f"{path.relative_to(ROOT)}:{hashlib.sha256(path.read_bytes()).hexdigest()}\n" for path in learning_core).encode()).hexdigest()


if __name__ == "__main__":
    main()
