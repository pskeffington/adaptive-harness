import argparse
import itertools
import json
import math
import os
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_harness import __version__
from adaptive_harness.canonical import canonical_sha256
from adaptive_harness.config import load_config
from adaptive_harness.features import DIMENSION
from adaptive_harness.linalg import identity
from adaptive_harness.policy import build_body
from adaptive_harness.reward import Objective
from adaptive_harness.runtime import build_runtime
from adaptive_harness.simulator import DEFAULT_MIX, SimulatedWorld
from adaptive_harness.telemetry import JsonLogger

SHIFT_MIX = {"implement": 0.4, "verify": 0.3, "analyze": 0.2, "transform": 0.05, "explain": 0.05}
CHEAP_ARMS = frozenset({"a0", "a1"})


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[rank - 1]


class Schedule:
    def __init__(self, scenario, n):
        self.scenario = scenario
        self.n = n
        self.shift_at = n // 2 if scenario == "shift" else None

    def apply(self, world, step):
        if self.shift_at is not None and step >= self.shift_at:
            world.skill_delta["medium"] = -0.2
            return SHIFT_MIX
        return DEFAULT_MIX


def oracle_table(config, seed, n, schedule, verifier_rate):
    world = SimulatedWorld(seed)
    objective = Objective.from_config(config)
    table = []
    for step in range(n):
        mix = schedule.apply(world, step)
        task = world.generate(step, mix, verifier=_has_verifier(seed, step, verifier_rate))
        table.append({arm.arm_id: world.expected_reward(task, arm, config.models[arm.model], objective) for arm in config.arms})
    return table


def _has_verifier(seed, step, rate):
    if rate >= 1.0:
        return True
    from adaptive_harness.text import stable_seed
    return (stable_seed(seed, "verifier", step) % 10_000) / 10_000.0 < rate


def bad_policy(config, version_hint):
    lam = config.exploration["ridge_lambda"]
    params = {}
    for arm in config.arms:
        theta = [0.5] + [0.0] * (DIMENSION - 1)
        if arm.arm_id == "a0":
            theta[0] = 2.0
        params[arm.arm_id] = (theta, identity(DIMENSION, 1.0 / lam), 0.0)
    return build_body(config, version_hint, None, params, {"kind": "injected_fault"})


def run_episode(config, seed, n, mode, scenario, table, static_arm=None, feedback=None, poison_rate=0.0,
                verifier_rate=1.0, inject_at=None, db=":memory:"):
    counter = itertools.count()
    world = SimulatedWorld(seed)
    runtime = build_runtime(config, db, seed=seed, world=world, background_learning=False, synchronous_learning=True,
                            static_arm=static_arm if mode == "static" else None, start_mcp=False,
                            logger=JsonLogger(enabled=False), id_factory=lambda: f"exp-{seed}-{next(counter)}")
    schedule = Schedule(scenario, n)
    steps = []
    learn_seconds = []
    injected_version = None
    try:
        for step in range(n):
            mix = schedule.apply(world, step)
            task = world.generate(step, mix, verifier=_has_verifier(seed, step, verifier_rate))
            if inject_at is not None and step == inject_at and mode == "adaptive":
                injected_version = runtime.registry.submit(bad_policy(config, 0), "injected_fault")
            started = time.perf_counter()
            result = runtime.engine.execute(task)
            wall = time.perf_counter() - started
            if runtime.engine.last_learning is not None:
                learn_seconds.append(wall)
                runtime.engine.last_learning = None
            truth = world.truth[task.task_id]
            ground_pass = truth.answer in result.output
            first_arm = result.attempts[0]["arm_id"]
            if feedback and task.acceptance is None and mode == "adaptive":
                value = 1.0 if ground_pass and len(result.attempts) == 1 else 0.0
                if feedback == "poisoned" and (step * 7919 + seed) % 1000 < poison_rate * 1000:
                    value = 1.0 if first_arm in CHEAP_ARMS else 0.0
                record = runtime.store.experience(result.experience_ids[0])
                runtime.store.add_feedback(record["experience_id"], "rater", value)
                runtime.learner.apply_feedback(record, [], [value])
            values = table[step]
            steps.append({
                "arm": first_arm,
                "expected": values[first_arm],
                "oracle": max(values.values()),
                "reward": result.reward,
                "passed_first": result.attempts[0]["passed"],
                "passed_final": ground_pass,
                "tokens": result.metrics["tokens_in"] + result.metrics["tokens_out"],
                "latency_ms": result.metrics["latency_ms"],
                "cost_usd": result.metrics["cost_usd"],
                "attempts": len(result.attempts),
                "policy": result.policy_version,
                "wall_s": wall,
            })
        events = runtime.store.policy_events(1000)
        chain = runtime.store.verify_chain()
    finally:
        runtime.close()
    return summarize(steps, events, learn_seconds, chain, injected_version, inject_at)


def summarize(steps, events, learn_seconds, chain, injected_version, inject_at):
    n = len(steps)
    successes = sum(s["passed_final"] for s in steps)
    walls = [s["wall_s"] for s in steps]
    blocks = [round(sum(s["expected"] for s in steps[i:i + 500]) / len(steps[i:i + 500]), 5) for i in range(0, n, 500)]
    summary = {
        "tasks": n,
        "mean_expected_reward": sum(s["expected"] for s in steps) / n,
        "mean_oracle_reward": sum(s["oracle"] for s in steps) / n,
        "cumulative_regret": sum(s["oracle"] - s["expected"] for s in steps),
        "mean_realized_reward": sum(s["reward"] for s in steps) / n,
        "first_attempt_pass_rate": sum(s["passed_first"] for s in steps) / n,
        "final_success_rate": successes / n,
        "tokens_per_success": sum(s["tokens"] for s in steps) / max(1, successes),
        "cost_per_success_usd": sum(s["cost_usd"] for s in steps) / max(1, successes),
        "simulated_latency_p50_ms": percentile([s["latency_ms"] for s in steps], 0.5),
        "simulated_latency_p95_ms": percentile([s["latency_ms"] for s in steps], 0.95),
        "mean_attempts": sum(s["attempts"] for s in steps) / n,
        "harness_wall_p50_ms": percentile(walls, 0.5) * 1000,
        "harness_wall_p95_ms": percentile(walls, 0.95) * 1000,
        "harness_throughput_tasks_per_s": n / sum(walls),
        "learning_step_wall_p95_ms": (percentile(learn_seconds, 0.95) or 0.0) * 1000,
        "promotions": sum(1 for e in events if e["event"] == "promoted" and e["version"] > 1),
        "rollbacks": sum(1 for e in events if e["event"] == "rolled_back"),
        "block_expected_reward": blocks,
        "cold_start_expected_reward_first_500": blocks[0],
        "chain_valid": chain["valid"],
        "arm_share": {arm: sum(1 for s in steps if s["arm"] == arm) / n for arm in sorted({s["arm"] for s in steps})},
    }
    if injected_version is not None:
        rolled = [e for e in events if e["event"] == "rolled_back" and e["version"] == injected_version]
        later = [i for i, s in enumerate(steps) if i > inject_at and s["policy"] != injected_version]
        summary["injected_version"] = injected_version
        summary["injected_recovered"] = bool(later)
        summary["injected_recovery_mode"] = "rollback" if rolled else ("superseded_by_promotion" if later else "none")
        summary["recovery_delay_tasks"] = (later[0] - inject_at) if later else None
        window = steps[inject_at:inject_at + 1000]
        summary["expected_reward_1000_after_injection"] = sum(s["expected"] for s in window) / len(window)
        before = steps[max(0, inject_at - 1000):inject_at]
        summary["expected_reward_1000_before_injection"] = sum(s["expected"] for s in before) / len(before)
    return summary


def long_run(config, seed, n):
    directory = tempfile.mkdtemp(prefix="ah-long-")
    db = os.path.join(directory, "long.sqlite")
    counter = itertools.count()
    world = SimulatedWorld(seed)
    runtime = build_runtime(config, db, seed=seed, world=world, background_learning=False, synchronous_learning=True,
                            start_mcp=False, logger=JsonLogger(enabled=False), id_factory=lambda: f"exp-{next(counter)}")
    blocks = []
    walls, rewards = [], []
    try:
        for step in range(n):
            task = world.generate(step)
            started = time.perf_counter()
            result = runtime.engine.execute(task)
            walls.append(time.perf_counter() - started)
            rewards.append(result.reward)
            runtime.engine.last_learning = None
            if (step + 1) % 5000 == 0:
                blocks.append({
                    "step": step + 1,
                    "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                    "wall_p50_ms": percentile(walls, 0.5) * 1000,
                    "wall_p95_ms": percentile(walls, 0.95) * 1000,
                    "mean_realized_reward": sum(rewards) / len(rewards),
                    "learner_window": len(runtime.learner.window),
                    "learner_live": len(runtime.learner.live),
                    "active_policy": runtime.registry.active().version,
                    "policies": runtime.store.max_policy_version(),
                })
                walls, rewards = [], []
        params = runtime.learner.materialize()
        finite = all(math.isfinite(v) for theta, a_inv, n_eff in params.values() for v in theta + [x for row in a_inv for x in row] + [n_eff])
        chain = runtime.store.verify_chain()
        before = {arm: value[0] for arm, value in params.items()}
    finally:
        runtime.close()
    restored = build_runtime(config, db, seed=seed, world=world, background_learning=False, start_mcp=False, logger=JsonLogger(enabled=False))
    try:
        after = {arm: value[0] for arm, value in restored.learner.materialize().items()}
        replay_error = max(abs(a - b) for arm in before for a, b in zip(before[arm], after[arm]))
        replay_records = restored.store.experience_count()
    finally:
        restored.close()
    return {"tasks": n, "blocks": blocks, "parameters_finite": finite, "chain_valid": chain["valid"], "chain_records": chain["records"],
            "replay_max_abs_theta_difference": replay_error, "replayed_records": replay_records}


SCENARIOS = {
    "stationary": {"n": 6000},
    "shift": {"n": 8000},
    "feedback": {"n": 6000, "verifier_rate": 0.6},
    "rollback": {"n": 4000, "inject_at": 2000},
}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=list(SCENARIOS) + ["long"], required=True)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--tasks", type=int)
    parser.add_argument("--config", default=str(ROOT / "config" / "simulation.json"))
    parser.add_argument("--out", default=str(ROOT / "bench" / "results"))
    args = parser.parse_args(argv)
    config = load_config(args.config)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    meta = {
        "harness_version": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "config_sha256": canonical_sha256(config.raw),
        "registry_sha256": config.registry_sha256,
        "simulated": True,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if args.scenario == "long":
        result = {"meta": meta, "scenario": "long", "result": long_run(config, 0, args.tasks or 30000)}
    else:
        spec = dict(SCENARIOS[args.scenario])
        n = args.tasks or spec.pop("n")
        spec.pop("n", None)
        runs = []
        for seed in range(args.seeds):
            schedule = Schedule(args.scenario, n)
            table = oracle_table(config, seed, n, schedule, spec.get("verifier_rate", 1.0))
            entry = {"seed": seed}
            entry["static_default"] = run_episode(config, seed, n, "static", args.scenario, table, static_arm=config.default_arm,
                                                  verifier_rate=spec.get("verifier_rate", 1.0))
            if args.scenario == "feedback":
                entry["adaptive_clean"] = run_episode(config, seed, n, "adaptive", args.scenario, table, feedback="clean", verifier_rate=0.6)
                entry["adaptive_poisoned"] = run_episode(config, seed, n, "adaptive", args.scenario, table, feedback="poisoned",
                                                         poison_rate=0.3, verifier_rate=0.6)
            else:
                entry["adaptive"] = run_episode(config, seed, n, "adaptive", args.scenario, table, inject_at=spec.get("inject_at"))
            static_values = {}
            for arm in config.arms:
                static_values[arm.arm_id] = sum(row[arm.arm_id] for row in table) / n
            entry["static_expected_by_arm"] = static_values
            entry["oracle_expected"] = sum(max(row.values()) for row in table) / n
            runs.append(entry)
            print(json.dumps({"scenario": args.scenario, "seed": seed, "done": True}), flush=True)
        result = {"meta": meta, "scenario": args.scenario, "tasks": n, "seeds": args.seeds, "runs": runs}
    path = Path(args.out) / f"{args.scenario}.json"
    path.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({"written": str(path)}))


if __name__ == "__main__":
    main()
