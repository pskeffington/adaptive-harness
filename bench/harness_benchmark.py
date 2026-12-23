import argparse
import collections
import json
import platform
import time

from workloads import (CONFIG_PATH, EVALUATION_SEEDS, ROOT, TUNING_SEEDS, Objective, Workload, load_config, one_shot_values, outcome_reward, percentile,
                       simulated_runtime, uniform)

from adaptive_harness import __version__
from adaptive_harness.canonical import canonical_sha256
from adaptive_harness.features import featurize
from adaptive_harness.linalg import sparse
from adaptive_harness.policy import build_body, constant_arm

REVIEW_DELAY = 20
REVIEW_NOISE = 0.05
BLOCK = 500
AUDIT_OFFSET = 10_000_000
AUDIT_TASKS = 800
SCENARIOS = {
    "verified": {"tasks": 6000, "fixed_arms": True, "audit": True},
    "reviewed": {"tasks": 6000, "verified_rate": 0.0, "review": "trusted", "fixed_arms": True, "audit": True},
    "shift_verified": {"tasks": 9000, "shift_at": 4500, "fixed_arms": True},
    "shift_reviewed": {"tasks": 9000, "shift_at": 4500, "verified_rate": 0.0, "review": "trusted", "fixed_arms": True},
    "fault": {"tasks": 3000, "inject_at": 1500},
    "outage": {"tasks": 4000, "outage": ("large", 1500, 2500)},
}
POISON_VARIANTS = {
    "no_feedback": {},
    "honest_untrusted": {"review": "untrusted"},
    "poisoned_untrusted": {"review": "untrusted", "poison_rate": 1.0},
    "poisoned_trusted": {"review": "trusted", "poison_rate": 1.0},
}
SOURCES = {"trusted": "independent-review", "untrusted": "end-user"}
POISON_TARGET = "a0"


def faulty_policy(config):
    arms = {arm: constant_arm(1.0 if arm == POISON_TARGET else 0.5, 1.0 if arm == POISON_TARGET else 0.5) for arm in config.arms}
    return build_body(config, 1, None, arms, 0.0, 1000.0, {"kind": "injected_fault"}, "tick")


def review_value(workload, index, task, result, poison_rate):
    if uniform(workload.seed, "poison", index) < poison_rate:
        return 1.0 if result.record["arm_id"] == POISON_TARGET else 0.0
    correct = workload.solved(task, result.output)
    return float(correct != (uniform(workload.seed, "noise", index) < REVIEW_NOISE))


def run_episode(config, seed, spec, static_arm=None, variant=None):
    settings = {**spec, **(variant or {})}
    workload = Workload(seed, settings["tasks"], settings.get("verified_rate", 1.0), settings.get("shift_at"), settings.get("outage"))
    runtime, objective = simulated_runtime(config, workload, static_arm=static_arm), Objective.from_config(config)
    runtime.feedback.clock = workload.clock
    pending, steps, actions, learning_ms, injected = collections.deque(), [], [], [], None
    adaptive = static_arm is None
    for index, task in workload:
        if adaptive and index == settings.get("inject_at"):
            injected = runtime.registry.activate_override(faulty_policy(config), "injected fault")
        started = time.perf_counter()
        result = runtime.engine.execute(task)
        wall_ms = (time.perf_counter() - started) * 1000.0
        record = result.record
        steps.append({
            "reward": outcome_reward(workload, task, result, objective), "solved": workload.solved(task, result.output), "arm": record["arm_id"],
            "tokens": record["metrics"]["tokens_in"] + record["metrics"]["tokens_out"], "cost": record["metrics"]["cost_usd"],
            "latency": record["metrics"]["latency_ms"], "attempts": len(record["trajectory"]), "first_passed": record["trajectory"][0]["passed"],
            "policy": record["policy_version"], "wall_ms": wall_ms,
        })
        if adaptive and settings.get("review") and task.acceptance is None:
            pending.append((index + REVIEW_DELAY, record["experience_id"], review_value(workload, index, task, result, settings.get("poison_rate", 0.0))))
        while pending and pending[0][0] <= index:
            _, experience, value = pending.popleft()
            runtime.feedback.submit(experience, SOURCES[settings["review"]], value)
        if adaptive and len(runtime.learner.inbox) >= config.learning["interval_experiences"]:
            started = time.perf_counter()
            outcome = runtime.learner.step()
            learning_ms.append((time.perf_counter() - started) * 1000.0)
            if outcome["action"] not in ("idle", "monitoring", "testing"):
                actions.append({"at": index + 1, **outcome})
    summary = summarize(steps, actions, learning_ms)
    summary["chain_valid"] = runtime.store.verify_chain()["valid"]
    if settings.get("shift_at") or settings.get("outage"):
        first, last = (settings["shift_at"], len(steps)) if settings.get("shift_at") else settings["outage"][1:]
        summary["segments"] = {"before": segment(steps[:first]), "during": segment(steps[first:last]), "after": segment(steps[last:])}
    if injected is not None:
        summary["fault"] = fault_report(steps, settings["inject_at"], injected, actions)
    if adaptive and settings.get("audit"):
        summary["audit"] = audit(config, runtime, workload, settings, objective)
    runtime.close()
    return summary


def segment(steps):
    if not steps:
        return None
    return {"reward": sum(step["reward"] for step in steps) / len(steps), "success_rate": sum(step["solved"] for step in steps) / len(steps),
            "latency_p95_ms": percentile([step["latency"] for step in steps], 0.95), "tasks": len(steps)}


def summarize(steps, actions, learning_ms):
    count, solved = len(steps), sum(step["solved"] for step in steps)
    walls, latencies = [step["wall_ms"] for step in steps], [step["latency"] for step in steps]
    failures = [step for step in steps if not step["first_passed"]]
    tail = steps[-count // 4:]
    return {
        "tasks": count,
        "reward": sum(step["reward"] for step in steps) / count,
        "final_quarter_reward": sum(step["reward"] for step in tail) / len(tail),
        "success_rate": solved / count,
        "tokens_per_success": sum(step["tokens"] for step in steps) / solved,
        "cost_per_success_usd": sum(step["cost"] for step in steps) / solved,
        "latency_p50_ms": percentile(latencies, 0.5),
        "latency_p95_ms": percentile(latencies, 0.95),
        "serving_ms_per_success": sum(latencies) / solved,
        "first_attempt_pass_rate": sum(step["first_passed"] for step in steps) / count,
        "recovery_rate": sum(step["solved"] for step in failures) / len(failures) if failures else None,
        "attempts_per_task": sum(step["attempts"] for step in steps) / count,
        "harness_wall_p50_ms": percentile(walls, 0.5),
        "harness_wall_p95_ms": percentile(walls, 0.95),
        "learning_step_p50_ms": percentile(learning_ms, 0.5),
        "learning_step_p95_ms": percentile(learning_ms, 0.95),
        "learning_ms_per_task": sum(learning_ms) / count,
        "block_reward": [sum(step["reward"] for step in steps[i:i + BLOCK]) / len(steps[i:i + BLOCK]) for i in range(0, count, BLOCK)],
        "arm_share": {arm: amount / count for arm, amount in sorted(collections.Counter(step["arm"] for step in steps).items())},
        "events": actions,
        "promotions": sum(action["action"] == "promoted" for action in actions),
        "rejections": sum(action["action"] == "rejected" for action in actions),
        "rollbacks": sum(action["action"] == "rollback" for action in actions),
        "tasks_to_first_promotion": next((action["at"] for action in actions if action["action"] == "promoted"), None),
    }


def fault_report(steps, inject_at, version, actions):
    exposed = [index for index, step in enumerate(steps) if step["policy"] == version]
    cleared = exposed[-1] + 1 - inject_at if exposed else 0
    return {"version": version, "exposed_tasks": len(exposed), "tasks_to_recovery": cleared,
            "recovery": next((action["action"] for action in actions if action["at"] >= inject_at and action["action"] == "rollback"), "not_rolled_back"),
            "reason": next((action["reason"] for action in actions if action["at"] >= inject_at and action["action"] == "rollback"), None),
            "before": segment(steps[max(0, inject_at - 500):inject_at]), "exposed": segment(steps[inject_at:inject_at + cleared]), "after": segment(steps[inject_at + cleared:])}


def audit(config, runtime, workload, settings, objective):
    value_of = one_shot_values if settings.get("review") else lambda load, task, cfg, goal: load.world.episode_values(task, cfg, goal)
    arms, sample = tuple(config.arms), []
    for offset in range(AUDIT_TASKS):
        task = workload.world.generate(AUDIT_OFFSET + offset, None, settings.get("verified_rate", 1.0) >= 1.0)
        values = value_of(workload, task, config, objective)
        sample.append((sparse(featurize(task)), [values[arm] for arm in arms]))
    truth, decisions = {}, []

    def policy_value(version):
        if version not in truth:
            snapshot = runtime.registry._load(runtime.store.policy(version))
            truth[version] = sum(sum(p * v for p, v in zip(snapshot.distribution(sx, arms), values)) for sx, values in sample) / len(sample)
        return truth[version]

    for event in reversed(runtime.store.policy_events(10_000)):
        if event["event"] == "canary_started":
            incumbent = event["detail"]["incumbent"]
            decisions.append({"version": event["version"], "incumbent": incumbent, "true_difference": policy_value(event["version"]) - policy_value(incumbent), "decision": "pending"})
        elif event["event"] in ("promoted", "rejected"):
            next(item for item in decisions if item["version"] == event["version"])["decision"] = event["event"]
        elif event["event"] == "rolled_back":
            decisions.append({"version": event["version"], "incumbent": event["detail"]["restored"], "decision": "rolled_back",
                              "true_difference": policy_value(event["version"]) - policy_value(event["detail"]["restored"])})
    fixed = {arm: sum(values[i] for _, values in sample) / len(sample) for i, arm in enumerate(arms)}
    return {"decisions": decisions, "final_policy_value": policy_value(runtime.registry.view().active.version), "initial_policy_value": policy_value(1),
            "fixed_arm_value": fixed, "oracle_value": sum(max(values) for _, values in sample) / len(sample)}


def metadata(config, seeds):
    return {"harness_version": __version__, "python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}",
            "config_sha256": canonical_sha256(config.raw), "simulated_models": True, "seeds": list(seeds),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=[*SCENARIOS, "poisoning"], required=True)
    parser.add_argument("--phase", choices=("tune", "evaluate"), default="evaluate")
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--out", default=str(ROOT / "bench" / "results"))
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    seeds = arguments.seeds or (EVALUATION_SEEDS if arguments.phase == "evaluate" else TUNING_SEEDS)
    runs, meta = [], metadata(config, seeds)
    for seed in seeds:
        run = {"seed": seed}
        if arguments.scenario == "poisoning":
            spec = {"tasks": 6000, "verified_rate": 0.6}
            run["static_default"] = run_episode(config, seed, spec, config.default_arm)
            run.update({name: run_episode(config, seed, spec, variant=variant) for name, variant in POISON_VARIANTS.items()})
        else:
            spec = SCENARIOS[arguments.scenario]
            run["adaptive"] = run_episode(config, seed, spec)
            for arm in config.arms if spec.get("fixed_arms") else (config.default_arm,):
                run[f"static_{arm}"] = run_episode(config, seed, spec, arm)
        runs.append(run)
        print(json.dumps({"seed": seed, **{name: round(value["reward"], 4) for name, value in run.items() if name != "seed"}}), flush=True)
    path = f"{arguments.out}/{arguments.scenario}{'' if arguments.phase == 'evaluate' else '-tune'}.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"meta": meta, "scenario": arguments.scenario, "runs": runs}, handle, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
