import json, math, statistics, sys
from pathlib import Path
root = Path("/home/claude/frozen/adaptive-harness"); sys.path.insert(0, str(root / "bench")); sys.dont_write_bytecode = True
import qualification as Q
from scenarios import SCENARIOS, Environment
from adaptive_harness.compiler import compile_prompt
config = Q.load_config(Q.CONFIG_PATH); threshold = config.monitoring["threshold"]
replay = json.loads(Path("/home/claude/frozen_replay/gradual_degradation-100.json").read_text())
arms = replay["first_arm_after_event"]; total = sum(arms.values())
environment = Environment("stationary_verified", 100); world = environment.world
tasks = [environment.task(i) for i in range(1200)]
medium = [name for name, arm in config.arms.items() if arm.model == "medium"]
prompts = {(t.task_id, a): "\n".join(m["content"] for m in compile_prompt(t, config.arms[a]).messages) for t in tasks for a in medium}
def probabilities(shift):
    world.skill_shift = {"medium": shift}
    return {a: [world.success_probability(t.task_id, config.arms[a], config.models["medium"], prompts[t.task_id, a]) for t in tasks] for a in medium}
base = probabilities(0.0); grid = [i / 40 for i in range(41)]
def information(shift):
    changed = probabilities(shift); weights = {a: arms.get(a, 0) for a in medium}; scale = sum(weights.values()) or 1
    kl = lambda q, p: q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))
    return {"nats": sum(weights[a] / scale * statistics.fmean(kl(q, p) for q, p in zip(changed[a], base[a])) for a in medium), "drop": sum(weights[a] / scale * statistics.fmean(p - q for q, p in zip(changed[a], base[a])) for a in medium)}
table = [information(-0.25 * g) for g in grid]
def at(g, key):
    position = min(39, int(g * 40)); part = g * 40 - position
    return table[position][key] * (1 - part) + table[position + 1][key] * part
def earliest(ramp, rate):
    gathered, step = 0.0, 0
    while gathered < threshold:
        gathered += rate * at(min(1.0, (step + 1) / ramp), "nats"); step += 1
    return step, at(min(1.0, step / ramp), "drop")
rows = {}
for name in ("abrupt_degradation", "gradual_degradation"):
    results = [json.loads((root / f"bench/results/evaluation/{name}-{seed}.json").read_text()) for seed in range(100, 110)]
    found = [r["detection_latency"] for r in results]; ramp = SCENARIOS[name].get("ramp", 1)
    before = json.loads(Path("/home/claude/frozen_replay/gradual_degradation-100.json").read_text())
    bound, drop = earliest(ramp, 0.7)
    rows[name] = {"ramp_tasks": ramp, "observed_detection": sorted(found), "median": statistics.median(found), "information_bound_tasks": bound, "first_attempt_success_drop_at_bound": round(drop, 4),
                  "first_attempt_success_drop_at_median_detection": round(at(min(1.0, statistics.median(found) / ramp), "drop"), 4), "ratio_to_bound": round(statistics.median(found) / bound, 2),
                  "first_alarms": [next((e.get("reason") for e in r["events"] if e["action"] == "degradation_suspected" and e["at"] >= r["event"]), None) for r in results],
                  "delivered_success_difference_after_event": round(statistics.fmean(r["segments"]["after"]["adaptive"]["success"] - r["segments"]["after"]["default"]["success"] for r in results), 5)}
print(json.dumps({"threshold_nats": threshold, "assumed_share_of_tasks_observing_the_degraded_model": 0.7, "first_arm_after_event_seed_100": arms, "results": rows}, indent=1))
