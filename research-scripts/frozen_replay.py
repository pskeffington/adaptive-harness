import json, sys, time
from pathlib import Path
root = Path("/home/claude/frozen/adaptive-harness")
sys.path.insert(0, str(root / "bench"))
sys.dont_write_bytecode = True
import qualification as Q
out = Path("/home/claude/frozen_replay"); out.mkdir(exist_ok=True)
freeze = json.loads((root / "bench/FREEZE.json").read_text())
config = Q.load_config(Q.CONFIG_PATH)
assert Q.canonical_sha256(config.raw) == freeze["config_sha256"] and Q.source_digest() == freeze["source_sha256"]
moved = ("reference_degradation", "reference_degradation_reviewed", "delayed_feedback")
work = [(name, 100) for name in freeze["scenarios"]] + [(name, seed) for seed in range(101, 110) for name in moved]
started, longest = time.monotonic(), 0.0
def quantiles(values):
    ordered = sorted(values)
    return {f"p{q}": round(ordered[min(len(ordered) - 1, int(q / 100 * len(ordered)))], 2) for q in (5, 25, 50, 75, 90, 95, 99)} | {"mean": round(sum(values) / len(values), 2)}
for name, seed in work:
    target = out / f"{name}-{seed}.json"
    if target.exists():
        continue
    if time.monotonic() - started + longest > float(sys.argv[1]):
        print("continue"); break
    begun = time.monotonic()
    adaptive, default = Q.run(config, name, seed), Q.run(config, name, seed, config.default_arm)
    stored = json.loads((root / f"bench/results/evaluation/{name}-{seed}.json").read_text())
    rows, base = adaptive["outcomes"], default["outcomes"]
    same = all(Q.segment(items, 0, len(items)) == stored["segments"]["all"][key] for key, items in (("adaptive", rows), ("default", base))) and adaptive["sequence_sha256"] == stored["sequence_sha256"] and adaptive["events"] == [{**item} for item in stored["events"]]
    replaced = next((item["at"] for item in adaptive["events"] if item["action"] == "fallback" and item.get("arm") != config.default_arm), len(rows))
    critical = [(index, a, d) for index, (a, d) in enumerate(zip(rows, base)) if a[5] == "critical"]
    after = [(a, d) for index, a, d in critical if index > replaced]
    arms = {}
    for row in rows[stored["event"] or 0:]:
        arms[row[6]] = arms.get(row[6], 0) + 1
    target.write_text(json.dumps({
        "scenario": name, "seed": seed, "reproduces_stored_result": same, "default_replaced_at": replaced if replaced < len(rows) else None,
        "critical_tasks": len(critical), "critical_changes_before_replacement": sum(a[0] != d[0] or a[6] != d[6] for index, a, d in critical if index <= replaced),
        "critical_success_after_replacement": {"adaptive": sum(a[0] for a, _ in after) / len(after), "default": sum(d[0] for _, d in after) / len(after), "tasks": len(after)} if after else None,
        "latency_ms": {"adaptive": quantiles([row[2] for row in rows]), "default": quantiles([row[2] for row in base])}, "first_arm_after_event": arms}))
    longest = max(longest, time.monotonic() - begun)
print("replayed", len(list(out.glob("*.json"))), "of", len(work), "reproduced", sum(json.loads(p.read_text())["reproduces_stored_result"] for p in out.glob("*.json")))
