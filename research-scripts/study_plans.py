import itertools, json, math, random, sys
sys.path.insert(0, "/home/claude/adaptive-harness/src")
from adaptive_harness.config import load_config
from adaptive_harness.compiler import compile_prompt
from adaptive_harness.reward import Objective
from adaptive_harness.simulator import SimulatedWorld
from adaptive_harness.text import approx_tokens
raw = json.load(open("/home/claude/adaptive-harness/config/simulation.json"))
base = [arm["arm_id"] for arm in raw["arms"]]
raw["arms"] = [{"arm_id": f"{m}-{t}-{c}", "model": m, "template": t, "compression": c, "temperature": 0.0, "max_output_tokens": 2048} for m in ("small", "medium", "large") for t in ("direct", "structured", "reflect") for c in ("none", "light", "aggressive")]
raw["default_arm"] = "large-structured-none"; raw["recovery"]["prior_order"] = [arm["arm_id"] for arm in raw["arms"]]
cfg = load_config(raw); obj = Objective.from_config(cfg); world = SimulatedWorld(777); rng = random.Random(1)
rows = []
for i in range(3000):
    task = world.generate(i); row = {}
    for a, arm in cfg.arms.items():
        spec = cfg.models[arm.model]; text = "\n".join(m["content"] for m in compile_prompt(task, arm).messages)
        ti, to = approx_tokens(text), world.output_tokens(task.task_id, arm)
        row[a] = (world.success_probability(task.task_id, arm, spec, text), ti + to, world.latency_ms(spec, ti, to), (ti * spec.price_in_per_mtok + to * spec.price_out_per_mtok) / 1e6, rng.random())
    rows.append(row)
def play(row, seq):
    t = l = c = 0
    for a in seq:
        p, tok, lat, cost, u = row[a]; t += tok; l += lat; c += cost
        if u < p: return 1, t, l, c
    return 0, t, l, c
def value(seq, sample):
    s = r = t = c = 0.0
    for row in sample:
        q, tok, lat, cost = play(row, seq); s += q; t += tok; c += cost
        r += obj.reward(float(q), {"tokens_in": tok, "tokens_out": 0, "latency_ms": lat, "cost_usd": cost, "tool_calls": 0, "memory_mib_s": None})
    n = len(sample); return round(r / n, 4), round(s / n, 4), round(t / s), round(1000 * c / s, 3)
print("singles: reward success tokens/success cost/success(milli)")
for a in cfg.arms: print(f"  {a:28s}", value((a,), rows))
A = {"a0": "small-direct-aggressive", "a1": "small-structured-light", "a2": "medium-direct-light", "a3": "medium-structured-none", "a4": "large-structured-none", "a5": "large-reflect-light"}
train, test = rows[:1000], rows[1000:]
def show(name, seq): print(f"{name:44s}", value([A.get(a, a) for a in seq], test), seq)
show("default a4 prior", ["a4", "a5", "a3", "a2"]); show("a2 first, prior order", ["a2", "a4", "a5", "a3"])
best = max(itertools.permutations(A.values(), 4), key=lambda s: value(s, train)[0]); show("best static order over existing six", best)
q0 = value([A[a] for a in ("a4", "a5", "a3", "a2")], train)[1]
best = max((s for s in itertools.permutations(A.values(), 4) if value(s, train)[1] >= q0 - 0.002), key=lambda s: value(s, train)[0]); show("  with equal success", best)
def greedy(pool, floor):
    seq = []
    current = [ "large-structured-none", "large-reflect-light", "medium-structured-none", "medium-direct-light"]
    for _ in range(3):
        for pos in range(4):
            options = [a for a in pool if a not in current or a == current[pos]]
            def score(a):
                s = current[:pos] + [a] + current[pos + 1:]; v = value(s, train); return (v[1] >= floor, v[0])
            current[pos] = max(options, key=score)
    return current
show("best order over 27 strategies", greedy(list(cfg.arms), q0 - 0.002))
def tokens(pool, floor):
    current = [ "large-structured-none", "large-reflect-light", "medium-structured-none", "medium-direct-light"]
    for _ in range(3):
        for pos in range(4):
            options = [a for a in pool if a not in current or a == current[pos]]
            current[pos] = min(options, key=lambda a: (value(current[:pos] + [a] + current[pos + 1:], train)[1] < floor, value(current[:pos] + [a] + current[pos + 1:], train)[2]))
    return current
show("fewest tokens over 27 strategies", tokens(list(cfg.arms), q0 - 0.002))
