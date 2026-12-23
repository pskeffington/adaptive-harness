import sys, json, collections, time
sys.path.insert(0,"src")
from adaptive_harness.config import load_config
from adaptive_harness.runtime import build_runtime
from adaptive_harness.telemetry import JsonLogger
from adaptive_harness.reward import Objective
cfg=load_config("config/simulation.json"); obj=Objective.from_config(cfg)
seed=int(sys.argv[2]) if len(sys.argv)>2 else 900
rt=build_runtime(cfg, ":memory:", seed=seed, logger=JsonLogger(enabled=False))
N=int(sys.argv[1]); arms=collections.Counter(); rew=[]; best=[]; stat=[]; t0=time.time(); eng=0
for i in range(N):
    task=rt.world.generate(i)
    vals=rt.world.episode_values(task,cfg,obj); best.append(max(vals.values())); stat.append(vals)
    s=time.perf_counter(); r=rt.engine.execute(task); eng+=time.perf_counter()-s
    arms[r.record["arm_id"]]+=1; rew.append(vals[r.record["arm_id"]])
    if len(rt.learner.inbox)>=50:
        o=rt.learner.step()
        if o["action"] not in ("monitoring","testing","idle"): print(i, {k:(round(v,4) if isinstance(v,float) else v) for k,v in o.items()})
    if (i+1)%1000==0: print("block", i+1, round(sum(rew[-1000:])/1000,4), "oracle", round(sum(best[-1000:])/1000,4), dict(arms), {a:round(sum(v[a] for v in stat[-1000:])/1000,4) for a in cfg.arms}); arms.clear()
print(rt.store.verify_chain(), time.time()-t0, "engine ms/task", eng/N*1000)
rt.close()
