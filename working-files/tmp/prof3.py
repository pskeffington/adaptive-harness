import sys,time,collections
sys.path.insert(0,"/home/claude/adaptive-harness/src")
from adaptive_harness.config import load_config
from adaptive_harness.runtime import build_runtime
from adaptive_harness.telemetry import JsonLogger
from adaptive_harness.offline import run_offline
cfg=load_config("/home/claude/adaptive-harness/config/simulation.json")
rt=build_runtime(cfg,seed=900,logger=JsonLogger(enabled=False))
t=time.time(); rep=run_offline(rt,(rt.world.generate(5_000_000+i) for i in range(10**6))); print(rep, round(time.time()-t,1),"s")
t=time.time(); c=collections.Counter()
for i in range(3000):
    r=rt.engine.execute(rt.world.generate(i)); c[r.record["purpose"]]+=1
    if len(rt.controller.inbox)>=100:
        o=rt.controller.step()
        if o["action"] not in ("steady","examining"): print(i,{k:(round(v,4) if isinstance(v,float) else v) for k,v in o.items()})
print(c, round(time.time()-t,1),"s", rt.store.verify_chain()["valid"], rt.engine.shadow_budget.spent)
