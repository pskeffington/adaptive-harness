import sys,math
sys.path.insert(0,"/home/claude/adaptive-harness")
from tests.support import *
from adaptive_harness.gate import estimate
import adaptive_harness.controller as C
orig=C.Controller._degraded_models
def spy(self,groups):
    cfg=self.config.monitoring
    for model in self.config.models:
        for kind,target,direction in (("model","first_pass",-1.0),("latency","log_latency",1.0),("cost","log_cost",1.0)):
            m=self.monitors[f"{kind}:{model}"]; values=[]
            for g in groups:
                items=[i for i in g.items.values() if i.model==model]
                if items: values.append(math.fsum(getattr(i,target)-self._predict(i,target) for i in items)/len(items))
            e=estimate(values); print(model,kind,"mean",round(e.mean,3),"se",round(e.se,3),"ready",m.ready,"count",m.count,"center",round(m.center,3),"neff",{a:round(self.state["baseline"][a]["n_eff"]) for a in self.config.arms if self.config.arms[a].model==model})
    return orig(self,groups)
C.Controller._degraded_models=spy
for seed in (900,901):
    s=Simulation(verified=False,seed=seed).run(900); s.runtime.world.skill_shift={"large":-.35}; s.run(2500,until="fallback"); print(s.events[-1]["degraded"],s.events[-1]["arm"],[ (e["at"],e["action"],e.get("reason")) for e in s.events]); s.close()
