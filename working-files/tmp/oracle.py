import sys, collections
sys.path.insert(0,"src")
from adaptive_harness.config import load_config
from adaptive_harness.simulator import SimulatedWorld
from adaptive_harness.reward import Objective
cfg=load_config("config/simulation.json"); obj=Objective.from_config(cfg)
w=SimulatedWorld(0)
tot=collections.Counter(); best=0; bestarm=collections.Counter(); bycat=collections.defaultdict(collections.Counter)
N=2000
for i in range(N):
    t=w.generate(i)
    vals={a.arm_id: w.expected_reward(t,a,cfg.models[a.model],obj) for a in cfg.arms}
    for k,v in vals.items(): tot[k]+=v
    b=max(vals,key=vals.get); best+=vals[b]; bestarm[b]+=1; bycat[t.category][b]+=1
print({k:round(v/N,4) for k,v in tot.items()}, "oracle", round(best/N,4)); print(bestarm); print(dict(bycat))
