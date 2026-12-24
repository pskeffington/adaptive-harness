import sys,time
sys.path.insert(0,"/home/claude/adaptive-harness")
from tests.support import *
t=time.time(); s=Simulation(seed=900); s.run(2500); print([(e["at"],e["action"],{k:(round(v,4) if isinstance(v,float) else v) for k,v in e.items() if k in("quality_weight","screened_reward","uses_memory","learned_retries","arm_ridge","evidence","reason")}) for e in s.events], round(time.time()-t,1),"s", s.runtime.store.verify_chain()["valid"])
r=s.results[-800:]; std=[x for x in r if x["workload_class"]=="standard"]
print("tokens/task",sum(x["metrics"]["tokens_in"]+x["metrics"]["tokens_out"] for x in std)/len(std),"cost",1000*sum(x["metrics"]["cost_usd"] for x in std)/len(std),"succ",sum(x["passed"] for x in std)/len(std)); print(s.runtime.registry.view().active.recovery); print(s.runtime.controller.describe()["sentinel"])
