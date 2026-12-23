import sys
sys.path.insert(0,"/home/claude/adaptive-harness/bench"); sys.path.insert(0,"/home/claude/adaptive-harness")
import qualification as Q
from adaptive_harness.controller import Controller
orig=Controller._propose
def spy(self,view):
    full=len(self._full_groups()); out=orig(self,view)
    if "full_groups" in out or out["action"]=="shadow_started":
        print("   live",self.live,"full",full,"target",self._learning_target(),"last",self.state["last_fit"],"short",self.state["shortfalls"],out["action"],{k:round(v,4) for k,v in out.items() if k in("screened_reward","screened_quality")})
    return out
Controller._propose=spy
cfg=Q.load_config(Q.CONFIG_PATH)
r=Q.run(cfg,"abrupt_degradation",901)
print([ (e["at"],e["action"]) for e in r["events"]], r["shadow"])
