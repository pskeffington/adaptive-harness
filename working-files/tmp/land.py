import sys, collections, random
sys.path.insert(0,"src")
import adaptive_harness.simulator as S
from adaptive_harness.config import load_config
from adaptive_harness.reward import Objective
cfg=load_config("config/simulation.json"); obj=Objective.from_config(cfg)
POL={"transform":(2,8),"explain":(2.5,6),"analyze":(5,4),"verify":(4,5),"implement":(8,3)}
class W(S.SimulatedWorld):
    def __init__(self, seed, pol): super().__init__(seed); self.pol=pol
    def generate(self, index, mix=None, verifiable=True):
        t=super().generate(index,mix,verifiable)
        if self.pol:
            r=random.Random(S.stable_seed(self.seed,"d",index)); a,b=self.pol[t.category]; d=min(.98,r.betavariate(a,b))
            tr=self.truth[t.task_id]; self.truth[t.task_id]=S.Truth(tr.answer,d,tr.key_fact,tr.category)
        return t
for slope,pol in ((6.0,None),(6.0,POL),(10.0,POL),(12.0,POL)):
    S.LOGIT_SLOPE=slope
    w=W(900,pol); N=1500; tot=collections.Counter(); best=0; win=collections.defaultdict(collections.Counter); cat=collections.defaultdict(collections.Counter); n=collections.Counter()
    for i in range(N):
        t=w.generate(i); v=w.episode_values(t,cfg,obj); b=max(v,key=v.get); best+=v[b]; win[t.category][b]+=1; n[t.category]+=1
        for a,x in v.items(): tot[a]+=x; cat[t.category][a]+=x
    print("slope",slope,"pol",bool(pol),{a:round(x/N,3) for a,x in tot.items()},"oracle",round(best/N,4),"bycat",round(sum(max(c.values()) for c in cat.values())/N,4))
    print("   ",{c:dict(x) for c,x in win.items()})
