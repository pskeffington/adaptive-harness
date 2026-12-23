import sys, pickle, copy, random, statistics as st
sys.path.insert(0,"/home/claude/adaptive-harness/bench"); sys.path.insert(0,"/tmp")
from tuner import *
from adaptive_harness.model import OutcomeModel
from adaptive_harness.linalg import dot_sparse
tables={s:pickle.load(open(f"/tmp/table-reviewed-{s}.pkl","rb")) for s in (900,901,902,903,904)}
arms=["a0","a1","a2","a3","a4","a5"]
res={}
for lam in (1.0,3.0,10.0):
    for la in (1.0,3.0,10.0,30.0):
        cfg=variant(learning__ridge_lambda=lam, learning__arm_ridge_lambda=la, learning__discount=0.9999)
        for n in (400,800,1600,3200):
            vals=[]
            for s,(ctx,rew,exp) in tables.items():
                for rep in range(2):
                    rng=random.Random(s*10+rep); m=OutcomeModel(cfg)
                    for t in range(n):
                        a="a4" if rng.random()>=.25 else rng.choice(["a0","a1","a2","a3","a5"])
                        r=rew[t][arms.index(a)]; m.advance(t+1); m.add(a,t+1,ctx[t],r,1.0 if r>0 else 0.0,1.0)
                    f=m.fit()
                    v=0
                    for t in range(4000,6000):
                        b=max(arms,key=lambda a: dot_sparse(f[a]["reward"],ctx[t])); v+=exp[t][b]
                    vals.append(v/2000)
            res[(lam,la,n)]=st.mean(vals)
for lam in (1.0,3.0,10.0):
    for la in (1.0,3.0,10.0,30.0): print(lam,la,[round(res[(lam,la,n)],4) for n in (400,800,1600,3200)])
base=st.mean(sum(e["a4"] for e in t[2][4000:])/2000 for t in tables.values()); best=st.mean(sum(max(e.values()) for e in t[2][4000:])/2000 for t in tables.values())
print("default",round(base,4),"oracle",round(best,4),"best fixed",round(max(st.mean(sum(e[a] for e in t[2][4000:])/2000 for t in tables.values()) for a in arms),4))
