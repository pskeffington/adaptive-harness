import sys, pickle, random, statistics as st, collections
sys.path.insert(0,"/home/claude/adaptive-harness/bench"); sys.path.insert(0,"/tmp")
from tuner import *
from adaptive_harness.model import OutcomeModel, DIMENSION
from adaptive_harness.linalg import dot_sparse
tables={s:pickle.load(open(f"/tmp/table-reviewed-{s}.pkl","rb")) for s in (900,901,902,903,904)}
arms=["a0","a1","a2","a3","a4","a5"]; GRID=(1.0,3.0,10.0,30.0,100.0)
def loss(m,f,fold,target,equal):
    tot=0; k=0
    for a in arms:
        c=(fold,a); n=m.samples[c]
        if n<=0: continue
        th=f[a][target]; G=m.gram[c]; b=m.moments[target][c]
        l=sum(th[i]*(sum(G[i][j]*th[j] for j in range(DIMENSION))-2*b[i]) for i in range(DIMENSION))
        tot+= l/n if equal else l; k+=1
    return tot
def run(explore,cap_arms,label):
    out=collections.defaultdict(list); picks=collections.defaultdict(collections.Counter)
    for n in (400,800,1600,3200):
        for s,(ctx,rew,exp) in tables.items():
            for rep in range(2):
                rng=random.Random(s*10+rep); m=OutcomeModel(variant(learning__discount=0.9999))
                for t in range(n):
                    a="a4" if rng.random()>=explore else rng.choice(cap_arms)
                    r=rew[t][arms.index(a)]; m.advance(t+1); m.add(a,t+1,ctx[t],r,1.0 if r>0 else 0.0,1.0)
                scores={}
                for g in GRID:
                    m.arm_ridge=[1.0]+[g]*(DIMENSION-1)
                    fa,fb=m.fit((0,)),m.fit((1,))
                    scores[g]=loss(m,fa,1,"reward",True)+loss(m,fb,0,"reward",True)
                g=min(scores,key=scores.get); picks[n][g]+=1
                m.arm_ridge=[1.0]+[g]*(DIMENSION-1); f=m.fit(); v=0
                for t in range(4000,6000):
                    b=max(arms,key=lambda a: dot_sparse(f[a]["reward"],ctx[t])); v+=exp[t][b]
                out[n].append(v/2000)
    print(label,[round(st.mean(out[n]),4) for n in (400,800,1600,3200)],{n:dict(c) for n,c in picks.items()})
run(.25,["a0","a1","a2","a3","a5"],"cv explore .25")
run(.40,["a0","a1","a2","a3","a5"],"cv explore .40")
