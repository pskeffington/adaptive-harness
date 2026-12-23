import sys
sys.path.insert(0,"/home/claude/adaptive-harness/bench")
from workloads import *
from adaptive_harness.compiler import compile_prompt
cfg=load_config(CONFIG_PATH); obj=Objective.from_config(cfg)
for seed in (900,901):
    w=Workload(seed,1,0.0); rows=[]
    for i in range(1500):
        t=w.world.generate(10_000_000+i,None,False); v=one_shot_values(w,t,cfg,obj)
        q={}
        for a,arm in cfg.arms.items():
            spec=cfg.models[arm.model]; text="\n".join(m["content"] for m in compile_prompt(t,arm).messages)
            q[a]=(1-w.world.error_rate(spec))*w.world.success_probability(t.task_id,arm,spec,text)
        rows.append((v,q))
    n=len(rows); base=sum(q["a4"] for _,q in rows)/n
    print("seed",seed,"fixed reward",{a:round(sum(v[a] for v,_ in rows)/n,3) for a in cfg.arms},"fixed quality",{a:round(sum(q[a] for _,q in rows)/n,3) for a in cfg.arms})
    for margin in (0.0,0.02,0.05,0.1,0.2):
        lo,hi=0.0,50.0
        for _ in range(40):
            mu=(lo+hi)/2; Q=R=0
            for v,q in rows:
                a=max(v,key=lambda k:v[k]+mu*q[k]); Q+=q[a]; R+=v[a]
            if Q/n>=base-margin: hi=mu
            else: lo=mu
        Q=R=0
        for v,q in rows:
            a=max(v,key=lambda k:v[k]+hi*q[k]); Q+=q[a]; R+=v[a]
        print("   margin",margin,"mu",round(hi,3),"reward",round(R/n,4),"quality",round(Q/n,4),"base",round(base,4))
