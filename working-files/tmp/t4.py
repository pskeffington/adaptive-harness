import sys; sys.path.insert(0,"/tmp")
from tuner import *
def shift(name,cfg,seeds=(900,901,902)):
    for s in ("shift_reviewed","shift_verified"):
        t=time.time(); runs=[H.run_episode(cfg,seed,H.SCENARIOS[s]) for seed in seeds]
        base=[H.run_episode(cfg,seed,H.SCENARIOS[s],"a4") for seed in seeds] if name=="base" else None
        seg=lambda rs,k,m: round(st.mean(r["segments"][k][m] for r in rs),4)
        print(f"{name:16s} {s:15s} reward {st.mean(r['reward'] for r in runs):.4f} before {seg(runs,'before','reward')} during {seg(runs,'during','reward')} succ-during {seg(runs,'during','success_rate')} promo {[r['promotions'] for r in runs]} rb {[r['rollbacks'] for r in runs]} blocks {[round(st.mean(r['block_reward'][i] for r in runs),3) for i in range(18)]} {time.time()-t:.0f}s",flush=True)
        if base: print(f"   default reward {st.mean(r['reward'] for r in base):.4f} before {seg(base,'before','reward')} during {seg(base,'during','reward')} succ-during {seg(base,'during','success_rate')}",flush=True)
which=sys.argv[1:]
opts={"base":{}, "disc.999":dict(learning__discount=.999), "share.4":dict(rollout__canary_share=.4), "holdback.05":dict(rollout__holdback_share=.05), "probation.1":dict(rollout__probation_share=.1)}
for w in which: shift(w,variant(**opts[w]))
