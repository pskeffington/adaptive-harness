import sys, copy, json, statistics as st, time
sys.path.insert(0,"/home/claude/adaptive-harness/bench")
import harness_benchmark as H
from workloads import load_config, CONFIG_PATH
base=load_config(CONFIG_PATH).raw
def variant(**kw):
    raw=copy.deepcopy(base)
    for k,v in kw.items():
        sec,key=k.split("__"); raw[sec][key]=v
    return load_config(raw)
def score(name,cfg,settings=("reviewed","verified"),seeds=(900,901,902),tasks=8000):
    for s in settings:
        t=time.time(); spec={**H.SCENARIOS[s],"tasks":tasks,"audit":False}
        runs=[H.run_episode(cfg,seed,spec) for seed in seeds]
        q=tasks//4
        print(f"{name:28s} {s:9s} reward {st.mean(r['reward'] for r in runs):.4f} final {st.mean(r['final_quarter_reward'] for r in runs):.4f} succ {st.mean(r['success_rate'] for r in runs):.3f} first {[r['tasks_to_first_promotion'] for r in runs]} promo {[r['promotions'] for r in runs]} rej {[r['rejections'] for r in runs]} rb {[r['rollbacks'] for r in runs]} each {[round(r['reward'],4) for r in runs]} {time.time()-t:.0f}s",flush=True)
