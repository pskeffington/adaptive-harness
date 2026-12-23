import sys, pickle, copy, statistics as st
sys.path.insert(0,"/home/claude/adaptive-harness/bench")
import algorithm_selection as A
from workloads import load_config, CONFIG_PATH
raw=load_config(CONFIG_PATH).raw
def cfg(arm_ridge, ridge, discount):
    r=copy.deepcopy(raw); r["learning"].update(arm_ridge_lambda=arm_ridge, ridge_lambda=ridge, discount=discount); return load_config(r)
setting=sys.argv[1]; seeds=[int(x) for x in sys.argv[2].split(",")]
tables={s:pickle.load(open(f"/tmp/table-{setting}-{s}.pkl","rb")) for s in seeds}
def run(name,params,c):
    out=[A.replay(tables[s],name,params,c,s) for s in seeds]
    return [o["mean_value"] for o in out],[o["final_quarter_value"] for o in out]
rows=[]
for ar in (1,3,10):
    c=cfg(ar,1,.9995)
    for g,cap in ((20,.1),(20,.2),(50,.15),(50,.25),(100,.15),(100,.25)):
        m,f=run("inverse_gap_pooled",{"gamma_scale":g,"cap":cap},c); rows.append((round(st.mean(m),4),round(st.mean(f),4),round(st.stdev(m),4),"igw",ar,g,cap))
    for e in (.03,.05,.1):
        m,f=run("epsilon_greedy_pooled",{"epsilon":e},c); rows.append((round(st.mean(m),4),round(st.mean(f),4),round(st.stdev(m),4),"eps",ar,e))
for e in (.03,.05,.1):
    m,f=run("epsilon_greedy_disjoint",{"epsilon":e},cfg(10,1,.9995)); rows.append((round(st.mean(m),4),round(st.mean(f),4),round(st.stdev(m),4),"disjoint",e))
for r in sorted(rows,reverse=True): print(r)
