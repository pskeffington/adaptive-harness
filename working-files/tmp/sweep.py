import sys, pickle, copy, itertools, time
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
    return sum(o["mean_value"] for o in out)/len(out), sum(o["final_quarter_value"] for o in out)/len(out)
rows=[]
for ar,rd,dc in ((10,1,.9995),(3,1,.9995),(1,1,.9995),(0.3,1,.9995),(1,0.3,.9995),(1,1,1.0),(1,1,.999)):
    c=cfg(ar,rd,dc)
    for g,cap in ((2,.1),(5,.1),(5,.15),(10,.15),(20,.2)):
        m,f=run("inverse_gap_pooled",{"gamma_scale":g,"cap":cap},c); rows.append((round(m,4),round(f,4),"igw",ar,rd,dc,g,cap))
    m,f=run("epsilon_greedy_pooled",{"epsilon":.05},c); rows.append((round(m,4),round(f,4),"eps.05",ar,rd,dc))
m,f=run("epsilon_greedy_disjoint",{"epsilon":.05},cfg(10,1,.9995)); rows.append((round(m,4),round(f,4),"disjoint.05"))
for r in sorted(rows,reverse=True)[:16]: print(r)
print("worst",sorted(rows)[0])
