import sys, pickle, time
sys.path.insert(0,"/home/claude/adaptive-harness/bench")
import algorithm_selection as A
setting=sys.argv[1]; seeds=[int(s) for s in sys.argv[2].split(",")]; n=int(sys.argv[3])
for s in seeds:
    t=time.time(); table=A.build_table(setting,s,n); pickle.dump(table,open(f"/tmp/table-{setting}-{s}.pkl","wb")); print(setting,s,round(time.time()-t,1),flush=True)
