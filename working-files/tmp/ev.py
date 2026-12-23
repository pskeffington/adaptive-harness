import sys; sys.path.insert(0,"/tmp")
from tuner import *
def events(cfg,setting,seed,tasks):
    t=time.time(); r=H.run_episode(cfg,seed,{**H.SCENARIOS[setting],"tasks":tasks})
    print("==",setting,seed,"reward",round(r["reward"],4),"learn ms/task",round(r["learning_ms_per_task"],3),"p95",round(r["learning_step_p95_ms"],1),round(time.time()-t,1),"s")
    truth={x["version"]:x["true_difference"] for x in r["audit"]["decisions"]}
    for e in r["events"]:
        print("  ",e["at"],e["action"],"v",e.get("version"),"true",round(truth.get(e.get("version"),float('nan')),4),e.get("reason") or "",{k:round(e[k],3) for k in ("reward_difference","reward_se","quality_difference","quality_se","quality_allowance","predicted_reward","predicted_quality","quality_weight","look") if k in e})
if __name__=="__main__":
    c=variant(exploration__cap=.25, rollout__looks=[200,500,1200,2400])
    for s in (900,901,902): events(c,"reviewed",s,8000)
