import glob, json, statistics, sys
sys.path.insert(0,"/home/claude/adaptive-harness/bench")
P=json.load(open("/home/claude/adaptive-harness/bench/MONITORING_PROTOCOL.json"))
from qualification import check_result
from pathlib import Path
rows=[check_result(Path(p),{"source_sha256":P["source_sha256"]}) for p in sorted(glob.glob("/home/claude/m1_evidence/monitoring-validation/*.json"))]
expected={(s,seed,d) for s in P["stages"] for seed in P["validation_seeds"] for d in (True,False)}
assert {(r["stage"],r["seed"],r["degraded"]) for r in rows}==expected
out={"protocol":P,"runs":len(rows),"stages":{}}
for s in P["stages"]:
    deg=[r for r in rows if r["stage"]==s and r["degraded"]]; con=[r for r in rows if r["stage"]==s and not r["degraded"]]
    lat=sorted(r["alarm_after"] for r in deg if r.get("alarm_after") is not None); w=[r["without_reviews"] for r in con if r["reached"]]
    out["stages"][s]={"reached":sum(r["reached"] for r in deg+con),"detected":len(lat),"degraded_runs":len(deg),"missed_seeds":[r["seed"] for r in deg if r.get("alarm_after") is None],"latency":{"median":statistics.median(lat) if lat else None,"minimum":lat[0] if lat else None,"maximum":lat[-1] if lat else None},
      "false_alarms":[{"seed":r["seed"],"after":r["alarm_after"],"alarm":r["alarm"]} for r in con if r.get("alarm_after") is not None],"control_runs":len(con),
      "comparison_tokens_per_task":round(statistics.fmean(x["comparison_tokens_per_task"] for x in w)),"delivered_tokens_per_task":round(statistics.fmean(x["delivered_tokens_per_task"] for x in w)),
      "comparison_cost_usd_per_task":round(statistics.fmean(x["comparison_cost_usd_per_task"] for x in w),6),"delivered_cost_usd_per_task":round(statistics.fmean(x["delivered_cost_usd_per_task"] for x in w),6)}
S=out["stages"].values(); fa=sum(len(x["false_alarms"]) for x in S); n=sum(x["control_runs"] for x in S)
out["criteria"]={"detection":"PASS" if all(not x["missed_seeds"] for x in S) else "FAIL","false_alarms":"PASS" if fa<=0.05*n else "FAIL","critical_protection":"PASS" if not sum(r.get("critical_live_experiments",0) for r in rows) else "FAIL","integrity":"PASS" if all(r.get("chain_valid") for r in rows if r["reached"]) else "FAIL"}
out["totals"]={"detected":sum(x["detected"] for x in S),"degraded_runs":sum(x["degraded_runs"] for x in S),"false_alarms":fa,"control_runs":n}
json.dump(out,open("/home/claude/m1_evidence/monitoring-validation-summary.json","w"),indent=2); print(json.dumps({k:out[k] for k in ("criteria","totals")})); [print(k,json.dumps(v)) for k,v in out["stages"].items()]
