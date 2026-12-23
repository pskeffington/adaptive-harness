import json,sys
for sc in sys.argv[1:]:
    d=json.load(open(f"/tmp/tune/{sc}-tune.json"))
    for r in d["runs"]:
        a=r["adaptive"]; s=r["static_a4"]
        print(sc,r["seed"],"reward",round(a["reward"],4),"vs",round(s["reward"],4),"| success",round(a["success_rate"],3),"vs",round(s["success_rate"],3),"| cost/s",round(a["cost_per_success_usd"]*1e3,3),"vs",round(s["cost_per_success_usd"]*1e3,3),"promo",a["promotions"],"rej",a["rejections"],"rb",a["rollbacks"],"first",a["tasks_to_first_promotion"], "learn ms p95",round(a["learning_step_p95_ms"],1))
        print("   blocks",[round(x,3) for x in a["block_reward"]],"share",{k:round(v,2) for k,v in a["arm_share"].items()})
        if "audit" in a:
            print("   init",round(a["audit"]["initial_policy_value"],3),"final",round(a["audit"]["final_policy_value"],3),"oracle",round(a["audit"]["oracle_value"],3))
            for x in a["audit"]["decisions"]: print("      ",x["version"],"vs",x["incumbent"],x["decision"],round(x["true_difference"],4))
        for e in a["events"]:
            print("        ev",e["at"],e["action"],e.get("reason") or "",{k:round(e[k],4) for k in ("reward_difference","reward_se","quality_difference","quality_se","quality_allowance","predicted_reward","predicted_quality","quality_weight","look") if k in e})
