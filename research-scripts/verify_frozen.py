import glob, hashlib, json, os, sys
root = "/home/claude/frozen/adaptive-harness"
sys.path.insert(0, root + "/bench")
sys.dont_write_bytecode = True
import qualification as Q
from adaptive_harness.canonical import canonical_sha256
freeze = json.load(open(root + "/bench/FREEZE.json"))
if canonical_sha256(Q.load_config(Q.CONFIG_PATH).raw) != freeze["config_sha256"] or Q.source_digest() != freeze["source_sha256"]:
    raise SystemExit("frozen source or configuration changed")
recorded = {item["file"]: item["sha256"] for item in json.load(open("/home/claude/baselines/frozen-result-inventory.json"))["results"]}
seen, problems = set(), []
for path in sorted(glob.glob(root + "/bench/results/evaluation/*.json")):
    name, raw = os.path.basename(path), open(path, "rb").read()
    try:
        result = json.loads(raw)
    except ValueError:
        problems.append(f"{name}: incomplete")
        continue
    key = (result.get("scenario"), result.get("seed"))
    valid = (result.get("config_sha256") == freeze["config_sha256"] and result.get("source_sha256") == freeze["source_sha256"] and result.get("phase") == "evaluation"
             and result.get("tasks") == freeze["tasks_per_run"] and name == f"{key[0]}-{key[1]}.json" and key[0] in freeze["scenarios"] and key[1] in freeze["evaluation_seeds"] and key not in seen)
    if not valid:
        problems.append(f"{name}: mismatched or duplicated")
    if name in recorded and hashlib.sha256(raw).hexdigest() != recorded[name]:
        problems.append(f"{name}: changed since the checkpoint")
    seen.add(key)
missing = [name for name in recorded if (name[:-5].rsplit("-", 1)[0], int(name[:-5].rsplit("-", 1)[1])) not in seen]
print(json.dumps({"verified": len(seen), "problems": problems, "lost": missing}))
if problems or missing:
    raise SystemExit(1)
