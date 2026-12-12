import json, sys
from pathlib import Path
import xgboost as xgb
app = Path(sys.argv[1]); out = Path(sys.argv[2])
b = xgb.Booster(); b.load_model(app/"residual.ubj")
m = json.loads(b.save_raw("json"))
L = m["learner"]; gb = L["gradient_booster"]
print("objective", L["objective"]["name"], "base_score", L["learner_model_param"]["base_score"], "booster", gb["name"], "num_feature", L["learner_model_param"]["num_feature"])
print("tree_info set", set(gb["model"]["tree_info"]), "iteration_indptr", gb["model"].get("iteration_indptr", [])[:3], "ntrees", len(gb["model"]["trees"]))
print("weight_drop?", gb.get("weight_drop") is not None)
trees=[]
for t in gb["model"]["trees"]:
    assert not t.get("categories_nodes"), "categorical splits"
    trees.append([t["left_children"], t["right_children"], t["split_indices"], t["split_conditions"], t["default_left"]])
bs = float(L["learner_model_param"]["base_score"].strip("[]"))
cfg = json.loads((app/"model.json").read_text(encoding="utf-8"))
json.dump({"base_score": bs, "trees": trees}, open(out/"residual.json","w"), separators=(",",":"))
json.dump(cfg, open(out/"model.json","w",encoding="utf-8"), ensure_ascii=False, separators=(",",":"))
