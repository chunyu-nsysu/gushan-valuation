import json, sys
from pathlib import Path
import numpy as np, pandas as pd
repo = Path(sys.argv[1]); out = Path(sys.argv[2])
sys.path.insert(0, str(repo/"website")); sys.path.insert(0, str(repo/"website/gushan_site_v2"))
from backtest_2026 import load_csv, prepare, FEATURES
from inference import load_preview, predict, get_comparables
cfg, booster, comps = load_preview()
data = prepare(load_csv("gushan_2026_cleaned.csv"))[FEATURES].copy()
rng = np.random.default_rng(0)
roads = list(cfg["roads"]); kinds = ["住宅大樓","華廈","公寓"]
n = 3000
syn = pd.DataFrame(dict(road_name=rng.choice(roads,n), building_type=rng.choice(kinds,n),
  building_area_ping=np.round(rng.uniform(8,120,n)*2)/2, age_years=np.round(rng.uniform(0,60,n)*2)/2,
  floor=rng.integers(1,30,n), total_floors=rng.integers(2,38,n), bedrooms=rng.integers(0,6,n),
  living_rooms=rng.integers(0,3,n), bathrooms=rng.integers(0,4,n), parking_count=rng.integers(0,3,n),
  trade_time=2026+11/12))
allc = pd.concat([data, syn], ignore_index=True)
pred = predict(allc, cfg, booster)
cases = []
for i, row in enumerate(allc.to_dict("records")):
    row = {k:(v.item() if hasattr(v,"item") else v) for k,v in row.items()}
    c = dict(values=row, pred=float(pred[i]))
    if i >= len(data):
        v = dict(row); v["parking_count"] = int(v["parking_count"]); v["floor"]=int(v["floor"])
        label, nb = get_comparables(comps, v)
        c["label"] = label; c["comps"] = [int(x) for x in nb.index]
    cases.append(c)
json.dump(cases, open(out,"w"), ensure_ascii=False, allow_nan=True)
print(len(data), "real +", n, "synthetic")
