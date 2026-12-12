"""Serve the frozen B model without depending on a scikit-learn pickle."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent

def load_preview():
    config = json.loads((ROOT / "model.json").read_text(encoding="utf-8"))
    booster = xgb.Booster()
    booster.load_model(ROOT / "residual.ubj")
    booster.set_param({"nthread": 2})
    comps = pd.read_csv(ROOT / "recent_comparables.csv", parse_dates=["transaction_date"])
    return config, booster, comps

def predict(df, cfg, booster):
    parts = {}
    for key in ("ridge", "tree"):
        p = cfg[key]
        num = df[p["numeric"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        num = np.where(np.isfinite(num), num, p["median"])
        if key == "ridge":
            num = (num - p["mean"]) / p["scale"]
        masks = []
        for col, categories in p["categories"].items():
            val = df[col].fillna("未知").astype(str).to_numpy()
            masks.append(val[:,None] == np.asarray(categories)[None,:])
        parts[key] = np.concatenate([num, *masks], axis=1)
    ridge = parts["ridge"] @ np.asarray(cfg["ridge"]["coef"]) + cfg["ridge"]["intercept"]
    return ridge + booster.inplace_predict(parts["tree"])

def get_comparables(df, values):
    # Do not pretend distant roads are the same as the requested road.
    area = values["building_area_ping"]
    age = values["age_years"]
    target_floor = values["floor"]
    rows = df[(df.building_type == values["building_type"]) &
              df.building_area_ping.between(.7*area,1.3*area) &
              df.age_years.sub(age).abs().le(12) &
              df.parking_count.eq(values["parking_count"])].copy()
    same = rows.loc[rows.road_name.eq(values["road_name"])]
    rows["score"] = (np.abs(np.log(rows.building_area_ping / area)) * 3
                     + rows.age_years.sub(age).abs() / 12
                     + rows.floor.sub(target_floor).abs().fillna(10).clip(upper=10) / 16)
    same = rows.loc[rows.road_name.eq(values["road_name"])]
    order = ["score", "transaction_date"]
    if len(same) >= 3:
        return "同路名相似成交", same.sort_values(order,ascending=[True,False]).head(5)
    others = rows.loc[~rows.road_name.eq(values["road_name"])].sort_values(order,ascending=[True,False])
    result = pd.concat([same.sort_values(order,ascending=[True,False]),others]).head(5)
    return "同路名不足，補列鼓山區其他路名", result
