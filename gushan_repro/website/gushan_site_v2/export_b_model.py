"""在同一個 Spyder 的 Python 環境匯出已驗證的 B 版，未通過校驗就不產生網站模型。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = next((p for p in (HERE.parent, HERE) if (p/"backtest_2026.py").is_file()),None)
if PROJECT is None:
    raise FileNotFoundError("請把網站資料夾放到 backtest_2026.py 所在的資料夾內。")
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(PROJECT))
from backtest_2026 import load_csv, prepare, params, FEATURES, TARGET, RidgeTrendXGB
from inference import predict

hist = prepare(load_csv("gushan_cleaned.csv"))
new = prepare(load_csv("gushan_2026_cleaned.csv"))
raw = load_csv("鼓山區_2026官方實價登錄買賣_截至1211.csv")
new = new.drop(columns=["來源批次","成交日_ISO"],errors="ignore").merge(
    raw[["編號","來源批次","成交日_ISO"]],on="編號",validate="one_to_one")
assert new["transaction_date"].eq(pd.to_datetime(new["成交日_ISO"])).all(), "來源成交日對不上"
assert len(new)==652
train0 = hist.loc[hist.transaction_date.dt.year.between(2024,2025)]
train1 = new.loc[new["來源批次"].isin(["115S1","115S2"]) & new.transaction_date.lt("2026-07-02")]
train = pd.concat([train0,train1],ignore_index=True)
hold = new.loc[new.transaction_date.between("2026-07-02","2026-09-30")]
late = new.loc[new.transaction_date.ge("2026-10-01")]
assert (len(train0),len(train1),len(hold),len(late))==(2661,222,187,25)
assert set(train["編號"]).isdisjoint(hold["編號"]) and set(train["編號"]).isdisjoint(late["編號"])
model = RidgeTrendXGB(params).fit(train[FEATURES], train[TARGET])

def stage(pipe,linear):
    pre=pipe.named_steps["prep"]
    num=pre.named_transformers_["num"]
    cat=pre.named_transformers_["cat"]
    nd=pre.transformers_[0][2]
    cd=pre.transformers_[1][2]
    result={"numeric":list(nd),
            "median":num.named_steps["impute"].statistics_.tolist(),
            "categories":{key:[str(v) for v in vals] for key,vals in zip(cd,cat.categories_)}}
    if linear:
        result.update(mean=num.named_steps["scale"].mean_.tolist(),scale=num.named_steps["scale"].scale_.tolist(),
                      coef=pipe.named_steps["model"].coef_.tolist(),intercept=float(pipe.named_steps["model"].intercept_))
    return result

audit = hold[TARGET].to_numpy() - model.predict(hold[FEATURES])
late_err = late[TARGET].to_numpy() - model.predict(late[FEATURES])
q_audit = float(np.partition(np.abs(audit),150)[150])
mae_cal=float(np.abs(audit).mean())
mae_late=float(np.abs(late_err).mean())
hits=int((np.abs(late_err)<=q_audit).sum())
print(f"一致性檢查：校準組 MAE={mae_cal:.4f}，半寬={q_audit:.4f}，後期 MAE={mae_late:.4f}，涵蓋={hits}/25")
if abs(mae_cal-3.1573)>=.002 or abs(q_audit-4.4605)>=.002 or abs(mae_late-3.2728)>=.002 or hits!=18:
    raise RuntimeError("這次與先前 Spyder 輸出不同，未匯出網站模型。請把上面的一致性檢查貼回。")
cols = ["building_area_ping","age_years","floor","total_floors","bedrooms","living_rooms","bathrooms","parking_count"]
ranges={c:[float(train[c].min()),float(train[c].max())] for c in cols}
counts=train.groupby(["road_name","building_type"]).size()
roads={}
for (road, kind),n in counts.items():
    if road not in ("","未知"):
        roads.setdefault(road,{})[kind]=int(n)
cfg={"model_name":"B｜Ridge＋XGBoost 殘差","model_version":"B-2026-07-02",
     "ridge":stage(model.linear_,True),"tree":stage(model.tree_,False),"radius":q_audit,
     "release_cutoff":"2026-12-11","valuation_month":"2026-12",
     "latest_eligible":str(new.transaction_date.max().date()),
     "train_n":2883,"cutoff":"2026-07-02","cal_n":187,"late_n":25,"late_hits":hits,
     "late_mae":mae_late,"recent_from":"2026-06-01","roads":roads,"ranges":ranges}
booster=model.tree_.named_steps["model"].get_booster()
rows=pd.concat([train,hold,late],ignore_index=True)
direct=model.predict(rows[FEATURES])
exported=predict(rows[FEATURES],cfg,booster)
np.testing.assert_allclose(direct,exported,rtol=1e-7,atol=1e-6)
booster.save_model(HERE/"residual.ubj")
(HERE/"model.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf-8")
# Keep only reference fields needed by the viewer, no addresses, remarks or identifiers.
cols = ["transaction_date","road_name","building_type","building_area_ping","age_years","floor","parking_count",TARGET]
comps=new.loc[new.transaction_date.ge(cfg["recent_from"]) & new.road_name.ne("未知"),cols].copy()
comps.to_csv(HERE/"recent_comparables.csv",index=False,encoding="utf-8-sig")
print("匯出成功：網站模型與原 B 版逐筆預測吻合。下一步依 README 啟動網站。")
