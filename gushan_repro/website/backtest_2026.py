# -*- coding: utf-8 -*-
"""鼓山估價 2026 資料增量回測。可由專案根目錄的 run_project.py 執行。"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgb_model import BASE_PARAMS, FEATURES, TARGET, RidgeTrendXGB, build_features

folder = Path(__file__).resolve().parent
# 和網站展示版相同的 XGBoost 參數；不使用 2026 測試資料重新選參數。
params = dict(max_depth=4, learning_rate=0.05, n_estimators=1000, min_child_weight=1)
BASE_PARAMS["n_jobs"] = 4

def load_csv(name):
    key = {"鼓山區_2026官方實價登錄買賣_截至1211.csv": "gushan_2026_original_release_index.csv"}.get(name, name)
    path = folder.parent / "data" / key
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {name}。請將附件完整解壓後，確認 data 資料夾仍在。")
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"編號": str}, low_memory=False)

def prepare(data):
    needed = (set(FEATURES) - {"trade_time"}) | {"編號", "transaction_date", "總價元"}
    if missing := needed - set(data.columns):
        raise ValueError(f"缺少清理後的欄位：{', '.join(sorted(missing))}")
    data = data.copy()
    data["transaction_date"] = pd.to_datetime(data["transaction_date"], errors="raise")
    data["總價元"] = pd.to_numeric(data["總價元"], errors="raise")
    data = build_features(data)
    return data.loc[np.isfinite(data[TARGET]) & data[TARGET].gt(0)].copy()

def main():
    hist = prepare(load_csv("gushan_cleaned.csv"))
    new = prepare(load_csv("gushan_2026_cleaned.csv"))
    # 利用官方原始 CSV 的編號帶回來源批次，無須讓舊清理程式另外處理新欄位。
    raw = load_csv("鼓山區_2026官方實價登錄買賣_截至1211.csv")
    new = new.drop(columns=["來源批次", "成交日_ISO"], errors="ignore").merge(
        raw[["編號", "來源批次", "成交日_ISO"]], on="編號", how="left", validate="one_to_one")
    if new["來源批次"].isna().any() or not new["transaction_date"].eq(pd.to_datetime(new["成交日_ISO"])).all():
        raise ValueError("2026 清理後資料的編號或成交日與官方來源檔不一致。")
    if not new["transaction_date"].dt.year.eq(2026).all():
        raise ValueError("gushan_2026_cleaned.csv 應只包含 2026 年成交。")
    # 115S1、115S2 的官方 ZIP 內高雄買賣 CSV 時戳為 4/1、7/1。
    # 採 7/2 作為保守的成交切點；不把之後才揭露的上半年成交偷偷放回訓練。
    old_train = hist.loc[hist["transaction_date"].dt.year.between(2024, 2025)]
    added = new.loc[new["來源批次"].isin(["115S1", "115S2"]) &
                    new["transaction_date"].lt("2026-07-02")]
    test = new.loc[new["transaction_date"].between("2026-07-02","2026-09-30")].copy()
    if min(len(old_train), len(added), len(test)) == 0:
        raise ValueError("訓練或測試資料為空；請確認 2026 清理檔包含上半年與 7–9 月。")
    assert set(old_train["編號"]).isdisjoint(test["編號"])
    assert set(added["編號"]).isdisjoint(test["編號"])
    train_sets = {"A_只用2024至2025": old_train,
                  "B_加2026已公開交易": pd.concat([old_train,added],ignore_index=True)}
    print(f"只改訓練資料；新增 {len(added)} 筆；兩版都測 {len(test)} 筆。")
    result = test[["編號","transaction_date","building_type",TARGET]].copy()
    result = result.rename(columns={TARGET:"實際單價"})
    summary=[]
    for name, train in train_sets.items():
        # Ridge 的係數與懲罰強度由各自的訓練資料依同一 RidgeCV 設定估計。
        model=RidgeTrendXGB(params).fit(train[FEATURES],train[TARGET])
        pred=model.predict(test[FEATURES])
        err=pred-test[TARGET].to_numpy()
        result[name]=pred
        summary.append({"版本":name,"訓練筆數":len(train),"測試筆數":len(test),
                        "測試MAE":mean_absolute_error(test[TARGET],pred),"平均誤差":err.mean()})
    results=pd.DataFrame(summary)
    print(results.round(4).to_string(index=False))
    print(f"加入 2026 後 MAE 變化（負值為改善）：{results.iloc[1]['測試MAE']-results.iloc[0]['測試MAE']:+.4f} 萬元／坪")
    by=[]
    for key, col in [("成交月", result["transaction_date"].dt.to_period("M")),
                     ("建物型態",result["building_type"])]:
        for label, g in result.groupby(col):
            by.append({"分組":key,"組別":str(label),"筆數":len(g),
                       **{name:mean_absolute_error(g["實際單價"],g[name]) for name in train_sets}})
    by=pd.DataFrame(by)
    print("\n分組比較（樣本很少的組別只供參考）")
    print(by.round(4).to_string(index=False))
    results.to_csv(folder/"backtest_2026_mae.csv",encoding="utf-8-sig",index=False)
    by.to_csv(folder/"backtest_2026_groups.csv",encoding="utf-8-sig",index=False)
    result.to_csv(folder/"backtest_2026_predictions.csv",encoding="utf-8-sig",index=False)

if __name__=="__main__":
    main()
