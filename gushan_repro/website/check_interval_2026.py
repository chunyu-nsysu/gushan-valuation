# -*- coding: utf-8 -*-
"""固定 B 版，校準單價區間並檢查 2026 年第四季已揭露的成交。"""
import numpy as np
import pandas as pd
from backtest_2026 import (folder, load_csv, prepare, params, FEATURES, TARGET,
                           RidgeTrendXGB)

CUTOFF = pd.Timestamp("2026-07-02")
CHECK_FROM = pd.Timestamp("2026-10-01")
NOMINAL = 0.80

def interval_radius(errors, nominal=NOMINAL):
    """用校準誤差的有限樣本順位定出半寬，不使用後期測試資料。"""
    errors = np.asarray(errors, dtype=float)
    if not len(errors) or not np.isfinite(errors).all():
        raise ValueError("校準誤差為空或包含無效數值。")
    k = int(np.ceil((len(errors) + 1) * nominal))
    if not 1 <= k <= len(errors):
        raise ValueError("校準樣本不足，無法估計指定的區間。")
    return float(np.partition(errors, k-1)[k-1])

def interval_result(data, pred, radius):
    y = data[TARGET].to_numpy(dtype=float)
    area = data["building_area_ping"].to_numpy(dtype=float)
    pred = np.asarray(pred, dtype=float)
    if not np.isfinite(pred).all():
        raise ValueError("模型預測包含無效數值。")
    lo, hi = np.maximum(0, pred-radius), np.maximum(0, pred+radius)
    out = data[["編號","transaction_date","building_type"]].copy()
    out["實際單價"] = y
    out["預測單價"] = pred
    out["單價下限"] = lo
    out["單價上限"] = hi
    out["總價下限"] = lo*area
    out["總價上限"] = hi*area
    out["涵蓋"] = (y>=lo)&(y<=hi)
    return out

def summarize(label, df):
    return {"樣本":label, "筆數":len(df), "涵蓋筆數":int(df["涵蓋"].sum()),
            "覆蓋率(%)":100*df["涵蓋"].mean(),
            "平均區間寬(萬元/坪)":(df["單價上限"]-df["單價下限"]).mean(),
            "MAE(萬元/坪)":(df["預測單價"]-df["實際單價"]).abs().mean()}

def main():
    hist = prepare(load_csv("gushan_cleaned.csv"))
    new = prepare(load_csv("gushan_2026_cleaned.csv"))
    raw = load_csv("鼓山區_2026官方實價登錄買賣_截至1211.csv")
    new = new.drop(columns=["來源批次","成交日_ISO"], errors="ignore").merge(
        raw[["編號","來源批次","成交日_ISO"]], on="編號", how="left", validate="one_to_one")
    if new["來源批次"].isna().any() or not new["transaction_date"].eq(pd.to_datetime(new["成交日_ISO"])).all():
        raise ValueError("清理檔的編號或日期與官方來源檔不一致。")
    train_old = hist.loc[hist["transaction_date"].dt.year.between(2024,2025)]
    train_new = new.loc[new["來源批次"].isin(["115S1","115S2"]) & new["transaction_date"].lt(CUTOFF)]
    train = pd.concat([train_old,train_new],ignore_index=True)
    cal = new.loc[new["transaction_date"].ge(CUTOFF) & new["transaction_date"].lt(CHECK_FROM)]
    check = new.loc[new["transaction_date"].ge(CHECK_FROM)]
    assert (len(train),len(cal))==(2883,187), "資料版本與原 B 版不同，請用上次的完整回測包。"
    assert train["編號"].is_unique and set(train["編號"]).isdisjoint(cal["編號"])
    assert set(train["編號"]).isdisjoint(check["編號"]) and set(cal["編號"]).isdisjoint(check["編號"])
    if check.empty:
        raise ValueError("沒有 10 月起的成交可檢查。")

    # 用相同訓練資料及參數重建 B；7–9 月和 10–11 月都不加入訓練。
    model = RidgeTrendXGB(params).fit(train[FEATURES],train[TARGET])
    cal_pred = model.predict(cal[FEATURES])
    radius = interval_radius(np.abs(cal[TARGET].to_numpy()-cal_pred))
    check_pred = model.predict(check[FEATURES])
    cal_out = interval_result(cal,cal_pred,radius)
    check_out = interval_result(check,check_pred,radius)
    headline = pd.DataFrame([summarize("7–9 月校準（非驗收）",cal_out),
                             summarize("10 月起已揭露的成交",check_out)])
    details = [summarize(str(m),rows) for m,rows in check_out.groupby(check_out["transaction_date"].dt.to_period("M"))]
    print(f"B 版訓練 {len(train)} 筆；校準 {len(cal)} 筆；後期檢查 {len(check)} 筆。")
    print(f"80% 目標區間的單價半寬：±{radius:.4f} 萬元／坪")
    print(headline.round(4).to_string(index=False))
    print("\n後期分月（樣本少，僅供參考）")
    print(pd.DataFrame(details).round(4).to_string(index=False))
    headline.assign(**{"目標覆蓋率(%)":100*NOMINAL,"單價半寬(萬元/坪)":radius}).to_csv(
        folder/"interval_2026_summary.csv",index=False,encoding="utf-8-sig")
    check_out.to_csv(folder/"interval_2026_late_predictions.csv",index=False,encoding="utf-8-sig")

if __name__=="__main__":
    main()
