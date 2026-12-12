# -*- coding: utf-8 -*-
"""獨立驗算已匯出的網站模型，不重新訓練。"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from backtest_2026 import load_csv, prepare, FEATURES, TARGET

app = Path(__file__).resolve().parent / "gushan_site_v2"
sys.path.insert(0, str(app))
from inference import load_preview, predict

def main():
    cfg, booster, _ = load_preview()
    data = prepare(load_csv("gushan_2026_cleaned.csv"))
    cal = data.loc[data.transaction_date.between("2026-07-02", "2026-09-30")]
    late = data.loc[data.transaction_date.ge("2026-10-01")]
    if (len(cal), len(late)) != (187, 25):
        raise ValueError("校準與後期樣本數與報告不同。")
    rad = cfg["radius"]
    output = []
    for name, df, expected in [("2026年7至9月校準", cal, (3.1573, 151)), ("2026年10月起後期檢驗", late, (3.2728, 18))]:
        pred = predict(df[FEATURES], cfg, booster)
        exact = df[TARGET].to_numpy(float)
        lo, hi = np.maximum(0, pred - rad), np.maximum(0, pred + rad)
        n = int(((exact >= lo) & (exact <= hi)).sum())
        mae = float(np.abs(pred - exact).mean())
        if n != expected[1] or round(mae, 4) != expected[0] or round(rad, 4) != 4.4605:
           raise RuntimeError(f"{name} 預測與書面報告不符：MAE={mae:.4f}，涵蓋={n}，半寬={rad:.4f}")
        output.append(dict(用途=name, 筆數=len(df), 涵蓋筆數=n, 覆蓋率=n/len(df), 單價區間半寬=rad, MAE=mae))
    out = pd.DataFrame(output)
    dest = Path(__file__).resolve().parents[1] / "outputs" / "website"
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / "已匯出模型驗算.csv", index=False, encoding="utf-8-sig")
    print(out.round(4).to_string(index=False))
    print("已匯出模型的 MAE、半寬與涵蓋筆數均與報告一致。")

if __name__ == "__main__":
    main()
