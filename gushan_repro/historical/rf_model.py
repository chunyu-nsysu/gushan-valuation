# -*- coding: utf-8 -*-
"""鼓山區住宅每坪成交單價預測｜隨機森林

本檔把三個實驗放在同一支程式內，依序執行：
  A. 一次切分＋重訓，共同 10 項特徵
  B. 一次切分＋重訓，11 項特徵（10 項＋交易時間 trade_time）
  C. 滾動驗證（兩輪），11 項特徵
一次切分：2021–2023 年訓練、2024 年驗證（只用來選超參數）、
          2021–2024 年重訓，最後用 2025 年測試。
滾動驗證：第 1 輪 2021–2022 年訓練、2023 年驗證、2021–2023 年重訓，預測 2024 年；
          第 2 輪 2022–2023 年訓練、2024 年驗證、2022–2024 年重訓，預測 2025 年。
基準：以重訓資料（訓練＋驗證）每坪單價的中位數預測。

使用方式：修改程式上方的 DATA_PATH 為你的資料檔路徑（.csv 或 .xlsx）後直接執行；
          或把資料檔放在本程式旁邊；也可用環境變數 GUSHAN_CSV_PATH（或第一個命令列參數）指定。
輸出：本程式旁的 output_rf/ 資料夾（績效、超參數、逐筆預測三個 CSV）。
環境：Python 3.9 以上；numpy、pandas、scikit-learn（讀 .xlsx 另需 openpyxl）。
"""
import itertools
from ast import literal_eval
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")

MODEL = "隨機森林"
TAG = "rf"
SEED = 42
TARGET = "unit_price"                       # 每坪單價 = 總價元 ÷ 10,000 ÷ 建物坪數（萬元／坪）
TIME = "trade_time"                         # 交易時間（小數年）= 年 + (月 - 1) / 12
NUM10 = ["building_area_ping", "age_years", "floor", "total_floors",
         "bedrooms", "living_rooms", "bathrooms", "parking_count"]
CAT = ["road_name", "building_type"]
NUM11 = NUM10 + [TIME]

# (實驗名稱, 數值特徵, 訓練年, 驗證年, 預測年)
EXPERIMENTS = [
    ("A 一次切分，10 項特徵", NUM10, [2021, 2022, 2023], 2024, 2025),
    ("B 一次切分，11 項特徵", NUM11, [2021, 2022, 2023], 2024, 2025),
    ("C 滾動第 1 輪，11 項特徵", NUM11, [2021, 2022], 2023, 2024),
    ("C 滾動第 2 輪，11 項特徵", NUM11, [2022, 2023], 2024, 2025),
]


# ---------------------------------------------------------------- 讀資料
# 資料檔路徑：換電腦時只要改這一行（也可用命令列參數或環境變數 GUSHAN_CSV_PATH 覆蓋）。
# 支援 .csv 與 .xlsx（讀 .xlsx 需要 openpyxl）；找不到時會改找程式旁邊的 gushan_cleaned 檔。
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "gushan_cleaned.csv"


def find_data():
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    given = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GUSHAN_CSV_PATH")
    candidates = [Path(given).expanduser()] if given else []
    candidates.append(Path(DATA_PATH))
    for name in ("gushan_cleaned.csv", "gushan_cleaned(1).csv", "gushan_cleaned_2.csv",
                 "gushan_cleaned(1).xlsx", "gushan_cleaned.xlsx"):
        candidates.append(here / name)
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("找不到資料檔。已嘗試：\n  " + "\n  ".join(str(c) for c in candidates)
                            + "\n請修改程式上方的 DATA_PATH，或把資料檔放在程式旁邊。")


def load_data():
    path = find_data()
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path, dtype={"編號": str})
    else:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype={"編號": str}, low_memory=False)
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    area = df["building_area_ping"].where(df["building_area_ping"] > 0)   # 坪數無效者無法算單價
    df[TARGET] = df["總價元"] / 10000 / area
    df = df[df[TARGET].notna()].reset_index(drop=True)
    for c in NUM10:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in CAT:
        df[c] = df[c].astype(object).where(df[c].notna(), "未知").astype(str)
    df["year"] = df["transaction_date"].dt.year
    df[TIME] = df["year"] + (df["transaction_date"].dt.month - 1) / 12
    print(f"資料檔：{path}\n可用筆數：{len(df)}（逐年：{df.groupby('year').size().to_dict()}）")
    return df


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"MAE": np.abs(e).mean(),
            "RMSE": np.sqrt((e ** 2).mean()),
            "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
            "MdAPE(%)": np.median(np.abs(e) / y) * 100,
            "平均誤差": e.mean()}


# ---------------------------------------------------------------- 模型專屬
GRID = list(itertools.product([None, 12, 20], [1, 3, 5], [0.33, 0.6, 1.0]))   # 27 組候選


def make_model(num, n_trees, max_depth, min_samples_leaf, max_features):
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="未知")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ])
    rf = RandomForestRegressor(n_estimators=n_trees, max_depth=max_depth,
                               min_samples_leaf=min_samples_leaf, max_features=max_features,
                               random_state=SEED, n_jobs=-1)
    return Pipeline([("prep", pre), ("rf", rf)])


def tune(tr, va, num):
    """候選階段每組 300 棵樹，以驗證年 MAE 最低者為準。"""
    best, best_mae = None, np.inf
    for g in GRID:
        m = make_model(num, 300, *g).fit(tr[num + CAT], tr[TARGET])
        mae = np.abs(m.predict(va[num + CAT]) - va[TARGET]).mean()
        if mae < best_mae:
            best, best_mae = g, mae
    return {"max_depth": best[0], "min_samples_leaf": best[1], "max_features": best[2],
            "n_estimators_final": 500, "驗證MAE": round(float(best_mae), 4)}


def fit(f, num, params):
    m = make_model(num, params["n_estimators_final"], params["max_depth"],
                   params["min_samples_leaf"], params["max_features"]).fit(f[num + CAT], f[TARGET])
    return lambda d: m.predict(d[num + CAT])


# ---------------------------------------------------------------- 主程式
def main():
    data = load_data()
    out = (Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()) / f"output_{TAG}"
    out.mkdir(exist_ok=True)
    rows, prows, pframes = [], [], []
    # 可選：沿用期末報告所選參數，直接重訓及評估；預設仍完整調參。
    frozen = {}
    if os.environ.get("GUSHAN_FIXED_PARAMS") == "1":
        reference = Path(__file__).resolve().parents[1] / "evidence" / f"{TAG}_超參數.csv"
        table = pd.read_csv(reference, encoding="utf-8-sig")
        frozen = {row["實驗"]: literal_eval(row["超參數"]) for _, row in table.iterrows()}
        if set(frozen) != {exp[0] for exp in EXPERIMENTS}:
            raise ValueError("參照檔的實驗名稱與程式設定不符。")

    for name, num, tr_years, va_year, te_year in EXPERIMENTS:
        tr = data[data["year"].isin(tr_years)]
        va = data[data["year"] == va_year]
        te = data[data["year"] == te_year]
        fit_df = pd.concat([tr, va])                      # 重訓資料：訓練＋驗證
        y = te[TARGET].to_numpy()
        info = {"實驗": name, "訓練年": f"{tr_years[0]}–{tr_years[-1]}", "驗證年": va_year,
                "重訓年": f"{tr_years[0]}–{va_year}", "預測年": te_year, "預測筆數": len(te)}
        rows.append({**info, "模型": "基準（中位數）",
                     **metrics(y, np.full(len(te), fit_df[TARGET].median()))})
        params = frozen[name] if frozen else tune(tr, va, num)                        # 只用訓練與驗證資料選超參數
        predict = fit(fit_df, num, params)                # 選定後併入驗證年重訓
        p = np.asarray(predict(te), float)
        rows.append({**info, "模型": MODEL, **metrics(y, p)})
        prows.append({"實驗": name, "超參數": str(params)})
        pframes.append(pd.DataFrame({"實驗": name, "編號": te["編號"].values, "y_true": y, "y_pred": p}))
        print(f"完成：{name}　{MODEL} MAE = {rows[-1]['MAE']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    show = res[["實驗", "模型", "MAE", "RMSE", "R2", "MdAPE(%)", "平均誤差"]].round(3)
    print("\n" + show.to_string(index=False))
    res.to_csv(out / f"{TAG}_績效.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prows).to_csv(out / f"{TAG}_超參數.csv", index=False, encoding="utf-8-sig")
    pd.concat(pframes).to_csv(out / f"{TAG}_逐筆預測.csv", index=False, encoding="utf-8-sig")
    print(f"\n結果已存到：{out}")


if __name__ == "__main__":
    main()
