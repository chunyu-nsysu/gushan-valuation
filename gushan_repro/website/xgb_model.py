# -*- coding: utf-8 -*-
"""
鼓山區住宅估價｜XGBoost 模型（每坪單價版，xgb_model.py）

    * 預測目標：整筆交易單價（萬元／坪）＝ 申報成交總價（萬元）÷ 建物移轉總坪數（含車位，不另扣除）
    * 特徵：11 項（8 項數值＋交易時間＋路名、建物型態）
    * 滾動訓練驗證（每個視窗都只用前兩年訓練，預測年不參與訓練與調參）：
          視窗 1：2021–2022 訓練、2023 驗證、2024 預測
          視窗 2：2022–2023 訓練、2024 驗證、2025 預測
步驟：
    1. 網格搜尋 54 組超參數，以兩個視窗驗證 MAE 的平均選出一組參數
    2. 各視窗的學習曲線、過度配適檢查（訓練集／同期 5 折交叉驗證／驗證年／預測年）
    3. 各視窗預測；對照組（不含交易時間的 10 項）與延伸實驗（Ridge 趨勢 + XGBoost 殘差）
    4. 80% 預測區間（split conformal，比例誤差）；排列重要性與 SHAP（視窗 2、2025）
    5. 以最近兩年（2024–2025）資料重新訓練並存檔，供 xgb_app.py 網站使用

執行：python xgb_model.py（gushan_cleaned.csv 放在同一資料夾）
"""
from pathlib import Path
import sys, itertools, time, json

import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from xgboost import XGBRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def find_base_dir() -> Path:
    candidates = []
    try:
        candidates.append(Path(__file__).resolve().parent)
    except NameError:                      # Spyder 只選取程式碼執行時沒有 __file__
        pass
    candidates += [Path.cwd()]
    for d in candidates:
        if (d / "gushan_cleaned.csv").is_file():
            return d
    raise FileNotFoundError("找不到 gushan_cleaned.csv，請把本程式放在同一個資料夾")


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "model_output"
SEED = 42
EXPERIMENT_ID = "unit_price_f11_rolling_v1"

# 11 項特徵＝原共同 10 項＋交易時間（小數年）
NUM_FEATURES = ["building_area_ping", "age_years", "floor", "total_floors",
                "bedrooms", "living_rooms", "bathrooms", "parking_count", "trade_time"]
CAT_FEATURES = ["road_name", "building_type"]
FEATURES = NUM_FEATURES + CAT_FEATURES
FEATURES_10 = [f for f in FEATURES if f != "trade_time"]   # 對照組：不含交易時間
FEATURES_T = FEATURES
# 滾動視窗：(名稱, 訓練年, 驗證年, 預測年)
FOLDS = [("視窗 1", [2021, 2022], 2023, 2024), ("視窗 2", [2022, 2023], 2024, 2025)]
FINAL_YEARS = [2024, 2025]                      # 網站用最終模型的訓練年（與視窗相同長度的最近兩年）
TARGET = "unit_price"                            # 整筆交易單價（萬元／坪）
UNKNOWN = "未知"

BASE_PARAMS = dict(objective="reg:squarederror", tree_method="hist", subsample=0.8,
                   colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, n_jobs=-1)
GRID = {"max_depth": [4, 6, 8], "learning_rate": [0.03, 0.05, 0.1],
        "n_estimators": [300, 600, 1000], "min_child_weight": [1, 5]}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """逐筆轉換（網站也用同一個函式）。不使用其他樣本的統計量，不會造成資料洩漏。"""
    out = df.copy()
    if "transaction_date" in out.columns:
        d = pd.to_datetime(out["transaction_date"])
        out["trade_time"] = d.dt.year + (d.dt.month - 1) / 12
    for c in NUM_FEATURES:
        if c not in out.columns: continue
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    for c in CAT_FEATURES:
        out[c] = out[c].astype(object).where(out[c].notna(), UNKNOWN).astype(str)
    if "總價元" in out.columns:
        area = out["building_area_ping"].where(out["building_area_ping"] > 0)
        out["total_price_wan"] = out["總價元"] / 10000
        out[TARGET] = out["total_price_wan"] / area
    return out


def load_data() -> pd.DataFrame:
    df = pd.read_csv(find_base_dir() / "gushan_cleaned.csv", encoding="utf-8-sig", dtype={"編號": "string"},
                     parse_dates=["transaction_date", "completion_date"], low_memory=False)
    data = build_features(df)
    n0 = len(data)
    data = data[data[TARGET].notna()].reset_index(drop=True)   # 沒有有效坪數就無法計算單價
    print(f"讀入 {n0} 筆，可計算整筆交易單價 {len(data)} 筆")
    return data


def make_preprocessor(num, scale=False):
    steps = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([("num", Pipeline(steps), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES)])


def make_xgb(params, features=FEATURES):
    num = [f for f in features if f not in CAT_FEATURES]
    return Pipeline([("prep", make_preprocessor(num)), ("model", XGBRegressor(**BASE_PARAMS, **params))])


class RidgeTrendXGB(BaseEstimator, RegressorMixin):
    """延伸實驗：Ridge 先擬合單價（含交易時間的線性趨勢），XGBoost 再學殘差。"""

    def __init__(self, params=None):
        self.params = params

    def fit(self, X, y):
        num = [f for f in FEATURES_T if f not in CAT_FEATURES]
        self.linear_ = Pipeline([("prep", make_preprocessor(num, scale=True)),
                                 ("model", RidgeCV(alphas=np.logspace(-3, 3, 25)))]).fit(X, y)
        self.tree_ = make_xgb(self.params, FEATURES_T).fit(X, np.asarray(y) - self.linear_.predict(X))
        return self

    def predict(self, X):
        return self.linear_.predict(X) + self.tree_.predict(X)

    def annual_trend(self):
        """Ridge 對交易時間的係數：其他條件相同時，每年單價變動（萬元／坪）。"""
        ridge = self.linear_.named_steps["model"]
        scaler = self.linear_.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
        i = [f for f in FEATURES_T if f not in CAT_FEATURES].index("trade_time")
        return float(ridge.coef_[i] / scaler.scale_[i])


def evaluate(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ape = np.abs(p - y) / y * 100
    return {"MAE(萬/坪)": mean_absolute_error(y, p), "RMSE(萬/坪)": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p), "平均誤差(萬/坪)": float(np.mean(p - y)),
            "MAPE(%)": float(ape.mean()), "MdAPE(%)": float(np.median(ape)),
            "低估比例(%)": float(np.mean(p < y) * 100)}


def split_fold(data, fold):
    name, tr_years, va_year, te_year = fold
    y = data["transaction_date"].dt.year
    return data[y.isin(tr_years)], data[y == va_year], data[y == te_year]


def fold_label(fold):
    name, tr, va, te = fold
    return f"{name}（{tr[0]}–{tr[-1]} 訓練）"


def pred_frame(part, p, name, split, fold):
    return pd.DataFrame({"編號": part["編號"].values, "transaction_date": part["transaction_date"].dt.date.values,
                         "y_true": part[TARGET].values, "y_pred": p, "model_name": name,
                         "experiment_id": EXPERIMENT_ID, "split": split, "fold": fold[0]})


def main():
    OUT_DIR.mkdir(exist_ok=True)
    data = load_data()
    parts = {f[0]: split_fold(data, f) for f in FOLDS}
    for f in FOLDS:
        tr, va, te = parts[f[0]]
        print(f"{f[0]}：訓練 {f[1][0]}–{f[1][-1]} {len(tr)} 筆　驗證 {f[2]} {len(va)} 筆　預測 {f[3]} {len(te)} 筆")

    # 1. 網格搜尋：每組參數在兩個視窗各訓練一次，以驗證 MAE 平均值排序
    rows, t0, keys = [], time.time(), list(GRID)
    for combo in itertools.product(*GRID.values()):
        params = dict(zip(keys, combo)); r = dict(params)
        for f in FOLDS:
            tr, va, _ = parts[f[0]]
            m = make_xgb(params).fit(tr[FEATURES], tr[TARGET])
            r[f"{f[0]} 驗證 {f[2]} MAE"] = mean_absolute_error(va[TARGET], m.predict(va[FEATURES]))
        r["平均驗證 MAE"] = np.mean([r[f"{f[0]} 驗證 {f[2]} MAE"] for f in FOLDS])
        rows.append(r)
    tuning = pd.DataFrame(rows).sort_values("平均驗證 MAE")
    tuning.to_csv(OUT_DIR / "xgb_tuning.csv", index=False, encoding="utf-8-sig")
    best = {k: (int(v) if k != "learning_rate" else float(v)) for k, v in tuning.iloc[0][keys].items()}
    print(f"網格搜尋 {len(rows)} 組 × {len(FOLDS)} 視窗，耗時 {time.time() - t0:.0f} 秒；最佳參數：{best}")
    pd.set_option("display.width", 250)
    print(tuning.head(5).round(3).to_string(index=False))

    comp, preds, overfit, lcs, fitted, intervals = [], [], [], [], {}, {}
    for f in FOLDS:
        tr, va, te = parts[f[0]]
        Xtr, ytr = tr[FEATURES], tr[TARGET]
        # 2. 學習曲線
        prep = make_preprocessor(NUM_FEATURES).fit(Xtr)
        lc = XGBRegressor(**BASE_PARAMS, **{**best, "n_estimators": 1500}, eval_metric="rmse")
        lc.fit(prep.transform(Xtr), ytr, eval_set=[(prep.transform(Xtr), ytr),
                                                  (prep.transform(va[FEATURES]), va[TARGET])], verbose=False)
        ev = lc.evals_result()
        lcs.append(pd.DataFrame({"fold": f[0], "n_trees": np.arange(1, 1501), "train_rmse": ev["validation_0"]["rmse"],
                                 "valid_rmse": ev["validation_1"]["rmse"]}))
        # 3. 主模型（只用該視窗的兩年訓練）
        m = make_xgb(best).fit(Xtr, ytr); fitted[f[0]] = m
        p_tr, p_va, p_te = (m.predict(d[FEATURES]) for d in (tr, va, te))
        cv = []
        for a, b in KFold(5, shuffle=True, random_state=SEED).split(tr):
            mm = make_xgb(best).fit(tr.iloc[a][FEATURES], tr.iloc[a][TARGET])
            cv.append(evaluate(tr.iloc[b][TARGET], mm.predict(tr.iloc[b][FEATURES])))
        yrs = f"{f[1][0]}–{f[1][-1]}"
        overfit += [{"視窗": f[0], "資料": f"訓練集 {yrs}", **evaluate(ytr, p_tr)},
                    {"視窗": f[0], "資料": f"同期 5 折交叉驗證 {yrs}", **pd.DataFrame(cv).mean().to_dict()},
                    {"視窗": f[0], "資料": f"{f[2]} 驗證", **evaluate(va[TARGET], p_va)},
                    {"視窗": f[0], "資料": f"{f[3]} 預測", **evaluate(te[TARGET], p_te)}]
        # 對照組與延伸實驗
        variants = {"XGBoost（11 項特徵）": (m, FEATURES),
                    "對照：XGBoost（10 項，不含交易時間）": (make_xgb(best, FEATURES_10).fit(tr[FEATURES_10], ytr), FEATURES_10),
                    "延伸：Ridge 趨勢 + XGBoost 殘差": (RidgeTrendXGB(best).fit(Xtr, ytr), FEATURES)}
        fitted[f[0] + "_ridge"] = variants["延伸：Ridge 趨勢 + XGBoost 殘差"][0]
        for name, (mdl, feats) in variants.items():
            for split, yr, part in [("validation", f[2], va), ("test", f[3], te)]:
                p = mdl.predict(part[feats])
                comp.append({"模型": name, "視窗": f[0], "評估": f"{'驗證' if split == 'validation' else '預測'} {yr}",
                             **evaluate(part[TARGET], p)})
                preds.append(pred_frame(part, p, name, split, f))
        # 5. 預測區間：以驗證年校準，檢查預測年覆蓋率
        NOM = 0.80
        r_va = np.abs(np.log(va[TARGET].values / p_va)); n = len(r_va)
        q = float(np.quantile(r_va, min(1.0, np.ceil((n + 1) * NOM) / n)))
        r_te = np.abs(np.log(te[TARGET].values / p_te))
        intervals[f[0]] = {"q_valid": q, "coverage_test": float(np.mean(r_te <= q)),
                           "q_test_80": float(np.quantile(r_te, NOM)), "r_test": r_te, "r_valid": r_va}

    overfit = pd.DataFrame(overfit); comp = pd.DataFrame(comp)
    print(overfit.round(3).to_string(index=False)); print(comp.round(3).to_string(index=False))
    overfit.to_csv(OUT_DIR / "xgb_overfit.csv", index=False, encoding="utf-8-sig")
    comp.to_csv(OUT_DIR / "xgb_comparison.csv", index=False, encoding="utf-8-sig")
    pd.concat(preds).to_csv(OUT_DIR / "xgb_predictions.csv", index=False, encoding="utf-8-sig")
    pd.concat(lcs).to_csv(OUT_DIR / "xgb_learning_curve.csv", index=False, encoding="utf-8-sig")
    # 兩個預測年合併（2024＋2025）
    allp = pd.concat(preds); allp = allp[allp.split == "test"]
    pooled = pd.DataFrame([{"模型": nm, **evaluate(g.y_true, g.y_pred)} for nm, g in allp.groupby("model_name", sort=False)])
    pooled.to_csv(OUT_DIR / "xgb_pooled_test.csv", index=False, encoding="utf-8-sig")
    print("兩個預測年合併：\n", pooled.round(3).to_string(index=False))
    trends = {f[0]: fitted[f[0] + "_ridge"].annual_trend() for f in FOLDS}

    q_dep = max(max(v["q_valid"], v["q_test_80"]) for v in intervals.values())
    interval = {"q_deploy": q_dep}
    for k, v in intervals.items():
        interval[k] = {"q_valid": v["q_valid"], "coverage_test_with_q_valid": v["coverage_test"],
                       "coverage_valid_deploy": float(np.mean(v["r_valid"] <= q_dep)),
                       "coverage_test_deploy": float(np.mean(v["r_test"] <= q_dep))}
    print("預測區間：", json.dumps(interval, ensure_ascii=False))

    # 6. 排列重要性與 SHAP（視窗 2 模型，2025 預測年）
    m2 = fitted["視窗 2"]; _, _, te2 = parts["視窗 2"]
    pi = permutation_importance(m2, te2[FEATURES], te2[TARGET], n_repeats=5, random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": FEATURES, "perm_importance": pi.importances_mean, "perm_std": pi.importances_std})
    Xt = m2.named_steps["prep"].transform(te2[FEATURES])
    names = m2.named_steps["prep"].get_feature_names_out()
    contrib = m2.named_steps["model"].get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[:, :-1]
    orig = [next(f for f in FEATURES if nm.split("__", 1)[1] == f or nm.split("__", 1)[1].startswith(f + "_"))
            for nm in names]
    shap_df = pd.DataFrame(contrib, columns=orig).T.groupby(level=0).sum().T
    imp["shap_mean_abs"] = imp["feature"].map(shap_df.abs().mean())
    imp = imp.sort_values("perm_importance", ascending=False)
    imp.to_csv(OUT_DIR / "xgb_importance.csv", index=False, encoding="utf-8-sig")
    print(imp.round(4).to_string(index=False))

    # 7. 最終模型：最近兩年（2024–2025）重新訓練（網站用）
    recent = data[data["transaction_date"].dt.year.isin(FINAL_YEARS)]
    final = make_xgb(best).fit(recent[FEATURES], recent[TARGET])
    road_counts = data["road_name"].value_counts()
    meta = {"n_samples": int(len(recent)), "date_min": str(recent["transaction_date"].min().date()),
            "date_max": str(recent["transaction_date"].max().date()), "roads": road_counts.index.tolist(),
            "road_counts": road_counts.to_dict(), "building_types": ["住宅大樓", "華廈", "公寓"],
            "final_years": FINAL_YEARS}
    comps = data[["road_name", "transaction_date", "building_type", "building_area_ping", "age_years", "floor",
                  "total_floors", "bedrooms", "living_rooms", "bathrooms", "parking_count",
                  "total_price_wan", TARGET]].copy()
    summary = {"best_params": best, "interval": interval, "ridge_trend_per_year": trends,
               "n": {f[0]: [len(x) for x in parts[f[0]]] for f in FOLDS} | {"final": len(recent)}}
    (OUT_DIR / "xgb_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    joblib.dump({"model": final, "model_name": "XGBoost（每坪單價，11 項特徵，滾動驗證）", "best_params": best,
                 "interval": interval, "comparison": comp, "pooled": pooled, "overfit": overfit, "importance": imp,
                 "tuning": tuning, "meta": meta, "comps": comps}, OUT_DIR / "xgb_model.joblib", compress=3)
    print(f"Ridge 趨勢：{trends}；已輸出 {OUT_DIR / 'xgb_model.joblib'}")


if __name__ == "__main__":
    import xgb_model
    xgb_model.main()
