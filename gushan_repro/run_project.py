# -*- coding: utf-8 -*-
"""鼓山住宅估價：跨平台重跑入口。"""
import argparse
import csv
import importlib.metadata
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HIST = ROOT / "historical"
SITE = ROOT / "website"
APP = SITE / "gushan_site_v2"
REF = ROOT / "evidence"
OUT = ROOT / "outputs"
MODELS = ("ols", "ridge", "lasso", "rf", "xgb")

def run(program, *args, workdir=ROOT, settings=None):
    env = os.environ.copy()
    env.update(settings or {})
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if str(program).startswith("-"):
        argv = [program, *args]
    else:
        argv = [str(Path(program).resolve()), *map(str, args)]
    print("\n執行：", " ".join(argv), flush=True)
    subprocess.run([sys.executable, *argv], cwd=workdir, env=env, check=True)

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))

def save_outputs(src, dst, names):
    dst.mkdir(exist_ok=True, parents=True)
    for name in names:
        shutil.copy2(src / name, dst / name)

def check_installed(names):
    missing = []
    for name in names:
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    if missing:
        raise SystemExit(f"缺少套件：{', '.join(missing)}。請依 README 安裝 requirements.txt。")

def history(models, fixed_params=False):
    check_installed(["numpy", "pandas", "scikit-learn"] + (["xgboost"] if "xgb" in models else []))
    output_group = OUT / ("historical_fixed_params" if fixed_params else "historical")
    differences = []
    comparison = []
    for tag in models:
        run(HIST / f"{tag}_model.py", ROOT / "data" / "gushan_cleaned.csv", settings={"GUSHAN_FIXED_PARAMS": "1" if fixed_params else "0"})
        out = output_group / tag
        save_outputs(HIST / f"output_{tag}", out, [f"{tag}_{kind}.csv" for kind in ("績效", "超參數", "逐筆預測")])
        a, b = rows(REF / f"{tag}_績效.csv"), rows(out / f"{tag}_績效.csv")
        if len(a) != len(b):
            raise RuntimeError(f"{tag} 的實驗輸出筆數與第八組參照不符。")
        for ref, got in zip(a, b):
            for key in ("實驗", "重訓年", "預測年", "預測筆數", "模型"):
                if ref[key] != got[key]:
                    raise RuntimeError(f"{tag} 的 {key} 與參照不符。")
            change = float(got["MAE"]) - float(ref["MAE"])
            match = f'{float(ref["MAE"]):.2f}' == f'{float(got["MAE"]):.2f}'
            comparison.append([tag, got["實驗"], got["模型"], got["預測筆數"], ref["MAE"], got["MAE"], f"{change:+.8f}", "是" if match else "否"])
            if not match:
                differences.append((tag, got["實驗"], ref["MAE"], got["MAE"]))
    with (output_group / "MAE_核對.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w=csv.writer(fh)
        w.writerow(["程式", "實驗", "模型", "預測筆數", "第八組MAE", "本次MAE", "差異", "報告兩位小數相符"])
        w.writerows(comparison)
    if not differences:
        print("\n歷史 MAE 與第八組參照在小數兩位相符。")
    else:
        print(f"\n部分 MAE 與報告在小數兩位不符；請查 {output_group.relative_to(ROOT) / 'MAE_核對.csv'}。參照檔未變更。")

def website_eval():
    check_installed(["numpy", "pandas", "scikit-learn", "xgboost"])
    run(SITE / "backtest_2026.py")
    run(SITE / "check_interval_2026.py")
    save_outputs(SITE, OUT / "website",
                 ["backtest_2026_mae.csv", "backtest_2026_groups.csv",
                  "backtest_2026_predictions.csv", "interval_2026_summary.csv",
                  "interval_2026_late_predictions.csv"])
    actual = rows(OUT / "website" / "backtest_2026_mae.csv")
    ref = rows(REF / "website_報告回測.csv")
    print("\n網站模型重跑對照（萬元／坪）：")
    for a,b in zip(actual,ref):
        print(f'{b["資料組別"]}: 報告 {b["MAE"]}，本次 {float(a["測試MAE"]):.4f}')
    print("完整結果：outputs/website/。區間參照：evidence/website_報告區間.csv。")

def export():
    check_installed(["numpy", "pandas", "scikit-learn", "xgboost"])
    run(APP / "export_b_model.py")

def site(port):
    check_installed(["numpy", "pandas", "xgboost", "streamlit"])
    absent = [name for name in ("model.json", "residual.ubj", "recent_comparables.csv") if not (APP / name).is_file()]
    if absent:
        raise SystemExit("缺少網站的已匯出模型：" + "、".join(absent) + "。可放入原網站的三個檔案，或先執行 python run_project.py export（須通過原始一致性檢查）。")
    run("-m", "streamlit", "run", str(APP / "app.py"), "--server.address", "127.0.0.1", "--server.port", str(port), workdir=APP)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="task", required=True)
    h = sub.add_parser("history", help="重跑第三章的五個歷史模型")
    h.add_argument("--model", choices=("all", *MODELS), default="all")
    h.add_argument("--fixed-params", action="store_true", help="沿用報告超參數重訓，不重新選參")
    sub.add_parser("website-eval", help="重跑第四章的 2026 比較與價格區間")
    sub.add_parser("verify-site", help="驗算附件中的原網站模型，不重新訓練")
    sub.add_parser("export", help="通過原有數字檢查後，重新匯出網站模型")
    w = sub.add_parser("site", help="使用已匯出的模型啟動本機網站")
    w.add_argument("--port", type=int, default=8502)
    args = ap.parse_args()
    try:
        if args.task == "history":
            history(MODELS if args.model == "all" else [args.model], args.fixed_params)
        elif args.task == "website-eval":
            website_eval()
        elif args.task == "verify-site":
            check_installed(["numpy", "pandas", "scikit-learn", "xgboost"])
            run(SITE / "verify_saved_model.py")
        elif args.task == "export":
            export()
        else:
            site(args.port)
    except subprocess.CalledProcessError as exc:
        print(f"\n這個步驟未完成（結束代碼 {exc.returncode}），詳情見上方訊息。", file=sys.stderr)
        raise SystemExit(exc.returncode)

if __name__ == "__main__":
    main()
