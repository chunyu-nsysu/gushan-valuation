鼓山區住宅估價｜第八組可重跑程式包
================================

先完整解壓到一般資料夾，不要在 ZIP 預覽中執行。進入含有
run_project.py 的 gushan_repro 資料夾，建議使用 Python 3.12 或 3.13。
不需要 Spyder，也不需要修改原本組員電腦的檔案路徑。

【第一次設定】
Windows PowerShell：
  py -3.12 -m venv .venv
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt

macOS 或 Linux 終端機：
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt

以下命令所寫的 python，請換成上一步用的虛擬環境 Python
（Windows：.\.venv\Scripts\python.exe；macOS／Linux：.venv/bin/python）。
套件版本以原網站驗收所用的 Python 套件版本為主。若 Mac 匯入 xgboost
時出現 libomp 缺失，請先安裝 OpenMP 函式庫（如使用 Homebrew：brew install libomp）。

【只想看網站，不必重訓】
  python run_project.py site
瀏覽器開啟 http://127.0.0.1:8502，終端機按 Ctrl+C 可關閉。
已內附原先通過核對的 model.json、residual.ubj 及近期相似成交表。
此為 2026 年 12 月估價的報告展示版本，只在自己的電腦上啟動。
若埠號已被使用，可在 site 後加上 --port 8503。

【第三章：歷史模型比較】
  python run_project.py history
五個模型依原研究程式跑完 10／11 特徵固定切分與兩輪滾動評估。隨機
森林及 XGBoost 會重新測試候選超參數，運算時間較長。可先用下式試跑：
  python run_project.py history --model ols

若想沿用報告中的超參數、直接重新訓練與評估，不必重做參數搜尋：
  python run_project.py history --fixed-params
兩種模式分別將績效、超參數、逐筆預測及報告 MAE 對照存入
outputs/historical/ 或 outputs/historical_fixed_params/。不同套件版本、
作業系統及數值運算環境可能導致結果有差異；evidence/ 的參照不會覆寫。

【第四章：2026 年更新回測與區間】
若只想確認報告採用的原網站模型，不必重訓，可先執行：
  python run_project.py verify-site
程式會用內附模型對 187 筆校準與 25 筆後期交易重新預測，驗算 MAE、
半寬與涵蓋筆數。此命令驗證的是近期資料擴充組，不重新擬合歷史資料組。

  python run_project.py website-eval
使用 Ridge＋XGBoost 殘差模型比較兩組訓練資料，並重新校準及檢驗區間。
新結果放在 outputs/website/。evidence/ 留存報告所據的回測及區間輸出。
模型重新擬合的數字若有差異，請與同資料、同設定的報告數字分開呈現。

只有需要重新匯出網站模型時才執行：
  python run_project.py export
保留原專案的一致性檢查：不符原報告數值時停止匯出，不覆寫已附的模型。

【程式與資料】
historical/ 是第三章的五個獨立模型；website/ 是第四章的混合模型、
回測、校準及網站程式。兩個 xgb_model.py 用途不同，請保留各自位置。
data/ 提供內政部實價登錄整理後的建模欄位與 2026 年發布批次索引。
本包從清理後資料開始，不包含原始資料的地址、交易備註或其他建模未用欄位。
資料來源：內政部不動產成交案件實際資訊資料供應系統
https://plvr.land.moi.gov.tw/DownloadOpenData
