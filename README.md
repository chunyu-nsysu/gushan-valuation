# 鼓山住宅估價｜第八組

高雄市鼓山區住宅估價專題。以 2026 年 12 月為估價時間，輸入房屋條件，查看每坪與整筆總價參考區間，以及近期相似成交。

**網站：<https://chunyu-nsysu.github.io/gushan-valuation/>**

估價僅供課程專題展示，不是正式鑑價。

## Repo 內容

| 資料夾 | 內容 |
|---|---|
| `docs/` | 公開網站（GitHub Pages）。在瀏覽器內直接執行已凍結的 B 版模型（11 特徵 Ridge＋XGBoost 殘差），不需要伺服器，輸入資料不會上傳。 |
| `gushan_repro/` | 原始可重跑程式包：第三章歷史模型比較、第四章 2026 年回測與區間、Streamlit 版網站。操作方式見 [`gushan_repro/README.txt`](gushan_repro/README.txt)。 |
| `site_tools/` | 把 Streamlit 版模型轉成網頁版的工具，以及網頁版與 Python 版的一致性核對腳本。 |

## 網頁版與原 Streamlit 版的關係

`docs/` 的估價邏輯是 `gushan_repro/website/gushan_site_v2/inference.py` 的 JavaScript 移植：

- `model.json`：與原版相同的設定檔（Ridge 係數、類別、範圍、區間半寬）。
- `residual.json`：由原 `residual.ubj` 匯出的 1,000 棵 XGBoost 樹。
- `recent_comparables.csv`：與原版相同的近期相似成交表。

交付前以 652 筆 2026 年成交與 3,000 組隨機條件比對，網頁版與 Python 版的估價最大差距為 2.8×10⁻¹⁴ 萬元／坪，3,000 組相似成交清單完全相同。

重新產生與核對（需先依 `gushan_repro/requirements.txt` 安裝套件，並另備 Node.js）：

```bash
python site_tools/export_js.py gushan_repro/website/gushan_site_v2 docs
cp gushan_repro/website/gushan_site_v2/recent_comparables.csv docs/
python site_tools/make_cases.py gushan_repro cases.json
node site_tools/check.js docs cases.json
```

## 在自己電腦跑原本的 Streamlit 版

```bash
cd gushan_repro
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_project.py site
```

## 資料來源

[內政部不動產成交案件實際資訊資料供應系統](https://plvr.land.moi.gov.tw/DownloadOpenData)。本 repo 從清理後的建模欄位開始，不含原始資料的地址、交易備註或其他建模未用欄位。
