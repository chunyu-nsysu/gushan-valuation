# -*- coding: utf-8 -*-
"""2026 年 12 月鼓山住宅估價｜本機預覽"""
from pathlib import Path
import sys
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import numpy as np
import pandas as pd
import streamlit as st
from inference import load_preview, predict, get_comparables

st.set_page_config(page_title="鼓山住宅估價｜2026 年 12 月", page_icon="🏠", layout="centered")
model = st.cache_resource(load_preview)
if not (APP_DIR/"model.json").is_file() or not (APP_DIR/"residual.ubj").is_file() or not (APP_DIR/"recent_comparables.csv").is_file():
    st.title("鼓山住宅估價")
    st.info("請先在之前用來跑回測的 Spyder 執行 export_b_model.py，再重新載入本頁。")
    st.stop()
cfg, booster, comps = model()
roads = sorted(cfg["roads"])
default = roads.index("美術東四路") if "美術東四路" in roads else 0

st.caption("高雄市鼓山區住宅估價專題　／　B 版預覽")
st.title("鼓山住宅估價")
st.write("以 **2026 年 12 月**為估價時間，輸入房屋條件，查看單價、總價參考區間與近期相似成交。")
st.info(f"實價資料更新至 **{cfg['release_cutoff']}** 發布批次；模型口徑下最新成交日 **{cfg['latest_eligible']}**。"
        " 12 月估價是以已知資料推估，不是 12 月已成交行情，也不是正式鑑價。")

with st.form("estimate"):
    st.subheader("房屋條件")
    a,b = st.columns(2)
    road = a.selectbox("道路",roads,index=default,key="road")
    kind = b.selectbox("建物型態",["住宅大樓","華廈","公寓"],key="kind")
    a,b = st.columns(2)
    area = a.number_input("建物移轉總坪數",min_value=.01,value=45.,step=.5,key="area",
                          help="使用申報整筆移轉坪數，不另扣車位面積。")
    age = b.number_input("2026 年 12 月的屋齡（年）",min_value=0.,value=10.,step=.5,key="age")
    a,b = st.columns(2)
    floor = a.number_input("所在樓層",min_value=-10,value=5,key="floor")
    floors = b.number_input("總樓層數",min_value=1,value=15,key="floors")
    a,b,c,e = st.columns(4)
    bed = a.number_input("房數",min_value=0,value=3,key="bed")
    live = b.number_input("廳數",min_value=0,value=2,key="live")
    bath = c.number_input("衛浴數",min_value=0,value=2,key="bath")
    parking = e.number_input("車位數",min_value=0,value=1,key="parking")
    submitted = st.form_submit_button("查看估價與相似成交",type="primary")

if submitted:
    values = dict(road_name=road,building_type=kind,building_area_ping=area,age_years=age,
                  floor=floor,total_floors=floors,bedrooms=bed,living_rooms=live,bathrooms=bath,
                  parking_count=parking,trade_time=2026+11/12)
    support = cfg["roads"][road].get(kind,0)
    names = dict(building_area_ping="建物移轉總坪數",age_years="屋齡",floor="所在樓層",
                 total_floors="總樓層數",bedrooms="房數",living_rooms="廳數",bathrooms="衛浴數",parking_count="車位數")
    outside = [names[k] for k,(lo,hi) in cfg["ranges"].items() if not lo<=values[k]<=hi]
    if floor == 0 or floor > floors:
        st.error("請核對所在樓層：不可為 0，也不可超過總樓層數。")
    elif outside or support < 5:
        msg = ("、".join(outside)+"超出訓練資料範圍。") if outside else ""
        if support < 5:
            msg += f"「{road}・{kind}」在訓練期只有 {support} 筆。"
        st.warning("參考資料不足，先不顯示價格。" + msg)
    else:
        point = float(predict(pd.DataFrame([values]),cfg,booster)[0])
        if point <= 0 or not np.isfinite(point):
            st.warning("模型未能產出有效估價。")
        else:
            lo,hi=max(0,point-cfg["radius"]),point+cfg["radius"]
            st.subheader("估價結果")
            st.metric("整筆總價參考區間（含車位）",f"{lo*area:,.0f}–{hi*area:,.0f} 萬元")
            a,b = st.columns(2)
            a.metric("每坪參考區間",f"{lo:.2f}–{hi:.2f} 萬元／坪")
            b.metric("每坪模型估價",f"{point:.2f} 萬元／坪")
            st.caption(f"單價上下限 × {area:g} 坪＝整筆總價區間，不另加車位價。"
                       f" 同路名、同建物型態的訓練樣本：{support} 筆。")
            st.warning(f"區間半寬 ±{cfg['radius']:.2f} 萬元／坪。10 月起的後期初檢僅 {cfg['late_n']} 筆，"
                       f"{cfg['late_hits']} 筆涵蓋（{cfg['late_hits']/cfg['late_n']:.0%}）；不代表已驗證達 80%。")
        st.subheader("近期相似成交")
        label, nearby = get_comparables(comps,values)
        if nearby.empty:
            st.info("沒有找到符合條件的近期案例。")
        else:
            same_n = int(nearby.road_name.eq(road).sum())
            if same_n >= 3:
                st.caption(f"同路名 {same_n} 筆。")
            else:
                st.caption(f"同路名相似成交只有 {same_n} 筆；下表共 {len(nearby)} 筆，"
                           "若有其他路名，僅供區內比較，不視為同一路段行情。")
            shown = pd.DataFrame({
                "成交月":nearby.transaction_date.dt.strftime("%Y-%m"),
                "道路":nearby.road_name,
                "建物型態":nearby.building_type,
                "坪數":nearby.building_area_ping.round(1),
                "屋齡":nearby.age_years.round(1),
                "車位":nearby.parking_count.astype(int),
                "每坪單價":nearby.unit_price.round(2),
                "整筆總價":(nearby.unit_price*nearby.building_area_ping).round(0).astype(int),
            })
            st.dataframe(shown,hide_index=True)
            st.caption("單價：萬元／坪；總價：萬元。候選須為同型態、同車位數、坪數差在 30% 內、屋齡差不超過 12 年。"
                       "先列同路名，再按條件相似程度排序。這些案例不會事後改動模型估值。")

with st.expander("這個區間怎麼來的？"):
    st.write("B 版是 11 特徵 Ridge＋XGBoost 殘差模型，用 2024–2025 年和早期已公開的 2026 年成交，共 2,883 筆訓練。")
    st.write("7–9 月的 187 筆用於校準區間，10 月起的 25 筆只作後期初檢，平均區間寬 8.92 萬元／坪。"
             " 近期成交只作對照，尚未併回重訓。")
    st.write("資料來源：[內政部不動產成交案件實際資訊資料供應系統](https://plvr.land.moi.gov.tw/DownloadOpenData)。")
