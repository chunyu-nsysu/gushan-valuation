// 瀏覽器版估價：與 website/gushan_site_v2/inference.py 的 predict()、get_comparables() 同一邏輯。
(function (root) {
  "use strict";
  const f32 = Math.fround;

  function featureRows(values, p, standardize) {
    const num = p.numeric.map((k, i) => {
      const v = Number(values[k]);
      return Number.isFinite(v) ? v : p.median[i];
    });
    const out = standardize ? num.map((v, i) => (v - p.mean[i]) / p.scale[i]) : num;
    for (const [col, cats] of Object.entries(p.categories)) {
      const raw = values[col] == null ? "未知" : String(values[col]);
      for (const c of cats) out.push(raw === c ? 1 : 0);
    }
    return out;
  }

  function treePredict(x, booster) {
    const xs = x.map(f32);
    let sum = f32(booster.base_score);
    for (const [left, right, feat, cond, defLeft] of booster.trees) {
      let n = 0;
      while (left[n] !== -1) {
        const v = xs[feat[n]];
        if (Number.isNaN(v)) n = defLeft[n] ? left[n] : right[n];
        else n = v < f32(cond[n]) ? left[n] : right[n];
      }
      sum = f32(sum + f32(cond[n]));
    }
    return sum;
  }

  function predict(values, cfg, booster) {
    const r = featureRows(values, cfg.ridge, true);
    let ridge = 0;
    for (let i = 0; i < r.length; i++) ridge += r[i] * cfg.ridge.coef[i];
    ridge += cfg.ridge.intercept;
    return ridge + treePredict(featureRows(values, cfg.tree, false), booster);
  }

  // numpy.round：放大後四捨六入五成雙
  function npRound(x, d) {
    const s = Math.pow(10, d), y = x * s, fl = Math.floor(y), diff = y - fl;
    let r;
    if (diff > 0.5) r = fl + 1;
    else if (diff < 0.5) r = fl;
    else r = fl % 2 === 0 ? fl : fl + 1;
    return r / s;
  }

  function parseComparables(text) {
    const lines = text.replace(/^﻿/, "").trim().split(/\r?\n/);
    const head = lines[0].split(",");
    const numeric = new Set(["building_area_ping", "age_years", "floor", "parking_count", "unit_price"]);
    return lines.slice(1).map((line, idx) => {
      const cells = line.split(","), row = { _i: idx };
      head.forEach((h, i) => {
        const c = cells[i];
        row[h] = numeric.has(h) ? (c === "" || c == null ? NaN : Number(c)) : c;
      });
      return row;
    });
  }

  function getComparables(rows, values) {
    const area = values.building_area_ping, age = values.age_years, tf = values.floor;
    const cand = rows.filter(r => r.building_type === values.building_type &&
      r.building_area_ping >= 0.7 * area && r.building_area_ping <= 1.3 * area &&
      Math.abs(r.age_years - age) <= 12 && r.parking_count === values.parking_count)
      .map(r => {
        let fd = Math.abs(r.floor - tf);
        if (Number.isNaN(fd)) fd = 10;
        fd = Math.min(fd, 10);
        return Object.assign({}, r, {
          score: Math.abs(Math.log(r.building_area_ping / area)) * 3 + Math.abs(r.age_years - age) / 12 + fd / 16
        });
      });
    const order = (a, b) => (a.score - b.score) ||
      (a.transaction_date < b.transaction_date ? 1 : a.transaction_date > b.transaction_date ? -1 : 0) ||
      (a._i - b._i);
    const same = cand.filter(r => r.road_name === values.road_name).sort(order);
    if (same.length >= 3) return ["同路名相似成交", same.slice(0, 5)];
    const others = cand.filter(r => r.road_name !== values.road_name).sort(order);
    return ["同路名不足，補列鼓山區其他路名", same.concat(others).slice(0, 5)];
  }

  const api = { predict, getComparables, parseComparables, npRound };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.GushanModel = api;
})(this);
