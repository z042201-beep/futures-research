"""多台積電期貨（CDF）／空台指期（TX）：盤中與隔夜相對報酬。

原始規則（看結果前寫定）：
- 2021-2025 年，日盤近月合約，每日開盤做多 CDF、放空 TX，收盤平倉。
- 對沖比例 = 過去 60 日盤中報酬的迴歸 beta（只用前一日以前）。
- 報酬 = r_cdf - beta * r_tx，以多方名目金額為分母。

本版修正與延伸（交易規則不變）：
1. 隔夜與收盤到收盤報酬一律用同一合約計算。
2. 除息日把 CDF 的現金股利權益數調整加回買方報酬。
3. 近月合約直接取當日有成交的最近月份，涵蓋結算日順延。
4. 成本改以當時的最小跳動單位估計。
5. 用 2026 年資料檢查 2024-2025 年觀察到的隔夜現象。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "output"
API = "https://api.finmindtrade.com/api/v4/data"
START, END = "2021-01-01", "2026-12-28"
PERIODS = {"2021-2023": ("2021", "2023"), "2024-2025": ("2024", "2025"),
           "2021-2025": ("2021", "2025"), "2026": ("2026", "2026")}
TAX = 0.00002  # 期交稅，每邊十萬分之二


def fetch(dataset, data_id, start, end):
    body = requests.get(API, params={"dataset": dataset, "data_id": data_id,
                                     "start_date": start, "end_date": end}, timeout=90).json()
    if body.get("status") != 200:
        raise RuntimeError(body.get("msg"))
    return pd.DataFrame(body["data"])


def load_futures(fid):
    path = DATA / f"{fid}.csv"
    if not path.exists():
        frames = []
        for y in range(2021, 2027):
            frames.append(fetch("TaiwanFuturesDaily", fid, f"{y}-01-01", min(f"{y}-12-31", END)))
            time.sleep(1)
        d = pd.concat(frames, ignore_index=True)
        d = d[(d.trading_session == "position") & d.contract_date.astype(str).str.fullmatch(r"\d{6}")]
        d[["date", "contract_date", "open", "close", "volume"]].to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["date"], dtype={"contract_date": str})


def load_dividends():
    path = DATA / "div_2330.csv"
    if not path.exists():
        d = fetch("TaiwanStockDividendResult", "2330", START, END)
        d[["date", "stock_and_cache_dividend", "stock_or_cache_dividend"]].to_csv(path, index=False)
    d = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    assert (d.stock_or_cache_dividend == "息").all()
    return d.stock_and_cache_dividend


def near_month(d):
    d = d[(d.open > 0) & (d.close > 0)].sort_values(["contract_date", "date"]).copy()
    d["prev_close"] = d.groupby("contract_date").close.shift()
    d["prev_date"] = d.groupby("contract_date").date.shift()
    n = d.sort_values(["date", "contract_date"]).groupby("date").first()
    cal_prev = n.index.to_series().shift()
    assert (n.prev_date.iloc[1:] == cal_prev.iloc[1:]).all()
    n["naive_prev"] = n.close.shift()
    n["rolled"] = n.contract_date.ne(n.contract_date.shift()) & cal_prev.notna()
    return n


def rolling_beta(y, x, w=60):
    return y.shift().rolling(w).cov(x.shift()) / x.shift().rolling(w).var()


def cdf_tick(price: pd.Series) -> pd.Series:
    """股票期貨最小跳動單位；2026-07-06 起 1 元級距上限由 1,000 元提高到 2,500 元。

    只涵蓋 50 元以上的級距，適用於本樣本期間的台積電。
    """
    assert (price >= 50).all()
    cap = np.where(price.index < "2026-07-06", 1000, 2500)
    t = np.select([price < 100, price < 500, price < cap], [0.1, 0.5, 1.0], 5.0)
    return pd.Series(t, index=price.index)


def build():
    tx, cdf = near_month(load_futures("TX")), near_month(load_futures("CDF"))
    assert tx.index.equals(cdf.index) and (tx.contract_date == cdf.contract_date).all()
    div = load_dividends().reindex(tx.index).fillna(0.0)
    m = pd.DataFrame({"contract": tx.contract_date, "rolled": tx.rolled, "div": div,
                      "open_cdf": cdf.open, "open_tx": tx.open})
    m["id_tx"] = tx.close / tx.open - 1
    m["id_cdf"] = cdf.close / cdf.open - 1
    m["on_tx"] = tx.open / tx.prev_close - 1
    m["on_cdf_raw"] = cdf.open / cdf.prev_close - 1
    m["on_cdf"] = (cdf.open + div) / cdf.prev_close - 1
    m["cc_tx"] = tx.close / tx.prev_close - 1
    m["cc_cdf"] = (cdf.close + div) / cdf.prev_close - 1
    b = m["beta"] = rolling_beta(m.id_cdf, m.id_tx)
    m["intraday"] = m.id_cdf - b * m.id_tx
    m["overnight"] = m.on_cdf - b * m.on_tx
    m["close_close"] = m.cc_cdf - b * m.cc_tx
    m["overnight_orig"] = (cdf.open / cdf.naive_prev - 1) - b * (tx.open / tx.naive_prev - 1)
    m["overnight_same"] = m.on_cdf_raw - b * m.on_tx
    m["overnight_onbeta"] = m.on_cdf - rolling_beta(m.on_cdf, m.on_tx) * m.on_tx
    m["overnight_h1"] = m.on_cdf - m.on_tx
    m["tick_cdf"] = cdf_tick(cdf.open) / cdf.open
    # 每腳每邊付半跳（來回一跳）＋期交稅，不含手續費
    m["cost"] = m.tick_cdf + 2 * TAX + b * (1 / tx.open + 2 * TAX)
    m["intraday_net"] = m.intraday - m.cost
    return m


def stats(r):
    r = r.dropna()
    se = r.std() / np.sqrt(len(r))
    return {"days": len(r), "mean_bp": r.mean() * 1e4, "t": r.mean() / se,
            "lo_bp": (r.mean() - 1.96 * se) * 1e4, "hi_bp": (r.mean() + 1.96 * se) * 1e4,
            "median_bp": r.median() * 1e4, "sd_bp": r.std() * 1e4}


def main():
    DATA.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    m = build()
    cols = ["intraday", "overnight", "close_close", "overnight_orig", "overnight_same",
            "overnight_onbeta", "overnight_h1", "intraday_net"]
    tab = pd.DataFrame([{"series": c, "period": p, **stats(m[c].loc[a:b])}
                        for c in cols for p, (a, b) in PERIODS.items()])
    yearly = pd.DataFrame([{"year": y, "series": c, **stats(g[c])}
                           for y, g in m.groupby(m.index.year) for c in ("intraday", "overnight")])
    s = m.loc["2021":"2025"]
    v = s.dropna(subset=["beta"])
    info = {
        "end": str(m.index[-1].date()), "days_2021_2025": len(s),
        "corr": s.id_cdf.corr(s.id_tx), "beta_full": np.polyfit(s.id_tx, s.id_cdf, 1)[0],
        "tx_id_bp": s.id_tx.mean() * 1e4,
        "h_grid": {str(h): stats(s.id_cdf - h * s.id_tx) for h in (0, 0.5, 1.0, 1.5)},
        "tick_bp": s.tick_cdf.mean() * 1e4, "tick_bp_2025": s.tick_cdf.loc["2025"].mean() * 1e4,
        "cost_bp": v.cost.mean() * 1e4,
        "div_events": int((v["div"] > 0).sum()),
        "div_yield_bp": ((v.on_cdf - v.on_cdf_raw)[v["div"] > 0]).mean() * 1e4,
        "exdiv_raw_bp": v.overnight_same[v["div"] > 0].mean() * 1e4,
        "exdiv_adj_bp": v.overnight[v["div"] > 0].mean() * 1e4,
        "roll_gap_bp": (v.overnight_orig - v.overnight_same)[v.rolled].mean() * 1e4,
        "rolls": int(v.rolled.sum()),
        "neg_months_2026": int((m.overnight.loc["2026"].resample("ME").mean() < 0).sum()),
    }
    m.to_csv(OUT / "daily.csv")
    tab.to_csv(OUT / "summary.csv", index=False)
    yearly.to_csv(OUT / "yearly.csv", index=False)
    (OUT / "info.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(tab.round(2).to_string()); print(yearly.round(2).to_string()); print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
