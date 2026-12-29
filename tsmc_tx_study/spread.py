"""台積電期貨與台指期的 beta 避險價差。規則見 研究設計_價差.md。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import study as S

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
ENTRY, STOP, HOLD, WIN = 2.0, 4.0, 20, 60
PERIODS = {"樣本內": ("2021-01-01", "2023-12-31"), "樣本外": ("2024-01-01", "2026-12-31"),
           "全期": ("2021-01-01", "2026-12-31")}


def prepare():
    tx, cdf = S.near_month(S.load_futures("TX")), S.near_month(S.load_futures("CDF"))
    assert tx.index.equals(cdf.index) and (tx.contract_date == cdf.contract_date).all()
    div = S.load_dividends().reindex(tx.index).fillna(0.0)
    m = pd.DataFrame({
        "rolled": tx.rolled, "close_cdf": cdf.close, "close_tx": tx.close,
        "cc_cdf": (cdf.close + div) / cdf.prev_close - 1,
        "cc_tx": tx.close / tx.prev_close - 1,
    })
    m["beta"] = S.rolling_beta(m.cc_cdf, m.cc_tx)
    m["resid"] = m.cc_cdf - m.beta * m.cc_tx
    m = m.dropna(subset=["beta", "resid"]).copy()
    m["spread"] = m.resid.cumsum()
    mu = m.spread.rolling(WIN).mean()
    sd = m.spread.rolling(WIN).std()
    m["z"] = (m.spread - mu) / sd
    tick = S.cdf_tick(cdf.close) / cdf.close
    m["cost_side"] = 0.5 * tick + S.TAX + m.beta * (0.5 / tx.close + S.TAX)
    return m.dropna(subset=["z"])


def simulate(m, entry=ENTRY):
    z, resid, cost = m.z.to_numpy(), m.resid.to_numpy(), m.cost_side.to_numpy()
    # 舊合約最後交易日：下一列才換成新近月
    last_old = np.r_[m.rolled.to_numpy()[1:], False]
    n = len(m)
    pos = np.zeros(n)
    gross = np.zeros(n)
    net = np.zeros(n)
    trades = []
    p = 0
    held = 0
    cool = False
    entry_i = None

    def close_trade(i, reason):
        nonlocal p, held, entry_i, cool
        net[i] -= cost[i]
        trades.append({"entry": m.index[entry_i], "exit": m.index[i], "side": p,
                       "days": held, "reason": reason,
                       "gross": float(gross[entry_i:i + 1].sum()),
                       "net": float((gross[entry_i:i + 1] + net[entry_i:i + 1]).sum())})
        if reason == "停損":
            cool = True
        p, held, entry_i = 0, 0, None

    for i in range(n):
        # 今日收盤：先結算持倉損益，再依昨日訊號調整部位
        if p != 0:
            gross[i] = p * resid[i]
            held += 1
        sig = z[i - 1] if i else np.nan
        if p != 0 and np.isfinite(sig):
            if (p == 1 and sig >= 0) or (p == -1 and sig <= 0):
                close_trade(i, "回到均線")
            elif abs(sig) >= STOP:
                close_trade(i, "停損")
            elif held >= HOLD:
                close_trade(i, "到期")
        if i == n - 1 and p != 0:
            close_trade(i, "期末平倉")
        if cool and np.isfinite(z[i]) and abs(z[i]) < entry:
            cool = False
        if p == 0 and not cool and i < n - 1 and np.isfinite(sig) and abs(sig) >= entry:
            p = -1 if sig > 0 else 1
            entry_i = i
            held = 0
            net[i] -= cost[i]
        if p != 0 and last_old[i]:
            net[i] -= 2 * cost[i]
        pos[i] = p
    out = m.copy()
    out["pos"] = pos
    out["gross"] = gross
    out["net"] = gross + net
    out["cost"] = -net
    return out, pd.DataFrame(trades)


def half_life(spread):
    s = spread.dropna()
    y, x = s.iloc[1:].to_numpy(), s.iloc[:-1].to_numpy()
    phi = np.polyfit(x, y, 1)[0]
    if not (0 < phi < 1):
        return {"phi": float(phi), "half_life": None}
    return {"phi": float(phi), "half_life": float(-np.log(2) / np.log(phi))}


def perf(daily, trades, a, b):
    r = daily.loc[a:b, "net"]
    g = daily.loc[a:b, "gross"]
    nav = (1 + r).cumprod()
    tr = trades[(trades.exit >= a) & (trades.exit <= b)] if len(trades) else trades
    se = r.std() / np.sqrt(len(r)) if len(r) else np.nan
    return {
        "days": int(len(r)),
        "trades": int(len(tr)),
        "win_rate": float((tr.net > 0).mean()) if len(tr) else None,
        "hold": float(tr.days.mean()) if len(tr) else None,
        "gross_sum": float(g.sum()),
        "net_sum": float(r.sum()),
        "gross_ann": float(g.mean() * 252),
        "net_ann": float(r.mean() * 252),
        "net_t": float(r.mean() / se) if se and se > 0 else None,
        "mdd": float((nav / nav.cummax() - 1).min()) if len(r) else None,
        "cost_sum": float(daily.loc[a:b, "cost"].sum()),
        "exposure": float((daily.loc[a:b, "pos"] != 0).mean()),
        "gross_comp": float((1 + g).prod() - 1),
        "net_comp": float((1 + r).prod() - 1),
    }


def main():
    OUT.mkdir(exist_ok=True)
    m = prepare()
    daily, trades = simulate(m)
    rows = []
    for name, (a, b) in PERIODS.items():
        rows.append({"period": name, "rule": "主規則 z=2", **perf(daily, trades, a, b)})
    robust = []
    for entry in (1.5, 2.5):
        d, tr = simulate(m, entry=entry)
        for name, (a, b) in PERIODS.items():
            robust.append({"period": name, "rule": f"門檻 {entry}", **perf(d, tr, a, b)})
    yearly = []
    for y, g in daily.groupby(daily.index.year):
        tr = trades[trades.exit.dt.year == y] if len(trades) else trades
        yearly.append({"year": int(y), **perf(daily, trades, f"{y}-01-01", f"{y}-12-31")})
    hl = {name: half_life(m.loc[a:b, "spread"]) for name, (a, b) in PERIODS.items()}
    oos = next(r for r in rows if r["period"] == "樣本外")
    info = {
        "start": str(m.index[0].date()), "end": str(m.index[-1].date()),
        "corr": float(m.cc_cdf.corr(m.cc_tx)),
        "beta_mean": float(m.beta.mean()),
        "resid_vol": float(m.resid.std() * np.sqrt(252)),
        "half_life": hl,
        "pass": bool(oos["net_sum"] > 0 and (oos["net_t"] or 0) > 1.96 and oos["trades"] >= 20),
        "main": rows, "robust": robust,
        "reasons": trades.reason.value_counts().to_dict() if len(trades) else {},
    }
    daily.to_csv(OUT / "spread_daily.csv")
    trades.to_csv(OUT / "spread_trades.csv", index=False)
    pd.DataFrame(rows + robust).to_csv(OUT / "spread_summary.csv", index=False)
    pd.DataFrame(yearly).to_csv(OUT / "spread_yearly.csv", index=False)
    (OUT / "spread_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows + robust).round(3).to_string(index=False))
    print(pd.DataFrame(yearly).round(3).to_string(index=False))
    print(json.dumps({k: info[k] for k in ("start", "end", "corr", "beta_mean", "resid_vol", "half_life", "pass", "reasons")},
                     ensure_ascii=False, indent=1))
    if len(trades):
        print(trades.round(4).tail(8).to_string(index=False))


if __name__ == "__main__":
    main()
