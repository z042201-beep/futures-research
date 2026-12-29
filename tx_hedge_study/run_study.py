"""執行全部比較，輸出 CSV、JSON 與圖表到 output/。"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import hedge as H

OUT = Path(__file__).resolve().parent / "output"
PERIODS = {"全期": (H.START, H.END), "2021-2024": (H.START, H.SPLIT), "2025-2026/09": ("2025-01-01", H.END)}
COLORS = {"不避險": "#8a8f98", "固定避險 50%": "#3b82c4", "固定避險 100%": "#1f4e79", "依分級避險": "#d9822b"}


def table(sims, fut):
    rows = []
    for p, (a, b) in PERIODS.items():
        for name, s in sims.items():
            x = s.loc[a:b]
            rows.append({"period": p, "variant": name, **H.perf(x["ret"], fut["fwd"]),
                         "avg_hedge": x["hedge"].mean(), "fut_cost_ann": x["fut_cost"].mean() * 252,
                         "max_margin_use": x["margin_use"].max()})
    return pd.DataFrame(rows)


def run_all(stock, beta, fut, base=H.HedgeConfig()):
    return {k: H.simulate_hedge(stock, beta, fut, replace(base, ratio=v)) for k, v in H.VARIANTS.items()}


def contest(fut, at_close=False):
    """初賽實際淨值疊加假設的期貨避險。避險在每日開盤依當日下單後的持股調整。

    at_close=True 時改在當日收盤才調整，作為較保守的對照。
    """
    nav = pd.read_csv(H.DATA / "contest_nav.csv", index_col=0, parse_dates=["date"])
    hold = pd.read_csv(H.DATA / "contest_holdings.csv", dtype={"code": str}, parse_dates=["date"])
    close = pd.read_csv(H.DATA / "contest_close.csv", index_col=0, parse_dates=True)
    w = hold.pivot(index="date", columns="code", values="weight").fillna(0.0)
    beta = H.portfolio_beta(w, H.stock_betas(close, fut["ret"]))
    stock_r = nav["nav_end"] / nav["nav_start"] - 1
    out = pd.DataFrame({"level": nav["level"], "beta": beta, "stock_w": w.sum(axis=1)})
    for name, ratio in H.VARIANTS.items():
        cfg = H.HedgeConfig(ratio=ratio)
        v, n, rets = cfg.capital, 0, []
        for t in nav.index:
            i = fut.index.get_loc(t)
            f, pf = fut.iloc[i], fut.iloc[i - 1]
            if at_close:
                pnl, px = -n * pf["price"] * f["ret"] * cfg.mult, f["price"]
            else:
                pnl, px = -n * (f["prev_open"] - pf["price"]) * cfg.mult, f["open"]
            unit = px * cfg.mult
            target = ratio[int(nav.at[t, "level"])] * beta[t] * cfg.stock_share
            want = int(round(target * v / unit))
            if f["roll"]:
                traded, new_n = n + want, want
            elif want == 0 or n == 0 or abs(want - n) * unit > cfg.band * v:
                traded, new_n = abs(want - n), want
            else:
                traded, new_n = 0, n
            n = new_n
            pnl += -n * (f["price"] - px) * cfg.mult - cfg.cost(traded, px)
            r = cfg.stock_share * stock_r[t] + pnl / v
            v *= 1 + r
            rets.append(r)
        out[name] = rets
    out["actual"] = stock_r
    out["tx"] = fut["ret"].reindex(out.index)
    return out


def stress_windows(fwd, fut, years=(2022, 2024, 2025, 2026)):
    """各年台指期做多的最大一段回撤（高點收盤到低點收盤）。"""
    nxt = fut.index.to_series().shift(-1)
    out = {}
    for y in years:
        nav = (1 + fwd.loc[str(y)]).cumprod()
        dd = nav / nav.cummax() - 1
        trough = dd.idxmin()
        peak = nav.loc[:trough].idxmax()
        rows = nav.loc[peak:trough].index[1:]
        out[f"{nxt[peak]:%Y/%m/%d}-{nxt[trough]:%m/%d}"] = rows
    return out


def charts(sims, fut, live):
    plt.rcParams.update({"font.sans-serif": ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "DejaVu Sans"], "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for k, s in sims.items():
        nav = (1 + s["ret"]).cumprod()
        a1.plot(nav, label=k, color=COLORS[k], lw=1.6)
        a2.plot(100 * (nav / nav.cummax() - 1), color=COLORS[k], lw=1.2)
    a1.axvline(pd.Timestamp("2025-01-01"), color="#999", ls="--", lw=0.8)
    a1.set_ylabel("淨值（起始 = 1）"); a1.legend(frameon=False, ncol=2); a1.grid(alpha=0.25)
    a2.set_ylabel("回撤（%）"); a2.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(OUT / "nav_drawdown.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(live) + 1)
    for k in sims:
        ax.plot(x, 100 * np.r_[0, (1 + live[k]).cumprod() - 1], label=k, color=COLORS[k], lw=1.8,
                ls="--" if k == "依分級避險" else "-")
    ax.axhline(0, color="#999", lw=0.8)
    ticks = [0, 4, 8, 12, 16, 20, 24]
    ax.set_xticks(ticks, ["起始"] + [live.index[i - 1].strftime("%m/%d") for i in ticks[1:]])
    ax.set_ylabel("累積報酬（%）"); ax.legend(frameon=False, ncol=2); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(OUT / "contest.png", dpi=160); plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    close, vwap, mask = H.read_panel("close"), H.read_panel("vwap"), H.read_panel("mask").astype(bool)
    core, core_l5, levels, fut = H.read_panel("core"), H.read_panel("core_l5"), H.load_levels(), H.load_futures()
    close = close.where(close > 0)

    # 1. 對帳：原回測（均價成交）扣成本前後
    orig, _ = H.simulate_stocks(core, core_l5, vwap, levels)
    bench = (vwap.shift(-1) / vwap - 1).where(mask).mean(axis=1).reindex(orig.index)
    rec = []
    for p, (a, b) in PERIODS.items():
        g, n, bm = (H.perf(s.loc[a:b]) for s in (orig["gross"], orig["net"], bench))
        rec.append({"period": p, "gross": g["ann"], "net": n["ann"], "bench": bm["ann"],
                    "gross_sharpe": g["sharpe"], "gross_mdd": g["mdd"],
                    "gross_excess": g["ann"] - bm["ann"], "net_excess": n["ann"] - bm["ann"],
                    "net_sharpe": n["sharpe"], "net_mdd": n["mdd"],
                    "turnover": orig["turnover"].loc[a:b].mean() * 252})

    # 2. 主結果：兩腳都在收盤成交
    stock, w = H.simulate_stocks(core, core_l5, close, levels)
    assert fut["fwd"].reindex(stock.index).notna().all()
    assert (fut.index.to_series().shift(-1).reindex(stock.index).values
            == close.index.to_series().shift(-1).reindex(stock.index).values).all()
    beta = H.portfolio_beta(w, H.stock_betas(close, fut["ret"]))
    sims = run_all(stock, beta, fut)
    main_t = table(sims, fut)
    rets = pd.DataFrame({k: s["ret"] for k, s in sims.items()})
    yearly = (1 + rets.assign(**{"台指期（做多）": fut["fwd"].reindex(rets.index)})).groupby(rets.index.year).prod() - 1

    # 3. 壓力期間：台指期做多的主要回撤
    tx = fut["fwd"].reindex(rets.index)
    st = pd.DataFrame({k: (1 + rets.assign(**{"台指期（做多）": tx}).loc[rows]).prod() - 1
                       for k, rows in stress_windows(tx, fut).items()}).T

    # 分級避險的對照：平均避險比例相同的固定避險，差額即為擇時效果
    same = float(stock["level"].map(H.REGIME).mean())
    fixed = H.simulate_hedge(stock, beta, fut, H.HedgeConfig(ratio=H.flat(same)))
    matched = table({"同比例固定避險": fixed}, fut)
    gap = rets["依分級避險"] - fixed["ret"]
    by_level = []
    for p, (a, b) in PERIODS.items():
        g = pd.DataFrame({"level": stock["level"], "tx": tx}).loc[a:b].groupby("level")["tx"]
        by_level.append(pd.DataFrame({"period": p, "days": g.size(), "tx_mean": g.mean(),
                                      "tx_vol": g.std() * np.sqrt(252)}).reset_index())
    by_level = pd.concat(by_level)

    # 4. 穩健性
    rob = []
    def add(label, s):
        t = table(s, fut); t.insert(0, "case", label); rob.append(t)
    add("基準設定", sims)
    for win in (60, 250):
        add(f"beta 視窗 {win} 日", run_all(stock, H.portfolio_beta(w, H.stock_betas(close, fut["ret"], win)), fut))
    add("beta 不收縮", run_all(stock, H.portfolio_beta(w, H.stock_betas(close, fut["ret"], shrink=1.0)), fut))
    add("期貨滑價 6 點", run_all(stock, beta, fut, H.HedgeConfig(slip=6.0)))
    add("股票手續費 6 折", run_all(H.simulate_stocks(core, core_l5, close, levels, cost_mult=(0.001425 * 1.2 + 0.003) / 0.00585)[0], beta, fut))
    s12, w12 = H.simulate_stocks(H.read_panel("core12"), H.read_panel("core12_l5"), close, levels)
    add("改用 12 個月動能", run_all(s12, H.portfolio_beta(w12, H.stock_betas(close, fut["ret"])), fut))
    rob = pd.concat(rob)

    live = contest(fut)
    info = {
        "turnover": stock["turnover"].mean() * 252, "turnover12": s12["turnover"].mean() * 252,
        "beta_mean": beta.mean(), "beta_min": beta.min(), "beta_max": beta.max(),
        "rolls": int(fut.loc[H.START:H.END, "roll"].sum()),
        "tx_ann": {p: H.perf(fut["fwd"].reindex(stock.loc[a:b].index)) for p, (a, b) in PERIODS.items()},
        "level_share": stock["level"].value_counts(normalize=True).sort_index().to_dict(),
        "contest": {k: float((1 + live[k]).prod() - 1) for k in [*H.VARIANTS, "actual", "tx"]},
        "contest_mdd": {k: H.perf(live[k])["mdd"] for k in H.VARIANTS},
        "contest_beta": live["beta"].mean(),
        "contracts_mean": sims["固定避險 100%"]["contracts"].mean(),
        "worst_fut_day": sims["固定避險 100%"]["fut_pnl"].min(),
    }
    # 保證金壓力：20% 現金緩衝下，空單連續虧損的最大幅度
    fp = sims["固定避險 100%"]["fut_pnl"]
    info["worst_fut_10d"] = fp.rolling(10).sum().min()
    info["worst_fut_20d"] = fp.rolling(20).sum().min()
    info["worst_fut_10d_end"] = str(fp.rolling(10).sum().idxmin().date())
    info["days"] = len(stock)
    info["stock_cost_ann"] = orig["cost"].mean() * 252
    info["close_stock_ann"] = H.perf(stock["net"])["ann"]
    info["matched_ratio"] = same
    info["timing"] = {p: {"diff": gap.loc[a:b].mean() * 252,
                          "t": gap.loc[a:b].mean() / gap.loc[a:b].std() * np.sqrt(len(gap.loc[a:b]))}
                      for p, (a, b) in PERIODS.items()}
    info["contracts_range"] = [int(sims["固定避險 100%"]["contracts"].min()), int(sims["固定避險 100%"]["contracts"].max())]
    info["level_changes_ann"] = (stock["level"].diff().iloc[1:] != 0).mean() * 252
    info["mdd_window"] = {}
    for k in rets:
        nav = (1 + rets[k]).cumprod()
        tr = (nav / nav.cummax() - 1).idxmin()
        info["mdd_window"][k] = [str(nav.loc[:tr].idxmax().date()), str(tr.date())]
    late = contest(fut, at_close=True)
    info["contest_at_close"] = {k: float((1 + late[k]).prod() - 1) for k in H.VARIANTS}
    info["contest_realized"] = H.perf(live["actual"], live["tx"])

    for name, df in {"reconcile": pd.DataFrame(rec), "main": main_t, "robust": rob,
                     "matched": matched, "by_level": by_level}.items():
        df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    for name, df in {"yearly": yearly, "stress": st, "contest": live, "daily": rets}.items():
        df.to_csv(OUT / f"{name}.csv", encoding="utf-8-sig")
    (OUT / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    charts(sims, fut, live)

    print(pd.DataFrame(rec).round(3).to_string())
    print(main_t.round(3).to_string())
    print(yearly.round(3).to_string()); print(st.round(3).to_string())
    print(matched.round(3).to_string()); print(by_level.round(5).to_string())
    print(rob.pivot_table(index=["case", "variant"], columns="period", values=["ann", "sharpe", "mdd"], sort=False).round(3).to_string())
    print(json.dumps(info, ensure_ascii=False, indent=1, default=float))
    print(live.round(3).to_string())


if __name__ == "__main__":
    main()
