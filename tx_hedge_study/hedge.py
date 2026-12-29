"""選股組合＋台指期 beta 避險的回測引擎。

時點：交易日 t 的選股分數與大盤等級只用 t 開盤前的資訊。
股票與期貨都在 t 日收盤成交，第 t 列記錄 t 收盤到 t+1 收盤的損益。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
START, END, SPLIT = "2021-01-01", "2026-09-30", "2024-12-31"

BUY_COST, SELL_COST = 0.001425, 0.004425
NAMES = {1: 25, 2: 24, 3: 22, 4: 20, 5: 20}
CASH = {1: 0.02, 2: 0.035, 3: 0.045, 4: 0.08, 5: 0.06}
EXIT_RANK, TOL, TILT = 40, 0.015, 1.3


def read_panel(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv.gz", index_col=0, parse_dates=True)


def load_levels() -> pd.Series:
    return pd.read_csv(DATA / "levels.csv", index_col=0, parse_dates=True)["level"].astype(int)


# ---------------- 期貨 ----------------

def build_futures(raw: pd.DataFrame) -> pd.DataFrame:
    """每個交易日收盤時持有哪一口合約，以及同一合約的報酬。

    近月合約在最後交易日的前一個交易日收盤換到次月。
    """
    raw = raw.copy()
    raw["contract_date"] = raw["contract_date"].astype(str)
    px = raw.pivot(index="date", columns="contract_date", values="close").sort_index()
    px = px.where(px > 0)
    days = px.index
    expiry = {c: px[c].last_valid_index() for c in px.columns}
    held = []
    for i, d in enumerate(days):
        live = [c for c in sorted(px.columns) if pd.notna(px.at[d, c])]
        # 資料尾端尚未到期的合約，其 last_valid_index 等於資料最後一天
        nxt = days[min(i + 1, len(days) - 1)]
        ok = [c for c in live if expiry[c] > nxt or expiry[c] == days[-1]]
        held.append(ok[0])
    held = pd.Series(held, index=days)
    prev = held.shift(1)
    out = pd.DataFrame({"contract": held})
    out["price"] = [px.at[d, c] for d, c in held.items()]
    op = raw.pivot(index="date", columns="contract_date", values="open").sort_index()
    out["open"] = [op.at[d, c] for d, c in held.items()]
    # 舊合約在 t 日開盤的價格，供開盤調整部位時計算隔夜損益
    out["prev_open"] = [np.nan] + [op.at[days[i], held.iloc[i - 1]] for i in range(1, len(days))]
    out["roll"] = held.ne(prev) & prev.notna()
    # ret[t]：t-1 收盤持有的合約，從 t-1 到 t 的報酬
    out["ret"] = [np.nan] + [px.at[days[i], held.iloc[i - 1]] / px.at[days[i - 1], held.iloc[i - 1]] - 1
                             for i in range(1, len(days))]
    out["fwd"] = out["ret"].shift(-1)
    return out


def load_futures() -> pd.DataFrame:
    return build_futures(pd.read_csv(DATA / "futures_TX.csv", parse_dates=["date"]))


# ---------------- 股票 ----------------

def select(rank: pd.Series, held: list[str], n: int) -> list[str]:
    keep = sorted((c for c in held if c in rank.index and rank[c] <= EXIT_RANK), key=lambda c: rank[c])[:n]
    return keep + [c for c in rank.sort_values().index if c not in keep][: n - len(keep)]


def simulate_stocks(core, core_l5, price, levels, start=START, end=END, cost_mult=1.0):
    """沿用初賽正式規則。回傳每日結果與每日收盤後持股權重。"""
    # 第 t 列為 t 日成交到 t+1 日成交的報酬
    fwd = (price.shift(-1) / price - 1).fillna(0.0)
    dates = price.loc[start:end].index
    held, w, rows, weights = [], pd.Series(dtype=float), [], {}
    for t in dates:
        lv = int(levels.get(t, 3))
        invest = 1 - CASH[lv]
        s = (core_l5 if lv == 5 else core).loc[t].where(price.loc[t].notna()).dropna()
        rank = s.rank(ascending=False)
        held = select(rank, held, NAMES[lv])
        mult = pd.Series({c: TILT if rank[c] <= 10 else 1.0 for c in held})
        target = invest * mult / mult.sum()
        idx = target.index.union(w.index)
        cur, tgt = w.reindex(idx, fill_value=0.0), target.reindex(idx, fill_value=0.0)
        trade = (cur == 0) | (tgt == 0) | ((tgt - cur).abs() > TOL)
        new = cur.where(~trade, tgt)
        new = new[new > 0]
        cash_after = 1 - new.sum()
        if cash_after > CASH[lv] + 0.05 or cash_after > 0.20:
            new = target
        if new.sum() > 1:
            new = new / new.sum()
        diff = new.sub(w, fill_value=0.0)
        buy, sell = diff.clip(lower=0).sum(), -diff.clip(upper=0).sum()
        cost = cost_mult * (buy * BUY_COST + sell * SELL_COST)
        r = fwd.loc[t, new.index]
        gross = float((new * r).sum())
        weights[t] = new
        w = new * (1 + r) / (1 + gross)
        rows.append({"date": t, "gross": gross, "cost": cost, "net": (1 - cost) * (1 + gross) - 1,
                     "turnover": sell, "level": lv})
    return pd.DataFrame(rows).set_index("date"), pd.DataFrame(weights).T.fillna(0.0)


# ---------------- beta ----------------

def stock_betas(close: pd.DataFrame, mkt: pd.Series, window=120, shrink=0.67) -> pd.DataFrame:
    """第 t 列的 beta 只用到 t-1 收盤的報酬，並向 1 收縮。

    預設 0.67 × 估計值 + 0.33，源自 Blume (1971) 對 beta 均值回歸的觀察，
    權重沿用業界常見的調整 beta 慣例（如 Bloomberg adjusted beta），未針對本樣本估計。
    """
    r = close.ffill().pct_change(fill_method=None).clip(-0.2, 0.2)
    m = mkt.reindex(r.index)
    mp = int(window * 0.6)
    var = m.rolling(window, min_periods=mp).var()
    cov = r.rolling(window, min_periods=mp).cov(m)
    b = cov.div(var, axis=0)
    return (shrink * b + (1 - shrink)).fillna(1.0).shift(1).fillna(1.0)


def portfolio_beta(weights: pd.DataFrame, betas: pd.DataFrame) -> pd.Series:
    b = betas.reindex(index=weights.index, columns=weights.columns).fillna(1.0)
    return (weights * b).sum(axis=1)


# ---------------- 避險 ----------------

@dataclass(frozen=True)
class HedgeConfig:
    capital: float = 100_000_000
    stock_share: float = 0.80       # 其餘 20% 留作期貨保證金與緩衝
    mult: float = 200               # 大台每點 200 元
    fee: float = 50                 # 每口單邊手續費
    tax: float = 0.00002
    slip: float = 2.0               # 每口單邊滑價（點）
    band: float = 0.05              # 名目部位偏離目標超過淨值 5% 才調整
    margin: float = 0.08            # 原始保證金占名目本金的假設比例
    ratio: dict = field(default_factory=lambda: {k: 1.0 for k in range(1, 6)})

    def cost(self, n: float, price: float) -> float:
        return abs(n) * (self.fee + self.slip * self.mult + self.tax * price * self.mult)


def flat(x: float) -> dict:
    return {k: x for k in range(1, 6)}


REGIME = {1: 0.0, 2: 0.25, 3: 0.5, 4: 1.0, 5: 1.0}
VARIANTS = {"不避險": flat(0.0), "固定避險 50%": flat(0.5), "固定避險 100%": flat(1.0), "依分級避險": REGIME}


def simulate_hedge(stock: pd.DataFrame, beta: pd.Series, fut: pd.DataFrame, cfg: HedgeConfig) -> pd.DataFrame:
    nav, n, rows = cfg.capital, 0, []
    for t, s in stock.iterrows():
        f = fut.loc[t]
        unit = f["price"] * cfg.mult
        target = cfg.ratio[int(s["level"])] * beta[t] * cfg.stock_share
        want = int(round(target * nav / unit))
        if f["roll"]:
            traded, new_n = n + want, want
        elif want == 0 or n == 0 or abs(want - n) * unit > cfg.band * nav:
            traded, new_n = abs(want - n), want
        else:
            traded, new_n = 0, n
        n = new_n
        cost = cfg.cost(traded, f["price"])
        hedge_pnl = -n * unit * f["fwd"]
        stock_pnl = cfg.stock_share * nav * s["net"]
        notional = n * unit
        ret = (stock_pnl + hedge_pnl - cost) / nav
        rows.append({"date": t, "ret": ret, "contracts": n, "hedge": notional / nav,
                     "net_beta": cfg.stock_share * beta[t] - notional / nav,
                     "fut_pnl": hedge_pnl / nav, "fut_cost": cost / nav,
                     "margin_use": cfg.margin * notional / ((1 - cfg.stock_share) * nav)})
        nav *= 1 + ret
    return pd.DataFrame(rows).set_index("date")


# ---------------- 績效 ----------------

def perf(r: pd.Series, mkt: pd.Series | None = None) -> dict:
    nav = (1 + r).cumprod()
    peak = np.maximum(nav.cummax(), 1.0)
    ann = nav.iloc[-1] ** (252 / len(r)) - 1
    dd = (nav / peak - 1).min()
    out = {"ann": ann, "vol": r.std() * np.sqrt(252), "sharpe": r.mean() / r.std() * np.sqrt(252),
           "mdd": dd, "calmar": ann / abs(dd), "worst24": ((1 + r).rolling(24).apply(np.prod, raw=True) - 1).min()}
    if mkt is not None:
        m = mkt.reindex(r.index)
        b = np.cov(r, m)[0, 1] / m.var()
        a = (r - b * m)  # 平均即 OLS 截距；t 值為一般標準誤，未做自我相關調整
        out.update(beta=b, alpha=a.mean() * 252, alpha_t=a.mean() / a.std() * np.sqrt(len(a)),
                   r2=np.corrcoef(r, m)[0, 1] ** 2)
    return out
