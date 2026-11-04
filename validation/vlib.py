"""Validator's own utilities for M-030 (lane V). Written independently of code/evalkit.py — do not import developer code.

Conventions (from SPEC §5, re-implemented):
  * daily IC = Spearman rank correlation of score vs label within a session (>= 20 names), mean over sessions;
  * Newey-West t of a daily mean with a Bartlett kernel, L lags (SPEC: 5);
  * equal-weight books per session: long the k highest scores, short the k lowest; each leg pays a round trip of
    2 x per-side cost; LS = (long leg + short leg) / 2, i.e. the return on gross capital.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "validation" / "out"
COCKPIT = ROOT.parent / "sp500-dashboard"
OUT.mkdir(parents=True, exist_ok=True)


def log(msg, f=None):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if f:
        with open(f, "a") as fh:
            fh.write(line + "\n")


def nw_se(x, lags=5):
    """Newey-West standard error of the sample mean (Bartlett weights 1 - j/(L+1))."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = x.size
    if n < 10:
        return np.nan
    d = x - x.mean()
    s = np.dot(d, d) / n
    for j in range(1, min(lags, n - 1) + 1):
        s += 2.0 * (1.0 - j / (lags + 1.0)) * np.dot(d[j:], d[:-j]) / n
    return np.sqrt(s / n) if s > 0 else np.nan


def nw_t(x, lags=5):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    se = nw_se(x, lags)
    return float(x.mean() / se) if se and np.isfinite(se) else np.nan


def summarize(r, scale=1e4, lags=5):
    """Mean (bp), NW t, NW 95% interval, hit rate and share of positive calendar months of a daily series."""
    r = pd.Series(r).dropna()
    if len(r) < 10:
        return dict(n=int(len(r)), mean=np.nan, t=np.nan, lo95=np.nan, hi95=np.nan)
    se = nw_se(r.to_numpy(), lags)
    mon = r.groupby(pd.DatetimeIndex(r.index).to_period("M")).sum()
    return dict(n=int(len(r)), mean=round(float(r.mean() * scale), 3), t=round(float(r.mean() / se), 3),
                lo95=round(float((r.mean() - 1.96 * se) * scale), 3), hi95=round(float((r.mean() + 1.96 * se) * scale), 3),
                hit=round(float((r > 0).mean() * 100), 1), months_pos=round(float((mon > 0).mean() * 100), 1),
                n_months=int(len(mon)))


def spearman_by_day(df, s="score", y="y", d="date", min_n=20):
    """Per-day Spearman correlation via average ranks -> Pearson on ranks (independent implementation)."""
    x = df[[d, s, y]].dropna()
    x = x[np.isfinite(x[s]) & np.isfinite(x[y])]
    g = x.groupby(d, sort=True)
    rs = g[s].rank(method="average")
    ry = g[y].rank(method="average")
    t = pd.DataFrame({d: x[d].to_numpy(), "rs": rs.to_numpy(), "ry": ry.to_numpy()})
    t["n"] = t.groupby(d)["rs"].transform("size")
    t = t[t.n >= min_n]
    m = t.groupby(d)[["rs", "ry"]].transform("mean")
    t["a"] = t.rs - m.rs
    t["b"] = t.ry - m.ry
    t["ab"], t["aa"], t["bb"] = t.a * t.b, t.a * t.a, t.b * t.b
    agg = t.groupby(d)[["ab", "aa", "bb"]].sum()
    return (agg.ab / np.sqrt(agg.aa * agg.bb)).rename("ic")


def book(df, score="score", k=10, ret="y_rest", cost="cost_bp", d="date", cost_mult=1.0,
         long_ret=None, short_ret=None, extra=None, extra_flag_long=None, extra_flag_short=None):
    """Per-session equal-weight top-k / bottom-k book. Returns a frame [long, short, ls] (return units, net).
    long leg  = mean(ret_long  - 2*cost*mult) over the k highest scores
    short leg = mean(-ret      - 2*cost*mult) over the k lowest scores  (short_ret, when given, is already signed)
    extra: optional extra per-side cost column charged when the flag column is 1 (stop fills)."""
    x = df[np.isfinite(df[score])]
    x = x.assign(_r=x.groupby(d)[score].rank(method="first", ascending=True),
                 _n=x.groupby(d)[score].transform("size"))
    x = x[x._n >= 2 * k]
    top = x[x._r > x._n - k]
    bot = x[x._r <= k]
    lr = top[long_ret] if long_ret else top[ret]
    sr = bot[short_ret] if short_ret else -bot[ret]
    lc = 2 * top[cost] * cost_mult / 1e4
    sc = 2 * bot[cost] * cost_mult / 1e4
    if extra is not None:
        lc = lc + top[extra_flag_long] * top[extra] / 1e4
        sc = sc + bot[extra_flag_short] * bot[extra] / 1e4
    L = (lr - lc).groupby(top[d]).mean()
    S = (sr - sc).groupby(bot[d]).mean()
    out = pd.DataFrame({"long": L, "short": S})
    out["ls"] = 0.5 * (out.long + out.short)
    return out


def gross_book(df, score="score", k=10, ret="y_rest", d="date"):
    x = df[np.isfinite(df[score])]
    x = x.assign(_r=x.groupby(d)[score].rank(method="first", ascending=True),
                 _n=x.groupby(d)[score].transform("size"))
    x = x[x._n >= 2 * k]
    top = x[x._r > x._n - k]
    bot = x[x._r <= k]
    return pd.DataFrame({"long": top[ret].groupby(top[d]).mean(), "short": (-bot[ret]).groupby(bot[d]).mean()})


def dump(obj, name):
    p = OUT / name
    with open(p, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    return p
