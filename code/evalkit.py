"""Shared evaluation utilities for M-030 (SPEC §4–§5): rank transforms, daily IC, Newey-West t, cost-aware books."""
import numpy as np
import pandas as pd
from scipy.special import ndtri


def nw_t(x, lags=5):
    """Newey-West t-stat of the mean of a daily series (Bartlett kernel)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        w = 1 - k / (lags + 1)
        v += 2 * w * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(v / n) if v > 0 else np.nan


def rank_gauss_by_date(y, dates):
    """Per-day rank -> standard normal scores (training label transform)."""
    s = pd.Series(y).groupby(np.asarray(dates)).rank(pct=True, method="average")
    n = pd.Series(1, index=s.index).groupby(np.asarray(dates)).transform("size")
    u = (s * n - 0.5) / n
    return ndtri(u.clip(1e-6, 1 - 1e-6)).to_numpy(np.float32)


def rank_by_date_matrix(X, dates):
    """Per-day percentile ranks of every column (NaN -> 0.5)."""
    df = pd.DataFrame(X)
    r = df.groupby(np.asarray(dates)).rank(pct=True)
    return r.fillna(0.5).to_numpy(np.float32)


def daily_ic(score, y, dates):
    df = pd.DataFrame({"s": score, "y": y, "d": dates})
    df = df[np.isfinite(df.s) & np.isfinite(df.y)]
    ic = df.groupby("d").apply(lambda g: g.s.rank().corr(g.y.rank()) if len(g) >= 20 else np.nan, include_groups=False)
    return ic.dropna()


def books(df, score_col, k=10, ret_col="y_rest", cost_col="cost_bp", stop=False, extra_col="tier_bp", stop_sfx=""):
    """Daily equal-weight books from a frame with [date, score, y_rest, cost_bp, (r_long_stop, r_short_stop, ...)].
    Returns DataFrame indexed by date with long, short, ls (net, in return units; ls = mean of the two legs)."""
    out = []
    for d, g in df.groupby("date", sort=True):
        g = g[np.isfinite(g[score_col])]
        if len(g) < 2 * k:
            continue
        g = g.sort_values(score_col)
        lo, hi = g.head(k), g.tail(k)
        c_hi = 2 * hi[cost_col].to_numpy() / 1e4
        c_lo = 2 * lo[cost_col].to_numpy() / 1e4
        if stop:
            rl = (hi["r_long_stop" + stop_sfx].to_numpy() - c_hi
                  - hi["long_stop_hit" + stop_sfx].to_numpy() * hi[extra_col].to_numpy() / 1e4)
            rs = (lo["r_short_stop" + stop_sfx].to_numpy() - c_lo
                  - lo["short_stop_hit" + stop_sfx].to_numpy() * lo[extra_col].to_numpy() / 1e4)
        else:
            rl = hi[ret_col].to_numpy() - c_hi
            rs = -lo[ret_col].to_numpy() - c_lo
        out.append((d, rl.mean(), rs.mean(), 0.5 * (rl.mean() + rs.mean()), hi["spy_rest"].iloc[0] if "spy_rest" in hi else np.nan))
    b = pd.DataFrame(out, columns=["date", "long", "short", "ls", "spy"]).set_index("date")
    return b


def book_stats(r):
    """Summary of a daily net return series (return units)."""
    r = pd.Series(r).dropna()
    if len(r) == 0:
        return dict(mean_bp=np.nan, t=np.nan, sharpe=np.nan, hit=np.nan, months_pos=np.nan, n_days=0)
    m = r.groupby(pd.DatetimeIndex(r.index).to_period("M")).sum()
    return dict(mean_bp=round(float(r.mean() * 1e4), 2), t=round(float(nw_t(r.to_numpy())), 2),
                sharpe=round(float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan, 2),
                hit=round(float((r > 0).mean() * 100), 1), months_pos=round(float((m > 0).mean() * 100), 1),
                n_days=int(len(r)), n_months=int(len(m)))


def bh_q(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        j = o[i]
        prev = min(prev, p[j] * n / (i + 1))
        q[j] = prev
    return q
