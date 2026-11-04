"""Shared pieces for the D0 lane (M-030): data loading, folds, model grid, books and statistics.

SPEC §4/§5 (frozen 2026-11-03). Everything here is deterministic given the seeds below.
"""
import os
import resource
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.dataset as pads  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import features_daily as fd  # noqa: E402

ROOT = fd.ROOT
DATA = ROOT / "data" / "d0_dataset.parquet"
RES = ROOT / "results"
WF = RES / "d0_wf"
MODELS = ROOT / "models"
EXPLOG = ROOT / "experiments.log"
NTHREADS = 4

DEV_START, DEV_END = "2016-07-06", "2025-06-30"
HO_START, HO_END = "2025-07-01", "2026-10-30"
RAW = list(fd.DAILY_FEATS)
RK = [f + "_rk" for f in RAW]
FAMILIES = {k: list(v) for k, v in fd.FAMILIES.items()}
CONST_FEATS = list(fd.FAMILIES["market"])          # constant across stocks within a day
SUBSAMPLE_SEED = 20261103
KO_FOLDS = [2, 5, 8, 11, 14]                        # "every 3rd dev fold" (i % 3 == 2), fixed before the grid ran


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg} [peak RSS {rss_gb():.2f} GB]", flush=True)


def explog(line):
    with open(EXPLOG, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} D0 {line}\n")


# ---------------------------------------------------------------- folds
def dev_folds():
    """15 expanding half-year test folds 2018H1..2025H1 (SPEC §4)."""
    out = []
    for y in range(2018, 2026):
        for h in (1, 2):
            if (y, h) > (2025, 1):
                break
            a = pd.Timestamp(f"{y}-01-01" if h == 1 else f"{y}-07-01")
            b = pd.Timestamp(f"{y}-06-30" if h == 1 else f"{y}-12-31")
            out.append({"k": len(out), "name": f"{y}H{h}", "test_start": a, "test_end": b})
    return out


# ---------------------------------------------------------------- data
def load(period="dev", extra=()):
    """Load rows of the D0 dataset for 'dev' (2016-07-06..2025-06-30) or 'holdout' (2025-07-01..2026-10-30).
    Returns meta DataFrame (date, symbol, labels, cost...) and X float32 [RAW | RK] (n, 92)."""
    lo, hi = (DEV_START, DEV_END) if period == "dev" else (HO_START, HO_END)
    ds = pads.dataset(str(DATA), format="parquet")
    flt = (pc.field("date") >= pd.Timestamp(lo)) & (pc.field("date") <= pd.Timestamp(hi))
    meta_cols = ["date", "symbol", "sector", "y_oc", "y_oc_x", "y_rg", "y_oc_x_next", "dv20", "px", "cost_bp",
                 "tier_bp", "liquid", "gap", "e_rxn", "vix"] + list(extra)
    meta = ds.to_table(columns=meta_cols, filter=flt).to_pandas()
    n = len(meta)
    X = np.empty((n, len(RAW) + len(RK)), dtype=np.float32)
    for j, c in enumerate(RAW + RK):
        X[:, j] = ds.to_table(columns=[c], filter=flt).column(0).to_numpy(zero_copy_only=False)
    order = np.lexsort((meta["symbol"].cat.codes.to_numpy(), meta["date"].to_numpy()))
    if not np.array_equal(order, np.arange(n)):
        meta = meta.iloc[order].reset_index(drop=True)
        X = X[order]
    return meta, X


def day_blocks(dates):
    """Start offsets of contiguous date blocks (data sorted by date)."""
    d = np.asarray(dates)
    starts = np.r_[0, np.nonzero(d[1:] != d[:-1])[0] + 1]
    return starts, np.r_[starts[1:], len(d)]


def session_subsample(dates, frac, seed=SUBSAMPLE_SEED):
    """Fixed-seed subsample of SESSIONS (identical for every candidate). Returns boolean row mask."""
    ud = np.unique(np.asarray(dates))
    keep = np.random.default_rng(seed).random(len(ud)) < frac
    return np.isin(np.asarray(dates), ud[keep])


def fold_index(dates, fold, train_mask=None):
    """Train rows: dates < test_start minus a 1-session embargo (the last session before the test start is dropped).
    Test rows: dates within the fold."""
    d = np.asarray(dates)
    ud = np.unique(d)
    before = ud[ud < np.datetime64(fold["test_start"])]
    embargo_day = before[-1]
    tr = (d < embargo_day)
    if train_mask is not None:
        tr &= train_mask
    te = (d >= np.datetime64(fold["test_start"])) & (d <= np.datetime64(fold["test_end"]))
    return np.nonzero(tr)[0], np.nonzero(te)[0], embargo_day


# ---------------------------------------------------------------- model grid (SPEC §4, 15 candidates)
def grid():
    c = []
    for a in (1, 10, 100):
        c.append({"name": f"ridge_a{a}", "family": "ridge", "alpha": a, "complexity": (47, -a, 0)})
    for d in (3, 5):
        for eta in (0.03, 0.1):
            for mcw in (50, 200):
                c.append({"name": f"xgb_d{d}_e{eta}_m{mcw}", "family": "xgb", "max_depth": d, "eta": eta,
                          "min_child_weight": mcw, "complexity": (300 * 2 ** d, -mcw, eta)})
    for d in (3, None):
        c.append({"name": f"hgb_d{d or 'None'}", "family": "hgb", "max_depth": d, "lr": 0.05,
                  "complexity": (100 * (2 ** d if d else 31), 0, 0)})
    for a in (1e-4, 1e-2):
        c.append({"name": f"mlp_a{a:g}", "family": "mlp", "alpha": a, "complexity": (46 * 64 + 64 * 32 + 32 + 97, -a, 0)})
    return c


def cols_for(cand, drop_feats=()):
    """Trees get raw + ranks; Ridge/MLP get ranks (SPEC §4). Returns column indices into X."""
    drop = set(drop_feats)
    raw_idx = [j for j, f in enumerate(RAW) if f not in drop]
    rk_idx = [len(RAW) + j for j, f in enumerate(RAW) if f not in drop]
    return (raw_idx + rk_idx) if cand["family"] in ("xgb", "hgb") else rk_idx


def prep(cand, Xs):
    if cand["family"] in ("ridge", "mlp"):
        Xs = np.where(np.isfinite(Xs), Xs, np.float32(0.5))        # neutral rank for missing values
    return np.ascontiguousarray(Xs, dtype=np.float32)


class Fitted:
    def __init__(self, cand, model):
        self.cand, self.model = cand, model

    def predict(self, Xs):
        Xs = prep(self.cand, Xs)
        if self.cand["family"] == "xgb":
            import xgboost as xgb
            return self.model.predict(xgb.DMatrix(Xs, nthread=NTHREADS)).astype(np.float64)
        return self.model.predict(Xs).astype(np.float64)


def fit(cand, Xtr, ytr, seed=1):
    Xtr = prep(cand, Xtr)
    f = cand["family"]
    if f == "ridge":
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=cand["alpha"]).fit(Xtr, ytr)
    elif f == "xgb":
        import xgboost as xgb
        params = {"objective": "reg:squarederror", "tree_method": "hist", "max_depth": cand["max_depth"],
                  "eta": cand["eta"], "min_child_weight": cand["min_child_weight"], "subsample": 0.8,
                  "colsample_bytree": 0.8, "nthread": NTHREADS, "seed": seed, "verbosity": 0}
        dtr = xgb.QuantileDMatrix(Xtr, label=ytr, nthread=NTHREADS)
        m = xgb.train(params, dtr, num_boost_round=300)
        del dtr
    elif f == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        m = HistGradientBoostingRegressor(max_depth=cand["max_depth"], learning_rate=cand["lr"],
                                          random_state=seed).fit(Xtr, ytr)
    elif f == "mlp":
        from sklearn.neural_network import MLPRegressor
        m = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=cand["alpha"], batch_size=1024, max_iter=30,
                         early_stopping=True, validation_fraction=0.1, n_iter_no_change=3,
                         random_state=seed).fit(Xtr, ytr)
    else:
        raise ValueError(f)
    return Fitted(cand, m)


# ---------------------------------------------------------------- statistics
def nw_t(x, lags=5):
    """Newey-West (Bartlett, `lags`) t-stat of the mean of a daily series."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < lags + 2:
        return float("nan")
    m = x.mean()
    e = x - m
    s = e @ e / n
    for lag in range(1, lags + 1):
        s += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    return float(m / np.sqrt(s / n)) if s > 0 else float("nan")


def daily_ic(dates, score, y):
    """Daily Spearman IC (rows with finite score and y). Returns (unique dates, ic array)."""
    st, en = day_blocks(dates)
    out = np.full(len(st), np.nan)
    for i, (a, b) in enumerate(zip(st, en)):
        s, v = score[a:b], y[a:b]
        ok = np.isfinite(s) & np.isfinite(v)
        if ok.sum() >= 20:
            rs, rv = rankdata(s[ok]), rankdata(v[ok])
            out[i] = np.corrcoef(rs, rv)[0, 1]
    return np.asarray(dates)[st], out


def tiebreak_key(meta):
    """Deterministic pseudo-random tie-break key per (date, symbol) so equal scores never sort alphabetically."""
    h = pd.util.hash_pandas_object(meta[["date", "symbol"]].astype(str), index=False).to_numpy()
    return (h % np.uint64(2 ** 31)).astype(np.float64)


def book_daily(dates, score, y, cost_bp, k=10, side="ls", mask=None, tb=None):
    """Equal-weight daily book on (score, y). side: 'ls' long top-k + short bottom-k (per $1 long + $1 short),
    'long' top-k (excess label), 'short' bottom-k. Costs: per side cost_bp on entry and exit, both legs.
    Returns dict of arrays: gross, net, n_long, n_short (one entry per date)."""
    st, en = day_blocks(dates)
    nd = len(st)
    gross = np.full(nd, np.nan)
    net = np.full(nd, np.nan)
    for i, (a, b) in enumerate(zip(st, en)):
        s, v, c = score[a:b], y[a:b], cost_bp[a:b]
        ok = np.isfinite(s) & np.isfinite(v)
        if mask is not None:
            ok &= mask[a:b]
        if ok.sum() < 2 * k:
            continue
        s, v, c = s[ok], v[ok], c[ok]
        t = tb[a:b][ok] if tb is not None else np.zeros_like(s)
        o = np.lexsort((t, s))                   # ascending score, tie-break key
        lo, hi = o[:k], o[-k:]
        rl, rs = v[hi].mean(), v[lo].mean()
        cl, cs = 2 * c[hi].mean() / 1e4, 2 * c[lo].mean() / 1e4
        if side == "ls":
            gross[i], net[i] = rl - rs, rl - rs - cl - cs
        elif side == "long":
            gross[i], net[i] = rl, rl - cl
        else:
            gross[i], net[i] = -rs, -rs - cs
    return {"dates": np.asarray(dates)[st], "gross": gross, "net": net}


def series_stats(dates, x):
    """mean_bp, NW t, annualised Sharpe, hit, share of calendar months net-positive, n_days (NaN days dropped)."""
    x = np.asarray(x, dtype=np.float64)
    d = pd.DatetimeIndex(np.asarray(dates))
    ok = np.isfinite(x)
    x, d = x[ok], d[ok]
    if len(x) < 10:
        return {"mean_bp": float("nan"), "t": float("nan"), "sharpe": float("nan"), "hit": float("nan"),
                "months_pos": float("nan"), "n_days": int(len(x)), "n_months": 0}
    mon = pd.Series(x, index=d).groupby(d.to_period("M")).sum()
    return {"mean_bp": float(x.mean() * 1e4), "t": nw_t(x), "sharpe": float(x.mean() / x.std(ddof=1) * np.sqrt(252)),
            "hit": float((x > 0).mean()), "months_pos": float((mon > 0).mean()), "n_days": int(len(x)),
            "n_months": int(len(mon))}


def bh(p):
    """Benjamini-Hochberg q-values (NaN-safe)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return q
    o = np.argsort(pv)
    r = pv[o] * n / np.arange(1, n + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    qq = np.empty(n)
    qq[o] = np.minimum(r, 1.0)
    q[ok] = qq
    return q


def rule_book(dates, gap, y, cost_bp, sel, k=10, direction="fade", min_abs_gap=0.0, tb=None):
    """Gap rule books. direction='fade' (R2): short the k largest gap-ups, long the k largest gap-downs.
    'cont' (R3): long the k largest gap-ups, short the k largest gap-downs. Only rows with sel True and |gap| >= min.
    A leg with no qualifying names is flat (0 return, 0 cost). Returns dates, gross, net, n_long, n_short."""
    st, en = day_blocks(dates)
    nd = len(st)
    gross, net = np.zeros(nd), np.zeros(nd)
    nl, ns = np.zeros(nd, int), np.zeros(nd, int)
    for i, (a, b) in enumerate(zip(st, en)):
        g, v, c, m = gap[a:b], y[a:b], cost_bp[a:b], sel[a:b]
        t = tb[a:b] if tb is not None else np.zeros(b - a)
        ok = m & np.isfinite(g) & np.isfinite(v)
        up = np.nonzero(ok & (g >= max(min_abs_gap, 1e-12)))[0]
        dn = np.nonzero(ok & (g <= -max(min_abs_gap, 1e-12)))[0]
        up = up[np.lexsort((t[up], -g[up]))][:k]          # largest gap-ups first
        dn = dn[np.lexsort((t[dn], g[dn]))][:k]           # largest gap-downs first
        L, S = (dn, up) if direction == "fade" else (up, dn)
        rl = v[L].mean() if len(L) else 0.0
        rs = v[S].mean() if len(S) else 0.0
        cl = 2 * c[L].mean() / 1e4 if len(L) else 0.0
        cs = 2 * c[S].mean() / 1e4 if len(S) else 0.0
        gross[i] = rl - rs
        net[i] = rl - rs - cl - cs
        nl[i], ns[i] = len(L), len(S)
    return {"dates": np.asarray(dates)[st], "gross": gross, "net": net, "n_long": nl, "n_short": ns}
