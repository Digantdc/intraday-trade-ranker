"""Daily-bar features for M-030, aligned so that row t holds what is KNOWN BEFORE THE OPEN of session t
(computed from bars <= t-1), plus the open-print features of session t (gap) and the day-t labels.

Families (SPEC §3): P prior-day daily, G gap/earnings, labels for D0 (open -> close, excess vs SPY).
Wide numpy matrices (dates x symbols) keep it fast on ~3.7k US names x ~2.6k sessions.

  long = load_us_daily()                  # US stocks (no ETFs) + SPY/sector ETFs/VIX from benchmarks.parquet
  P    = make_panel(long)                 # wide matrices, stray dates dropped
  F    = daily_features(P, bench)         # dict name -> (nd, ns) matrix, row t = pre-open view of day t
  df   = to_long(P, F, mask)              # long frame [date, symbol, features...]
"""
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COCKPIT = ROOT.parent / "sp500-dashboard"
OHLCV = COCKPIT / "data" / "ohlcv.parquet"
BENCH = COCKPIT / "data" / "benchmarks.parquet"
EARN = COCKPIT / "data" / "earnings_ledger.parquet"

SECTOR_ETF = {"Information Technology": "XLK", "Financials": "XLF", "Energy": "XLE", "Health Care": "XLV",
              "Industrials": "XLI", "Consumer Discretionary": "XLY", "Consumer Staples": "XLP", "Utilities": "XLU",
              "Materials": "XLB", "Real Estate": "XLRE", "Communication Services": "XLC"}

# Families used by the feature-family study (owner's six first).
FAMILIES = {
    "ohlc_shape": ["clv1", "body1", "upwick1", "lowwick1", "rng1_atr", "clv_mean5"],
    "atr": ["atr_pct", "rv20", "atr_ratio_5_20"],
    "candles": ["c_doji", "c_hammer", "c_star", "c_bull_engulf", "c_bear_engulf", "c_inside", "c_nr7", "c_marubozu"],
    "chart_patterns": ["brk20", "dist20h_atr", "dist20l_atr", "compress5_20", "flag_proxy", "higher_lows"],
    "gap": ["gap", "gap_atr", "gap_x"],
    "earnings": ["e_rxn", "e_days_since", "e_gap_rxn"],
    "momentum_rs": ["r1", "r5", "r20", "r60", "r120"],
    "ma_dist": ["ma20_atr", "ma50_atr", "ma200_atr", "dist52wh"],
    "volume": ["rvol1", "log_dv20"],
    "clientele": ["on_mean20", "id_mean20"],
    "market": ["spy_gap", "spy_r1", "vix", "vix_chg1"],
}
DAILY_FEATS = [f for fam in FAMILIES.values() for f in fam]


@dataclass
class Panel:
    cal: np.ndarray
    syms: np.ndarray
    O: np.ndarray
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    V: np.ndarray
    sector: np.ndarray


def load_us_daily(start="2015-06-01", end=None):
    """US non-ETF names from the cockpit universe (region US), daily bars from ohlcv.parquet."""
    con = duckdb.connect()
    end_sql = f"and o.date <= '{end}'" if end else ""
    q = f"""
      with u as (select symbol, sector from read_csv_auto('{COCKPIT}/data/universe.csv', all_varchar=true)
                 where region = 'US' and coalesce(sector, '') not in ('ETF', 'Other'))
      select o.symbol, o.date, o.open, o.high, o.low, o.close, o.volume, u.sector
      from read_parquet('{OHLCV}') o join u using (symbol)
      where o.date >= '{start}' {end_sql}"""
    return con.execute(q).df()


def load_bench(start="2015-06-01"):
    con = duckdb.connect()
    df = con.execute(f"select symbol, date, open, high, low, close, volume from read_parquet('{BENCH}') "
                     f"where date >= '{start}'").df()
    return df


def stray_keep(counts):
    """Drop session dates with < 50% of the centred 21-date rolling median of names (holiday / partial artefacts)."""
    med = pd.Series(counts).rolling(21, center=True, min_periods=5).median().to_numpy()
    return counts >= 0.5 * med


def make_panel(df):
    df = df.drop_duplicates(["symbol", "date"], keep="last")
    syms, sj = np.unique(df.symbol.to_numpy().astype(str), return_inverse=True)
    dates = df.date.to_numpy().astype("datetime64[ns]")
    ud, dcode, cnt = np.unique(dates, return_inverse=True, return_counts=True)
    keep = stray_keep(cnt)
    cal = ud[keep]
    remap = np.cumsum(keep) - 1
    rk = keep[dcode]
    DC, SC = remap[dcode][rk], sj[rk]
    nd, ns = len(cal), len(syms)

    def wide(col):
        a = np.full((nd, ns), np.nan)
        a[DC, SC] = df[col].to_numpy(np.float64)[rk]
        return a
    O, H, L, C, V = (wide(c) for c in ("open", "high", "low", "close", "volume"))
    with np.errstate(invalid="ignore"):
        ok = (np.isfinite(O) & np.isfinite(H) & np.isfinite(L) & np.isfinite(C) & (O > 0) & (L > 0) & (C > 0)
              & (H >= np.maximum(O, C) * 0.999) & (L <= np.minimum(O, C) * 1.001))
    for a in (O, H, L, C, V):
        a[~ok] = np.nan
    sec = df.drop_duplicates("symbol").set_index("symbol")["sector"].reindex(syms).fillna("Unknown").to_numpy() \
        if "sector" in df else np.array(["Unknown"] * ns)
    return Panel(cal, syms, O, H, L, C, V, sec)


def sh(a, k):
    out = np.full_like(a, np.nan)
    if k > 0:
        out[k:] = a[:-k]
    elif k < 0:
        out[:k] = a[-k:]
    else:
        out[:] = a
    return out


def roll(a, w, fn, mp=None):
    return getattr(pd.DataFrame(a, copy=False).rolling(w, min_periods=mp or w), fn)().to_numpy()


def wilder_atr(H, L, C, n=14):
    pc = sh(C, 1)
    tr = np.fmax(H - L, np.fmax(np.abs(H - pc), np.abs(L - pc)))
    tr = np.where(np.isfinite(pc), tr, H - L)
    return pd.DataFrame(tr).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean().to_numpy()


def bench_series(bench, cal, sym):
    b = bench[bench.symbol == sym].drop_duplicates("date").set_index("date").sort_index()
    b = b.reindex(pd.DatetimeIndex(cal))
    return b


def daily_features(P, bench):
    """Return dict name -> (nd, ns) float32 matrix. Row t = pre-open view of session t (bars <= t-1) except the
    explicitly open-known gap family (uses O[t]) and the labels (use O[t], C[t], H[t], L[t])."""
    O, H, L, C, V = P.O, P.H, P.L, P.C, P.V
    F = {}
    with np.errstate(all="ignore"):
        atr = wilder_atr(H, L, C)
        rng = H - L
        rng_safe = np.where(rng > 0, rng, np.nan)
        clv = (C - L) / rng_safe
        body = (C - O) / rng_safe
        upw = (H - np.fmax(O, C)) / rng_safe
        loww = (np.fmin(O, C) - L) / rng_safe
        atr_pct = atr / C
        ret = C / sh(C, 1) - 1
        # ---- everything below is computed on day t-1 values and then shifted by one row (pre-open of day t)
        X = {}
        X["clv1"], X["body1"], X["upwick1"], X["lowwick1"] = clv, body, upw, loww
        X["rng1_atr"] = rng / atr
        X["clv_mean5"] = roll(clv, 5, "mean", 3)
        X["atr_pct"] = atr_pct
        X["rv20"] = roll(ret, 20, "std", 15)
        X["atr_ratio_5_20"] = roll(rng, 5, "mean", 4) / roll(rng, 20, "mean", 15)
        # candles (classic definitions, day t-1 vs t-2)
        pb = sh(body, 1)
        po, pcl, ph, pl = sh(O, 1), sh(C, 1), sh(H, 1), sh(L, 1)
        X["c_doji"] = (np.abs(body) <= 0.1).astype(float)
        X["c_hammer"] = ((loww >= 0.6) & (np.abs(body) <= 0.3) & (clv >= 0.6)).astype(float)
        X["c_star"] = ((upw >= 0.6) & (np.abs(body) <= 0.3) & (clv <= 0.4)).astype(float)
        X["c_bull_engulf"] = ((C > O) & (pcl < po) & (O <= pcl) & (C >= po)).astype(float)
        X["c_bear_engulf"] = ((C < O) & (pcl > po) & (O >= pcl) & (C <= po)).astype(float)
        X["c_inside"] = ((H < ph) & (L > pl)).astype(float)
        X["c_nr7"] = (rng <= roll(rng, 7, "min", 7)).astype(float)
        X["c_marubozu"] = (np.abs(body) >= 0.9).astype(float)
        # chart-pattern proxies
        hh20 = roll(H, 20, "max", 15)
        ll20 = roll(L, 20, "min", 15)
        X["brk20"] = (C >= sh(hh20, 1)).astype(float)
        X["dist20h_atr"] = (hh20 - C) / atr
        X["dist20l_atr"] = (C - ll20) / atr
        X["compress5_20"] = (roll(H, 5, "max", 4) - roll(L, 5, "min", 4)) / (hh20 - ll20)
        r10_old = sh(C, 4) / sh(C, 14) - 1
        X["flag_proxy"] = ((r10_old / atr_pct > 3) & ((roll(H, 4, "max", 4) - roll(L, 4, "min", 4)) / atr < 2.0)).astype(float)
        hl = sum((sh(L, k) > sh(L, k + 1)).astype(float) for k in range(0, 4))
        X["higher_lows"] = hl
        # momentum / RS raw returns (ranked later per day)
        for k in (1, 5, 20, 60, 120):
            X[f"r{k}"] = C / sh(C, k) - 1
        sma = {n: roll(C, n, "mean", int(n * 0.8)) for n in (20, 50, 200)}
        for n in (20, 50, 200):
            X[f"ma{n}_atr"] = (C - sma[n]) / atr
        X["dist52wh"] = C / roll(H, 252, "max", 200) - 1
        avgv20 = roll(sh(V, 1), 20, "mean", 15)
        X["rvol1"] = V / avgv20
        dv = C * V
        X["dv20"] = roll(dv, 20, "median", 15)
        X["log_dv20"] = np.log(X["dv20"])
        X["px"] = C
        on = O / sh(C, 1) - 1
        idr = C / O - 1
        X["on_mean20"] = roll(on, 20, "mean", 15)
        X["id_mean20"] = roll(idr, 20, "mean", 15)
        for k, v in X.items():
            F[k] = sh(v, 1)                      # pre-open alignment: day t sees day t-1 values
        # ---- open-known (session t)
        gap = O / sh(C, 1) - 1
        F["gap"] = gap
        F["gap_atr"] = gap / F["atr_pct"]
        # ---- market context (benchmarks)
        spy = bench_series(bench, P.cal, "SPY")
        vix = bench_series(bench, P.cal, "^VIX")
        spy_gap = (spy.open / spy.close.shift(1) - 1).to_numpy()
        spy_oc = (spy.close / spy.open - 1).to_numpy()
        F["spy_gap"] = np.repeat(spy_gap[:, None], len(P.syms), 1)
        F["spy_r1"] = np.repeat((spy.close / spy.close.shift(1) - 1).shift(1).to_numpy()[:, None], len(P.syms), 1)
        F["vix"] = np.repeat(vix.close.shift(1).to_numpy()[:, None], len(P.syms), 1)
        F["vix_chg1"] = np.repeat((vix.close / vix.close.shift(1) - 1).shift(1).to_numpy()[:, None], len(P.syms), 1)
        F["gap_x"] = gap - F["spy_gap"]
        # ---- labels (session t)
        F["y_oc"] = C / O - 1
        F["y_oc_x"] = F["y_oc"] - spy_oc[:, None]
        F["o_t"], F["h_t"], F["l_t"], F["c_t"] = O, H, L, C
    return F


def add_earnings(P, F, decision_et="09:30"):
    """e_rxn: session t is the first session that can react to a primary quarterly report (SEC ledger reaction_date,
    known before the open because the filing was accepted after the prior close or pre-market). e_days_since: sessions
    since the last reaction day (capped 90).
    2026-11-03 fix (lane D0): the ledger gives 'during_market' filings (8-K accepted 09:30-15:59 ET, ~500/yr) a
    reaction_date equal to the SAME session, which a decision taken at `decision_et` (ET, "HH:MM") cannot know when the
    filing was accepted at/after that time -> such events now count from the NEXT session. Default "09:30" = D0 (open
    print); D1/D1h callers should pass decision_et="10:00"/"10:30". Before/after-hours events are unchanged."""
    con = duckdb.connect()
    e = con.execute(f"""select symbol, reaction_date, session, accepted_et from read_parquet('{EARN}')
                        where reaction_date is not null and kind in ('quarterly','prelim') and status = 'reported'""").df()
    e["reaction_date"] = pd.to_datetime(e["reaction_date"]).dt.normalize()
    sidx = {s: j for j, s in enumerate(P.syms)}
    cal = pd.DatetimeIndex(P.cal)
    pos = cal.searchsorted(e["reaction_date"].to_numpy())     # first session >= reaction_date
    acc = pd.to_datetime(e["accepted_et"])
    late = ((e["session"] == "during_market") & ~((acc.dt.normalize() == e["reaction_date"])
                                                   & (acc.dt.strftime("%H:%M") < decision_et))).to_numpy()
    pos = np.where(late, cal.searchsorted(e["reaction_date"].to_numpy(), side="right"), pos)   # next session
    rxn = np.zeros(F["gap"].shape)
    for s, p in zip(e["symbol"], pos):
        j = sidx.get(s)
        if j is not None and p < len(cal):
            rxn[p, j] = 1.0
    F["e_rxn"] = rxn
    # sessions since the last reaction day strictly before t
    last = np.full(rxn.shape[1], -10_000.0)
    ds = np.empty_like(rxn)
    for t in range(rxn.shape[0]):
        ds[t] = np.minimum(t - last, 90)
        last = np.where(rxn[t] > 0, t, last)
    F["e_days_since"] = ds
    F["e_gap_rxn"] = F["gap"] * rxn
    return F


def tier_cost_bp(dv20, px):
    """Per-side cost in bp (SPEC §5): liquidity tier + IBKR commission 35/price bp."""
    tier = np.select([dv20 >= 1e9, dv20 >= 2.5e8, dv20 >= 1e8, dv20 >= 2.5e7], [2.0, 3.0, 5.0, 8.0], 12.0)
    return tier + 35.0 / np.maximum(px, 1.0), tier


def to_long(P, F, mask, cols):
    """Long frame for cells where mask is True."""
    ti, sj = np.nonzero(mask)
    out = {"date": pd.DatetimeIndex(P.cal)[ti], "symbol": P.syms[sj], "sector": P.sector[sj]}
    for c in cols:
        out[c] = F[c][ti, sj].astype(np.float32)
    return pd.DataFrame(out)


def universe_mask(F, min_px=5.0, min_dv=1e7):
    """Point-in-time universe (SPEC §2): prior close >= $5, 20-session median $vol >= $10M, open and close present."""
    with np.errstate(invalid="ignore"):
        return ((F["px"] >= min_px) & (F["dv20"] >= min_dv) & np.isfinite(F["o_t"]) & np.isfinite(F["c_t"])
                & np.isfinite(F["atr_pct"]) & np.isfinite(F["gap"]))


def rank_by_date(df, cols, by="date"):
    """Cross-sectional percentile ranks in [0,1] per date (NaN-safe)."""
    g = df.groupby(by, sort=False)
    for c in cols:
        df[c + "_rk"] = g[c].rank(pct=True).astype(np.float32)
    return df
