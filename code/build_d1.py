"""Build the opening-range (D1 / D1h) dataset for M-030 from TradingView intraday bars + the daily pre-open features.

Decision: after the first `or_bars` regular-session bars (60r: 09:30-10:30 -> decide 10:30 ET; 30r: 09:30-10:00 ->
decide 10:00 ET). Everything used as a feature ends at or before the decision time (SPEC §3); labels use the bars after.

  python3 code/build_d1.py --spec 60r --end 2026-10-30            -> data/d1h_dataset.parquet
  python3 code/build_d1.py --spec 30r --end 2026-10-30            -> data/d1_dataset.parquet
  (--pm adds pre-market features from data/intraday/60x when present)

Labels (SPEC §1/§5): y = C_close/P_dec - 1 - (SPY same window); stop variants: long stop at the opening-range low (LoD at
decision), short stop at the opening-range high (HoD); remaining-day range y_rng = log((H_rest - L_rest)/P_dec).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features_daily as fd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BARS = ROOT / "data" / "intraday"
SPECS = {"60r": dict(dec_min=630, out="d1h_dataset.parquet"), "30r": dict(dec_min=600, out="d1_dataset.parquet")}
CTX = ["SPY", "QQQ", "IWM", "DIA", "SMH", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE",
       "XLC", "VIX"]
OR_FEATS = ["or_ret", "or_ret_atr", "or_rng_atr", "or_clv", "or_body", "or_upw", "or_loww", "or_rvol", "lod_atr",
            "hod_atr", "lod_pct", "gap_i", "gap_filled", "gap_hold", "vwap_dist_atr", "rel_or", "rel_sec",
            "spy_or_ret", "qqq_or_ret", "iwm_or_ret", "spy_on_or", "vix_or_chg", "sec_or_ret", "or_breadth",
            "rest_mean20", "or_v_dollar"]
PM_FEATS = ["pm_rvol", "pm_rng_atr", "pm_ret", "pm_v_dollar"]
D1_FAMILIES = {
    "opening_range": ["or_ret", "or_ret_atr", "or_rng_atr", "rel_or", "rel_sec", "vwap_dist_atr"],
    "opening_candle": ["or_clv", "or_body", "or_upw", "or_loww"],
    "lod_hod": ["lod_atr", "hod_atr", "lod_pct"],
    "or_volume": ["or_rvol", "or_v_dollar"],
    "gap_intraday": ["gap_i", "gap_filled", "gap_hold"],
    "market_intraday": ["spy_or_ret", "qqq_or_ret", "iwm_or_ret", "spy_on_or", "vix_or_chg", "sec_or_ret", "or_breadth"],
    "periodicity": ["rest_mean20"],
    "premarket": PM_FEATS,
}


def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def load_bars(spec, symbols=None):
    d = BARS / spec
    ds = pads.dataset(sorted(str(f) for f in d.glob("*.parquet")), format="parquet")
    t = ds.to_table()
    df = t.to_pandas()
    if symbols is not None:
        df = df[df.symbol.isin(symbols)]
    et = pd.to_datetime(df.ts.to_numpy(), unit="s", utc=True).tz_convert("America/New_York")
    df["date"] = et.tz_localize(None).normalize()
    df["slot"] = (et.hour * 60 + et.minute).astype(np.int16)
    df["symbol"] = df["symbol"].astype("category")
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(np.float32)
    return df.drop(columns=["ts"])


def load_official():
    """Official consolidated daily OHLC, split-only (spec 1d). TradingView's anonymous INTRADAY bars are Cboe-venue
    trades only (~10-15% of US volume): their first print can sit 1-3% from the official open on small names, so the
    day open, prior close, gap and the closing exit come from these bars; Cboe bars give the in-session path."""
    d = BARS / "1d"
    files = sorted(str(f) for f in d.glob("*.parquet"))
    if not files:
        raise SystemExit("no official daily bars in data/intraday/1d — run pull_tv_intraday.py --specs 1d first")
    df = pads.dataset(files, format="parquet").to_table().to_pandas()
    df["date"] = pd.to_datetime(df.ts.to_numpy(), unit="s", utc=True).tz_localize(None).normalize()
    df = df.drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"])
    df["prev_c_off"] = df.groupby("symbol").close.shift(1)
    df = df.rename(columns={"open": "o_off", "high": "h_off", "low": "l_off", "close": "c_off"})
    return df[["symbol", "date", "o_off", "h_off", "l_off", "c_off", "prev_c_off"]]


def name_day(df, dec_min, end):
    """Per (symbol, date): day open, opening-range aggregates, rest-of-day aggregates and the close."""
    df = df[(df.slot >= 570) & (df.slot < 960) & (df.date <= pd.Timestamp(end))]
    df = df.sort_values(["symbol", "date", "slot"], kind="stable")
    last_slot = df.groupby("date").slot.max()                          # early-close days end at 12:30
    df = df.join(last_slot.rename("day_last"), on="date")
    g_all = df.groupby(["symbol", "date"], observed=True)
    first = g_all.agg(first_slot=("slot", "first"), o=("open", "first"), last=("slot", "last"), c_close=("close", "last"),
                      day_last=("day_last", "first"))
    orb = df[df.slot < dec_min]
    orb = orb.assign(tpv=(orb.high + orb.low + orb.close) / 3.0 * orb.volume)
    g_or = orb.groupby(["symbol", "date"], observed=True).agg(or_h=("high", "max"), or_l=("low", "min"),
                                                              p_dec=("close", "last"), or_v=("volume", "sum"),
                                                              tpv=("tpv", "sum"), n_or=("slot", "size"))
    rest = df[df.slot >= dec_min]
    g_rest = rest.groupby(["symbol", "date"], observed=True).agg(rest_h=("high", "max"), rest_l=("low", "min"),
                                                                 n_rest=("slot", "size"))
    # previous session's last print (split-only; within a few bp of the official close) — consecutive sessions only
    cnt = df.groupby("date").symbol.nunique()
    sessions = np.sort(cnt.index[cnt >= 0.5 * cnt.rolling(21, center=True, min_periods=5).median()].to_numpy())
    sidx = pd.Series(np.arange(len(sessions)), index=pd.DatetimeIndex(sessions))
    fr = first.reset_index()[["symbol", "date", "c_close"]]
    fr["si"] = fr.date.map(sidx)
    fr = fr.sort_values(["symbol", "date"])
    gp = fr.groupby("symbol", observed=True)
    fr["prev_c_off"] = np.where(gp.si.diff() == 1, gp.c_close.shift(1), np.nan)
    first = first.join(fr.set_index(["symbol", "date"])["prev_c_off"])
    nd = first.join(g_or, how="inner").join(g_rest, how="inner").reset_index()
    nd = nd[(nd.first_slot == 570) & (nd["last"] == nd.day_last) & (nd.or_v > 0)]
    nd["or_vwap"] = nd.tpv / nd.or_v
    nd["symbol"] = nd["symbol"].astype(str)
    return nd.drop(columns=["tpv", "first_slot", "last", "day_last"])


def pm_features(end):
    """Pre-market aggregates from 60-min extended bars: bars that START at 04:00..08:00 ET end by 09:00 (the 09:00 bar
    is excluded because an hourly extended bar starting 09:00 may straddle the 09:30 open)."""
    d = BARS / "60x"
    if not d.exists() or not any(d.glob("*.parquet")):
        return None
    df = load_bars("60x")
    df = df[(df.slot >= 240) & (df.slot < 540) & (df.date <= pd.Timestamp(end))]
    g = df.groupby(["symbol", "date"], observed=True).agg(pm_h=("high", "max"), pm_l=("low", "min"),
                                                          pm_last=("close", "last"), pm_v=("volume", "sum"))
    g = g.reset_index()
    g["symbol"] = g["symbol"].astype(str)
    return g


def build(spec, end, with_pm):
    t0 = time.time()
    dec_min = SPECS[spec]["dec_min"]
    bars = load_bars(spec)
    log(f"bars {spec}: {len(bars):,} rows, {bars.symbol.nunique()} symbols, {bars.date.min().date()}..{bars.date.max().date()}")
    nd = name_day(bars, dec_min, end)
    del bars
    log(f"name-days with complete opening range + close: {len(nd):,}")
    nd = nd[np.isfinite(nd.prev_c_off) & (nd.prev_c_off > 0)]
    nd["o_cboe"] = nd.o

    ctx = nd[nd.symbol.isin(CTX)].copy()
    nd = nd[~nd.symbol.isin(CTX)]
    ctx["or_ret"] = ctx.p_dec / ctx.o - 1
    ctx["rest_ret"] = ctx.c_close / ctx.p_dec - 1
    cw = ctx.pivot(index="date", columns="symbol", values="or_ret")
    rw = ctx.pivot(index="date", columns="symbol", values="rest_ret")
    spy = ctx[ctx.symbol == "SPY"].set_index("date").sort_index()

    # ---- daily pre-open features (point-in-time universe lives here)
    long = fd.load_us_daily(start="2021-06-01")
    bench = fd.load_bench(start="2021-06-01")
    P = fd.make_panel(long)
    F = fd.add_earnings(P, fd.daily_features(P, bench))
    mask = fd.universe_mask(F)
    cal = pd.DatetimeIndex(P.cal)
    mask[cal < nd.date.min()] = False
    mask[cal > pd.Timestamp(end)] = False
    keep = ["px", "dv20", "atr_pct", "o_t", "h_t", "l_t", "c_t"] + fd.DAILY_FEATS
    dl = fd.to_long(P, F, mask, list(dict.fromkeys(keep)))
    log(f"daily universe cells in window: {len(dl):,}")
    df = nd.merge(dl, on=["symbol", "date"], how="inner")
    log(f"joined: {len(df):,} name-days, {df.symbol.nunique()} names, median {df.groupby('date').size().median():.0f}/day")

    # ---- data QA: intraday open/close vs daily panel
    # daily panel is dividend-adjusted back in time; the official split-only bars are not: their ratio is the
    # cumulative dividend factor and must be (nearly) the same for open and close of a day
    # TradingView's anonymous intraday bars are Cboe-venue prints; the daily panel is official + dividend-adjusted.
    # Official open (split-only) is rebuilt from pre-decision information: previous last print x (1 + official gap).
    df["o_est"] = df.prev_c_off * (1 + df.gap)
    qa = (df.o_cboe / df.o_est - 1).abs()
    r_c = df.c_close / df.c_t                                   # cumulative dividend factor (outcome side only)
    log(f"QA Cboe first print vs official-open estimate: median {qa.median()*1e4:.1f} bp, >0.5% {(qa > .005).mean()*100:.1f}%, "
        f">2% {(qa > .02).mean()*100:.2f}% · dividend factor median {r_c.median():.4f} p95 {r_c.quantile(.95):.4f}")
    df["qa_bad"] = ((qa > 0.05) | (r_c < 0.7) | (r_c > 1.5)).astype(np.int8)   # gross mismatch: excluded from training
    df["o"] = df.o_est
    df["or_h"] = np.maximum(df.or_h, df.o_est)                  # the opening print belongs to the opening range
    df["or_l"] = np.minimum(df.or_l, df.o_est)
    df["h_off"] = df.h_t * r_c                                  # official day high/low on the split-only scale
    df["l_off"] = df.l_t * r_c

    atr_d = df.atr_pct * df.prev_c_off
    rng = (df.or_h - df.or_l).where(lambda s: s > 0)
    df["or_ret"] = df.p_dec / df.o - 1
    df["or_ret_atr"] = df.or_ret / df.atr_pct
    df["or_rng_atr"] = (df.or_h - df.or_l) / atr_d
    df["or_clv"] = (df.p_dec - df.or_l) / rng
    df["or_body"] = (df.p_dec - df.o) / rng
    df["or_upw"] = (df.or_h - np.maximum(df.o, df.p_dec)) / rng
    df["or_loww"] = (np.minimum(df.o, df.p_dec) - df.or_l) / rng
    df["lod_atr"] = (df.p_dec - df.or_l) / atr_d
    df["hod_atr"] = (df.or_h - df.p_dec) / atr_d
    df["lod_pct"] = df.p_dec / df.or_l - 1
    df["gap_i"] = df.gap                                        # official gap (dividend-consistent)
    up, dn = df.gap_i > 0.002, df.gap_i < -0.002
    pc = df.prev_c_off
    df["gap_filled"] = np.where(up, (df.or_l <= pc).astype(float), np.where(dn, (df.or_h >= pc).astype(float), np.nan))
    df["gap_hold"] = np.where(up | dn, ((df.p_dec - pc) / (df.o - pc)).clip(-3, 3), np.nan)
    df["vwap_dist_atr"] = (df.p_dec - df.or_vwap) / atr_d
    df["or_v_dollar"] = np.log1p(df.or_v * df.or_vwap)
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    g = df.groupby("symbol", sort=False)
    base = g.or_v.transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
    df["or_rvol"] = (df.or_v / base.where(base > 0)).clip(0, 50)
    df["y_rest"] = df.c_close / df.p_dec - 1
    df["rest_mean20"] = g.y_rest.transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())

    # ---- market / sector context at the decision time
    def col(s):
        return df.date.map(cw[s]) if s in cw else np.nan
    df["spy_or_ret"], df["qqq_or_ret"], df["iwm_or_ret"] = col("SPY"), col("QQQ"), col("IWM")
    df["vix_or_chg"] = col("VIX")
    df["spy_on_or"] = df.date.map(spy.p_dec / spy.prev_c_off - 1)
    etf = df.sector.map(fd.SECTOR_ETF)
    sec_vals = np.full(len(df), np.nan)
    for s in etf.dropna().unique():
        m = (etf == s).to_numpy()
        sec_vals[m] = df.loc[m, "date"].map(cw[s]).to_numpy() if s in cw else np.nan
    df["sec_or_ret"] = sec_vals
    df["rel_or"] = df.or_ret - df.spy_or_ret
    df["rel_sec"] = df.or_ret - df.sec_or_ret
    df["or_breadth"] = df.groupby("date").or_ret.transform(lambda s: (s > 0).mean())

    # ---- pre-market (optional; 60x covers 2025-01 onward)
    if with_pm:
        pm = pm_features(end)
        if pm is not None:
            df = df.merge(pm, on=["symbol", "date"], how="left")
            df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
            gg = df.groupby("symbol", sort=False)
            pb = gg.pm_v.transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
            df["pm_rvol"] = (df.pm_v / pb.where(pb > 0)).clip(0, 50)
            df["pm_rng_atr"] = (df.pm_h - df.pm_l) / (df.atr_pct * df.prev_c_off)
            df["pm_ret"] = df.pm_last / df.prev_c_off - 1
            df["pm_v_dollar"] = np.log1p(df.pm_v * df.pm_last)
            df = df.drop(columns=["pm_h", "pm_l", "pm_last", "pm_v"])
            log(f"pre-market features: {df.pm_rvol.notna().mean()*100:.1f}% of rows")
    for c in PM_FEATS:
        if c not in df:
            df[c] = np.nan

    # ---- labels and trade outcomes
    df["spy_rest"] = df.date.map(rw["SPY"])
    df["y"] = df.y_rest - df.spy_rest
    hit_l = (df.rest_l <= df.or_l) | (df.l_off < df.or_l * (1 - 5e-4))   # conservative (Cboe bars are a subset)
    df["long_stop_hit"] = hit_l.astype(np.int8)
    df["r_long_stop"] = np.where(hit_l, df.or_l / df.p_dec - 1, df.y_rest)
    hit_s = (df.rest_h >= df.or_h) | (df.h_off > df.or_h * (1 + 5e-4))
    df["short_stop_hit"] = hit_s.astype(np.int8)
    df["r_short_stop"] = np.where(hit_s, -(df.or_h / df.p_dec - 1), -df.y_rest)
    # optimistic bound: stop judged on Cboe bars only (true consolidated low/high can only make stops hit MORE often)
    hl, hs = df.rest_l <= df.or_l, df.rest_h >= df.or_h
    df["long_stop_hit_opt"], df["short_stop_hit_opt"] = hl.astype(np.int8), hs.astype(np.int8)
    df["r_long_stop_opt"] = np.where(hl, df.or_l / df.p_dec - 1, df.y_rest)
    df["r_short_stop_opt"] = np.where(hs, -(df.or_h / df.p_dec - 1), -df.y_rest)
    df["y_rng"] = np.log(np.maximum(df.rest_h, df.p_dec) / np.minimum(df.rest_l, df.p_dec))
    cost, tier = fd.tier_cost_bp(df.dv20.to_numpy(), df.p_dec.to_numpy())
    df["cost_bp"], df["tier_bp"] = cost, tier
    df["liquid"] = (df.dv20 >= 1e8).astype(np.int8)
    df = df[np.isfinite(df.y) & np.isfinite(df.p_dec) & (df.p_dec > 0)]
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    out = ROOT / "data" / SPECS[spec]["out"]
    df.to_parquet(out, index=False)
    log(f"wrote {out.name}: {len(df):,} rows x {df.shape[1]} cols, {df.date.nunique()} sessions "
        f"{df.date.min().date()}..{df.date.max().date()} · qa_bad {df.qa_bad.mean()*100:.2f}% · {time.time()-t0:.0f}s")
    desc = df[["y", "y_rest", "r_long_stop", "r_short_stop", "long_stop_hit", "short_stop_hit", "y_rng", "or_rvol",
               "lod_atr", "cost_bp"]].describe().T[["mean", "50%", "std"]]
    print(desc.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="60r", choices=list(SPECS))
    ap.add_argument("--end", default="2026-10-30")
    ap.add_argument("--pm", action="store_true")
    a = ap.parse_args()
    build(a.spec, a.end, a.pm)
