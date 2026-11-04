"""V2 — independent recomputation, from RAW inputs, of the D1h label and six features on 1,000 random hold-out
name-days, compared with the developer's data/d1h_dataset.parquet. No developer code is imported.

Raw inputs: data/intraday/60r/<SYM>.parquet (Cboe-venue 60-min bars, ts = UTC epoch of bar START),
            sp500-dashboard/data/ohlcv.parquet (official daily bars, dividend-adjusted), benchmarks.parquet (calendar),
            data/intraday/1d/<SYM>.parquet (official split-only daily bars, 46 names: reconstruction check).
ET clock: an independent US DST rule (2nd Sunday of March 02:00 -> 1st Sunday of November 02:00), cross-checked
          against zoneinfo.

Definitions recomputed (SPEC §1/§3 as implemented):
  P      = close of the 09:30 ET 60-min bar (last Cboe print before 10:30); C = close of the session's last bar
  y      = C/P - 1 - (C_spy/P_spy - 1)
  gap    = O_t / C_{t-1} - 1 on the daily panel (official open, dividend-adjusted panel)
  atr_pct= Wilder ATR14_{t-1} / C_{t-1} (daily panel);  r5 = C_{t-1}/C_{t-6} - 1
  o_est  = prevC_cboe x (1 + gap) (developer's official-open reconstruction); or_ret = P/o_est - 1
  lod_atr= (P - min(OR low, o_est)) / (atr_pct x prevC_cboe)
  or_rvol= OR volume / mean OR volume of the prior 20 sessions (min 10)  [SPEC wording]  and the developer-equivalent
           variant (prior 20 rows of the dataset for that symbol)

  python3 validation/v2_raw_replication.py   -> validation/out/v2_raw_replication.json + v2_rows.csv
"""
import datetime as dt
import json
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

import vlib as V

SEED = 20261103
N = 1000
H0, H1 = pd.Timestamp("2026-01-02"), pd.Timestamp("2026-10-30")
TOL = 1e-4


def us_dst_offset_hours(utc):
    """UTC offset of New York (-4 in DST, -5 otherwise) from the post-2007 US rule, vectorised (independent of tzdb)."""
    utc = pd.DatetimeIndex(utc)
    years = np.unique(utc.year)
    starts, ends = {}, {}
    for y in years:
        mar1 = dt.date(y, 3, 1)
        first_sun = 1 + (6 - mar1.weekday()) % 7
        second_sun = first_sun + 7
        starts[y] = pd.Timestamp(y, 3, second_sun, 7, 0)           # 02:00 EST = 07:00 UTC
        nov1 = dt.date(y, 11, 1)
        first_sun_nov = 1 + (6 - nov1.weekday()) % 7
        ends[y] = pd.Timestamp(y, 11, first_sun_nov, 6, 0)          # 02:00 EDT = 06:00 UTC
    s = np.array([starts[y] for y in utc.year], dtype="datetime64[ns]")
    e = np.array([ends[y] for y in utc.year], dtype="datetime64[ns]")
    u = utc.tz_localize(None).to_numpy() if utc.tz is not None else utc.to_numpy()
    return np.where((u >= s) & (u < e), -4, -5)


def et_frame(bars):
    utc = pd.to_datetime(bars.ts.to_numpy(), unit="s")
    off = us_dst_offset_hours(utc)
    et = utc + pd.to_timedelta(off, unit="h")
    b = bars.copy()
    b["edate"] = et.normalize()
    b["slot"] = et.hour * 60 + et.minute
    return b


def session_table(bars):
    """Per ET date: OR bar (09:30) values, first/last slot, last close."""
    b = bars[(bars.slot >= 570) & (bars.slot < 960)].sort_values("ts")
    g = b.groupby("edate")
    t = pd.DataFrame({"first_slot": g.slot.min(), "last_slot": g.slot.max(), "C": g.close.last()})
    orb = b[b.slot == 570].drop_duplicates("edate", keep="last").set_index("edate")
    t["P"] = orb.close
    t["or_h"], t["or_l"], t["or_v"], t["o_cboe"] = orb.high, orb.low, orb.volume, orb.open
    return t


def wilder_atr(h, l, c, n=14):
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    tr = np.where(np.isnan(pc), h - l, tr)
    out = np.full(len(tr), np.nan)
    a = np.nan
    for i, x in enumerate(tr):
        if np.isnan(x):
            out[i] = a
            continue
        a = x if np.isnan(a) else a + (x - a) / n
        out[i] = a
    return out


def main():
    cols = ["symbol", "date", "y", "gap", "or_ret", "or_rvol", "lod_atr", "atr_pct", "r5", "p_dec", "c_close",
            "prev_c_off", "o_est", "o_cboe", "or_l", "or_h", "or_v", "qa_bad", "spy_rest", "y_rest", "c_t"]
    D = pd.read_parquet(V.ROOT / "data" / "d1h_dataset.parquet", columns=cols)
    D["symbol"] = D.symbol.astype(str)
    hold = D[(D.date >= H0) & (D.date <= H1) & (D.qa_bad == 0)]
    samp = hold.sample(N, random_state=SEED).sort_values(["symbol", "date"]).reset_index(drop=True)
    syms = sorted(samp.symbol.unique())
    V.log(f"sample {len(samp)} rows, {len(syms)} symbols")

    # --- calendar (SPY in benchmarks) and SPY Cboe sessions
    bench = pd.read_parquet(V.COCKPIT / "data" / "benchmarks.parquet")
    cal = pd.DatetimeIndex(np.sort(bench[bench.symbol == "SPY"].date.unique()))
    cal = cal[cal >= "2024-01-01"]
    spy = session_table(et_frame(pd.read_parquet(V.ROOT / "data" / "intraday" / "60r" / "SPY.parquet")))
    day_last = spy.last_slot

    # --- tz cross-check on SPY bars
    sb = pd.read_parquet(V.ROOT / "data" / "intraday" / "60r" / "SPY.parquet")
    z = pd.to_datetime(sb.ts, unit="s", utc=True).dt.tz_convert(ZoneInfo("America/New_York"))
    mine = et_frame(sb)
    tz_mismatch = int(((z.dt.hour * 60 + z.dt.minute).to_numpy() != mine.slot.to_numpy()).sum())

    # --- daily panel for the sampled names
    dset = pads.dataset(str(V.COCKPIT / "data" / "ohlcv.parquet"))
    pnl = dset.to_table(filter=(pads.field("symbol").isin(syms)) & (pads.field("date") >= pd.Timestamp("2024-01-01")),
                        columns=["symbol", "date", "open", "high", "low", "close", "volume"]).to_pandas()

    # developer row membership for the developer-equivalent rvol base
    member = D[["symbol", "date"]].copy()
    rows = []
    for s in syms:
        f = V.ROOT / "data" / "intraday" / "60r" / f"{s}.parquet"
        bt = session_table(et_frame(pd.read_parquet(f)))
        bt = bt[bt.index.isin(cal)]
        p = pnl[pnl.symbol == s].drop_duplicates("date", keep="last").set_index("date").reindex(cal)
        atr = wilder_atr(p.high.to_numpy(), p.low.to_numpy(), p.close.to_numpy())
        pf = pd.DataFrame(index=cal)
        pf["atr_pct"] = pd.Series(atr / p.close.to_numpy(), index=cal).shift(1)
        pf["r5"] = (p.close / p.close.shift(5) - 1).shift(1)
        pf["gap"] = p.open / p.close.shift(1) - 1
        pf["c_panel"] = p.close
        pf["c_panel_prev"] = p.close.shift(1)
        # Cboe previous-session last print (previous calendar session must have bars)
        ct = bt.reindex(cal)
        pf["prevC_cboe"] = ct.C.shift(1)
        pf["C_cboe_prev"] = ct.C.shift(1)
        # OR volume bases
        orv = bt.or_v.where(bt.first_slot == 570).reindex(cal)
        base_spec = orv.shift(1).rolling(20, min_periods=10).mean()
        mrows = member[member.symbol == s].date
        orv_dev = orv.reindex(pd.DatetimeIndex(mrows)).dropna()
        base_dev = orv_dev.shift(1).rolling(20, min_periods=10).mean()
        for _, r in samp[samp.symbol == s].iterrows():
            d = r.date
            if d not in bt.index:
                rows.append(dict(symbol=s, date=d, missing="no Cboe session"))
                continue
            b = bt.loc[d]
            q = pf.loc[d]
            P, C = b.P, b.C
            Ps, Cs = spy.loc[d, "P"], spy.loc[d, "C"]
            y = C / P - 1 - (Cs / Ps - 1)
            o_est = q.prevC_cboe * (1 + q.gap)
            or_l = np.fmin(b.or_l, o_est)
            lod = (P - or_l) / (q.atr_pct * q.prevC_cboe)
            rv_spec = b.or_v / base_spec.get(d, np.nan) if base_spec.get(d, np.nan) > 0 else np.nan
            rv_dev = b.or_v / base_dev.get(d, np.nan) if base_dev.get(d, np.nan) > 0 else np.nan
            rows.append(dict(symbol=s, date=d, complete=bool(b.first_slot == 570 and b.last_slot == day_last.get(d)),
                             y_v=y, gap_v=q.gap, or_ret_v=P / o_est - 1, or_rvol_v=min(rv_spec, 50) if np.isfinite(rv_spec) else np.nan,
                             or_rvol_devdef_v=min(rv_dev, 50) if np.isfinite(rv_dev) else np.nan,
                             lod_atr_v=lod, atr_pct_v=q.atr_pct, r5_v=q.r5, P_v=P, C_v=C, prevC_v=q.prevC_cboe,
                             o_est_v=o_est, c_panel=q.c_panel, c_panel_prev=q.c_panel_prev,
                             y=r.y, gap=r.gap, or_ret=r.or_ret, or_rvol=r.or_rvol, lod_atr=r.lod_atr, atr_pct=r.atr_pct,
                             r5=r.r5, p_dec=r.p_dec, c_close=r.c_close, prev_c_off=r.prev_c_off, o_est=r.o_est,
                             o_cboe=r.o_cboe))
    R = pd.DataFrame(rows)
    R.to_csv(V.OUT / "v2_rows.csv", index=False)
    res = dict(n_sample=N, n_symbols=len(syms), tz_rule_vs_zoneinfo_mismatches=tz_mismatch,
               missing=int(R.get("missing", pd.Series(dtype=object)).notna().sum()) if "missing" in R else 0,
               incomplete_by_validator=int((~R.complete.fillna(False)).sum()), fields={})
    ok = R[R.complete.fillna(False)]
    for fld, kind in [("y", "abs"), ("gap", "abs"), ("or_ret", "abs"), ("r5", "abs"), ("atr_pct", "rel"),
                      ("lod_atr", "rel"), ("or_rvol", "rel"), ("p_dec", "rel"), ("c_close", "rel"), ("prev_c_off", "rel")]:
        vcol = {"p_dec": "P_v", "c_close": "C_v", "prev_c_off": "prevC_v"}.get(fld, fld + "_v")
        a, b = ok[vcol].astype(float), ok[fld].astype(float)
        both = np.isfinite(a) & np.isfinite(b)
        diff = (a - b).abs() if kind == "abs" else ((a - b).abs() / b.abs().clip(lower=1e-12))
        nan_mismatch = int((np.isfinite(a) != np.isfinite(b)).sum())
        res["fields"][fld] = dict(kind=kind, n_compared=int(both.sum()), nan_mismatch=nan_mismatch,
                                  max_diff=float(diff[both].max()) if both.any() else np.nan,
                                  p99_diff=float(diff[both].quantile(0.99)) if both.any() else np.nan,
                                  n_over_tol=int((diff[both] > TOL).sum()))
    # developer-equivalent rvol definition
    a, b = ok.or_rvol_devdef_v.astype(float), ok.or_rvol.astype(float)
    both = np.isfinite(a) & np.isfinite(b)
    rel = ((a - b).abs() / b.abs().clip(lower=1e-12))[both]
    res["fields"]["or_rvol_devdef"] = dict(kind="rel", n_compared=int(both.sum()), max_diff=float(rel.max()),
                                           n_over_tol=int((rel > TOL).sum()),
                                           nan_mismatch=int((np.isfinite(a) != np.isfinite(b)).sum()))
    # spec-vs-developer rvol definition gap (how far apart the two definitions are)
    sp = ok.or_rvol_v.astype(float)
    bb = np.isfinite(sp) & np.isfinite(b)
    res["or_rvol_spec_vs_dev_def"] = dict(share_differ_gt_1pct=float((((sp - b).abs() / b.clip(lower=1e-12))[bb] > 0.01).mean()),
                                          median_ratio=float((sp[bb] / b[bb]).median()))
    V.dump(res, "v2_raw_replication.json")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
