"""V2b — universe coverage on the D1h hold-out: rebuild the point-in-time universe from raw inputs (60r Cboe bars +
daily panel) with the validator's own code and compare with the developer's rows; measure daily-panel HOLES (sessions
present in the Cboe bars but missing in ohlcv.parquet) and the qa_bad exclusions, and whether either selects on
volatility (which could hide or fake an edge).

  python3 validation/v2b_coverage.py   -> validation/out/v2b_coverage.json
"""
import json

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

import vlib as V
from v2_raw_replication import et_frame

H0, H1 = pd.Timestamp("2026-01-02"), pd.Timestamp("2026-10-30")


def main():
    uni = pd.read_csv(V.COCKPIT / "data" / "universe.csv", dtype=str)
    us = set(uni[(uni.region == "US") & (~uni.sector.fillna("").isin(["ETF", "Other"]))].symbol)
    files = sorted((V.ROOT / "data" / "intraday" / "60r").glob("*.parquet"))
    t0 = int(pd.Timestamp("2025-11-15").timestamp())
    t1 = int(pd.Timestamp("2026-10-31").timestamp())
    bars = pads.dataset([str(f) for f in files]).to_table(
        filter=(pads.field("ts") >= t0) & (pads.field("ts") < t1)).to_pandas()
    bars = et_frame(bars)
    bars = bars[(bars.slot >= 570) & (bars.slot < 960)]
    day_last = bars[bars.symbol == "SPY"].groupby("edate").slot.max()
    bars = bars[bars.symbol.isin(us)].sort_values(["symbol", "ts"])
    g = bars.groupby(["symbol", "edate"])
    S = pd.DataFrame({"first_slot": g.slot.min(), "last_slot": g.slot.max(), "C": g.close.last()})
    orb = bars[bars.slot == 570].drop_duplicates(["symbol", "edate"], keep="last").set_index(["symbol", "edate"])
    S["or_v"], S["o_cboe"], S["P"] = orb.volume, orb.open, orb.close
    S = S.reset_index().rename(columns={"edate": "date"})
    cal = pd.DatetimeIndex(np.sort(day_last.index))
    ci = pd.Series(np.arange(len(cal)), index=cal)
    S["ci"] = S.date.map(ci)
    S = S.sort_values(["symbol", "date"])
    prev = S.groupby("symbol").shift(1)
    S["prevC"] = np.where(S.ci - prev.ci == 1, prev.C, np.nan)
    S["complete"] = (S.first_slot == 570) & (S.last_slot == S.date.map(day_last)) & (S.or_v > 0) & np.isfinite(S.prevC)
    syms = sorted(S.symbol.unique())
    V.log(f"Cboe sessions: {len(S):,} rows, {len(syms)} US symbols")

    # daily panel on the SPY calendar
    pnl = pads.dataset(str(V.COCKPIT / "data" / "ohlcv.parquet")).to_table(
        filter=(pads.field("symbol").isin(syms)) & (pads.field("date") >= pd.Timestamp("2025-09-01")),
        columns=["symbol", "date", "open", "high", "low", "close", "volume"]).to_pandas()
    pnl = pnl.drop_duplicates(["symbol", "date"], keep="last")
    bench = pd.read_parquet(V.COCKPIT / "data" / "benchmarks.parquet")
    pcal = pd.DatetimeIndex(np.sort(bench[(bench.symbol == "SPY") & (bench.date >= "2025-09-01")].date.unique()))
    W = {c: pnl.pivot(index="date", columns="symbol", values=c).reindex(pcal) for c in ("open", "close", "volume")}
    C, O, Vv = W["close"], W["open"], W["volume"]
    px = C.shift(1)
    dv20 = (C * Vv).rolling(20, min_periods=15).median().shift(1)
    gap = O / C.shift(1) - 1
    have_t, have_tm1 = C.notna() & O.notna(), C.shift(1).notna()
    long = pd.DataFrame({"px": px.stack(future_stack=True), "dv20": dv20.stack(future_stack=True),
                         "gap": gap.stack(future_stack=True), "have_t": have_t.stack(future_stack=True),
                         "have_tm1": have_tm1.stack(future_stack=True)})
    long.index.names = ["date", "symbol"]
    long = long.reset_index()
    X = S.merge(long, on=["symbol", "date"], how="left")
    X = X[(X.date >= H0) & (X.date <= H1)]
    X["have_t"] = X.have_t.fillna(False).astype(bool)
    X["have_tm1"] = X.have_tm1.fillna(False).astype(bool)
    X["elig_px_dv"] = (X.px >= 5) & (X.dv20 >= 1e7)
    X["mine"] = X.complete & X.elig_px_dv & np.isfinite(X.gap)
    dev = pd.read_parquet(V.ROOT / "data" / "d1h_dataset.parquet", columns=["symbol", "date", "qa_bad", "gap", "or_ret"])
    dev["symbol"] = dev.symbol.astype(str)
    dev = dev[(dev.date >= H0) & (dev.date <= H1)]
    dev["dev"] = True
    M = X.merge(dev[["symbol", "date", "dev", "qa_bad"]], on=["symbol", "date"], how="outer")
    M["dev"] = M.dev.fillna(False).astype(bool)
    M["mine"] = M.mine.fillna(False).astype(bool)
    res = dict(holdout_sessions=int(M.date.nunique()),
               validator_rows=int(M.mine.sum()), developer_rows=int(M.dev.sum()),
               both=int((M.mine & M.dev).sum()), only_validator=int((M.mine & ~M.dev).sum()),
               only_developer=int((~M.mine & M.dev).sum()))
    ov = M[M.mine & ~M.dev]
    res["only_validator_examples"] = ov[["symbol", "date", "px", "dv20"]].head(8).astype(str).to_dict("records")
    od = M[~M.mine & M.dev]
    res["only_developer_reasons"] = dict(
        incomplete_cboe=int((~od.complete.fillna(False).astype(bool)).sum()),
        px_dv_fail=int((~od.elig_px_dv.fillna(False).astype(bool)).sum()),
        no_validator_row=int(od.px.isna().sum()))
    # ---- daily-panel holes: complete Cboe sessions, px/dv eligible on the last known values, panel day t or t-1 missing
    cb = X[X.complete].copy()
    last_px = C.ffill().shift(1).stack(future_stack=True)
    last_dv = (C * Vv).ffill().rolling(20, min_periods=15).median().shift(1).stack(future_stack=True)
    lk = pd.DataFrame({"lpx": last_px, "ldv": last_dv})
    lk.index.names = ["date", "symbol"]
    cb = cb.merge(lk.reset_index(), on=["symbol", "date"], how="left")
    cb["hole"] = ~(cb.have_t & cb.have_tm1)
    elig = cb[(cb.lpx >= 5) & (cb.ldv >= 1e7)]
    elig = elig.assign(cboe_gap=(elig.o_cboe / elig.prevC - 1).abs(), or_abs=(elig.P / elig.o_cboe - 1).abs())
    hs = elig[elig.hole]
    res["panel_holes"] = dict(
        eligible_complete_cboe_name_days=int(len(elig)), hole_name_days=int(len(hs)),
        hole_share_pct=round(float(len(hs) / max(len(elig), 1) * 100), 3),
        hole_symbols=int(hs.symbol.nunique()),
        hole_days_by_month=hs.groupby(hs.date.dt.to_period("M")).size().astype(int).rename(str).to_dict(),
        median_abs_cboe_gap_hole_pct=float(hs.cboe_gap.median() * 100),
        median_abs_cboe_gap_nonhole_pct=float(elig[~elig.hole].cboe_gap.median() * 100),
        share_abs_gap_gt5pct_hole=float((hs.cboe_gap > 0.05).mean() * 100),
        share_abs_gap_gt5pct_nonhole=float((elig[~elig.hole].cboe_gap > 0.05).mean() * 100),
        median_abs_or_ret_hole_pct=float(hs.or_abs.median() * 100),
        median_abs_or_ret_nonhole_pct=float(elig[~elig.hole].or_abs.median() * 100),
        worst_symbols=hs.symbol.value_counts().head(10).astype(int).to_dict())
    # ---- qa_bad exclusions in the developer's hold-out rows
    qd = dev.assign(agap=dev.gap.abs())
    res["qa_bad"] = dict(share_pct=float(qd.qa_bad.mean() * 100), n=int(qd.qa_bad.sum()),
                         share_when_abs_gap_gt5pct=float(qd[qd.agap > 0.05].qa_bad.mean() * 100),
                         share_when_abs_gap_lt1pct=float(qd[qd.agap < 0.01].qa_bad.mean() * 100),
                         share_of_abs_gap_gt10pct_rows_excluded=float(qd[qd.agap > 0.10].qa_bad.mean() * 100),
                         n_abs_gap_gt10pct=int((qd.agap > 0.10).sum()))
    V.dump(res, "v2b_coverage.json")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
