"""Build the D0 dataset for M-030 (decision = 09:30 ET open print; label = open->close excess vs SPY).

Universe cells 2016-07-06 -> 2026-10-30 (benchmarks.parquet, hence y_oc_x, start 2016-07-06; the SPEC hold-out ends
2026-10-30, bars after it are ignored). Output: data/d0_dataset.parquet (+ results/d0_data_profile.json).

Memory: features_daily works column-wise on wide (dates x symbols) float64 matrices; on the full 3.7k-name panel that is
~130 matrices (~11 GB). We therefore compute it per symbol chunk (CHUNK names) -> peak RSS < ~2.5 GB, then compute the
per-day cross-sectional ranks and write one parquet row group per calendar year.

Columns: date, symbol, sector | DAILY_FEATS raw (float32) | <f>_rk per-day pct rank (market family = 0.5: constant
across stocks within a day, so it carries no cross-sectional rank) | y_oc, y_oc_x, y_rg (per-day rank-gauss of y_oc_x,
training label), y_oc_x_next (placebo: same name, next session) | dv20, px, cost_bp (per side), tier_bp, liquid.

Run: OMP_NUM_THREADS=4 python3 code/build_d0.py     (~2-4 min)
"""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features_daily as fd  # noqa: E402

ROOT = fd.ROOT
OUT = ROOT / "data" / "d0_dataset.parquet"
PROFILE = ROOT / "results" / "d0_data_profile.json"
START, END = "2016-07-06", "2026-10-30"
HOLDOUT_START = "2025-07-01"
CHUNK = 300
CONST_FEATS = list(fd.FAMILIES["market"])
RANK_FEATS = fd.DAILY_FEATS
EXTRA = ["y_oc", "y_oc_x", "y_oc_x_next", "dv20", "px"]


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # macOS: bytes


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg} [peak RSS {rss_gb():.2f} GB]", flush=True)


def build_long():
    long = fd.load_us_daily(start="2015-06-01", end=END)
    bench = fd.load_bench()
    bench = bench[bench.date <= pd.Timestamp(END)]
    P = fd.make_panel(long)
    del long
    log(f"panel {P.C.shape} {P.cal[0]}..{P.cal[-1]}")
    cal = pd.DatetimeIndex(P.cal)
    in_rng = np.asarray((cal >= pd.Timestamp(START)) & (cal <= pd.Timestamp(END)))
    frames, n_rxn_old, n_rxn_new = [], 0, 0
    for c0 in range(0, len(P.syms), CHUNK):
        sl = slice(c0, c0 + CHUNK)
        Pc = fd.Panel(P.cal, P.syms[sl], P.O[:, sl], P.H[:, sl], P.L[:, sl], P.C[:, sl], P.V[:, sl], P.sector[sl])
        F = fd.daily_features(Pc, bench)
        F = fd.add_earnings(Pc, F, decision_et="09:30")
        F["y_oc_x_next"] = fd.sh(F["y_oc_x"], -1)
        with np.errstate(invalid="ignore"):
            m = fd.universe_mask(F) & in_rng[:, None] & np.isfinite(F["y_oc_x"])
        df = fd.to_long(Pc, F, m, RANK_FEATS + EXTRA)
        df["symbol"] = pd.Categorical(df["symbol"], categories=P.syms)
        df["sector"] = pd.Categorical(df["sector"], categories=np.unique(P.sector))
        frames.append(df)
        n_rxn_new += int(F["e_rxn"][m].sum())
        del F, Pc
    df = pd.concat(frames, ignore_index=True)
    del frames
    df = df.sort_values(["date", "symbol"], kind="mergesort").reset_index(drop=True)
    log(f"long frame {df.shape}")
    return df, n_rxn_new


def add_cols(d):
    cost, tier = fd.tier_cost_bp(d["dv20"].to_numpy(np.float64), d["px"].to_numpy(np.float64))
    d["cost_bp"] = cost.astype(np.float32)
    d["tier_bp"] = tier.astype(np.float32)
    d["liquid"] = (d["dv20"] >= 1e8).to_numpy()
    g = d.groupby("date", sort=False)
    for c in RANK_FEATS:
        if c in CONST_FEATS:
            d[c + "_rk"] = np.float32(0.5)
        else:
            d[c + "_rk"] = g[c].rank(pct=True).astype(np.float32)
    r = g["y_oc_x"].rank(method="average")
    n = g["y_oc_x"].transform("count")
    d["y_rg"] = ndtri(((r - 0.5) / n).to_numpy(np.float64)).astype(np.float32)
    return d


def profile(df, n_rxn_new):
    yrs = df["date"].dt.year
    per_day = df.groupby("date").size()
    prof = {
        "rows": int(len(df)), "dates": int(df["date"].nunique()),
        "first": str(df["date"].min().date()), "last": str(df["date"].max().date()),
        "symbols": int(df["symbol"].nunique()),
        "dup_date_symbol": int(df.duplicated(["date", "symbol"]).sum()),
        "names_per_day_median_by_year": {int(y): float(v) for y, v in
                                         per_day.groupby(per_day.index.year).median().items()},
        "liquid_names_per_day_median_by_year": {int(y): float(v) for y, v in
                                                df[df.liquid].groupby("date").size().groupby(
                                                    lambda x: x.year).median().items()},
        "y_oc_x_mean_bp_by_year": {int(y): round(float(v) * 1e4, 2) for y, v in
                                   df.groupby(yrs)["y_oc_x"].mean().items()},
        "y_oc_mean_bp_by_year": {int(y): round(float(v) * 1e4, 2) for y, v in df.groupby(yrs)["y_oc"].mean().items()},
        "y_oc_abs_gt_50pct": int((df["y_oc"].abs() > 0.5).sum()),
        "gap_abs_gt_50pct": int((df["gap"].abs() > 0.5).sum()),
        "e_rxn_cells": int(n_rxn_new), "e_rxn_share": float(df["e_rxn"].mean()),
        "nan_pct_dev": {c: round(float(df.loc[df.date < HOLDOUT_START, c].isna().mean() * 100), 2) for c in RANK_FEATS},
        "nan_pct_holdout": {c: round(float(df.loc[df.date >= HOLDOUT_START, c].isna().mean() * 100), 2)
                            for c in RANK_FEATS},
        "cost_bp_per_side_mean": float(df["cost_bp"].mean()),
        "liquid_share": float(df["liquid"].mean()),
        "note": "universe = names in sp500-dashboard universe.csv region US (current listings only: no delisted "
                "names in ohlcv.parquet for US -> survivor panel)",
    }
    PROFILE.parent.mkdir(exist_ok=True)
    PROFILE.write_text(json.dumps(prof, indent=1))
    return prof


def main():
    t0 = time.time()
    df, n_rxn_new = build_long()
    df = add_cols(df)
    log("ranks + label done")
    assert df.duplicated(["date", "symbol"]).sum() == 0
    prof = profile(df, n_rxn_new)
    tmp = OUT.with_suffix(".parquet.tmp")
    writer = None
    for y, part in df.groupby(df["date"].dt.year, sort=True):
        tbl = pa.Table.from_pandas(part, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(tmp, tbl.schema, compression="zstd")
        writer.write_table(tbl)
    writer.close()
    tmp.replace(OUT)
    log(f"wrote {OUT} rows={prof['rows']:,} dates={prof['dates']} {prof['first']}..{prof['last']} "
        f"in {time.time() - t0:.0f}s")
    print(json.dumps({k: prof[k] for k in ("rows", "dates", "symbols", "dup_date_symbol",
                                           "names_per_day_median_by_year", "y_oc_x_mean_bp_by_year",
                                           "e_rxn_share", "liquid_share")}, indent=0))


if __name__ == "__main__":
    main()
