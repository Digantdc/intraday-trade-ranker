"""Reg SHO Rule 201 (short-sale restriction) flags for an opening-range dataset — evaluation only, never a feature.
ssr = the name fell >= 10% below the prior official close yesterday (restriction carries into today) OR has done so in
today's opening range (restriction starts immediately). Writes data/<dataset>_flags.parquet [symbol, date, ssr]."""
import sys
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
OHLCV = ROOT.parent / "sp500-dashboard" / "data" / "ohlcv.parquet"
name = sys.argv[1] if len(sys.argv) > 1 else "d1h_dataset"
ds = pd.read_parquet(ROOT / "data" / f"{name}.parquet", columns=["symbol", "date", "or_l", "prev_c_off"])
d = duckdb.connect().execute(f"select symbol, date, low, close from read_parquet('{OHLCV}') where date >= '2022-06-01'").df()
d = d.drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"])
g = d.groupby("symbol")
d["prev_low_drop"] = g.low.shift(1) / g.close.shift(2) - 1          # yesterday's low vs the close before it
ds = ds.merge(d[["symbol", "date", "prev_low_drop"]], on=["symbol", "date"], how="left")
ds["ssr"] = ((ds.prev_low_drop <= -0.10) | (ds.or_l / ds.prev_c_off - 1 <= -0.10)).astype(np.int8)
ds[["symbol", "date", "ssr"]].to_parquet(ROOT / "data" / f"{name}_flags.parquet", index=False)
print(f"{name}: ssr share {ds.ssr.mean()*100:.2f}% of {len(ds):,} name-days")
