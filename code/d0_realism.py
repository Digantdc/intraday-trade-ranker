"""D0 decision-time realism tests (validation hypothesis in state/briefs/D0b_holdout.md).

D0 scores use the official open print (gap) and enter AT that print. Live, the print is known only after the auction.
Re-measure the SAME hold-out picks with entry at later real prices, exit at the close, on identical name-days:
  open (as tested) · 09:35 (5-min bars, last ~65 sessions) · 10:00 (30-min bars, top-1,500) · 10:30 (60-min bars)
and the IC vs labels that do not contain O(t) (shared-noise test).  -> results/D0_realism.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as ek  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
K = 10


def ls_stats(df, ycol, cost=True):
    """Daily LS-10 by D0 score on rows of df: long top-10, short bottom-10, label ycol (excess), net of 2x cost_bp."""
    out = []
    for d, g in df.groupby("date"):
        if len(g) < 2 * K:
            continue
        g = g.sort_values("score")
        lo, hi = g.head(K), g.tail(K)
        c = (2 * hi.cost_bp.to_numpy() / 1e4).mean() + (2 * lo.cost_bp.to_numpy() / 1e4).mean() if cost else 0
        out.append((d, 0.5 * (hi[ycol].mean() - lo[ycol].mean()) - 0.5 * c))
    s = pd.Series(dict(out))
    st = ek.book_stats(s)
    ic = ek.daily_ic(df.score.to_numpy(), df[ycol].to_numpy(), df.date.to_numpy())
    st.update(ic=round(float(ic.mean()), 4), ic_t=round(float(ek.nw_t(ic.to_numpy())), 2))
    return st


def p935():
    files = sorted(str(f) for f in (ROOT / "data" / "intraday" / "5r").glob("*.parquet"))
    b = pads.dataset(files, format="parquet").to_table().to_pandas()
    et = pd.to_datetime(b.ts.to_numpy(), unit="s", utc=True).tz_convert("America/New_York")
    b["date"] = et.tz_localize(None).normalize()
    b["slot"] = et.hour * 60 + et.minute
    b = b[b.slot == 570][["symbol", "date", "close"]].rename(columns={"close": "p935"})
    return b


def main():
    sc = pd.read_parquet(ROOT / "results" / "d0_holdout_scores.parquet")
    d0 = pd.read_parquet(ROOT / "data" / "d0_dataset.parquet", columns=["date", "symbol", "y_oc_x", "cost_bp"])
    base = sc.merge(d0, on=["date", "symbol"], how="inner")
    h = pd.read_parquet(ROOT / "data" / "d1h_dataset.parquet",
                        columns=["date", "symbol", "p_dec", "c_close", "y", "spy_rest", "qa_bad"])
    h = h[h.qa_bad == 0].rename(columns={"p_dec": "p1030", "y": "y_1030"})
    m = base.merge(h, on=["date", "symbol"], how="inner")
    out = {"note": "same D0 hold-out scores; identical name-days within each comparison; exit at the close; LS-10 net "
                   "of 2x cost_bp per leg (the D0 cost model)"}
    out["open_vs_1030"] = {"n_name_days": int(len(m)), "entry_open": ls_stats(m, "y_oc_x"), "entry_1030": ls_stats(m, "y_1030")}
    # 10:00 (30-min bars, top-1,500 names)
    p1 = ROOT / "data" / "d1_dataset.parquet"
    if p1.exists():
        d1 = pd.read_parquet(p1, columns=["date", "symbol", "y", "qa_bad"])
        d1 = d1[d1.qa_bad == 0].rename(columns={"y": "y_1000"}).drop(columns="qa_bad")
        m2 = m.merge(d1, on=["date", "symbol"], how="inner")
        out["open_vs_1000"] = {"n_name_days": int(len(m2)), "entry_open": ls_stats(m2, "y_oc_x"),
                               "entry_1000": ls_stats(m2, "y_1000"), "entry_1030": ls_stats(m2, "y_1030")}
    # 09:35 (5-min bars, last ~65 sessions)
    p5 = p935()
    spy5 = p5[p5.symbol == "SPY"].set_index("date").p935
    m3 = m.merge(p5, on=["date", "symbol"], how="inner")
    # SPY close/p935 from the 5-min SPY bars + SPY's close in the 60-min data (context rows are not in d1h; use spy_rest)
    m3["spy_935"] = m3.date.map(spy5)
    # SPY close: reconstruct from SPY 10:30 price and spy_rest is not possible without SPY's 10:30 price; use 5r SPY bars
    files = [str(ROOT / "data" / "intraday" / "5r" / "SPY.parquet")]
    s = pads.dataset(files, format="parquet").to_table().to_pandas()
    et = pd.to_datetime(s.ts.to_numpy(), unit="s", utc=True).tz_convert("America/New_York")
    s["date"] = et.tz_localize(None).normalize()
    spy_close = s.sort_values("ts").groupby("date").close.last()
    m3["spy_c"] = m3.date.map(spy_close)
    m3 = m3[np.isfinite(m3.spy_935) & np.isfinite(m3.spy_c) & (m3.p935 > 0)]
    m3["y_0935"] = (m3.c_close / m3.p935 - 1) - (m3.spy_c / m3.spy_935 - 1)
    out["open_vs_0935"] = {"n_name_days": int(len(m3)), "sessions": int(m3.date.nunique()),
                           "entry_open": ls_stats(m3, "y_oc_x"), "entry_0935": ls_stats(m3, "y_0935"),
                           "entry_1030": ls_stats(m3, "y_1030")}
    json.dump(out, open(ROOT / "results" / "D0_realism.json", "w"), indent=1, default=float)
    for k, v in out.items():
        if isinstance(v, dict):
            print(k, {kk: (vv if not isinstance(vv, dict) else {x: vv[x] for x in ("mean_bp", "t", "ic", "ic_t", "n_days")})
                      for kk, vv in v.items()})


if __name__ == "__main__":
    main()
