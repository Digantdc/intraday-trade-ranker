import sys, time
sys.path.insert(0, "code")
import numpy as np, pandas as pd
import features_daily as fd
t0 = time.time()
long = fd.load_us_daily(start="2015-06-01")
bench = fd.load_bench()
P = fd.make_panel(long)
F = fd.daily_features(P, bench)
F = fd.add_earnings(P, F)
m = fd.universe_mask(F)
print(f"panel {P.C.shape} cal {P.cal[0]}..{P.cal[-1]} built in {time.time()-t0:.0f}s; universe cells {m.sum():,}; per-day median {np.median(m.sum(1)[m.sum(1)>0]):.0f}")
j = list(P.syms).index("AAPL"); t = list(pd.DatetimeIndex(P.cal)).index(pd.Timestamp("2026-10-29"))
print("AAPL 2026-10-29 pre-open view:", {k: round(float(F[k][t, j]), 5) for k in ["px", "atr_pct", "r1", "gap", "y_oc", "y_oc_x", "clv1", "rvol1", "e_rxn", "e_days_since", "spy_gap", "vix"]})
print("raw bars 10-28/10-29:", P.O[t-1:t+1, j], P.C[t-1:t+1, j])
print("e_rxn share in universe:", float(F["e_rxn"][m].mean()))
for k in fd.DAILY_FEATS:
    v = F[k][m]; print(f"{k:16s} nan%={np.isnan(v).mean()*100:5.1f} mean={np.nanmean(v): .4f}")
