"""Feature-timing audit for D0 (gate S6, part 2) -- a perturbation (causality) test, not a code read.

For a sample of names and several test sessions t*, perturb the session-t* bar and recompute every feature with the
production code (features_daily.daily_features + add_earnings). A feature passes if rows <= t* are bit-identical
(NaN-equal) to the unperturbed run, with the documented exceptions:
  A  H/L/C/V of t* perturbed      -> NO feature row <= t* may change (labels must change: sanity)
  B  O of t* perturbed            -> rows < t* unchanged; row t* may change only for the open-known gap family
                                      {gap, gap_atr, gap_x, e_gap_rxn}
  C  SPY H/L/C + VIX close of t*  -> no feature row <= t* may change (y_oc_x must change: sanity)
  D  SPY open of t*               -> row t* may change only for {spy_gap, gap_x}
Also: earnings-flag placement by ledger session (before_open -> same session; after_close / during_market -> next
session at a 09:30 decision) and a hand trace of two dataset rows against the raw parquet files.
Output: results/d0_timing_audit.json.   Run: python3 code/audit_timing_d0.py  (~2 min, < 2 GB)
"""
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features_daily as fd  # noqa: E402

ROOT = fd.ROOT
OUT = ROOT / "results" / "d0_timing_audit.json"
GAP_FAM = {"gap", "gap_atr", "gap_x", "e_gap_rxn"}
FEATS = fd.DAILY_FEATS + ["dv20", "px"]


def feats(P, bench):
    F = fd.daily_features(P, bench)
    return fd.add_earnings(P, F, decision_et="09:30")


def same(a, b):
    return bool(np.array_equal(a, b, equal_nan=True))


def sub_panel(P, idx):
    return fd.Panel(P.cal, P.syms[idx], P.O[:, idx].copy(), P.H[:, idx].copy(), P.L[:, idx].copy(),
                    P.C[:, idx].copy(), P.V[:, idx].copy(), P.sector[idx])


def main():
    t0 = time.time()
    long = fd.load_us_daily(start="2015-06-01", end="2026-10-30")
    bench = fd.load_bench()
    bench = bench[bench.date <= pd.Timestamp("2026-10-30")].reset_index(drop=True)
    P = fd.make_panel(long)
    del long
    rng = np.random.default_rng(7)
    idx = np.sort(rng.choice(len(P.syms), 200, replace=False))
    if "AAPL" in set(P.syms):
        idx = np.unique(np.r_[idx, list(P.syms).index("AAPL")])
    base = sub_panel(P, idx)
    F0 = feats(base, bench)
    cal = pd.DatetimeIndex(P.cal)
    tstars = [int(np.searchsorted(cal, pd.Timestamp(d))) for d in
              ("2016-09-15", "2018-03-07", "2020-03-16", "2022-06-13", "2025-07-01", "2026-10-29")]
    res = {f: {"A": True, "B": True, "C": True, "D": True} for f in FEATS}
    sanity = {"A_label_changed": True, "C_label_changed": True, "B_gap_changed": True, "D_spy_gap_changed": True}
    for ts in tstars:
        # A: H/L/C/V of t*
        Pa = sub_panel(P, idx)
        f = np.exp(rng.normal(0, 0.05, Pa.C.shape[1]))
        Pa.C[ts] = Pa.C[ts] * f
        Pa.H[ts] = np.fmax(np.fmax(Pa.H[ts], Pa.C[ts]), Pa.O[ts]) * 1.03
        Pa.L[ts] = np.fmin(np.fmin(Pa.L[ts], Pa.C[ts]), Pa.O[ts]) * 0.97
        Pa.V[ts] = Pa.V[ts] * 3.0
        Fa = feats(Pa, bench)
        for k in FEATS:
            res[k]["A"] &= same(Fa[k][:ts + 1], F0[k][:ts + 1])
        sanity["A_label_changed"] &= not same(Fa["y_oc"][ts], F0["y_oc"][ts])
        # B: O of t*
        Pb = sub_panel(P, idx)
        Pb.O[ts] = Pb.O[ts] * 1.04
        Fb = feats(Pb, bench)
        for k in FEATS:
            ok = same(Fb[k][:ts], F0[k][:ts]) and (k in GAP_FAM or same(Fb[k][ts], F0[k][ts]))
            res[k]["B"] &= ok
        sanity["B_gap_changed"] &= not same(Fb["gap"][ts], F0["gap"][ts])
        # C: SPY H/L/C and VIX close of t*;  D: SPY open of t*
        d = cal[ts]
        bc = bench.copy()
        sel = (bc.symbol == "SPY") & (bc.date == d)
        bc.loc[sel, ["close", "high", "low"]] = bc.loc[sel, ["close", "high", "low"]].to_numpy() * [1.02, 1.03, 0.97]
        bc.loc[(bc.symbol == "^VIX") & (bc.date == d), "close"] *= 1.10
        Fc = feats(sub_panel(P, idx), bc)
        for k in FEATS:
            res[k]["C"] &= same(Fc[k][:ts + 1], F0[k][:ts + 1])
        sanity["C_label_changed"] &= not same(Fc["y_oc_x"][ts], F0["y_oc_x"][ts])
        bd = bench.copy()
        bd.loc[(bd.symbol == "SPY") & (bd.date == d), "open"] *= 1.01
        Fd = feats(sub_panel(P, idx), bd)
        for k in FEATS:
            ok = same(Fd[k][:ts], F0[k][:ts]) and (k in {"spy_gap", "gap_x"} or same(Fd[k][ts], F0[k][ts]))
            res[k]["D"] &= ok
        sanity["D_spy_gap_changed"] &= not same(Fd["spy_gap"][ts], F0["spy_gap"][ts])
        print(f"t*={d.date()} done {time.time() - t0:.0f}s", flush=True)

    # earnings placement by ledger session at a 09:30 decision
    con = duckdb.connect()
    e = con.execute(f"""select symbol, reaction_date, event_date, session, accepted_et from read_parquet('{fd.EARN}')
                        where reaction_date is not null and kind in ('quarterly','prelim') and status='reported'
                          and reaction_date >= '2016-08-01' and reaction_date <= '2026-10-28'""").df()
    syms = {s: j for j, s in enumerate(base.syms)}
    e = e[e.symbol.isin(syms)]
    place = {}
    for sess, g in e.groupby(e["session"].fillna("none")):
        offs = []
        for s, rd in zip(g.symbol, pd.to_datetime(g.reaction_date)):
            j = syms[s]
            p0 = int(cal.searchsorted(rd))
            hits = np.nonzero(F0["e_rxn"][max(p0 - 2, 0):p0 + 3, j] > 0)[0]
            offs.append(int(hits[0]) + max(p0 - 2, 0) - p0 if len(hits) else None)
        vc = pd.Series(offs, dtype="object").value_counts(dropna=False).to_dict()
        place[sess] = {str(k): int(v) for k, v in vc.items()}

    # hand trace of two dataset rows vs raw parquet
    trace = []
    ds = ROOT / "data" / "d0_dataset.parquet"
    if ds.exists():
        con2 = duckdb.connect()
        for sym, day in (("AAPL", "2026-10-29"), ("AAPL", "2019-05-15")):
            row = con2.execute(f"select * from read_parquet('{ds}') where symbol='{sym}' and date='{day}'").df()
            raw = con2.execute(f"select date, open, high, low, close, volume from read_parquet('{fd.OHLCV}') "
                               f"where symbol='{sym}' and date <= '{day}' order by date desc limit 2").df()
            spy = con2.execute(f"select date, open, close from read_parquet('{fd.BENCH}') where symbol='SPY' "
                               f"and date <= '{day}' order by date desc limit 2").df()
            if len(row) and len(raw) == 2:
                t, p = raw.iloc[0], raw.iloc[1]
                hand = {"gap": t.open / p.close - 1, "y_oc": t.close / t.open - 1,
                        "y_oc_x": (t.close / t.open - 1) - (spy.iloc[0].close / spy.iloc[0].open - 1),
                        "spy_gap": spy.iloc[0].open / spy.iloc[1].close - 1, "px": p.close,
                        "clv1": (p.close - p.low) / (p.high - p.low)}
                trace.append({"symbol": sym, "date": day,
                              **{k: {"hand": round(float(v), 6), "dataset": round(float(row.iloc[0][k]), 6),
                                     "match": bool(abs(float(v) - float(row.iloc[0][k])) < 1e-4 * max(1, abs(v)))}
                                 for k, v in hand.items()}})
    rows = [{"feature": k, "family": next((fam for fam, fs in fd.FAMILIES.items() if k in fs), "size/cost"),
             "timing": ("O[t] (open print) + bars <= t-1" if k in GAP_FAM | {"spy_gap"} else "bars <= t-1"),
             **{p: res[k][p] for p in "ABCD"}, "pass": all(res[k].values())} for k in FEATS]
    out = {"test_sessions": [str(cal[t].date()) for t in tstars], "n_names": int(len(idx)),
           "features": rows, "all_pass": bool(all(r["pass"] for r in rows) and all(sanity.values())),
           "sanity": sanity, "earnings_placement_offset_sessions": place, "hand_trace": trace,
           "notes": ["calendar: make_panel drops session dates with < 50% of the centred 21-date median name count "
                     "(holiday artefacts) -- affects which dates exist, not feature values",
                     "universe mask requires the day-t close (label availability) -- standard evaluation filter",
                     "earnings: offset 0 = flagged on the ledger reaction session; 1 = moved to the next session "
                     "(during_market filings at a 09:30 decision, fix 2026-11-03)"],
           "runtime_s": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({"all_pass": out["all_pass"], "sanity": sanity, "fails": [r["feature"] for r in rows if not r["pass"]],
                      "placement": place, "trace": trace}, indent=1, default=str))


if __name__ == "__main__":
    main()
