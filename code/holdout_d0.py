"""D0 one-time hold-out evaluation (SPEC §4/§5): 2025-07-01..2026-10-30, read ONCE after the champion is fixed.

  1. requires results/d0_dev_selection.json (champion fixed on dev folds) and the timing audit
  2. writes state/D0_HOLDOUT_READ + an experiments.log line BEFORE any hold-out row is loaded; refuses a second read
     unless --reread "<reason>" (the reason is logged and must be reported)
  3. retrains the champion on ALL dev rows with seeds 1..3 (models/d0_champion_s{1,2,3}.*), ensemble = mean score
  4. books LS10 (primary) / L10 / S10 / LS5 / LS20 / liquid-only LS10, baselines R2 / R3, IC, placebo, gates S1..S6
Outputs: results/d0_holdout.json, results/d0_holdout_daily.csv, results/d0_holdout_scores.parquet
Run (detached): nohup python3 code/holdout_d0.py > state/d0_holdout.log 2>&1 &
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d0_common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

SEL = C.RES / "d0_dev_selection.json"
AUDIT = C.RES / "d0_timing_audit.json"
MARK = C.ROOT / "state" / "D0_HOLDOUT_READ"
OUT = C.RES / "d0_holdout.json"
DAILY = C.RES / "d0_holdout_daily.csv"
SCORES = C.RES / "d0_holdout_scores.parquet"


def save_model(m, seed):
    C.MODELS.mkdir(exist_ok=True)
    if m.cand["family"] == "xgb":
        p = C.MODELS / f"d0_champion_s{seed}.json"
        m.model.save_model(str(p))
    else:
        p = C.MODELS / f"d0_champion_s{seed}.pkl"
        p.write_bytes(pickle.dumps(m.model))
    return p.name


def stats(dates, x):
    return C.series_stats(dates, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reread", default="")
    args = ap.parse_args()
    if not SEL.exists():
        raise SystemExit("champion not fixed: results/d0_dev_selection.json missing")
    audit = json.loads(AUDIT.read_text())
    sel = json.loads(SEL.read_text())
    if MARK.exists() and not args.reread:
        raise SystemExit(f"hold-out already read ({MARK.read_text().strip()}); pass --reread '<reason>' to re-run")
    cand = next(c for c in C.grid() if c["name"] == sel["champion"]["name"])
    note = (f"HOLDOUT-READ champion={cand['name']} trained on ALL dev rows, seeds 1-3 (mean score); period "
            f"{C.HO_START}..{C.HO_END}; S6 reading (pre-declared): placebo = day-t scores vs the same names' NEXT-session "
            f"y_oc_x, pass iff |NW t| < 2 for BOTH the LS10 gross and the daily IC, AND the timing audit passes"
            + (f" | RE-READ reason: {args.reread}" if args.reread else ""))
    C.explog(note)
    MARK.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + " " + note + "\n" + (MARK.read_text() if MARK.exists() else ""))
    t0 = time.time()
    # ---------------------------------------------------------------- retrain on all dev rows
    meta, X = C.load("dev")
    cols = C.cols_for(cand)
    y = meta["y_rg"].to_numpy(np.float32)
    Xd = X if len(cols) == X.shape[1] else np.ascontiguousarray(X[:, cols])
    del X
    models, files = [], []
    for seed in (1, 2, 3):
        ts = time.time()
        m = C.fit(cand, Xd, y, seed=seed)
        models.append(m)
        files.append(save_model(m, seed))
        C.log(f"champion {cand['name']} seed {seed} trained on {len(y):,} dev rows in {time.time() - ts:.0f}s")
    del Xd, meta
    # ---------------------------------------------------------------- score the hold-out once
    hm, HX = C.load("holdout")
    HXc = HX if len(cols) == HX.shape[1] else HX[:, cols]
    per_seed = np.column_stack([m.predict(HXc) for m in models])
    score = per_seed.mean(1)
    seed_corr = float(np.corrcoef(per_seed.T)[np.triu_indices(3, 1)].mean())
    del HX, HXc
    pd.DataFrame({"date": hm.date, "symbol": hm.symbol.astype(str), "score": score.astype(np.float32)}).to_parquet(SCORES)
    C.log(f"hold-out scored: {len(hm):,} rows {hm.date.min().date()}..{hm.date.max().date()}")
    dates = hm["date"].to_numpy()
    yx = hm["y_oc_x"].to_numpy(np.float64)
    cost = hm["cost_bp"].to_numpy(np.float64)
    tb = C.tiebreak_key(hm)
    liq = hm["liquid"].to_numpy()
    ud, ic = C.daily_ic(dates, score, yx)
    books = {
        "LS10": C.book_daily(dates, score, yx, cost, 10, "ls", tb=tb),
        "L10": C.book_daily(dates, score, yx, cost, 10, "long", tb=tb),
        "S10": C.book_daily(dates, score, yx, cost, 10, "short", tb=tb),
        "LS5": C.book_daily(dates, score, yx, cost, 5, "ls", tb=tb),
        "LS20": C.book_daily(dates, score, yx, cost, 20, "ls", tb=tb),
        "liquid_LS10": C.book_daily(dates, score, yx, cost, 10, "ls", mask=liq, tb=tb),
    }
    gap = hm["gap"].to_numpy(np.float64)
    r2 = C.rule_book(dates, gap, yx, cost, np.ones(len(hm), bool), 10, "fade", 0.02, tb=tb)
    r3 = C.rule_book(dates, gap, yx, cost, hm["e_rxn"].to_numpy() > 0, 10, "cont", tb=tb)
    # placebo: same scores vs the NEXT session's label of the same names
    yn = hm["y_oc_x_next"].to_numpy(np.float64)
    _, pic = C.daily_ic(dates, score, yn)
    pls = C.book_daily(dates, score, yn, cost, 10, "ls", tb=tb)
    # ---------------------------------------------------------------- statistics
    B = {k: stats(v["dates"], v["net"]) for k, v in books.items()}
    for k, v in books.items():
        B[k]["gross_bp"] = float(np.nanmean(v["gross"]) * 1e4)
        B[k]["gross_t"] = C.nw_t(v["gross"])
    base = {"R2": stats(r2["dates"], r2["net"]), "R3": stats(r3["dates"], r3["net"])}
    for k, v in (("R2", r2), ("R3", r3)):
        base[k]["gross_bp"] = float(np.mean(v["gross"]) * 1e4)
        base[k]["days_traded"] = int(((v["n_long"] + v["n_short"]) > 0).sum())
        base[k]["avg_names"] = float(np.mean(v["n_long"] + v["n_short"]))
    best_base = max(("R2", "R3"), key=lambda k: base[k]["mean_bp"])
    bdf = pd.DataFrame({"date": r2["dates"], "R2": r2["net"], "R3": r3["net"]}).set_index("date")
    ls = pd.Series(books["LS10"]["net"], index=books["LS10"]["dates"])
    diff = (ls - bdf[best_base]).dropna()
    ic_mean, ic_t = float(np.nanmean(ic)), C.nw_t(ic)
    plc = {"ic_mean": float(np.nanmean(pic)), "ic_t": C.nw_t(pic), "ls10_gross_bp": float(np.nanmean(pls["gross"]) * 1e4),
           "ls10_gross_t": C.nw_t(pls["gross"]), "n_days": int(np.isfinite(pic).sum()),
           "definition": "day-t champion scores vs the same names' session t+1 y_oc_x"}
    gates = [
        {"id": "S1", "label": "LS-10 net mean > 0 and NW t >= 2", "value": [B["LS10"]["mean_bp"], B["LS10"]["t"]],
         "threshold": "> 0 bp and t >= 2.0", "pass": bool(B["LS10"]["mean_bp"] > 0 and B["LS10"]["t"] >= 2.0)},
        {"id": "S2", "label": "daily IC mean > 0 and NW t >= 2", "value": [ic_mean, ic_t],
         "threshold": "> 0 and t >= 2.0", "pass": bool(ic_mean > 0 and ic_t >= 2.0)},
        {"id": "S3", "label": "share of calendar months LS-10 net > 0", "value": B["LS10"]["months_pos"],
         "threshold": ">= 0.60", "pass": bool(B["LS10"]["months_pos"] >= 0.60)},
        {"id": "S4", "label": "liquid-only LS-10 net mean > 0", "value": B["liquid_LS10"]["mean_bp"],
         "threshold": "> 0 bp", "pass": bool(B["liquid_LS10"]["mean_bp"] > 0)},
        {"id": "S5", "label": f"LS-10 net minus best rule baseline ({best_base}), paired daily mean",
         "value": float(diff.mean() * 1e4), "threshold": "> 0 bp", "pass": bool(diff.mean() > 0),
         "paired_t": C.nw_t(diff.to_numpy())},
        {"id": "S6", "label": "placebo (next-session labels) |t| < 2 for LS-10 gross and IC; timing audit passes",
         "value": [plc["ls10_gross_t"], plc["ic_t"], audit["all_pass"]], "threshold": "|t| < 2, |t| < 2, audit pass",
         "pass": bool(abs(plc["ls10_gross_t"]) < 2 and abs(plc["ic_t"]) < 2 and audit["all_pass"])},
    ]
    # ---------------------------------------------------------------- diagnostics
    q = pd.PeriodIndex(pd.DatetimeIndex(ud), freq="Q")
    by_q = pd.DataFrame({"ic": ic, "ls10_net": books["LS10"]["net"], "ls10_gross": books["LS10"]["gross"]},
                        index=q).groupby(level=0).agg(["mean", "count"])
    by_quarter = [{"quarter": str(k), "ic": float(r[("ic", "mean")]), "ls10_net_bp": float(r[("ls10_net", "mean")] * 1e4),
                   "ls10_gross_bp": float(r[("ls10_gross", "mean")] * 1e4), "n_days": int(r[("ic", "count")])}
                  for k, r in by_q.iterrows()]
    st, en = C.day_blocks(dates)
    vix_day = hm["vix"].to_numpy()[st]
    reg = {}
    for lab, msk in (("vix_lt_20", vix_day < 20), ("vix_ge_20", vix_day >= 20)):
        reg[lab] = {"n_days": int(msk.sum()), "ic": float(np.nanmean(ic[msk])) if msk.any() else None,
                    "ls10_net_bp": float(np.nanmean(books["LS10"]["net"][msk]) * 1e4) if msk.any() else None}
    dec = np.zeros(10)
    cnt = 0
    for a, b in zip(st, en):
        s, v = score[a:b], yx[a:b]
        r = np.floor(C.rankdata(s) / (len(s) + 1e-9) * 10).astype(int).clip(0, 9)
        dec += np.array([v[r == d].mean() for d in range(10)])
        cnt += 1
    deciles = [float(x) for x in dec / cnt * 1e4]
    sens = {}
    for mult in (0.0, 0.5, 1.0, 2.0):
        bk = C.book_daily(dates, score, yx, cost * mult, 10, "ls", tb=tb)
        sens[f"cost_x{mult:g}"] = float(np.nanmean(bk["net"]) * 1e4)
    g = books["LS10"]["gross"]
    gs = np.sort(g[np.isfinite(g)])[::-1]
    conc = {"top5_days_share_of_gross_sum": float(gs[:5].sum() / gs.sum()) if gs.sum() != 0 else None,
            "gross_bp_ex_top5_days": float(gs[5:].mean() * 1e4)}
    picks_cost = []
    for a, b in zip(st, en):
        o = np.lexsort((tb[a:b], score[a:b]))
        picks_cost.append(np.r_[cost[a:b][o[:10]], cost[a:b][o[-10:]]].mean())
    out = {"period": [C.HO_START, C.HO_END], "first_day": str(pd.Timestamp(ud[0]).date()),
           "last_day": str(pd.Timestamp(ud[-1]).date()), "n_days": int(len(ud)), "rows": int(len(hm)),
           "champion": {"name": cand["name"], "config": sel["champion"]["config"], "model_files": files,
                        "seed_score_corr": seed_corr, "ic_mean": ic_mean, "ic_t": ic_t, "books": B},
           "baselines": base, "best_baseline": best_base, "gates": gates, "placebo": plc,
           "verdict": "FIT WITH CONDITIONS" if all(gt["pass"] for gt in gates) else "NOT FIT",
           "by_quarter": by_quarter, "vix_regime": reg, "score_deciles_mean_y_oc_x_bp": deciles,
           "cost_sensitivity_ls10_net_bp": sens, "concentration": conc,
           "ls10_avg_cost_bp_per_side": float(np.mean(picks_cost)), "runtime_s": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(out, indent=1, default=float))
    daily = pd.DataFrame({"date": pd.DatetimeIndex(ud).date, "n_universe": en - st, "ic": ic,
                          **{f"{k}_net": v["net"] for k, v in books.items()},
                          "LS10_gross": books["LS10"]["gross"], "R2_net": r2["net"], "R3_net": r3["net"],
                          "R2_n_long": r2["n_long"], "R2_n_short": r2["n_short"], "R3_n_long": r3["n_long"],
                          "R3_n_short": r3["n_short"], "placebo_ic": pic, "placebo_LS10_gross": pls["gross"]})
    daily.to_csv(DAILY, index=False, float_format="%.6g")
    C.log(f"HOLD-OUT {cand['name']}: IC {ic_mean:+.4f} (t {ic_t:.2f}); LS10 net {B['LS10']['mean_bp']:+.2f}bp "
          f"(t {B['LS10']['t']:.2f}); gates {[(gt['id'], gt['pass']) for gt in gates]} -> {out['verdict']}")


if __name__ == "__main__":
    with threadpool_limits(limits=C.NTHREADS):
        main()
