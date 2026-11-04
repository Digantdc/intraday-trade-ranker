"""D0 dev walk-forward (SPEC §4) -- dev data only (2016-07-06..2025-06-30); the hold-out is never loaded here.

Phases (run detached: nohup python3 code/wf_d0.py <phase> ... > state/d0_wf.log 2>&1 &):
  timing   one fit per model family on the largest fold at a pilot session fraction -> extrapolated grid runtime
  grid     15 candidates x 15 expanding half-year folds (2018H1..2025H1), 1-session embargo, rank-gauss label;
           training sessions subsampled with a fixed seed (identical for every candidate) when --frac < 1.
           Resume-safe: results/d0_wf/grid/<cand>/f<k>.parquet (+ scores .npy) are skipped when present.
  select   aggregate -> results/d0_dev_selection.json (champion by mean daily IC; tie <= 0.002 -> simpler)
  family   feature-family study on dev folds: per-feature daily IC + NW t + BH (all dev test days), and family
           knock-out dIC of the champion config on folds KO_FOLDS (+ a seed-2 noise reference)
           -> results/d0_family_study.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d0_common as C  # noqa: E402  (sets thread env before numpy)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

GRID_DIR = C.WF / "grid"
SEL = C.RES / "d0_dev_selection.json"
FAM = C.RES / "d0_family_study.json"
TIMING = C.WF / "timing.json"


def eval_fold(meta_te, score, tb):
    dates = meta_te["date"].to_numpy()
    y = meta_te["y_oc_x"].to_numpy(np.float64)
    ud, ic = C.daily_ic(dates, score, y)
    bk = C.book_daily(dates, score, y, meta_te["cost_bp"].to_numpy(np.float64), k=10, side="ls", tb=tb)
    st, en = C.day_blocks(dates)
    return pd.DataFrame({"date": ud, "ic": ic, "ls10_gross": bk["gross"], "ls10_net": bk["net"], "n": en - st})


def run_one(cand, meta, X, tr, te, tb, seed=1, drop=()):
    cols = C.cols_for(cand, drop)
    y = meta["y_rg"].to_numpy(np.float32)
    t0 = time.time()
    m = C.fit(cand, X[np.ix_(tr, cols)] if len(cols) < X.shape[1] else X[tr], y[tr], seed=seed)
    t_fit = time.time() - t0
    s = m.predict(X[np.ix_(te, cols)] if len(cols) < X.shape[1] else X[te])
    res = eval_fold(meta.iloc[te], s, tb[te])
    return res, s, t_fit


def phase_timing(args):
    meta, X = C.load("dev")
    folds = C.dev_folds()
    tb = C.tiebreak_key(meta)
    sub = C.session_subsample(meta["date"].to_numpy(), args.frac)
    rows_per_fold = []
    for f in folds:
        tr, te, _ = C.fold_index(meta["date"].to_numpy(), f, sub)
        rows_per_fold.append(len(tr))
    f = folds[-1]
    tr, te, emb = C.fold_index(meta["date"].to_numpy(), f, sub)
    C.log(f"timing fold {f['name']} train rows {len(tr):,} (frac {args.frac}) test rows {len(te):,}")
    picks = ["ridge_a10", "hgb_d3", "hgb_dNone", "mlp_a0.0001", "xgb_d3_e0.1_m50", "xgb_d5_e0.03_m50"]
    out = {"frac": args.frac, "fold": f["name"], "train_rows_largest": int(len(tr)),
           "rows_per_fold": rows_per_fold, "fits": {}}
    for cand in [c for c in C.grid() if c["name"] in picks]:
        res, s, t_fit = run_one(cand, meta, X, tr, te, tb)
        out["fits"][cand["name"]] = {"sec": round(t_fit, 1), "ic": float(np.nanmean(res.ic))}
        C.log(f"timing {cand['name']}: {t_fit:.1f}s ic={np.nanmean(res.ic):+.4f}")
    # extrapolate: fit time ~ linear in training rows
    scale = sum(rows_per_fold) / rows_per_fold[-1]
    fam_sec = {"ridge": out["fits"]["ridge_a10"]["sec"],
               "hgb": (out["fits"]["hgb_d3"]["sec"] + out["fits"]["hgb_dNone"]["sec"]) / 2,
               "mlp": out["fits"]["mlp_a0.0001"]["sec"],
               "xgb": (out["fits"]["xgb_d3_e0.1_m50"]["sec"] + out["fits"]["xgb_d5_e0.03_m50"]["sec"]) / 2}
    n_by_fam = {"ridge": 3, "xgb": 8, "hgb": 2, "mlp": 2}
    est = sum(fam_sec[k] * n_by_fam[k] for k in fam_sec) * scale
    out["est_grid_minutes_at_frac"] = round(est / 60, 1)
    out["note"] = "fit time assumed linear in training rows; scale = sum(rows over folds)/rows(largest fold)"
    TIMING.parent.mkdir(parents=True, exist_ok=True)
    TIMING.write_text(json.dumps(out, indent=1))
    C.log(f"estimated grid runtime at frac {args.frac}: {est / 60:.1f} min")


def phase_grid(args):
    meta, X = C.load("dev")
    C.log(f"dev rows {len(meta):,} X {X.shape} {meta.date.min().date()}..{meta.date.max().date()}")
    folds = C.dev_folds()
    tb = C.tiebreak_key(meta)
    sub = C.session_subsample(meta["date"].to_numpy(), args.frac)
    cands = C.grid()
    if args.only:
        cands = [c for c in cands if c["name"] in args.only.split(",")]
    t_all = time.time()
    for f in folds:
        tr, te, emb = C.fold_index(meta["date"].to_numpy(), f, sub)
        for cand in cands:
            d = GRID_DIR / cand["name"]
            out = d / f"f{f['k']:02d}.parquet"
            if out.exists():
                continue
            d.mkdir(parents=True, exist_ok=True)
            res, s, t_fit = run_one(cand, meta, X, tr, te, tb)
            res["fold"] = f["name"]
            res.to_parquet(out)
            np.save(d / f"f{f['k']:02d}_scores.npy", s.astype(np.float32))
            C.log(f"{f['name']} {cand['name']:20s} train {len(tr):>9,} (embargo {str(emb)[:10]}) fit {t_fit:6.1f}s "
                  f"IC {np.nanmean(res.ic):+.4f} LS10net {np.nanmean(res.ls10_net) * 1e4:+7.2f}bp "
                  f"elapsed {(time.time() - t_all) / 60:.1f}m")
    (C.WF / "GRID_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    C.log("grid done")


def load_grid(name):
    d = GRID_DIR / name
    parts = sorted(d.glob("f*.parquet"))
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else None


def phase_select(args):
    folds = C.dev_folds()
    rows = []
    for cand in C.grid():
        r = load_grid(cand["name"])
        if r is None or r["fold"].nunique() < len(folds):
            raise SystemExit(f"incomplete grid for {cand['name']}")
        st = C.series_stats(r.date, r.ls10_net)
        rows.append({"name": cand["name"], "config": {k: v for k, v in cand.items() if k not in ("name", "complexity")},
                     "complexity": list(cand["complexity"]),
                     "ic_mean": float(np.nanmean(r.ic)), "ic_t": C.nw_t(r.ic.to_numpy()),
                     "ls10_gross_bp": float(np.nanmean(r.ls10_gross) * 1e4), "ls10_net_bp": st["mean_bp"],
                     "ls10_t": st["t"], "ls10_months_pos": st["months_pos"], "n_days": int(r.ic.notna().sum()),
                     "ic_by_fold": {fn: float(g.ic.mean()) for fn, g in r.groupby("fold", sort=False)}})
    best = max(r["ic_mean"] for r in rows)
    tied = [r for r in rows if r["ic_mean"] >= best - 0.002]
    champ = min(tied, key=lambda r: tuple(r["complexity"]))
    # dev baselines on the identical dev test days
    meta, _ = C.load("dev")
    days = sorted({d for r in [load_grid(champ["name"])] for d in r.date})
    m = meta[meta.date.isin(days)].reset_index(drop=True)
    tb = C.tiebreak_key(m)
    args_ = (m.date.to_numpy(), m.gap.to_numpy(np.float64), m.y_oc_x.to_numpy(np.float64), m.cost_bp.to_numpy(np.float64))
    r2 = C.rule_book(*args_, sel=np.ones(len(m), bool), k=10, direction="fade", min_abs_gap=0.02, tb=tb)
    r3 = C.rule_book(*args_, sel=m.e_rxn.to_numpy() > 0, k=10, direction="cont", tb=tb)
    base = {"R2": C.series_stats(r2["dates"], r2["net"]), "R3": C.series_stats(r3["dates"], r3["net"])}
    base["R2"]["gross_bp"] = float(np.mean(r2["gross"]) * 1e4)
    base["R3"]["gross_bp"] = float(np.mean(r3["gross"]) * 1e4)
    out = {"folds": [f["name"] for f in folds], "selection_rule": "highest mean daily IC over all dev test days; "
           "candidates within 0.002 of the best -> lowest complexity tuple (leaf/parameter budget, then stronger "
           "regularisation)", "best_ic": best, "tied": [r["name"] for r in tied],
           "champion": {"name": champ["name"], "config": champ["config"]}, "models": rows, "dev_baselines": base,
           "frac": json.loads(TIMING.read_text())["frac_used"] if TIMING.exists() and
           "frac_used" in json.loads(TIMING.read_text()) else None}
    SEL.write_text(json.dumps(out, indent=1, default=float))
    C.explog(f"SELECT champion={champ['name']} ic_mean={champ['ic_mean']:+.4f} (best {best:+.4f}; tied {out['tied']})")
    for r in sorted(rows, key=lambda r: -r["ic_mean"]):
        print(f"{r['name']:20s} IC {r['ic_mean']:+.4f} t {r['ic_t']:5.1f}  LS10 gross {r['ls10_gross_bp']:+6.1f} "
              f"net {r['ls10_net_bp']:+6.1f}bp t {r['ls10_t']:5.1f}")
    print("champion:", champ["name"], "| dev baselines:", {k: round(v["mean_bp"], 2) for k, v in base.items()})


def phase_family(args):
    sel = json.loads(SEL.read_text())
    cand = next(c for c in C.grid() if c["name"] == sel["champion"]["name"])
    meta, X = C.load("dev")
    folds = C.dev_folds()
    dates = meta["date"].to_numpy()
    y = meta["y_oc_x"].to_numpy(np.float64)
    test_mask = dates >= np.datetime64(folds[0]["test_start"])
    # 1) univariate daily Spearman IC per feature over all dev test days (2018-01..2025-06)
    feats = []
    mt, Xt = meta[test_mask].reset_index(drop=True), X[test_mask]
    for j, f in enumerate(C.RAW):
        if f in C.CONST_FEATS:
            feats.append({"feature": f, "ic": None, "ic_t": None, "p": None, "n_days": 0,
                          "note": "constant across stocks within a day: cross-sectional IC not measurable"})
            continue
        ud, ic = C.daily_ic(mt.date.to_numpy(), Xt[:, j].astype(np.float64), mt.y_oc_x.to_numpy(np.float64))
        t = C.nw_t(ic)
        feats.append({"feature": f, "ic": float(np.nanmean(ic)), "ic_t": t, "p": float(2 * norm.sf(abs(t))),
                      "n_days": int(np.isfinite(ic).sum()),
                      "ic_pos_halfyears": None})
    q = C.bh([r["p"] if r["p"] is not None else np.nan for r in feats])
    for r, qq in zip(feats, q):
        r["bh_q"] = None if not np.isfinite(qq) else float(qq)
    C.log("univariate feature ICs done")
    # 2) knock-out dIC on KO folds (same subsample + seed as the grid), plus seed-2 noise reference
    sub = C.session_subsample(dates, args.frac)
    tb = C.tiebreak_key(meta)
    full = load_grid(cand["name"])
    ko_names = [folds[k]["name"] for k in C.KO_FOLDS]
    full_ko = full[full.fold.isin(ko_names)]
    ko_dir = C.WF / "ko"
    runs = [("_seed2", (), 2)] + [(fam, tuple(fs), 1) for fam, fs in C.FAMILIES.items()]
    C.explog(f"FAMILY-KO champion={cand['name']} folds={ko_names} frac={args.frac} runs={[r[0] for r in runs]}")
    ko = {}
    for tag, drop, seed in runs:
        parts = []
        for k in C.KO_FOLDS:
            f = folds[k]
            out = ko_dir / tag / f"f{k:02d}.parquet"
            if out.exists():
                parts.append(pd.read_parquet(out))
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            tr, te, _ = C.fold_index(dates, f, sub)
            res, s, t_fit = run_one(cand, meta, X, tr, te, tb, seed=seed, drop=drop)
            res["fold"] = f["name"]
            res.to_parquet(out)
            parts.append(res)
            C.log(f"KO {tag:15s} {f['name']} fit {t_fit:.1f}s IC {np.nanmean(res.ic):+.4f}")
        r = pd.concat(parts, ignore_index=True)
        dic = r.ic.to_numpy() - full_ko.set_index("date").loc[r.date, "ic"].to_numpy()
        ko[tag] = {"ic": float(np.nanmean(r.ic)), "d_ic": float(np.nanmean(dic)), "d_ic_t": C.nw_t(dic),
                   "n_days": int(np.isfinite(dic).sum())}
    full_ic = float(np.nanmean(full_ko.ic))
    fams = []
    for fam, fs in C.FAMILIES.items():
        fr = [r for r in feats if r["feature"] in fs and r["ic_t"] is not None]
        bestf = min(fr, key=lambda r: r["bh_q"]) if fr else None
        dic = ko[fam]["d_ic"]
        a = dic <= -0.002
        b = bestf is not None and bestf["bh_q"] < 0.05
        verdict = "Helps" if (a and b) else ("Weak" if (a or b) else "No edge")
        fams.append({"family": fam, "features": fs, "best_feature": bestf["feature"] if bestf else None,
                     "ic": bestf["ic"] if bestf else None, "ic_t": bestf["ic_t"] if bestf else None,
                     "bh_q": bestf["bh_q"] if bestf else None, "ko_dic": dic, "ko_dic_t": ko[fam]["d_ic_t"],
                     "verdict": verdict, "ko_rule_met": bool(a), "bh_rule_met": bool(b),
                     "n_sig_features_bh05": int(sum(1 for r in fr if r["bh_q"] < 0.05))})
    out = {"champion": cand["name"], "ko_folds": ko_names, "full_ic_on_ko_folds": full_ic,
           "seed_noise_d_ic": ko["_seed2"]["d_ic"], "families": fams, "features": feats,
           "rule": "Helps = KO dIC <= -0.002 AND best-feature BH q < 0.05; Weak = one; No edge = neither",
           "univariate_period": f"{folds[0]['test_start'].date()}..{C.DEV_END} (all dev test days)"}
    FAM.write_text(json.dumps(out, indent=1, default=float))
    for r in fams:
        print(f"{r['family']:15s} best {str(r['best_feature']):14s} IC {r['ic'] if r['ic'] is None else round(r['ic'], 4)} "
              f"q {r['bh_q']} KO dIC {r['ko_dic']:+.4f} -> {r['verdict']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["timing", "grid", "select", "family"])
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    with threadpool_limits(limits=C.NTHREADS):
        {"timing": phase_timing, "grid": phase_grid, "select": phase_select, "family": phase_family}[args.phase](args)


if __name__ == "__main__":
    main()
