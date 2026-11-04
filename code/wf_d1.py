"""Walk-forward, champion selection, one-time hold-out read, gates, range model and family study for D1 / D1h
(SPEC §4–§5). Stages run detached and write results/<decision>_*.json so an interruption loses one stage at most.

  python3 code/wf_d1.py --decision D1h --stage dev        # grid on dev folds -> results/D1h_dev.json
  python3 code/wf_d1.py --decision D1h --stage holdout    # champion -> hold-out once -> results/D1h_holdout.json
  python3 code/wf_d1.py --decision D1h --stage families   # dev-only family study -> results/D1h_families.json
  python3 code/wf_d1.py --decision D1h --stage range      # volatility model V1 -> results/D1h_range.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_d1 as b1  # noqa: E402
import evalkit as ek  # noqa: E402
import features_daily as fd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EXPLOG = ROOT / "experiments.log"
CFG = {
    "D1h": dict(data="d1h_dataset.parquet", dev=("2023-01-03", "2025-12-31"), hold=("2026-01-02", "2026-10-30"),
                folds="Q", first_test="2023-10-01"),
    "D1": dict(data="d1_dataset.parquet", dev=("2025-01-02", "2026-03-31"), hold=("2026-04-01", "2026-10-30"),
               folds="M", first_test="2025-07-01"),
}
GRID = ([("ridge", dict(alpha=a)) for a in (1, 10, 100)]
        + [("xgb", dict(max_depth=d, eta=e, min_child_weight=w)) for d in (3, 5) for e in (0.03, 0.1) for w in (50, 200)]
        + [("hgb", dict(max_depth=d)) for d in (3, None)]
        + [("mlp", dict(alpha=a)) for a in (1e-4, 1e-2)])
COMPLEXITY = {"ridge": 0, "hgb": 1, "xgb": 2, "mlp": 3}
THREADS = 3


def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def explog(m):
    with open(EXPLOG, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}\n")


def feature_list(df):
    feats = [f for f in fd.DAILY_FEATS if f in df] + [f for f in b1.OR_FEATS if f in df]
    feats += [f for f in b1.PM_FEATS if f in df and df[f].notna().mean() > 0.05]
    return list(dict.fromkeys(feats))


MARKET = set(fd.FAMILIES["market"]) | {"spy_or_ret", "qqq_or_ret", "iwm_or_ret", "spy_on_or", "vix_or_chg", "or_breadth"}


def load(decision):
    c = CFG[decision]
    df = pd.read_parquet(ROOT / "data" / c["data"])
    df = df[(df.qa_bad == 0) & np.isfinite(df.y)].sort_values(["date", "symbol"]).reset_index(drop=True)
    feats = feature_list(df)
    return df, feats


def design(df, feats, kind):
    """Trees: raw features + per-day ranks of the stock-specific ones; linear/MLP: ranks (+ raw market context)."""
    dates = df.date.to_numpy()
    stock = [f for f in feats if f not in MARKET]
    mkt = [f for f in feats if f in MARKET]
    R = ek.rank_by_date_matrix(df[stock].to_numpy(np.float32), dates)
    if kind in ("xgb", "hgb"):
        return np.hstack([df[feats].to_numpy(np.float32), R])
    M = df[mkt].to_numpy(np.float32)
    M = np.nan_to_num((M - np.nanmean(M, 0)) / (np.nanstd(M, 0) + 1e-9))
    return np.hstack([R - 0.5, M])


def fit_predict(kind, params, Xtr, ytr, Xte, seed=1):
    if kind == "ridge":
        m = Ridge(alpha=params["alpha"]).fit(Xtr, ytr)
        return m.predict(Xte)
    if kind == "xgb":
        p = dict(objective="reg:squarederror", tree_method="hist", max_depth=params["max_depth"], eta=params["eta"],
                 min_child_weight=params["min_child_weight"], subsample=0.8, colsample_bytree=0.8, nthread=THREADS,
                 seed=seed, verbosity=0)
        bst = xgb.train(p, xgb.DMatrix(Xtr, label=ytr), num_boost_round=300)
        return bst.predict(xgb.DMatrix(Xte))
    if kind == "hgb":
        m = HistGradientBoostingRegressor(max_depth=params["max_depth"], learning_rate=0.05, max_iter=300,
                                          random_state=seed).fit(Xtr, ytr)
        return m.predict(Xte)
    if kind == "mlp":
        m = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=params["alpha"], max_iter=30, early_stopping=True,
                         random_state=seed).fit(np.nan_to_num(Xtr), ytr)
        return m.predict(np.nan_to_num(Xte))
    raise ValueError(kind)


def fit_model(kind, params, Xtr, ytr, seed=1):
    """Same estimators as fit_predict, returning the fitted model (for persistence and shadow scoring)."""
    if kind == "xgb":
        p = dict(objective="reg:squarederror", tree_method="hist", max_depth=params["max_depth"], eta=params["eta"],
                 min_child_weight=params["min_child_weight"], subsample=0.8, colsample_bytree=0.8, nthread=THREADS,
                 seed=seed, verbosity=0)
        return xgb.train(p, xgb.DMatrix(Xtr, label=ytr), num_boost_round=300)
    if kind == "ridge":
        return Ridge(alpha=params["alpha"]).fit(Xtr, ytr)
    if kind == "hgb":
        return HistGradientBoostingRegressor(max_depth=params["max_depth"], learning_rate=0.05, max_iter=300,
                                             random_state=seed).fit(Xtr, ytr)
    return MLPRegressor(hidden_layer_sizes=(64, 32), alpha=params["alpha"], max_iter=30, early_stopping=True,
                        random_state=seed).fit(np.nan_to_num(Xtr), ytr)


def predict(kind, m, X):
    if kind == "xgb":
        return m.predict(xgb.DMatrix(X))
    return m.predict(np.nan_to_num(X) if kind == "mlp" else X)


def save_model(kind, m, path):
    import pickle
    if kind == "xgb":
        m.save_model(str(path) + ".json")
    else:
        pickle.dump(m, open(str(path) + ".pkl", "wb"))


def folds(df, decision):
    c = CFG[decision]
    dev = df[(df.date >= c["dev"][0]) & (df.date <= c["dev"][1])]
    per = dev.date.dt.to_period(c["folds"])
    out = []
    for p in sorted(per.unique()):
        if p.start_time < pd.Timestamp(c["first_test"]):
            continue
        test_days = dev.date[per == p]
        t0 = test_days.min()
        train_days = dev.date[dev.date < t0].unique()
        if len(train_days) < 120:
            continue
        out.append((str(p), np.sort(train_days)[:-1], np.sort(test_days.unique())))   # 1-session embargo
    return dev, out


def stage_dev(decision, sub_frac):
    df, feats = load(decision)
    dev, fl = folds(df, decision)
    log(f"{decision} dev: {len(dev):,} rows, {len(feats)} features, {len(fl)} folds; sub_frac={sub_frac}")
    explog(f"{decision} dev grid start: {len(GRID)} candidates x {len(fl)} folds, feats={len(feats)}, sub_frac={sub_frac}")
    y = ek.rank_gauss_by_date(dev.y.to_numpy(), dev.date.to_numpy())
    rng = np.random.default_rng(7)
    all_days = np.sort(dev.date.unique())
    sub_days = set(all_days[rng.random(len(all_days)) < sub_frac]) if sub_frac < 1 else set(all_days)
    Xs = {}
    res = {f"{k}:{json.dumps(p, sort_keys=True)}": dict(kind=k, params=p, folds=[]) for k, p in GRID}
    for name, trd, ted in fl:
        tr = dev.date.isin(trd).to_numpy() & dev.date.isin(sub_days).to_numpy()
        te = dev.date.isin(ted).to_numpy()
        for kind in ("ridge", "xgb", "hgb", "mlp"):
            if kind not in Xs:
                t = time.time()
                Xs[kind] = design(dev, feats, kind)
                log(f"design {kind}: {Xs[kind].shape} in {time.time()-t:.0f}s")
        for k, p in GRID:
            key = f"{k}:{json.dumps(p, sort_keys=True)}"
            t = time.time()
            pred = fit_predict(k, p, Xs[k][tr], y[tr], Xs[k][te])
            sub = dev.loc[te, ["date", "y", "y_rest", "cost_bp", "tier_bp", "spy_rest"]].copy()
            sub["score"] = pred
            ic = ek.daily_ic(sub.score.to_numpy(), sub.y.to_numpy(), sub.date.to_numpy())
            bk = ek.books(sub, "score", k=10)
            res[key]["folds"].append(dict(fold=name, ic=float(ic.mean()), n_days=int(len(ic)),
                                          ls10_bp=float(bk.ls.mean() * 1e4), secs=round(time.time() - t, 1)))
            log(f"fold {name} {key}: IC {ic.mean():+.4f} LS10 {bk.ls.mean()*1e4:+.2f}bp ({time.time()-t:.0f}s)")
        json.dump(dict(decision=decision, feats=feats, sub_frac=sub_frac, results=list(res.values())),
                  open(RES / f"{decision}_dev.json", "w"), indent=1)
    # selection rule (SPEC §4)
    rows = []
    for r in res.values():
        ics = [f["ic"] for f in r["folds"]]
        rows.append(dict(kind=r["kind"], params=r["params"], ic_mean=float(np.mean(ics)),
                         ic_t=float(np.mean(ics) / (np.std(ics, ddof=1) / np.sqrt(len(ics)))) if len(ics) > 1 else np.nan,
                         ls10_bp=float(np.mean([f["ls10_bp"] for f in r["folds"]]))))
    best = max(r["ic_mean"] for r in rows)
    tied = [r for r in rows if r["ic_mean"] >= best - 0.002]
    champ = sorted(tied, key=lambda r: (COMPLEXITY[r["kind"]], -r["ic_mean"]))[0]
    out = dict(decision=decision, feats=feats, sub_frac=sub_frac, folds=[f[0] for f in fl], models=rows, champion=champ)
    json.dump(out, open(RES / f"{decision}_dev.json", "w"), indent=1)
    explog(f"{decision} dev grid done: champion {champ['kind']} {champ['params']} IC {champ['ic_mean']:+.4f}")
    log(f"champion: {champ}")


def rule_scores(df):
    """R1 ORB on stocks in play; R2 gap fade; R3 earnings-gap continuation (score: high = long, low = short)."""
    s = {}
    sip = df.groupby("date").or_rvol.rank(ascending=False, method="first") <= 20
    s["R1"] = np.where(sip, np.sign(df.or_ret) * (1 + df.or_rvol.fillna(0)), np.nan)
    g = df.gap_i
    s["R2"] = np.where(g.abs() >= 0.02, -g, np.nan)
    s["R3"] = np.where(df.e_rxn > 0, g, np.nan)
    return s


def stage_holdout(decision):
    df, feats = load(decision)
    dev_info = json.load(open(RES / f"{decision}_dev.json"))
    champ = dev_info["champion"]
    assert dev_info["feats"] == feats, "feature list changed since the dev stage"
    c = CFG[decision]
    dev = df[(df.date >= c["dev"][0]) & (df.date <= c["dev"][1])].reset_index(drop=True)
    hold = df[(df.date >= c["hold"][0]) & (df.date <= c["hold"][1])].reset_index(drop=True)
    explog(f"{decision} HOLD-OUT READ (once): champion {champ['kind']} {champ['params']}, {hold.date.nunique()} sessions")
    log(f"hold-out {c['hold']}: {len(hold):,} rows, {hold.date.nunique()} sessions")
    both = pd.concat([dev, hold], ignore_index=True)
    X = design(both, feats, champ["kind"])
    ntr = len(dev)
    y = ek.rank_gauss_by_date(dev.y.to_numpy(), dev.date.to_numpy())
    preds = []
    for sd in (1, 2, 3):                                   # validated champion: trained on dev only, frozen
        m = fit_model(champ["kind"], champ["params"], X[:ntr], y, seed=sd)
        save_model(champ["kind"], m, ROOT / "models" / f"{decision}_champion_dev_s{sd}")
        preds.append(predict(champ["kind"], m, X[ntr:]))
    hold["score"] = np.mean(preds, 0)
    hold.to_parquet(RES / f"{decision}_holdout_scores.parquet", index=False)
    ic = ek.daily_ic(hold.score.to_numpy(), hold.y.to_numpy(), hold.date.to_numpy())
    out = dict(decision=decision, period=list(c["hold"]), n_days=int(hold.date.nunique()), champion=champ,
               ic_mean=float(ic.mean()), ic_t=float(ek.nw_t(ic.to_numpy())), books={}, baselines={}, equity={})
    main = None
    for k in (5, 10, 20):
        bk = ek.books(hold, "score", k=k)
        for leg in ("ls", "long", "short"):
            out["books"][f"{leg.upper()}{k}"] = ek.book_stats(bk[leg])
        if k == 10:
            main = bk
    stop = ek.books(hold, "score", k=10, stop=True)                      # conservative (official low/high count)
    out["books"]["LS10_stop"] = ek.book_stats(stop.ls)
    out["books"]["L10_stop"] = ek.book_stats(stop.long)
    out["books"]["S10_stop"] = ek.book_stats(stop.short)
    stop_o = ek.books(hold, "score", k=10, stop=True, stop_sfx="_opt")       # optimistic (Cboe bars only)
    out["books"]["LS10_stop_opt"] = ek.book_stats(stop_o.ls)
    out["books"]["L10_stop_opt"] = ek.book_stats(stop_o.long)
    out["books"]["S10_stop_opt"] = ek.book_stats(stop_o.short)
    liq = ek.books(hold[hold.liquid == 1], "score", k=10)
    out["books"]["liquid_LS10"] = ek.book_stats(liq.ls)
    # cost sensitivity (research lane: commission understated) — secondary, never confers FIT
    for mult in (1.5, 2.0):
        hc = hold.assign(cost_m=hold.cost_bp * mult)
        out["books"][f"LS10_cost{mult:g}x"] = ek.book_stats(ek.books(hc, "score", k=10, cost_col="cost_m").ls)
    # Reg SHO Rule 201: share of short picks under the restriction, and a short leg that skips them
    fl = ROOT / "data" / (CFG[decision]["data"].replace(".parquet", "_flags.parquet"))
    if fl.exists():
        hf = hold.merge(pd.read_parquet(fl), on=["symbol", "date"], how="left").fillna({"ssr": 0})
        picks = hf.sort_values("score").groupby("date").head(10)
        out["ssr_share_short10"] = round(float(picks.ssr.mean() * 100), 2)
        ns = ek.books(hf.assign(score_ns=np.where(hf.ssr > 0, np.nan, hf.score)), "score_ns", k=10)
        out["books"]["S10_noSSR"] = ek.book_stats(ns.short)
        out["books"]["LS10_noSSR"] = ek.book_stats(0.5 * (main.long + ns.short.reindex(main.index)))
    rs = rule_scores(hold)
    best_rule, best_mean, best_series = None, -np.inf, None
    for r, sc in rs.items():
        h2 = hold.assign(rule=sc)
        if r == "R1":                       # stocks in play: long every green OR bar, short every red one (variable k)
            g = h2[np.isfinite(h2.rule)]
            net = np.where(g.rule > 0, g.y_rest, -g.y_rest) - 2 * g.cost_bp / 1e4
            leg = pd.DataFrame({"date": g.date, "net": net, "side": np.sign(g.rule)})
            lg = leg[leg.side > 0].groupby("date").net.mean()
            sg = leg[leg.side < 0].groupby("date").net.mean()
            rb = pd.DataFrame({"long": lg, "short": sg}).fillna(0.0)
            rb["ls"] = 0.5 * (rb.long + rb.short)
        else:
            rb = ek.books(h2, "rule", k=10)
        st = ek.book_stats(rb.ls)
        out["baselines"][r] = st
        out["equity"][r] = rb.ls.cumsum().round(5).tolist()
        if st["n_days"] > 20 and st["mean_bp"] > best_mean:
            best_rule, best_mean, best_series = r, st["mean_bp"], rb.ls
    paired = (main.ls - best_series.reindex(main.index)).dropna() if best_series is not None else pd.Series(dtype=float)
    # placebo: scores vs the SAME symbol's NEXT-session label
    nxt = df.sort_values(["symbol", "date"]).assign(y_next=lambda d: d.groupby("symbol").y.shift(-1))
    hp = hold.merge(nxt[["symbol", "date", "y_next"]], on=["symbol", "date"], how="left")
    pic = ek.daily_ic(hp.score.to_numpy(), hp.y_next.to_numpy(), hp.date.to_numpy())
    out["placebo"] = dict(ic_mean=float(pic.mean()), ic_t=float(ek.nw_t(pic.to_numpy())))
    L = out["books"]["LS10"]
    out["gates"] = [
        dict(id="S1", label="LS-10 net mean > 0 and t >= 2", value=f"{L['mean_bp']} bp, t {L['t']}", threshold="> 0, t >= 2",
             pass_=bool(L["mean_bp"] > 0 and L["t"] >= 2)),
        dict(id="S2", label="IC mean > 0 and t >= 2", value=f"{out['ic_mean']:.4f}, t {out['ic_t']:.2f}", threshold="> 0, t >= 2",
             pass_=bool(out["ic_mean"] > 0 and out["ic_t"] >= 2)),
        dict(id="S3", label=">= 60% of months net-positive", value=f"{L['months_pos']}%", threshold=">= 60%",
             pass_=bool(L["months_pos"] >= 60)),
        dict(id="S4", label="liquid-only LS-10 net mean > 0", value=f"{out['books']['liquid_LS10']['mean_bp']} bp",
             threshold="> 0", pass_=bool(out["books"]["liquid_LS10"]["mean_bp"] > 0)),
        dict(id="S5", label=f"beats best rule ({best_rule})", value=f"{paired.mean()*1e4:+.2f} bp/day (t {ek.nw_t(paired.to_numpy()):.2f})",
             threshold="> 0", pass_=bool(paired.mean() > 0)),
        dict(id="S6", label="placebo |t| < 2 (next-session labels)", value=f"t {out['placebo']['ic_t']:.2f}", threshold="|t| < 2",
             pass_=bool(abs(out["placebo"]["ic_t"]) < 2)),
    ]
    out["fit"] = all(g["pass_"] for g in out["gates"])
    out["equity"]["dates"] = [str(d.date()) for d in main.index]
    out["equity"]["champion_LS10"] = main.ls.cumsum().round(5).tolist()
    out["equity"]["champion_L10"] = main.long.cumsum().round(5).tolist()
    out["equity"]["champion_S10"] = main.short.cumsum().round(5).tolist()
    out["equity"]["champion_LS10_stop"] = stop.ls.reindex(main.index).cumsum().round(5).tolist()
    yr = main.ls.groupby(pd.DatetimeIndex(main.index).to_period("M")).sum()
    out["by_month_ls10_bp"] = {str(k): round(float(v * 1e4), 1) for k, v in yr.items()}
    main.to_csv(RES / f"{decision}_holdout_daily.csv")
    json.dump(out, open(RES / f"{decision}_holdout.json", "w"), indent=1, default=float)
    explog(f"{decision} hold-out done: IC {out['ic_mean']:+.4f} t {out['ic_t']:.2f}, LS10 {L['mean_bp']} bp t {L['t']}, FIT={out['fit']}")
    log(json.dumps({k: out[k] for k in ("ic_mean", "ic_t", "fit")}) + " " + json.dumps(out["books"]["LS10"]))


def stage_families(decision):
    df, feats = load(decision)
    dev, fl = folds(df, decision)
    champ = json.load(open(RES / f"{decision}_dev.json"))["champion"]
    explog(f"{decision} family study start (dev only)")
    fam = dict(fd.FAMILIES)
    fam.update(b1.D1_FAMILIES)
    fam = {k: [f for f in v if f in feats] for k, v in fam.items()}
    fam = {k: v for k, v in fam.items() if v}
    # univariate daily IC per feature (dev only)
    uni = {}
    for f in feats:
        if f in MARKET:
            continue
        ic = ek.daily_ic(dev[f].to_numpy(np.float64), dev.y.to_numpy(), dev.date.to_numpy())
        t = ek.nw_t(ic.to_numpy())
        from scipy.stats import norm
        uni[f] = dict(ic=float(ic.mean()), t=float(t), p=float(2 * (1 - norm.cdf(abs(t)))) if np.isfinite(t) else 1.0)
    qs = ek.bh_q([u["p"] for u in uni.values()])
    for (f, u), q in zip(uni.items(), qs):
        u["q"] = float(q)
    # knock-out on every 3rd dev fold with the champion config
    y = ek.rank_gauss_by_date(dev.y.to_numpy(), dev.date.to_numpy())
    sel = fl[::3]
    def run(fs):
        X = design(dev, fs, champ["kind"])
        ics = []
        for name, trd, ted in sel:
            tr = dev.date.isin(trd).to_numpy()
            te = dev.date.isin(ted).to_numpy()
            pred = fit_predict(champ["kind"], champ["params"], X[tr], y[tr], X[te])
            ics.append(ek.daily_ic(pred, dev.y.to_numpy()[te], dev.date.to_numpy()[te]).mean())
        return float(np.mean(ics))
    base = run(feats)
    log(f"family base IC {base:+.4f} on folds {[s[0] for s in sel]}")
    rows = []
    for k, v in fam.items():
        ko = run([f for f in feats if f not in v])
        cand = [(f, uni[f]) for f in v if f in uni]
        bf = min(cand, key=lambda x: x[1]["q"]) if cand else (None, dict(ic=np.nan, t=np.nan, q=1.0))
        helps_ko = (ko - base) <= -0.002
        helps_uni = bf[1]["q"] < 0.05
        verdict = "Helps" if (helps_ko and helps_uni) else ("Weak" if (helps_ko or helps_uni) else "No edge")
        rows.append(dict(family=k, n_feats=len(v), best_feature=bf[0], ic=bf[1]["ic"], ic_t=bf[1]["t"], bh_q=bf[1]["q"],
                         ko_dic=round(ko - base, 4), verdict=verdict))
        log(f"family {k}: ko ΔIC {ko-base:+.4f} best {bf[0]} q={bf[1]['q']:.3g} -> {verdict}")
        json.dump(dict(decision=decision, base_ic=base, folds=[s[0] for s in sel], families=rows, univariate=uni),
                  open(RES / f"{decision}_families.json", "w"), indent=1, default=float)
    explog(f"{decision} family study done")


def stage_range(decision):
    """V1: remaining-day log range — XGB on all features vs naive OLS (log ATR% + log OR range)."""
    df, feats = load(decision)
    c = CFG[decision]
    df = df[np.isfinite(df.y_rng) & (df.y_rng > 0)].reset_index(drop=True)
    df["t_rng"] = np.log(df.y_rng)
    dev = df[(df.date >= c["dev"][0]) & (df.date <= c["dev"][1])].reset_index(drop=True)
    hold = df[(df.date >= c["hold"][0]) & (df.date <= c["hold"][1])].reset_index(drop=True)
    explog(f"{decision} range model V1 start (hold-out read once)")
    def naive_X(d):
        return np.column_stack([np.log(d.atr_pct.clip(1e-4)), np.log(d.or_rng_atr.clip(1e-3) * d.atr_pct.clip(1e-4)),
                                np.ones(len(d))])
    Xn, Xh = naive_X(dev), naive_X(hold)
    beta = np.linalg.lstsq(Xn, dev.t_rng.to_numpy(), rcond=None)[0]
    pn = Xh @ beta
    p = dict(objective="reg:squarederror", tree_method="hist", max_depth=5, eta=0.05, min_child_weight=200,
             subsample=0.8, colsample_bytree=0.8, nthread=THREADS, seed=1, verbosity=0)
    bst = xgb.train(p, xgb.DMatrix(dev[feats].to_numpy(np.float32), label=dev.t_rng.to_numpy()), num_boost_round=400)
    pm = bst.predict(xgb.DMatrix(hold[feats].to_numpy(np.float32)))
    yt = hold.t_rng.to_numpy()
    def r2(pred, yy):
        return float(1 - ((yy - pred) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
    months = hold.date.dt.to_period("M")
    mm = []
    for m in sorted(months.unique()):
        k = (months == m).to_numpy()
        mm.append(dict(month=str(m), r2_model=r2(pm[k], yt[k]), r2_naive=r2(pn[k], yt[k])))
    out = dict(decision=decision, r2_model=r2(pm, yt), r2_naive=r2(pn, yt), months=mm,
               months_better=float(np.mean([x["r2_model"] > x["r2_naive"] + 0 for x in mm]) * 100))
    out["pass_V1"] = bool(out["r2_model"] >= out["r2_naive"] + 0.02 and out["months_better"] >= 75)
    imp = bst.get_score(importance_type="gain")
    out["top_features"] = sorted(((feats[int(k[1:])], round(v, 1)) for k, v in imp.items()), key=lambda x: -x[1])[:10]
    bst.save_model(str(ROOT / "models" / f"{decision}_range_xgb.json"))
    json.dump(out, open(RES / f"{decision}_range.json", "w"), indent=1, default=float)
    explog(f"{decision} range V1 done: R2 {out['r2_model']:.3f} vs naive {out['r2_naive']:.3f}, pass={out['pass_V1']}")
    log(json.dumps({k: out[k] for k in ("r2_model", "r2_naive", "months_better", "pass_V1")}))


def stage_refit(decision, end):
    """Production refit for SHADOW scoring: champion config + range model on ALL rows through `end` (dev + hold-out).
    The validated (dev-only) champion stays in models/<D>_champion_dev_s*. Same spec, more data = recalibration."""
    df, feats = load(decision)
    dev_info = json.load(open(RES / f"{decision}_dev.json"))
    champ = dev_info["champion"]
    assert dev_info["feats"] == feats, "feature list changed since the dev stage"
    df = df[df.date <= pd.Timestamp(end)].reset_index(drop=True)
    X = design(df, feats, champ["kind"])
    y = ek.rank_gauss_by_date(df.y.to_numpy(), df.date.to_numpy())
    for sd in (1, 2, 3):
        save_model(champ["kind"], fit_model(champ["kind"], champ["params"], X, y, seed=sd),
                   ROOT / "models" / f"{decision}_champion_all_s{sd}")
    r = df[np.isfinite(df.y_rng) & (df.y_rng > 0)]
    p = dict(objective="reg:squarederror", tree_method="hist", max_depth=5, eta=0.05, min_child_weight=200,
             subsample=0.8, colsample_bytree=0.8, nthread=THREADS, seed=1, verbosity=0)
    bst = xgb.train(p, xgb.DMatrix(r[feats].to_numpy(np.float32), label=np.log(r.y_rng.to_numpy())), num_boost_round=400)
    bst.save_model(str(ROOT / "models" / f"{decision}_range_all.json"))
    meta = dict(decision=decision, champion=champ, feats=feats, trained_through=str(df.date.max().date()),
                n_rows=int(len(df)), n_sessions=int(df.date.nunique()), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(meta, open(ROOT / "models" / f"{decision}_production.json", "w"), indent=1)
    explog(f"{decision} production refit through {meta['trained_through']} ({meta['n_rows']:,} rows) for shadow scoring")
    log(json.dumps(meta)[:300])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--decision", default="D1h", choices=list(CFG))
    ap.add_argument("--stage", required=True, choices=["dev", "holdout", "families", "range", "refit"])
    ap.add_argument("--end", default="2026-10-30")
    ap.add_argument("--sub-frac", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    THREADS = a.threads
    RES.mkdir(exist_ok=True)
    {"dev": lambda: stage_dev(a.decision, a.sub_frac), "holdout": lambda: stage_holdout(a.decision),
     "families": lambda: stage_families(a.decision), "range": lambda: stage_range(a.decision),
     "refit": lambda: stage_refit(a.decision, a.end)}[a.stage]()
