"""Assemble the M-030 page feed (docs/PAGE_CONTRACT.md, schema 1) from the model repo's results and publish it to the
Cockpit (web/data/intraday_model.json) through code/site/page_json.py (contract check + atomic copy).

  python3 code/site_page_data.py            # build results/site/intraday_model.json, check, publish
  python3 code/site_page_data.py --dry-run  # build + check only
Inputs: results/D1h_*.json (+ holdout scores), D1_*.json, d0_*.json, D0_realism.json, D2_orb5.json, shadow/.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as ek  # noqa: E402
import features_daily as fd  # noqa: E402
import wf_d1 as w  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
NY, SG = ZoneInfo("America/New_York"), ZoneInfo("Asia/Singapore")
GITHUB = "https://github.com/Digantdc/intraday-trade-ranker"


def J(name):
    p = RES / name
    return json.load(open(p)) if p.exists() else None


def r(x, n=2):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def names():
    u = pd.read_csv(fd.COCKPIT / "data" / "universe.csv", usecols=["symbol", "name", "sector"], dtype=str)
    return u.drop_duplicates("symbol").set_index("symbol")


def next_update():
    now = dt.datetime.now(SG)
    for k in range(0, 8):
        d = (now + dt.timedelta(days=k)).replace(hour=10, minute=30, second=0, microsecond=0)
        if d > now and d.isoweekday() == 6:   # Saturdays: the weekly run scores the whole US week (weekly since 2026-12-05)
            return d.isoformat()
    return None


def shortlist(nm):
    lat = J("shadow/latest.json")
    if lat:
        sess = lat["as_of"]
        rows = {"long": lat["long"], "short": lat["short"]}
    else:                                   # before the first shadow run: last hold-out session (dev champion)
        s = pd.read_parquet(RES / "D1h_holdout_scores.parquet")
        sess = str(s.date.max().date())
        d = s[s.date == s.date.max()].sort_values("score")
        hi, lo = d.tail(10).iloc[::-1].copy(), d.head(10).copy()
        hi["side"], lo["side"] = "long", "short"
        for x in (hi, lo):
            x["net"] = np.where(x.side == "long", x.y_rest, -x.y_rest) - 2 * x.cost_bp / 1e4
            x["exp_range_pct"] = np.nan
        fl = pd.read_parquet(ROOT / "data" / "d1h_dataset_flags.parquet")
        lo = lo.merge(fl, on=["symbol", "date"], how="left")
        rows = {"long": hi.to_dict("records"), "short": lo.to_dict("records")}
    dec = dt.datetime.fromisoformat(sess).replace(hour=10, minute=30, tzinfo=NY)
    out = {"session": sess, "decision": dec.isoformat(), "kind": "shadow", "settled": True, "long": [], "short": []}
    for side in ("long", "short"):
        for i, x in enumerate(rows[side], 1):
            sym = x["symbol"]
            row = {"rank": i, "sym": sym, "name": nm["name"].get(sym) if sym in nm.index else None,
                   "sector": x.get("sector") or (nm["sector"].get(sym) if sym in nm.index else None),
                   "score": r(x["score"], 3), "px": r(x["p_dec"], 2),
                   "stop": r(x["or_l"] if side == "long" else x["or_h"], 2),
                   "stop_atr": r(x["lod_atr"] if side == "long" else x["hod_atr"], 2),
                   "exp_range_pct": r(x.get("exp_range_pct"), 2), "or_rvol": r(x.get("or_rvol"), 1),
                   "gap_pct": r(float(x["gap"]) * 100, 1) if x.get("gap") is not None else None,
                   "earn": "reaction" if float(x.get("e_rxn") or 0) > 0 else None,
                   "out_bp": r(float(x["net"]) * 1e4, 1), "exit": "close"}
            if side == "short":
                row["ssr"] = bool(float(x.get("ssr") or 0) > 0)
            out[side].append(row)
    return out


def ledger():
    p = RES / "shadow" / "ledger.csv"
    if not p.exists():
        return None
    led = pd.read_csv(p)
    led["date"] = pd.to_datetime(led["date"], format="mixed").dt.normalize()
    led = led.drop_duplicates("date", keep="last").sort_values("date")
    ix = pd.DatetimeIndex(led.date)
    books = []
    for bid, col in (("LS-10", "ls10_net"), ("Long-10", "long10_net"), ("Short-10", "short10_net")):
        st = ek.book_stats(pd.Series(led[col].to_numpy(), index=ix))
        books.append({"id": bid, "mean_bp": st["mean_bp"], "t": None if len(led) < 10 else st["t"],
                      "hit": st["hit"], "n_days": st["n_days"]})
    rec = [{"session": str(d.date()), "long_bp": r(lb * 1e4, 1), "short_bp": r(sb * 1e4, 1), "ls_bp": r(ls * 1e4, 1)}
           for d, lb, sb, ls in zip(led.date[::-1], led.long10_net[::-1], led.short10_net[::-1], led.ls10_net[::-1])][:20]
    return {"since": str(led.date.min().date()), "sessions": int(len(led)), "books": books, "recent": rec}


def timing():
    z = J("D0_realism.json")
    if not z:
        return None
    a, b, c = z["open_vs_1030"], z.get("open_vs_1000"), z["open_vs_0935"]
    rows = [{"at": "open", "label": f"Official opening print (as tested; {a['entry_open']['n_days']} sessions)",
             "ic": a["entry_open"]["ic"], "ic_t": a["entry_open"]["ic_t"], "net_bp": a["entry_open"]["mean_bp"],
             "n_days": a["entry_open"]["n_days"]},
            {"at": "09:35", "label": f"5 min later (last {c['sessions']} sessions; open on the same days "
                                     f"{c['entry_open']['mean_bp']:+.1f} bp)",
             "ic": c["entry_0935"]["ic"], "ic_t": c["entry_0935"]["ic_t"], "net_bp": c["entry_0935"]["mean_bp"],
             "n_days": c["entry_0935"]["n_days"]}]
    if b:
        rows.append({"at": "10:00", "label": f"After 30 min (top-1,500 names; open on the same days "
                                            f"{b['entry_open']['mean_bp']:+.1f} bp)",
                     "ic": b["entry_1000"]["ic"], "ic_t": b["entry_1000"]["ic_t"], "net_bp": b["entry_1000"]["mean_bp"],
                     "n_days": b["entry_1000"]["n_days"]})
    rows.append({"at": "10:30", "label": "After the first hour", "ic": a["entry_1030"]["ic"],
                 "ic_t": a["entry_1030"]["ic_t"], "net_bp": a["entry_1030"]["mean_bp"], "n_days": a["entry_1030"]["n_days"]})
    return {"model": "D0 open-print ranker (boosted trees, 10 years of daily bars)",
            "note": "Same hold-out picks (Jul 2025–Oct 2026) entered later, exit at the close, identical stock-days per "
                    "comparison. The edge lives in the opening print itself — it is gone five minutes later.",
            "rows": rows}


def costs(h):
    b = h["books"]
    one = b["LS10"]["mean_bp"]
    gross = one + 2 * (one - b["LS10_cost1.5x"]["mean_bp"])
    return {"book": "LS-10 · 10:30 ET champion · hold-out 2026", "gross_bp": r(gross, 1),
            "basis": "1× = liquidity-tier spread + slippage (2–12 bp per side) + IBKR $0.0035/share, on both legs",
            "rows": [{"mult": 1, "net_bp": b["LS10"]["mean_bp"], "t": b["LS10"]["t"]},
                     {"mult": 1.5, "net_bp": b["LS10_cost1.5x"]["mean_bp"], "t": b["LS10_cost1.5x"]["t"]},
                     {"mult": 2, "net_bp": b["LS10_cost2x"]["mean_bp"], "t": b["LS10_cost2x"]["t"]}]}


def breakout():
    z = J("D2_orb5.json")
    if not z:
        return None
    lo, hi = z["daily_net"]["mean_bp"], z["optimistic"]["daily_net"]["mean_bp"]
    return {"rule": "5-min opening-range breakout on the 20 'stocks in play' (stop 10% of ATR, exit at the close)",
            "source": "Zarattini, Barbon & Aziz (2024), SSRN 4729284",
            "url": "https://concretumgroup.com/a-profitable-day-trading-strategy-for-the-u-s-equity-market/",
            "sessions": z["n_sessions"], "net_bp_lo": min(lo, hi), "net_bp_hi": max(lo, hi),
            "variants": [{"label": "Conservative fills (a stop touch inside the entry bar counts)", "net_bp": lo,
                          "t": z["daily_net"]["t"]},
                         {"label": "Optimistic fills (stops checked from the next bar)", "net_bp": hi,
                          "t": z["optimistic"]["daily_net"]["t"]}],
            "verdict": "No edge",
            "note": f"{z['n_trades']} trades over {z['n_sessions']} sessions ({z['period'][0]} → {z['period'][1]}) on Cboe-venue "
                    f"5-min bars; {z['stop_rate']}% stopped out. Too short to judge alone — it simply does not reproduce."}


FAM_ROWS = [  # (label, owner_asked, family key in D1h study, literature line)
    ("OHLC shape (prior-day bar)", True, "ohlc_shape", "Bar-shape rules show no direction edge (Marshall 2006; Duvinage 2013)"),
    ("ATR %", True, "atr", "Measures how far, not which way: the core volatility input"),
    ("LoD % / HoD % (distance from the day's low/high)", True, "lod_hod", "Practitioner stop-placement metric; no academic test found"),
    ("Chart patterns", True, "chart_patterns", "Distribution changes, no profit (Lo, Mamaysky & Wang 2000)"),
    ("Candlestick patterns", True, "candles", "No edge after data-mining correction, daily or 5-min (Duvinage 2013)"),
    ("Pre-market gap", True, "gap", "Gaps matter only split by news: news continues, no-news reverts"),
    ("Pre-market volume and range", False, "premarket", "Attention proxy; untested on this platform before M-030"),
    ("Opening-range return and range", False, "opening_range", "Intraday momentum is market-level and weak per stock"),
    ("Opening-range candle (first-hour bar)", False, "opening_candle", "Intraday candles: no edge after costs"),
    ("Opening-range volume (stocks in play)", False, "or_volume", "The ORB claim rests on it; weakly replicated"),
    ("Short-term momentum / RS", False, "momentum_rs", "Short-term reversal is real but costly to trade"),
    ("Moving-average distance", False, "ma_dist", "Trend descriptor; no entry edge in platform audits"),
    ("Prior-day volume (RVOL)", False, "volume", "Same-day RVOL is a lookahead trap; prior-day carries little"),
    ("Earnings reaction day", False, "earnings", "Earnings gaps drift (Chan 2003) — not intraday, here"),
    ("Intraday periodicity", False, "periodicity", "Same-time-of-day returns persist, a few bp (Heston et al. 2010)"),
    ("Market context (SPY, VIX, sector at 10:30)", False, "market_intraday", "Nets out of SPY-excess labels"),
]
RANGE_TOP = None


_HOLD = {}


def hold_ic(decision, feat):
    """Descriptive hold-out daily IC of one feature vs the rest-of-day excess label (models already frozen)."""
    if decision not in _HOLD:
        p = RES / f"{decision}_holdout_scores.parquet"
        _HOLD[decision] = pd.read_parquet(p) if p.exists() else None
    h = _HOLD[decision]
    if h is None or feat not in h:
        return None, None
    ic = ek.daily_ic(h[feat].to_numpy(np.float64), h.y.to_numpy(np.float64), h.date.to_numpy())
    return float(ic.mean()), float(ek.nw_t(ic.to_numpy()))


def feature_verdicts():
    fam = {f["family"]: f for f in (J("D1h_families.json") or {}).get("families", [])}
    fam1 = {f["family"]: f for f in (J("D1_families.json") or {}).get("families", [])}
    d0 = {f["family"]: f for f in (J("d0_family_study.json") or {}).get("families", [])}
    rng = J("D1h_range.json") or {}
    top = [t[0] for t in rng.get("top_features", [])]
    fams_all = dict(fd.FAMILIES)
    fams_all.update(w.b1.D1_FAMILIES)
    out = []
    for label, owner, key, lit in FAM_ROWS:
        f = fam.get(key) or fam1.get(key)
        src = "10:30 ET" if key in fam else ("10:00 ET" if key in fam1 else None)
        feats = fams_all.get(key, [])
        rk = [top.index(x) for x in feats if x in top]
        rv = ("Helps" if rk and min(rk) < 6 else ("Weak" if rk else "No edge")) if top else None
        if f is None:
            out.append({"family": label, "owner_asked": owner, "lit": lit[:90], "ic": None, "ic_t": None, "ko_dic": None,
                        "verdict": "Not measurable", "note": "not in this decision's feature set", "range_verdict": rv})
            continue
        dec = "D1h" if key in fam else "D1"
        hic, ht = hold_ic(dec, f["best_feature"]) if f.get("best_feature") else (None, None)
        note = f"{src}: best feature {f['best_feature']} (dev BH q {f['bh_q']:.2g}); verdict from the dev-period study"
        if key in ("gap", "candles", "chart_patterns", "ohlc_shape") and key in d0:
            note += f" · open-print model (10 y): {d0[key]['verdict']}"
        if key == "gap":
            note += " — the open-print 'Helps' is the opening-auction bounce (gone by 09:35)"
        if key == "lod_hod":
            note += " · as a stop at 10:30 it is hit 52–71% of the time; stop books lose more"
        verdict = f["verdict"]
        if dec == "D1":     # 10:00 ET champion is a seeded tree model: knock-outs smaller than the seed spread carry no signal
            sn = J("D1_seed_noise.json") or {}
            spread = sn.get("seed_spread")
            if spread is not None and abs(f["ko_dic"]) < spread:
                verdict = "Weak" if f["bh_q"] < 0.05 else "No edge"
                note += f" · knock-out {(-f['ko_dic']):+.4f} is inside the seed-noise band ±{spread:.3f}, so only the univariate test counts"
        out.append({"family": label, "owner_asked": owner, "lit": lit[:90], "ic": r(hic, 4), "ic_t": r(ht, 2),
                    "ko_dic": r(-f["ko_dic"], 4), "verdict": verdict, "note": note[:240], "range_verdict": rv})
    return out


def baseline_series(hold):
    rs = w.rule_scores(hold)
    out = {}
    for name, sc in rs.items():
        h2 = hold.assign(rule=sc)
        if name == "R1":
            g = h2[np.isfinite(h2.rule)]
            net = np.where(g.rule > 0, g.y_rest, -g.y_rest) - 2 * g.cost_bp / 1e4
            leg = pd.DataFrame({"date": g.date, "net": net, "side": np.sign(g.rule)})
            lg = leg[leg.side > 0].groupby("date").net.mean()
            sg = leg[leg.side < 0].groupby("date").net.mean()
            b = pd.DataFrame({"long": lg, "short": sg}).fillna(0.0)
            out[name] = 0.5 * (b.long + b.short)
        else:
            out[name] = ek.books(h2, "rule", k=10).ls
    return out


def backtest(h, dev):
    hold = pd.read_parquet(RES / "D1h_holdout_scores.parquet")
    main = pd.read_csv(RES / "D1h_holdout_daily.csv", parse_dates=["date"]).set_index("date")
    stop = ek.books(hold, "score", k=10, stop=True)
    bases = baseline_series(hold)
    dates = main.index
    ser = {"Champion LS-10": main.ls, "Long-10": main.long, "Short-10": main.short, "LS-10 with LoD/HoD stop": stop.ls}
    labels = {"R1": "R1 stocks-in-play breakout (60-min)", "R2": "R2 gap fade", "R3": "R3 earnings-gap continuation"}
    for k, s in bases.items():
        ser[labels[k]] = s
    series = {k: (s.reindex(dates).fillna(0).cumsum() * 100).round(2).tolist() for k, s in ser.items()}
    B = h["books"]
    def bk(id_, kind, key, label=None, src=None):
        s = (src or B)[key]
        return {"id": id_, "kind": kind, "label": label, "mean_bp": s["mean_bp"], "t": s["t"], "sharpe": s.get("sharpe"),
                "hit": s.get("hit"), "months_pos": s.get("months_pos"), "n_days": s["n_days"]}
    books = [bk("LS-10", "champion", "LS10", "Long top-10 / short bottom-10 at 10:30, exit at the close"),
             bk("Long-10", "variant", "LONG10"), bk("Short-10", "variant", "SHORT10"),
             bk("LS-10 stop (conservative)", "variant", "LS10_stop", "Stop at LoD/HoD; official low/high counts as a hit"),
             bk("LS-10 stop (optimistic)", "variant", "LS10_stop_opt", "Stop judged on Cboe bars only"),
             bk("LS-10 liquid only", "variant", "liquid_LS10", "$100M+/day names"),
             bk("LS-10 excl. SSR shorts", "variant", "LS10_noSSR", "Reg SHO 201 names skipped on the short side")]
    for k, lab in labels.items():
        books.append(bk(k, "baseline", k, lab, h["baselines"]))
    # by year (dev folds of the champion) + hold-out + VIX regime
    ch = dev["champion"]
    key = f"{ch['kind']}:{json.dumps(ch['params'], sort_keys=True)}"
    res = json.load(open(RES / "D1h_dev.json"))
    by = []
    # dev per-fold results are kept in the models list only as means; derive per-year from the fold strings if present
    fold_rows = next((m for m in res.get("results", []) if f"{m['kind']}:{json.dumps(m['params'], sort_keys=True)}" == key), None)
    if fold_rows:
        fr = pd.DataFrame(fold_rows["folds"])
        fr["year"] = fr.fold.str[:4]
        for y, g in fr.groupby("year"):
            n = g.n_days.sum()
            by.append({"label": y, "kind": "year", "scope": "dev", "mean_bp": r((g.ls10_bp * g.n_days).sum() / n, 1),
                       "t": None, "n_days": int(n)})
    st = ek.book_stats(main.ls)
    by.append({"label": "2026 (hold-out)", "kind": "year", "scope": "holdout", "mean_bp": st["mean_bp"], "t": st["t"],
               "n_days": st["n_days"]})
    vix = duckdb.connect().execute(f"select date, close from read_parquet('{fd.BENCH}') where symbol = '^VIX'").df()
    vix = vix.set_index("date").close.sort_index().shift(1).reindex(dates)
    q = vix.quantile([1 / 3, 2 / 3]).to_numpy()
    for lab, m in (("VIX low tercile", vix <= q[0]), ("VIX mid tercile", (vix > q[0]) & (vix <= q[1])),
                   ("VIX high tercile", vix > q[1])):
        s = ek.book_stats(main.ls[m.to_numpy()])
        by.append({"label": lab, "kind": "regime", "scope": "holdout", "mean_bp": s["mean_bp"], "t": s["t"],
                   "n_days": s["n_days"]})
    return {"period": f"Hold-out {h['period'][0]} → {h['period'][1]} ({h['n_days']} sessions), read once",
            "books": books, "equity": {"dates": [str(d.date()) for d in dates], "series": series,
                                       "champion": "Champion LS-10", "unit": "cum_pct"}, "by_year": by}


def methods(dev):
    rows, fams = [], {}
    for m in dev["models"]:
        fams.setdefault(m["kind"], []).append(m)
    names_ = {"ridge": "Ridge regression (linear)", "xgb": "XGBoost (boosted trees)", "hgb": "HistGradientBoosting (trees)",
              "mlp": "MLP neural net (64-32)"}
    ch = dev["champion"]
    for k, ms in fams.items():
        best = max(ms, key=lambda x: x["ic_mean"])
        chosen = k == ch["kind"]
        if chosen:
            best = next(x for x in ms if x["params"] == ch["params"])
        rows.append({"name": f"{names_.get(k, k)} {json.dumps(best['params'])}", "ic": r(best["ic_mean"], 4),
                     "t": r(best["ic_t"], 2), "chosen": chosen, "net_bp": r(best["ls10_bp"], 1), "trials": len(ms)})
    return rows


def gates(h, rng):
    g = [{"id": x["id"], "label": x["label"], "value": x["value"], "threshold": x["threshold"], "pass": x["pass_"]}
         for x in h["gates"]]
    if rng:
        g.append({"id": "V1", "label": "Range model beats ATR + opening range by ≥ 0.02 R² in ≥ 75% of months",
                  "value": f"R² {rng['r2_model']:.3f} vs {rng['r2_naive']:.3f}; {rng['months_better']:.0f}% of months",
                  "threshold": "+0.02 and ≥ 75%", "pass": bool(rng["pass_V1"])})
    return g


RESEARCH = [
    ("Bar-based intraday ML: no after-cost success found; order-book deep nets lose accuracy on new data",
     "Prata et al. (2023), LOBCAST benchmark", "https://arxiv.org/abs/2308.01915"),
    ("DeepLOB: CNN+LSTM on limit-order-book levels (seconds horizon)", "Zhang, Zohren & Roberts (2019)",
     "https://arxiv.org/abs/1808.03668"),
    ("Trees and neural nets beat linear models on engineered stock features (monthly)", "Gu, Kelly & Xiu (2020)",
     "https://www.nber.org/papers/w25398"),
    ("Boosted trees ≥ linear > LSTM/Transformer on 158 OHLCV factors", "Microsoft Qlib benchmarks",
     "https://raw.githubusercontent.com/microsoft/qlib/main/examples/benchmarks/README.md"),
    ("CNNs on OHLC chart images predict 1–12 week returns, mostly in small caps", "Jiang, Kelly & Xiu (2023)",
     "https://www.aidf.nus.edu.sg/wp-content/uploads/2022/02/Xiu-Re-Imagining-Price-Trends.pdf"),
    ("Technical patterns change the return distribution but no profit is shown", "Lo, Mamaysky & Wang (2000)",
     "https://www.nber.org/papers/w7613"),
    ("End-of-day reversal: a few bp/day before costs", "Baltussen, Da & Soebhag (2025)",
     "https://academicweb.nd.edu/~zda/EOD.pdf"),
    ("5-min opening-range breakout on stocks in play: Sharpe 2.81 claimed (not peer-reviewed)",
     "Zarattini, Barbon & Aziz (2024)", "https://concretumgroup.com/a-profitable-day-trading-strategy-for-the-u-s-equity-market/"),
    ("Predictability exists at seconds–minutes on trades and quotes", "Aït-Sahalia, Fan, Xue & Zhou (2022)",
     "https://www.nber.org/papers/w30366"),
    ("Short-sale restriction after a 10% drop (Reg SHO Rule 201)", "17 CFR 242.201",
     "https://www.law.cornell.edu/cfr/text/17/242.201"),
    ("FINRA replaced the $25k pattern-day-trader rule with intraday margin (effective 2026-06-04)",
     "FINRA Regulatory Notice 26-10", "https://www.finra.org/rules-guidance/notices/26-10"),
]


def build():
    h, dev, rng = J("D1h_holdout.json"), J("D1h_dev.json"), J("D1h_range.json")
    d0, d1 = J("d0_holdout.json"), J("D1_holdout.json")
    nm = names()
    sl = shortlist(nm)
    led = ledger()
    L = h["books"]["LS10"]
    tm = timing()
    pts = [f"10:30 ET ranker (1-hour bars, 2023→): hold-out 2026 {L['mean_bp']:+.1f} bp/day after costs (t {L['t']:.1f}); "
           f"{L['months_pos']:.0f}% of months positive.",
           f"Open-print model (10 years): {d0['champion']['books']['LS10']['mean_bp']:+.1f} bp/day only at the official "
           f"opening print; entered at 09:35 {tm['rows'][1]['net_bp']:+.1f}, at 10:30 {tm['rows'][-1]['net_bp']:+.1f}."
           if d0 and tm else None,
           (f"10:00 ET ranker (30-min bars + pre-market): {d1['books']['LS10']['mean_bp']:+.1f} bp/day (t {d1['books']['LS10']['t']:.1f})."
            if d1 else None),
           "Candles, chart patterns, gaps, ATR and LoD% add no tradable direction; ATR and the opening range predict how "
           f"far a stock moves (R² {rng['r2_model']:.2f})." if rng else None,
           "Ridge, boosted trees and a neural net all score IC ≈ 0.02 — the limit is the signal, not the method."]
    feed = {
        "schema": 1, "model_id": "M-030", "name": "Intraday Trade Ranker", "mock": False,
        "as_of": sl["session"], "status": "NOT FIT · SHADOW",
        "verdict": "No intraday direction edge survives costs: every model and published rule lost money in the 2026 "
                   "hold-out. The range model works — use it for stops and position size, not direction.",
        "verdict_points": [p for p in pts if p][:5],
        "decision": {"et": "10:30", "sgt": dt.datetime.fromisoformat(sl["decision"]).astimezone(SG).strftime("%H:%M"),
                     "bars": "1-hour TradingView bars to 10:30 ET (Cboe-venue prints) + 10 years of daily history"},
        "next_update": next_update(), "shortlist": sl, "timing": tm, "costs": costs(h), "breakout_check": breakout(),
        "feature_verdicts": feature_verdicts(), "backtest": backtest(h, dev), "methods": methods(dev),
        "gates": gates(h, rng),
        "range_model": {"r2": r(rng["r2_model"], 3), "base_r2": r(rng["r2_naive"], 3),
                        "verdict": "FIT" if rng["pass_V1"] else "NOT FIT", "months_beat": r(rng["months_better"], 0),
                        "note": "Hold-out 2026, remaining-day log range at 10:30 ET; baseline = ATR% + opening-range width "
                                "(OLS). At 10:00 ET the lift is smaller and misses the gate — treat it as a sharper ATR, "
                                "not a new signal."},
        "research": [{"claim": c, "source": s, "url": u} for c, s, u in RESEARCH],
        "links": {"model_hub": "#mrm/M-030", "github": GITHUB},
    }
    if led:
        feed["ledger"] = led
    return feed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    feed = build()
    out = RES / "site" / "intraday_model.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(feed, indent=1, default=str, allow_nan=False))
    print(f"wrote {out} ({out.stat().st_size/1024:.0f} KB)")
    cmd = [sys.executable, str(ROOT / "code" / "site" / "page_json.py"), "check" if a.dry_run else "publish", str(out)]
    rc = subprocess.run(cmd).returncode
    sys.exit(rc)


if __name__ == "__main__":
    main()
