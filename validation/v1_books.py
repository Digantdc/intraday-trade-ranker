"""V1 — replicate the D1h hold-out headline (daily IC, LS-10 net and the secondary books) from the developer's scored
hold-out file with the validator's own book code (validation/vlib.py), then decompose gross vs cost and show deciles.
Tolerances (brief): +-0.5 bp/day on book means, +-0.001 on the IC mean.

  python3 validation/v1_books.py      -> validation/out/v1_books.json
"""
import json

import numpy as np
import pandas as pd

import vlib as V

COLS = ["symbol", "date", "score", "y", "y_rest", "spy_rest", "cost_bp", "tier_bp", "liquid", "p_dec", "dv20", "atr_pct",
        "r_long_stop", "r_short_stop", "long_stop_hit", "short_stop_hit", "r_long_stop_opt", "r_short_stop_opt",
        "long_stop_hit_opt", "short_stop_hit_opt", "e_rxn", "vix", "gap", "or_rvol", "qa_bad"]


def main():
    h = pd.read_parquet(V.ROOT / "results" / "D1h_holdout_scores.parquet", columns=COLS)
    dev = json.load(open(V.ROOT / "results" / "D1h_holdout.json"))
    out = {"n_rows": len(h), "n_days": int(h.date.nunique()), "names_per_day_median": float(h.groupby("date").size().median())}
    ic = V.spearman_by_day(h, "score", "y")
    out["ic"] = dict(mean=float(ic.mean()), nw_t=V.nw_t(ic.to_numpy()), n=int(len(ic)),
                     dev_mean=dev["ic_mean"], dev_t=dev["ic_t"], diff=float(ic.mean() - dev["ic_mean"]))
    ic_raw = V.spearman_by_day(h, "score", "y_rest")
    out["ic_on_raw_y_rest"] = float(ic_raw.mean())
    rows = {}
    for k in (5, 10, 20):
        b = V.book(h, k=k)
        for leg in ("ls", "long", "short"):
            rows[f"{leg.upper()}{k}"] = V.summarize(b[leg])
    b10 = V.book(h, k=10)
    # stop variants (developer construction: r_*_stop already signed; extra tier cost on stop fills)
    st = V.book(h, k=10, long_ret="r_long_stop", short_ret="r_short_stop", extra="tier_bp",
                extra_flag_long="long_stop_hit", extra_flag_short="short_stop_hit")
    so = V.book(h, k=10, long_ret="r_long_stop_opt", short_ret="r_short_stop_opt", extra="tier_bp",
                extra_flag_long="long_stop_hit_opt", extra_flag_short="short_stop_hit_opt")
    rows["LS10_stop"], rows["LS10_stop_opt"] = V.summarize(st.ls), V.summarize(so.ls)
    rows["liquid_LS10"] = V.summarize(V.book(h[h.liquid == 1], k=10).ls)
    for m in (1.5, 2.0):
        rows[f"LS10_cost{m:g}x"] = V.summarize(V.book(h, k=10, cost_mult=m).ls)
    fl = pd.read_parquet(V.ROOT / "data" / "d1h_dataset_flags.parquet")
    hf = h.merge(fl, on=["symbol", "date"], how="left")
    hf["ssr"] = hf.ssr.fillna(0)
    ns = V.book(hf.assign(score=np.where(hf.ssr > 0, np.nan, hf.score)), k=10)
    rows["LS10_noSSR(dev construction: long leg unchanged)"] = V.summarize(0.5 * (b10.long + ns.short.reindex(b10.index)))
    rows["LS10_noSSR(both legs drawn from SSR-free set)"] = V.summarize(ns.ls)
    cmp = {}
    for kname, v in rows.items():
        key = kname.split("(")[0]
        dv = dev["books"].get(key)
        if dv is not None:
            cmp[kname] = dict(validator=v["mean"], developer=dv["mean_bp"], diff_bp=round(v["mean"] - dv["mean_bp"], 3),
                              v_t=v["t"], d_t=dv["t"], within_tol=abs(v["mean"] - dv["mean_bp"]) <= 0.5)
    out["books"] = rows
    out["compare"] = cmp
    # gross vs cost decomposition of LS-10
    g = V.gross_book(h, k=10)
    x = h[np.isfinite(h.score)].copy()
    x["_r"] = x.groupby("date").score.rank(method="first")
    x["_n"] = x.groupby("date").score.transform("size")
    top, bot = x[x._r > x._n - 10], x[x._r <= 10]
    out["decomp_LS10"] = dict(
        gross_long_bp=float(g.long.mean() * 1e4), gross_short_bp=float(g.short.mean() * 1e4),
        gross_ls_bp=float(0.5 * (g.long + g.short).mean() * 1e4),
        gross_ls_nw_t=V.nw_t((0.5 * (g.long + g.short)).to_numpy()),
        roundtrip_cost_long_bp=float(2 * top.cost_bp.mean()), roundtrip_cost_short_bp=float(2 * bot.cost_bp.mean()),
        roundtrip_cost_universe_bp=float(2 * x.cost_bp.mean()),
        picks_median_price_long=float(top.p_dec.median()), picks_median_price_short=float(bot.p_dec.median()),
        picks_median_dv20_long_musd=float(top.dv20.median() / 1e6), picks_median_dv20_short_musd=float(bot.dv20.median() / 1e6),
        universe_median_dv20_musd=float(x.dv20.median() / 1e6),
        picks_median_atr_pct_long=float(top.atr_pct.median()), picks_median_atr_pct_short=float(bot.atr_pct.median()),
        universe_median_atr_pct=float(x.atr_pct.median()),
        spy_rest_mean_bp=float(h.groupby("date").spy_rest.first().mean() * 1e4))
    # excess-label (SPY-hedged) legs
    gx = V.gross_book(h, k=10, ret="y")
    out["decomp_LS10"]["gross_long_excess_bp"] = float(gx.long.mean() * 1e4)
    out["decomp_LS10"]["gross_short_excess_bp"] = float(gx.short.mean() * 1e4)
    # deciles (gross, SPY-excess, equal-weight within decile, mean over days) + top/bottom 1%
    x["dec"] = (x.groupby("date").score.rank(pct=True, method="first") * 10).clip(upper=9.999).astype(int)
    dm = x.groupby(["date", "dec"]).y.mean().unstack()
    out["deciles_gross_excess_bp"] = {int(c): dict(mean=round(float(dm[c].mean() * 1e4), 2), t=round(V.nw_t(dm[c].to_numpy()), 2))
                                      for c in dm.columns}
    sp = (dm[9] - dm[0])
    out["d10_minus_d1_gross_bp"] = dict(mean=float(sp.mean() * 1e4), t=V.nw_t(sp.to_numpy()))
    x["pct"] = x.groupby("date").score.rank(pct=True, method="first")
    t1 = x[x.pct > 0.99].groupby("date").y.mean() - x[x.pct <= 0.01].groupby("date").y.mean()
    out["top1pct_minus_bottom1pct_gross_bp"] = dict(mean=float(t1.mean() * 1e4), t=V.nw_t(t1.to_numpy()))
    V.dump(out, "v1_books.json")
    print(json.dumps({k: out[k] for k in ("ic", "compare", "decomp_LS10", "d10_minus_d1_gross_bp",
                                          "top1pct_minus_bottom1pct_gross_bp")}, indent=1, default=str))
    print(json.dumps(out["deciles_gross_excess_bp"]))


if __name__ == "__main__":
    main()
