#!/usr/bin/env python3
"""mock_feed.py — write a realistic SAMPLE feed for the #intraday page (docs/PAGE_CONTRACT.md, schema 1).

    python3 code/site/mock_feed.py [out.json]      # default results/site/intraday_model.mock.json

Every number here is invented to exercise the page; the file says "mock": true and the page paints a
"Sample data" ribbon. The main session replaces it with results/site/intraday_model.json built from
results/*, then: python3 code/site/page_json.py publish results/site/intraday_model.json
Deterministic (seeded), stdlib only.
"""
import datetime as dt
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results" / "site" / "intraday_model.mock.json"
R = random.Random(30)
HOL = {"2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07"}


def sessions(a, b):
    d, out = dt.date.fromisoformat(a), []
    while d <= dt.date.fromisoformat(b):
        if d.weekday() < 5 and d.isoformat() not in HOL:
            out.append(d.isoformat())
        d += dt.timedelta(days=1)
    return out


DATES = sessions("2026-01-02", "2026-10-30")
SERIES = {  # name: (mean bp/day, sd bp/day)
    "LS-10 (champion)": (-14.1, 88), "LS-10 before costs": (2.4, 88), "LS-10 stop at LoD/HoD": (-16.9, 80),
    "R1 opening-range breakout": (-9.0, 120), "R2 gap fade": (-6.2, 105), "R3 earnings-gap continuation": (-2.9, 60),
}


def curve(mu, sd):
    """Cumulative net % whose daily mean is exactly mu bp, so the curve ties to the books table."""
    z = [R.gauss(0, sd) for _ in DATES]
    m = sum(z) / len(z)
    c, out = 0.0, []
    for v in z:
        c += (v - m + mu) / 100.0             # bp → %
        out.append(round(c, 2))
    return out


LONG = [("PLTR", "Palantir Technologies", "Information Technology", 178.4, 6.1, "reaction"),
        ("AMD", "Advanced Micro Devices", "Information Technology", 251.2, 3.4, None),
        ("HOOD", "Robinhood Markets", "Financials", 141.7, 4.8, None),
        ("ANET", "Arista Networks", "Information Technology", 152.9, 2.2, None),
        ("UBER", "Uber Technologies", "Industrials", 98.6, 1.9, "tonight"),
        ("SHOP", "Shopify", "Information Technology", 161.3, 2.7, None),
        ("CRWD", "CrowdStrike", "Information Technology", 512.0, 1.4, None),
        ("COIN", "Coinbase Global", "Financials", 344.8, 5.2, None),
        ("DELL", "Dell Technologies", "Information Technology", 157.1, 1.1, None),
        ("VST", "Vistra", "Utilities", 196.5, 2.9, None)]
SHORT = [("MRNA", "Moderna", "Health Care", 24.1, -11.2, "reaction"),
         ("ENPH", "Enphase Energy", "Information Technology", 31.8, -6.4, None),
         ("NKE", "Nike", "Consumer Discretionary", 63.2, -2.8, None),
         ("PYPL", "PayPal Holdings", "Financials", 66.9, -3.9, "reaction"),
         ("INTC", "Intel", "Information Technology", 38.4, -1.7, None),
         ("LULU", "Lululemon Athletica", "Consumer Discretionary", 171.5, -2.2, None),
         ("SNAP", "Snap", "Communication Services", 8.1, -4.6, None),
         ("RIVN", "Rivian Automotive", "Consumer Discretionary", 13.2, -3.1, "tonight"),
         ("BA", "Boeing", "Industrials", 214.0, -1.3, None),
         ("CVS", "CVS Health", "Health Care", 78.3, -2.0, None)]


def rows(spec, side):
    out = []
    for i, (sym, name, sec, px, gap, earn) in enumerate(spec):
        atr_pct = R.uniform(2.2, 5.5)
        stop_atr = round(R.uniform(0.15, 0.9), 2)
        stop = px * (1 - stop_atr * atr_pct / 100) if side == "long" else px * (1 + stop_atr * atr_pct / 100)
        out_bp = round(R.gauss(-12, 120), 1)
        hit_stop = out_bp < -stop_atr * atr_pct * 100 * 0.8
        r = {"rank": i + 1, "sym": sym, "name": name, "sector": sec,
             "score": round((0.9 - 0.06 * i) * (1 if side == "long" else -1) + R.uniform(-0.02, 0.02), 3),
             "px": round(px, 2), "stop": round(stop, 2), "stop_atr": stop_atr,
             "exp_range_pct": round(atr_pct * R.uniform(0.45, 0.8), 2), "or_rvol": round(R.uniform(1.2, 6.5), 1),
             "gap_pct": gap, "earn": earn,
             "out_bp": round(-stop_atr * atr_pct * 100 - 6, 1) if hit_stop else out_bp, "exit": "stop" if hit_stop else "close"}
        if side == "short":
            r["ssr"] = gap <= -10.0
        out.append(r)
    return out


FV = [  # family, owner_asked, lit, ic, t, ko, verdict, note
    ("OHLC shape", True, "Single-bar shape gives weak direction; the range says how far, not which way",
     0.006, 1.1, 0.001, "Weak", "Opening-hour close location adds a little; prior-day candle adds nothing"),
    ("ATR %", True, "Strong for the size of the move, none for its sign",
     0.002, 0.4, 0.000, "No edge", "No direction — the main input for stops and size (range model)"),
    ("LoD %", True, "Practitioner stop-distance metric; no academic direction test found",
     -0.004, -0.8, -0.001, "No edge", "Sets the stop distance; buying near the low does not lift returns"),
    ("Chart patterns", True, "Shift return distributions; no after-cost profit shown (platform 0/36)",
     0.001, 0.2, 0.000, "No edge", "20-day breakout, compression, flag and higher-lows proxies all ≈ 0"),
    ("Candlestick patterns", True, "No value daily or at 5-min after data-snooping correction (platform 0/15)",
     -0.002, -0.4, -0.000, "No edge", "Doji, hammer, engulfing, inside day, NR7, marubozu: none survive"),
    ("Pre-market gap", True, "Direction only with news context; no-news extreme moves reverse",
     0.011, 2.1, 0.003, "Weak", "Carries the open-print edge, which is gone by 10:30 ET"),
    ("Opening-range RVOL", False, "The 'stocks in play' selector of the published breakout; not peer-reviewed",
     0.009, 1.7, 0.002, "Weak", "Picks where the moves are, not their direction"),
    ("Relative strength 1–60d", False, "Momentum is earned overnight; intraday part ≈ 0",
     0.004, 0.8, 0.001, "No edge", "Consistent with the overnight-momentum literature"),
    ("MA distance", False, "No intraday evidence found",
     0.002, 0.5, 0.000, "No edge", "20/50/200-day distance in ATRs"),
    ("Earnings reaction day", False, "Post-news drift, strongest after bad news (monthly)",
     0.007, 1.2, 0.002, "Weak", "Few names per day; the sign flips by quarter"),
    ("Short interest", False, "Platform: high SI underperforms over weeks; intraday untested",
     0.003, 0.6, 0.000, "No edge", "Weeks-scale signal; nothing same-day"),
    ("Market intraday momentum", False, "SPY's early-day return predicts its last half-hour",
     None, None, None, "Not measurable", "A market-wide input: it nets out of a cross-sectional rank"),
]


def main():
    ser = {k: curve(*v) for k, v in SERIES.items()}
    feed = {
        "schema": 1, "model_id": "M-030", "name": "Intraday Trade Ranker", "mock": True, "as_of": "2026-11-02",
        "status": "NOT FIT · SHADOW",
        "verdict": "No intraday direction edge survives costs.",
        "verdict_points": [
            "Open-print model: IC +0.048 at the official open print falls to ≈ 0 by 10:30 ET — the edge is the print itself.",
            "10:30 ET model: IC ≈ +0.02, but the long-short book loses about 14 bp/day after costs.",
            "The published 5-min opening-range breakout returns −29 to −2 bp/day over 72 sessions.",
            "Remaining-range (volatility) model: pending — it may be FIT for stops and position size.",
        ],
        "decision": {"et": "10:30", "sgt": "23:30", "bars": "the opening hour (09:30–10:30 ET, 60-min bars) + daily history"},
        "next_update": "2026-11-03T10:35:00-05:00",
        "shortlist": {"session": "2026-11-02", "decision": "2026-11-02T10:30:00-05:00", "kind": "shadow", "settled": True,
                      "long": rows(LONG, "long"), "short": rows(SHORT, "short")},
        "ledger": {"since": "2026-10-27", "sessions": 5,
                   "books": [{"id": "LS-10", "mean_bp": -8.6, "t": -1.0, "hit": 40.0, "n_days": 5},
                             {"id": "Long-10", "mean_bp": -6.2, "t": -0.6, "hit": 42.0, "n_days": 5},
                             {"id": "Short-10", "mean_bp": -11.0, "t": -1.1, "hit": 38.0, "n_days": 5}],
                   "recent": [{"session": s, "long_bp": a, "short_bp": b, "ls_bp": round((a + b) / 2, 1)}
                              for s, a, b in (("2026-11-02", -9.1, -14.2), ("2026-10-30", 12.4, -21.0),
                                              ("2026-10-29", -18.0, 4.1), ("2026-10-28", -3.3, -11.8),
                                              ("2026-10-27", -13.0, -12.1))]},
        "timing": {"model": "Open-print model (D0)", "note": "The same signal entered later; LS-10 net of costs.",
                   "rows": [{"at": "open", "label": "Official open print", "ic": 0.048, "ic_t": 4.4, "net_bp": 9.0, "n_days": 334},
                            {"at": "09:35", "label": "09:35 ET", "ic": 0.017, "ic_t": 1.6, "net_bp": -11.0, "n_days": 334},
                            {"at": "10:00", "label": "10:00 ET", "ic": 0.006, "ic_t": 0.6, "net_bp": -17.0, "n_days": 334},
                            {"at": "10:30", "label": "10:30 ET", "ic": 0.001, "ic_t": 0.1, "net_bp": -19.5, "n_days": 334}]},
        "costs": {"book": "LS-10 (10:30 ET model)", "gross_bp": 2.4,
                  "basis": "1× = SPEC §5 per-side spread by $ADV (2–12 bp) + IBKR commission, both legs, every day",
                  "rows": [{"mult": 1, "net_bp": -14.1, "t": -3.2}, {"mult": 1.5, "net_bp": -22.4, "t": -5.0},
                           {"mult": 2, "net_bp": -30.7, "t": -6.8}]},
        "breakout_check": {"rule": "5-min opening-range breakout on stocks in play (top 20 by opening-range RVOL)",
                           "source": "Concretum Group page (not peer-reviewed) + QuantConnect one-year replication",
                           "url": "https://concretumgroup.com/a-profitable-day-trading-strategy-for-the-u-s-equity-market/",
                           "sessions": 72, "net_bp_lo": -29.0, "net_bp_hi": -2.0,
                           "variants": [{"label": "As published (ATR stop)", "net_bp": -2.0, "t": -0.3},
                                        {"label": "Stop at the 5-min low / high", "net_bp": -11.5, "t": -1.4},
                                        {"label": "Top 5 by RVOL only", "net_bp": -29.0, "t": -2.3}],
                           "verdict": "No edge",
                           "note": "72 sessions of 5-min bars is a check, not a test — too short to confirm or refute"},
        "feature_verdicts": [{"family": f, "owner_asked": o, "lit": l, "ic": ic, "ic_t": t, "ko_dic": ko, "verdict": v,
                              "note": n, "range_verdict": None} for f, o, l, ic, t, ko, v, n in FV],
        "backtest": {
            "period": f"Hold-out {DATES[0]} → {DATES[-1]} ({len(DATES)} sessions), 10:30 ET entry, exit 15:55 ET",
            "books": [
                {"id": "LS-10", "kind": "champion", "label": "Long top-10, short bottom-10", "mean_bp": -14.1, "t": -3.2, "sharpe": -2.4, "hit": 41.6, "months_pos": 20.0, "n_days": len(DATES)},
                {"id": "Long-10", "kind": "variant", "label": "Long top-10 only", "mean_bp": -9.8, "t": -2.0, "sharpe": -1.5, "hit": 44.0, "months_pos": 30.0, "n_days": len(DATES)},
                {"id": "Short-10", "kind": "variant", "label": "Short bottom-10 only (SSR names skipped)", "mean_bp": -18.4, "t": -2.9, "sharpe": -2.0, "hit": 40.2, "months_pos": 20.0, "n_days": len(DATES)},
                {"id": "LS-10 stop", "kind": "variant", "label": "LS-10 with stops at LoD / HoD", "mean_bp": -16.9, "t": -3.6, "sharpe": -2.6, "hit": 38.3, "months_pos": 10.0, "n_days": len(DATES)},
                {"id": "R1", "kind": "baseline", "label": "Opening-range breakout, stocks in play", "mean_bp": -9.0, "t": -1.6, "sharpe": -1.2, "hit": 45.1, "months_pos": 30.0, "n_days": len(DATES)},
                {"id": "R2", "kind": "baseline", "label": "Gap fade (|gap| ≥ 2 %)", "mean_bp": -6.2, "t": -1.2, "sharpe": -0.9, "hit": 46.0, "months_pos": 40.0, "n_days": len(DATES)},
                {"id": "R3", "kind": "baseline", "label": "Earnings-gap continuation", "mean_bp": -2.9, "t": -0.4, "sharpe": -0.5, "hit": 47.3, "months_pos": 40.0, "n_days": 141},
            ],
            "equity": {"dates": DATES, "series": ser, "champion": "LS-10 (champion)", "unit": "cum_pct"},
            "by_year": [
                {"label": "2023 Q4", "kind": "year", "scope": "dev", "mean_bp": 4.2, "t": 0.7, "n_days": 63},
                {"label": "2024", "kind": "year", "scope": "dev", "mean_bp": 3.1, "t": 0.9, "n_days": 252},
                {"label": "2025", "kind": "year", "scope": "dev", "mean_bp": -4.2, "t": -1.1, "n_days": 250},
                {"label": "2026 hold-out", "kind": "year", "scope": "holdout", "mean_bp": -14.1, "t": -3.2, "n_days": len(DATES)},
                {"label": "VIX ≥ 20", "kind": "regime", "scope": "holdout", "mean_bp": -19.0, "t": -2.4, "n_days": 61},
                {"label": "VIX < 20", "kind": "regime", "scope": "holdout", "mean_bp": -12.0, "t": -2.2, "n_days": len(DATES) - 61},
                {"label": "SPY up by 10:30", "kind": "regime", "scope": "holdout", "mean_bp": -11.3, "t": -1.8, "n_days": 112},
                {"label": "SPY down by 10:30", "kind": "regime", "scope": "holdout", "mean_bp": -17.4, "t": -2.6, "n_days": len(DATES) - 112},
            ]},
        "methods": [
            {"name": "Ridge (α 10)", "ic": 0.012, "t": 1.9, "chosen": False, "net_bp": -19.0, "trials": 3},
            {"name": "XGBoost depth 3 · eta 0.03 · mcw 200", "ic": 0.019, "t": 2.6, "chosen": True, "net_bp": -12.2, "trials": 8},
            {"name": "XGBoost depth 5 · eta 0.1 · mcw 50", "ic": 0.016, "t": 2.2, "chosen": False, "net_bp": -14.8, "trials": 8},
            {"name": "HistGB depth 3 · lr 0.05", "ic": 0.017, "t": 2.4, "chosen": False, "net_bp": -13.5, "trials": 2},
            {"name": "MLP (64, 32)", "ic": 0.009, "t": 1.3, "chosen": False, "net_bp": -21.1, "trials": 2},
        ],
        "gates": [
            {"id": "S1", "label": "LS-10 net mean > 0 and t ≥ 2", "value": "−14.1 bp/day, t −3.2", "threshold": "> 0 · t ≥ 2.0", "pass": False},
            {"id": "S2", "label": "IC mean > 0 and t ≥ 2", "value": "+0.019, t 2.1", "threshold": "> 0 · t ≥ 2.0", "pass": True},
            {"id": "S3", "label": "Months net-positive", "value": "2 of 10 (20 %)", "threshold": "≥ 60 %", "pass": False},
            {"id": "S4", "label": "Liquid-only LS-10 net mean > 0", "value": "−9.8 bp/day", "threshold": "> 0", "pass": False},
            {"id": "S5", "label": "Beats the best rule baseline", "value": "−11.2 bp/day vs R3", "threshold": "paired difference > 0", "pass": False},
            {"id": "S6", "label": "Leakage placebo + feature-timing audit", "value": "t 0.4 · audit clean", "threshold": "|t| < 2 · audit passes", "pass": True},
            {"id": "V1", "label": "Remaining-range R² beats the naive baseline", "value": "pending", "threshold": "+0.02 R² in ≥ 75 % of months", "pass": None},
        ],
        "range_model": {"r2": None, "base_r2": 0.31, "verdict": "PENDING", "months_beat": None,
                        "note": "Remaining-day log range; naive baseline = OLS on log ATR% + log opening-range size"},
        "research": [
            {"claim": "End-of-day reversal: 3.78–6.86 bp/day gross since 1993, about one round-trip cost", "source": "Baltussen, Da & Soebhag (2025)", "url": "https://academicweb.nd.edu/~zda/EOD.pdf"},
            {"claim": "Opening-range breakout on stocks in play claims Sharpe 2.81 (2016–23); not peer-reviewed", "source": "Concretum Group", "url": "https://concretumgroup.com/a-profitable-day-trading-strategy-for-the-u-s-equity-market/"},
            {"claim": "One-year third-party replication of the stocks-in-play breakout", "source": "QuantConnect research", "url": "https://www.quantconnect.com/research/18444/opening-range-breakout-for-stocks-in-play/"},
            {"claim": "Chart-image CNNs predict 1–12-week returns, mostly in small stocks", "source": "Jiang, Kelly & Xiu, (Re-)Imag(in)ing Price Trends", "url": "https://www.aidf.nus.edu.sg/wp-content/uploads/2022/02/Xiu-Re-Imagining-Price-Trends.pdf"},
            {"claim": "Trees and neural nets lead monthly return prediction; momentum and liquidity dominate", "source": "Gu, Kelly & Xiu, NBER w25398", "url": "https://www.nber.org/papers/w25398"},
            {"claim": "Pattern recognition shifts return distributions, without after-cost profit", "source": "Lo, Mamaysky & Wang, NBER w7613", "url": "https://www.nber.org/papers/w7613"},
            {"claim": "Short-sale restriction (Rule 201) after a 10 % fall vs the prior close", "source": "17 CFR 242.201", "url": "https://www.law.cornell.edu/cfr/text/17/242.201"},
            {"claim": "FINRA replaced the pattern-day-trader $25k minimum, effective 2026-06-04", "source": "FINRA Regulatory Notice 26-10", "url": "https://www.finra.org/rules-guidance/notices/26-10"},
        ],
        "links": {"model_hub": "#mrm/M-030", "github": None},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(feed, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8")
    print(f"mock_feed: {OUT} ({OUT.stat().st_size:,} bytes, {len(DATES)} sessions)")


if __name__ == "__main__":
    main()
