"""D2 descriptive check (SPEC §1): the published 5-minute opening-range breakout on "stocks in play"
(Zarattini, Barbon & Aziz 2024), applied to the last ~65 sessions of 5-minute bars (too short to train or to pass gates).

Rule as published (per the research lane): universe price > $5, 14-day average volume > 1M shares, ATR14 > $0.50; stocks in
play = top 20 by first-5-minute relative volume (vs its 14-session mean) with RVOL >= 1; direction = colour of the first
5-minute candle; entry = stop order at the opening-range high (long) / low (short) after 09:35; stop = 10% of ATR14 from
entry; exit at the close. Fills are conservative: entry at max(OR high, bar open); a stop touched inside the entry bar counts
as hit. Bars are Cboe-venue prints (TradingView anonymous feed), so RVOL is a Cboe-volume ratio.

  python3 code/d2_orb5.py   -> results/D2_orb5.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as ek  # noqa: E402
import features_daily as fd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = sorted(str(f) for f in (ROOT / "data" / "intraday" / "5r").glob("*.parquet"))
    b = pads.dataset(files, format="parquet").to_table().to_pandas()
    et = pd.to_datetime(b.ts.to_numpy(), unit="s", utc=True).tz_convert("America/New_York")
    b["date"] = et.tz_localize(None).normalize()
    b["slot"] = et.hour * 60 + et.minute
    b = b[(b.slot >= 570) & (b.slot < 960) & (b.date <= "2026-10-30")].sort_values(["symbol", "date", "slot"])
    first = b[b.slot == 570].set_index(["symbol", "date"])[["open", "high", "low", "close", "volume"]]
    first.columns = ["o5", "h5", "l5", "c5", "v5"]
    first = first.reset_index().sort_values(["symbol", "date"])
    first["rvol5"] = first.v5 / first.groupby("symbol").v5.transform(lambda s: s.shift(1).rolling(14, min_periods=10).mean())

    long = fd.load_us_daily(start="2025-06-01")
    bench = fd.load_bench(start="2025-06-01")
    P = fd.make_panel(long)
    F = fd.daily_features(P, bench)
    mask = fd.universe_mask(F, min_px=5.0, min_dv=0)
    with np.errstate(all="ignore"):
        avgv14 = fd.sh(fd.roll(P.V, 14, "mean", 10), 1)
    F["avgv14"] = avgv14
    dl = fd.to_long(P, F, mask, ["px", "atr_pct", "avgv14", "dv20", "gap"])
    df = first.merge(dl, on=["symbol", "date"], how="inner")
    df["atr_d"] = df.atr_pct * df.px
    df = df[(df.avgv14 > 1e6) & (df.atr_d > 0.5) & (df.rvol5 >= 1) & (df.c5 != df.o5)]
    df["rk"] = df.groupby("date").rvol5.rank(ascending=False, method="first")
    sip = df[df.rk <= 20].copy()

    rest = b[b.slot >= 575].set_index(["symbol", "date"])
    trades = []
    for r in sip.itertuples(index=False):
        try:
            bars = rest.loc[(r.symbol, r.date)]
        except KeyError:
            continue
        if isinstance(bars, pd.Series) or len(bars) == 0:
            continue
        side = 1 if r.c5 > r.o5 else -1
        trig = r.h5 if side > 0 else r.l5
        hit = (bars.high.to_numpy() >= trig) if side > 0 else (bars.low.to_numpy() <= trig)
        if not hit.any():
            continue
        i = int(np.argmax(hit))
        bo = float(bars.open.iloc[i])
        entry = max(trig, bo) if side > 0 else min(trig, bo)
        stop = entry - side * 0.10 * r.atr_d
        cost, tier = fd.tier_cost_bp(np.array([r.dv20]), np.array([entry]))
        risk = 0.10 * r.atr_d / entry
        rec = dict(date=r.date, symbol=r.symbol, side=side, entry=entry, rvol5=r.rvol5)
        # conservative: a stop touch inside the entry bar counts; optimistic: stops checked from the next bar on
        for tag, after in (("", bars.iloc[i:]), ("_opt", bars.iloc[i + 1:])):
            hit_s = (after.low.to_numpy() <= stop) if side > 0 else (after.high.to_numpy() >= stop)
            st = bool(hit_s.any())
            exit_px = stop if st else float(bars.close.iloc[-1])
            gross = side * (exit_px / entry - 1)
            net = gross - 2 * cost[0] / 1e4 - (tier[0] / 1e4 if st else 0)
            rec.update({"stopped" + tag: st, "gross" + tag: gross, "net" + tag: net, "r_mult" + tag: net / risk})
        trades.append(rec)
    t = pd.DataFrame(trades)
    daily_opt = t.groupby("date").net_opt.mean()
    daily = t.groupby("date").net.mean()
    daily_r = t.groupby("date").r_mult.mean()
    out = dict(rule="5-min ORB on stocks in play (Zarattini, Barbon & Aziz 2024), as published; Cboe-venue 5-min bars",
               period=[str(t.date.min().date()), str(t.date.max().date())], n_sessions=int(t.date.nunique()),
               n_trades=int(len(t)), stop_rate=round(float(t.stopped.mean() * 100), 1),
               per_trade_gross_bp=round(float(t.gross.mean() * 1e4), 1), per_trade_net_bp=round(float(t.net.mean() * 1e4), 1),
               daily_net=ek.book_stats(daily), daily_r_mult_mean=round(float(daily_r.mean()), 3),
               daily_r_mult_t=round(float(ek.nw_t(daily_r.to_numpy())), 2),
               long=dict(n=int((t.side > 0).sum()), net_bp=round(float(t[t.side > 0].net.mean() * 1e4), 1)),
               short=dict(n=int((t.side < 0).sum()), net_bp=round(float(t[t.side < 0].net.mean() * 1e4), 1)),
               optimistic=dict(stop_rate=round(float(t.stopped_opt.mean() * 100), 1),
                               per_trade_gross_bp=round(float(t.gross_opt.mean() * 1e4), 1),
                               per_trade_net_bp=round(float(t.net_opt.mean() * 1e4), 1),
                               daily_net=ek.book_stats(daily_opt),
                               r_mult_mean=round(float(t.r_mult_opt.mean()), 3)),
               note="Descriptive only (~60 sessions after warm-up): too short for a verdict; not a gate. Headline numbers "
                    "= conservative fills (stop touch inside the entry bar counts); 'optimistic' = stops from the next bar.")
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "results" / "D2_orb5.json", "w"), indent=1, default=float)
    t.to_csv(ROOT / "results" / "D2_orb5_trades.csv", index=False)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
