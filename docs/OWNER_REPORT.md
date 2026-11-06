# M-030 Intraday Trade Ranker — what we found (owner report, 2026-11-04)

**Bottom line.** None of the intraday direction models makes money after costs: not at the open, not at 10:00 ET,
not at 10:30 ET. The one thing ML does well intraday is predict *how far* a stock will move for the rest of the day,
which is useful for setting stops and position size. It still can't tell you *which way*.

## Your question: do these inputs help?
| Input | Helps pick direction? | Helps predict how far it moves? | What we measured |
|---|---|---|---|
| OHLC shape (bar anatomy) | No | A little (yesterday's range) | 10:30 ET: "Weak" — a tiny significant correlation, removing it costs the model nothing |
| ATR % | No | **Yes — the single best input** | It drives most of the range model; as a direction signal it scores "No edge" |
| LoD % / HoD % | Barely | Some | Stops at the low of day (10:30 ET) get hit 52–71% of the time; the stop books lose 23–84 bp/day |
| Chart patterns | No | No | "No edge" at 10:30 ET and over 10 years at the open (platform audit 0/36 too) |
| Candlestick patterns | No | No | Inside-day flag is statistically detectable but worth nothing to the model (knock-out costs 0.0000 IC) |
| Pre-market gap | Only an illusion | Some (gap size ↔ volatility) | At the official 09:30 print it looks strong; 5 minutes later the edge is mostly gone |

Plain-English version: candles and chart patterns don't predict intraday direction, here or in the research. ATR and
how wide the first hour was tell you how much a stock will keep moving. The gap's apparent edge is the opening auction
itself. Sometimes the official open prints at an extreme and snaps back within minutes, but you can only trade at a
price after the print, by which time the snap-back has happened.

## The models (all tested on data they never saw, read once)
- **10:30 ET ranker** (main model, 1-hour bars 2023→2026, ~1,800 stocks a day). It went long the top 10 and short the
  bottom 10, exiting at the close. 2026 result: **−22.8 bp a day after costs**, with only 1 of 10 months positive.
  - Before costs it was −3.8 bp a day. Typical costs were about 14 bp round trip on the longs and 24 bp on the shorts,
    because the shorts tend to be small, thin names.
  - Worked example: on $10,000 per side, −22.8 bp a day is about −$23 a day, or roughly −$5,700 a year.
- **10:00 ET ranker** (30-minute bars plus pre-market volume, 2025→2026): −9.8 bp a day, t −1.0. Not distinguishable
  from zero, and not positive.
- **Open-print ranker** (10 years of daily bars): +26.7 bp a day only if you could buy *at* the official opening print.
  The same picks entered at 09:35 make +6.8, at 10:00 −14.7, and at 10:30 −27.7 bp a day.
- **Published 5-minute opening-range breakout** on "stocks in play" (the most-cited day-trading paper, Zarattini et al.
  2024). Re-run on our 5-minute bars for 72 sessions: −29 to −2 bp a day depending on fill assumptions, with 80–89% of
  trades stopped out. It does not reproduce.
- **Which ML method?** Ridge regression, boosted trees (XGBoost, HistGB) and a small neural net all scored the same IC,
  about 0.02. The limit is the signal, not the method. That matches the literature: boosted trees win on tabular
  features, deep order-book models fall apart on new data, and chart-image CNNs work at 1–12 week horizons, mostly in
  small caps (that is the swing-trading use case, not intraday).
- **Range model:** explains 58% of the variation in the rest-of-day range, vs 55% for ATR plus the first-hour range
  alone. It is better in 9 of 10 months. Use it as a sharper ATR for stops and size.

## What this means for you
1. Don't day-trade from these signals. Every variant we tried lost money after realistic IBKR costs, and our cost model
   is if anything too kind: doubling costs makes it −42 bp a day.
2. Use ATR and the first-hour range, or the range model, to size positions and set stops on trades you take for other
   reasons.
3. The only short-horizon signal this platform has found is overnight (M-023), not intraday.
4. FINRA has replaced the $25k pattern-day-trader rule with intraday margin rules (effective 2026-06-04). IBKR may
   keep the old rule until Oct 2027. Check your account before any day-trading.

## What's live
- The `#intraday` page on markets.digantdc.com: verdict, a nightly **shadow list** (what the model would have picked
  at 10:30 ET, with outcomes — not trade signals), the input matrix, the backtest and the sources.
- Model Hub card M-030. Repo: Digantdc/intraday-trade-ranker (private).
- The nightly shadow job runs at 10:30 SGT, Tue–Sat (after the platform's morning close refresh). Kill switch: `touch state/SHADOW_OFF`.

## Caveats
- **Data feed:** TradingView's free intraday bars are Cboe-only trades (about 10–15% of US volume). I rebuilt official
  prices where it mattered and bounded the stop results.
- **History:** intraday history starts in 2023, and delisted stocks are missing from it.
