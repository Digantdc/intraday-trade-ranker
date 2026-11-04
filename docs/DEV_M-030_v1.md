# M-030 Intraday Trade Ranker — Development document v1 (2026-11-04)

**Verdict:** NOT FIT for choosing trades. No intraday direction ranking of liquid US stocks survives costs in the
pre-registered hold-outs; the remaining-day range model (V1) is FIT for stop distance and position size only.

## 1. Purpose, use and decision
- Decision: which liquid US stocks to day-trade (long or short) after the open, exit by the close. User: the owner.
- Use asked for: an ML model for intraday trading; answer whether OHLC shape, ATR, LoD%, chart patterns, candlestick
  patterns and pre-market gaps help. Out of scope: options, overnight holds, non-US markets.
- Tier 2 (owner's own decisions, no client money). Pre-registration: SPEC.md §1–§5, sha256 in state/PREREG.sha256,
  frozen 2026-11-03 01:00 IST before any hold-out read.

## 2. Data (G1)
| Source | Use | Period | Point-in-time notes |
|---|---|---|---|
| TradingView anonymous chart websocket, 60-min regular bars | D1h features + labels | 2023-01 → 2026-10 | Cboe-venue prints only (~10–15% of US volume) |
| same, 30-min regular + 60-min extended (pre-market) | D1 features + labels | 2025-01 → 2026-10 | top ~1,500 names |
| same, 5-min regular | D2 breakout check, entry-timing test | Jun → Oct 2026 | ~72 sessions |
| Cockpit daily panel (TradingView/IBKR) | prior-day features, official gap, universe | 2016 → | official tape, dividend-adjusted back in time, delisted names kept |
| Cockpit benchmarks (SPY, sector ETFs, VIX) | context, excess labels | 2016 → | |
| SEC EDGAR earnings ledger | earnings reaction-day flag | 2004 → | reaction_date = first session that can react |

Data facts found and handled (all before any hold-out read):
1. **Cboe-venue intraday bars.** The first intraday print sits ≥ 0.5% from the official open on ~20–35% of small-name
   days. The builder rebuilds the official open as *previous last print × (1 + official gap)* (pre-decision information
   only); the opening range includes it. QA after the fix: median 19 bp, > 2% on 0.6% of name-days (excluded as qa_bad).
2. **Dividend-adjusted daily panel vs split-only intraday bars.** Ratios (returns, ATR%, gaps) are scale-free; dollar
   distances use the intraday scale (ATR$ = ATR% × previous last print). Mixing the two levels was a first-build bug,
   fixed before modelling.
3. **Stops on venue-subset bars** can be missed, so every stop book carries two bounds: optimistic (Cboe bars only) and
   conservative (the official day low/high beyond the stop counts as a hit).
4. **Survivorship.** Delisted names are not served intraday (2023 →); the daily panel (D0) keeps them.
5. **Rate limits.** Two concurrent pulls (12 sockets) drew HTTP 429 and an IP ban (2026-11-03 09:52 IST); the puller
   now aborts on 429/ban and runs ≤ 3 sockets.

Universe (per day, from the prior close): price ≥ $5, 20-session median $ volume ≥ $10M, complete bars to the decision.
D1h: 1.85M name-days, 960 sessions, ~1,780 names/day. D1: 634k name-days, 458 sessions. D0: 4.28M name-days.

## 3. Features (G2) — every one observable at its decision time
Families (code/features_daily.py, code/build_d1.py): prior-day OHLC shape; ATR%/realised vol; candlestick flags (doji,
hammer, shooting star, engulfing, inside day, NR7, marubozu); chart-pattern proxies (20-day breakout, distance to 20-day
high/low, range compression, flag proxy, higher lows); gap (official); earnings reaction day; momentum/RS; MA distance;
prior-day RVOL; overnight/intraday clientele means; market context; opening-range return, range and candle;
**LoD%/HoD%** (distance from the day's low/high in ATRs); opening-range relative volume ("stocks in play"); intraday gap
fill; VWAP distance; SPY/QQQ/IWM/sector opening-range returns; intraday periodicity (20-day mean rest-of-day return);
pre-market volume/range (D1). Never used: same-day full-session volume or any bar after the decision.

## 4. Training protocol (G3)
- Walk-forward, expanding, 1-session embargo: D0 half-years 2018H1→2025H1 (40% fixed-seed training-session subsample,
  logged); D1h quarters 2023Q4→2025Q4 (50% subsample); D1 months 2025-07→2026-03 (full).
- Fixed grid of 15 candidates (Ridge ×3, XGBoost ×8, HistGB ×2, MLP ×2); label = per-day rank-gauss of the SPY-excess
  return to the close; selection = best mean daily IC, ties within 0.002 → simpler model. Champion refit on all dev
  data, 3 seeds, scored once on the hold-out.
- Champions: D0 XGBoost (depth 5, eta 0.03, mcw 200), dev IC +0.044; **D1h Ridge α=100**, dev IC +0.019 (t 2.9; trees
  and the MLP scored 0.018–0.020 — the method does not matter); D1 XGBoost (depth 3, eta 0.1, mcw 50), dev IC +0.030.

## 5. Results (G4) — hold-outs read once
| Decision | Hold-out | IC (t) | LS-10 net bp/day (t) | Months + | Gates S1–S6 |
|---|---|---|---|---|---|
| D0 09:30 open print | 2025-07 → 2026-10 (337 s) | +0.048 (5.7) | +26.7 (1.3) | 56% | S1, S3 fail |
| **D1h 10:30 ET** | 2026-01 → 2026-10 (209 s) | +0.015 (1.8) | −22.8 (−3.9) | 10% | S1–S5 fail, S6 pass |
| D1 10:00 ET | 2026-04 → 2026-10 (148 s) | +0.013 (1.1) | −9.8 (−1.0) | 43% | fail |

- **D0 decision-time realism** (results/D0_realism.json): the same picks entered later, identical name-days — open
  +7.2 bp (IC 0.048) → 09:35 +6.8 bp vs +24.7 at the open on those 64 sessions (IC 0.024) → 10:00 −14.7 → 10:30
  −27.7 bp (IC −0.002). The edge is the opening-auction bounce: it shares noise between the gap feature and the
  open→close label and is not tradable after the print. NOT FIT.
- **D1h books:** Long-10 −12.8, Short-10 −32.8, LS-20 −20.3, liquid-only −12.1, stop variants −22.7 (optimistic) to
  −83.8 (conservative), costs ×1.5 −32.3, ×2 −41.8 bp/day. Gross LS-10 −3.8 bp/day: hold-out deciles are flat (±2 bp).
  Baselines: R1 stocks-in-play breakout (60-min) −14.9, R2 gap fade −16.2, R3 earnings-gap continuation −13.6 bp/day.
- **D2 published 5-min breakout** (Zarattini et al. 2024 rule, 72 sessions, 948 trades): −28.9 bp/day (conservative
  fills) to −2.0 (optimistic), 80–89% stopped. Descriptive only.
- **V1 range model** (log remaining range, 10:30 ET): R² 0.576 vs 0.555 naive (ATR% + opening-range width), better in
  9/10 months → **pass**. At 10:00 ET: 0.581 vs 0.563, 4/7 months → miss. ATR% dominates the split gain.

## 6. Feature-family study (dev only) — the owner's question
| Family | 10:30 ET (2023–25) | Open print (10 y) | Range model |
|---|---|---|---|
| OHLC shape | Weak (body q 0.045, knock-out +0.0009) | No edge | prior-day range in top 6 |
| ATR % | No edge for direction | Weak | **dominant input** |
| LoD % / HoD % | Weak (hod q 2e-6, knock-out −0.0016) | — | in top 10 |
| Chart patterns | No edge | No edge | — |
| Candlestick patterns | Weak (inside day q 0.04; knock-out 0.0000) | No edge | — |
| Pre-market gap | No edge (q 0.075) | "Helps" = opening-print bounce | — |
| Short-term momentum | **Helps** (1-day return, knock-out −0.0069) | Weak | — |
| Opening-range volume | Weak | — | 4th by gain |
Rule: Helps = knock-out ΔIC ≤ −0.002 AND best feature BH q < 0.05; Weak = one; No edge = neither.

## 7. Assumptions, limitations, monitoring
Assumptions: A1 Cboe-venue prints are representative of tradable prices for ≥ $10M/day names (bounded by the stop
bounds); A2 tier costs 2–12 bp/side + $0.0035/share (understated per research → sensitivity); A3 the official open
reconstruction is exact except on ex-dividend days (error ≈ dividend/price); A4 intraday shorts carry no borrow fee
(Reg SHO 201 names flagged: 4.9% of short picks). Limitations: 2023→ intraday history only; survivorship; hourly bars vs
the 5-min literature. Monitoring: nightly shadow ledger (results/shadow/ledger.csv); RED if after ≥ 60 sessions the
rolling LS-10 net > 0 with t ≥ 2 (would trigger a re-look, not capital); freshness via state/shadow.log.
Reproduce: see README.md (commands) and experiments.log (every configuration, written before each run).
