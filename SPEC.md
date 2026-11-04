# M-030 Intraday Trade Ranker — SPEC v1.0 (frozen 2026-11-03, pre-registration hash in §8)

## §0 Owner brief (2026-11-03, verbatim gist)
"Build an ML model for intraday trading. Do these help: Open/High/Low/Close, ATR, LoD%, chart patterns, candlestick
patterns, pre-gap up? Assess the web for intraday ML (and swing models built from the same data), which ML is used
intraday; use relevant metrics from markets.digantdc.com, IBKR and TradingView; refine the prompt, answer, plan, build,
push to markets.digantdc.com."

Refined prompt: build and validate a model that, at fixed decision times in the US cash session, ranks liquid US stocks
by the expected payoff of a same-day trade (long or short, exit by the close; stop variant at the low/high of day), net
of realistic costs; answer feature-by-feature whether the owner's six inputs carry information beyond a matched
control; publish verdict + evidence (+ live shortlist only if FIT; shadow list otherwise).

## §1 Problem framing (G0)
- Decision: which liquid US names to day-trade (long/short) after the open; action = enter at decision time, exit at
  the close (MOC) or at the stop. User: the owner (SGT; 10:00 ET = 23:00 SGT winter / 22:00 SGT summer).
- Decision times: **D0** 09:30 ET open print (daily bars, 2016→); **D1h** 10:30 ET after the 60-min opening range
  (60-min bars, 2023-01→); **D1** 10:00 ET after the 30-min range (30-min bars, 2025-01→); **D2** 09:35 ET 5-min
  range — descriptive check only (65 sessions, too short to train).
- Targets: D0 `y = C/O − 1 − (SPY C/O − 1)`; D1/D1h `y = C/P_dec − 1 − (SPY C/P_dec − 1)`, P_dec = close of the last
  opening-range bar. Secondary: remaining-day range `log((H_rest − L_rest)/P_dec)` (volatility model, for stop/size).
- Scope: US common stocks; ETFs and VIX only as context. Out of scope: options, overnight holds, other markets.
- Tier: 2 (owner's own trading decisions; no client money). Validation: independent replication lane + one-time hold-out.
- Benchmarks (built first, untuned): R1 opening-range breakout on stocks-in-play (top-20 by opening-range relative
  volume, long if OR bar green else short); R2 gap fade (short the 10 largest gap-ups, long the 10 largest gap-downs,
  |gap| ≥ 2%); R3 earnings-gap continuation (on earnings reaction days, trade in the gap direction); R0 no-skill
  (equal-weight universe, = 0 by construction for excess labels).

## §2 Data (G1)
- TradingView anonymous chart websocket (flat-rate): 60r 2023-01→, 30r 2025-01→, 60x (extended hours) 2025-01→,
  5r last ~65 sessions; adjustment = splits; timestamps UTC epoch → America/New_York sessions.
- Platform daily panel `sp500-dashboard/data/ohlcv.parquet` (TV/IBKR bars, US 2016→ incl. delisted).
- SEC earnings ledger `sp500-dashboard/data/earnings_ledger.parquet` (reaction_date = first session that can react).
- Optional families (included only if dev coverage ≥ 70% of universe-days, else "not measurable"): FINRA short interest
  (warehouse view short_interest, publication lag applied), IBKR implied vol (view iv_history), VIX (CBOE:VIX bars).
- IBKR: bar cross-check on a sample (≤ 20 requests, ≤ 100 concurrent across all processes); never snapshot calls.
- Known limits: delisted names are not served intraday (survivorship; daily panel has them, so D0 is survivorship-light);
  anonymous depth caps history; the live session's partial bars are dropped; dividends not adjusted (ex-div gaps).
- Universe per day (point-in-time, from the prior close): price ≥ $5; 20-session median dollar volume ≥ $10M; complete
  bars to the decision time. Liquid-only subset: 20-session median dollar volume ≥ $100M.

## §3 Features (G2) — every feature observable at its decision time
- **P prior-day daily** (known pre-open): returns 1/5/20/60d; ATR14% ; prior-day candle shape (body/range, wicks, close
  location CLV); candle flags (doji, hammer, shooting star, engulfing, inside day, NR7, marubozu); chart-pattern proxies
  (20d-high breakout, distance to 20d high/low in ATRs, 5d/20d range compression, flag proxy, higher-lows count); MA
  distances 20/50/200 in ATRs; 52w-high distance; RS ranks; prior-day RVOL; 20d mean overnight and mean intraday returns.
- **G gap** (known at 09:30): gap %, gap in ATRs, gap minus SPY gap; earnings reaction-day flag, days since earnings.
- **PM pre-market** (60x, 2025→): pre-market volume vs its 20d mean, pre-market range in ATRs, last pre-market price
  vs prior close.
- **OR opening range** (D1/D1h only): OR return in ATRs, OR range in ATRs, OR CLV and body (the opening candle),
  OR relative volume vs its 20d mean (stocks-in-play signal), **LoD% = (P_dec − LoD)/ATR** and HoD%, gap-filled flag,
  price vs OR VWAP, SPY/QQQ/IWM OR return, SPY overnight+OR return (market intraday momentum), sector-ETF OR return,
  OR breadth, 20d mean rest-of-day return (intraday periodicity).
- Never used: same-day full-session volume or any bar after the decision time (the known RVOL lookahead trap).

## §4 Training protocol (G3)
- Dev / hold-out: D0 dev 2016-01→2025-06-30, hold-out 2025-07-01→2026-10-30. D1h dev 2023-01-03→2025-12-31,
  hold-out 2026-01-02→2026-10-30. D1 dev 2025-01-02→2026-03-31, hold-out 2026-04-01→2026-10-30.
- Dev walk-forward (expanding, 1-session embargo): D0 test half-years 2018H1→2025H1; D1h test quarters 2023Q4→2025Q4;
  D1 test months 2025-07→2026-03. Labels are same-day, so no overlap purge beyond the embargo.
- Label transform for training: cross-sectional rank-gauss per day. Features: cross-sectional ranks per day for
  linear/MLP; raw + ranks for trees.
- Candidates (fixed grid, trial count logged): Ridge α∈{1,10,100}; XGBoost depth∈{3,5} × eta∈{0.03,0.1} ×
  min_child_weight∈{50,200}, 300 trees, subsample/colsample 0.8; sklearn HistGB depth∈{3,None}, lr 0.05; MLP (64,32)
  α∈{1e-4,1e-2}. Selection rule: highest mean daily IC across dev test folds; tie (≤0.002) → simpler model.
- Champion retrained on all dev data, scored once on the hold-out. Seeds 1-3; ensemble = mean of seeds.

## §5 Evaluation and pre-registered gates (G4)
- Books (equal weight, per day): **LS-10 primary** (long top-10, short bottom-10); secondary long-10, short-10, k=5/20,
  and the stop variant (long stop at LoD, short stop at HoD, checked on bars after entry).
- Costs per side (bp) by 20d median $ADV: ≥$1B 2 · $250M–1B 3 · $100–250M 5 · $25–100M 8 · $10–25M 12; plus
  commission 35/price bp (IBKR $0.0035/share); stop fills pay one extra tier cost. No borrow fee (intraday shorts).
- Statistics: daily series, Newey-West (5 lags) t; IC = daily Spearman; months = calendar months.
- **FIT gates (all on the hold-out, champion LS-10):** S1 net mean > 0 and t ≥ 2.0 · S2 IC mean > 0 and t ≥ 2.0 ·
  S3 ≥ 60% of months net-positive · S4 liquid-only LS-10 net mean > 0 · S5 beats the best rule baseline (paired mean
  difference > 0) · S6 leakage placebo (labels shifted one session) |t| < 2 and the feature-timing audit passes.
  All pass → FIT WITH CONDITIONS (60 shadow sessions before any capital). Any fail → NOT FIT → shadow only.
  Secondary books never confer FIT.
- Volatility model gate V1: hold-out R² of the remaining-day log range beats the naive baseline (log ATR% + log OR
  range, OLS) by ≥ 0.02 and in ≥ 75% of months → FIT for stop/size guidance.
- Feature-family study (the owner's question; dev folds only): per family univariate IC (date-clustered t, BH across
  families) and knock-out ΔIC in the champion; verdict per family = Helps / Weak / No edge.

## §6 Deliverables
Repo `intraday-trade-ranker` (M-030): SPEC, PROJECT_STATE, experiments.log, docs/DEV_M-030_v1.md,
docs/VAL_M-030_v1.md, docs/OWNER_REPORT.md, MODEL_CARD.json; Model Hub card; public page on markets.digantdc.com
leading with the verdict; shadow/live job per verdict; GitHub push (private).

## §7 Challenge log
Kept in validation/CHALLENGE_LOG.md (independent lane).

## §8 Pre-registration
sha256 of §1–§5 recorded in state/PREREG.sha256 before any hold-out read.

## §9 Deviations after the freeze (documented; none touched a hold-out before its single read)
1. Data (G1, before modelling): TradingView anonymous intraday bars are Cboe-venue prints → official open rebuilt as
   previous last print × (1 + official gap); dollar distances on the intraday scale (daily panel is dividend-adjusted);
   stop books reported with optimistic (Cboe-only) and conservative (official low/high) bounds.
2. Universe for D1 (10:00 ET) = top ~1,500 names by liquidity (pull scope after a TradingView rate-limit ban); D1h keeps
   the SPEC universe.
3. Dev grids subsampled training sessions with a fixed seed (D0 40%, D1h 50%), identical for every candidate; champions
   refit on all dev data.
4. R1 baseline book: long every green / short every red stock-in-play (variable k), not a fixed top/bottom-10 (bug fix
   before the D1h hold-out was scored).
5. D1h hold-out stage re-run once after a reporting crash (best-rule tracker initialised at −9 bp); champion, seeds and
   data unchanged, scores identical by construction (experiments.log).
6. Family verdicts for the 10:00 ET model: knock-outs inside the seed-noise band (±0.010 IC, results/D1_seed_noise.json)
   are ignored; verdict from the univariate BH test only.
7. Added after the freeze as descriptive checks (no gate): D0 entry-delay and shared-noise tests, D2 published-rule
   check, cost ×1.5/×2 and Reg SHO 201 sensitivity, hold-out univariate ICs on the page.
