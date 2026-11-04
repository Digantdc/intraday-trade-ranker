# intraday-trade-ranker (M-030)

Ranks liquid US stocks for same-day trades after the open (long/short, exit at the close) and tests, with
pre-registered hold-outs, whether OHLC shape, ATR, LoD%, chart patterns, candlestick patterns and pre-market gaps carry
intraday information.

**Verdict (2026-11-04): NOT FIT — shadow only.** No intraday direction edge survives costs at 09:30, 10:00 or 10:30 ET.
The remaining-day range model is fit for stop distance and position size only. Read `docs/OWNER_REPORT.md` first.

| Decision | Hold-out | IC (t) | Long/short top-10, net bp/day (t) |
|---|---|---|---|
| 09:30 open print (daily bars, 10 y) | 2025-07 → 2026-10 | +0.048 (5.7) | +26.7 (1.3) — gone by 09:35 (+6.8), −27.7 at 10:30 |
| 10:00 ET (30-min bars + pre-market) | 2026-04 → 2026-10 | +0.013 (1.1) | −9.8 (−1.0) |
| **10:30 ET (1-hour bars)** | 2026-01 → 2026-10 | +0.015 (1.8) | **−22.8 (−3.9)** |
| Published 5-min opening-range breakout | 72 sessions, 2026 | — | −28.9 … −2.0 |
| Remaining-range model (R²) | 2026 | 0.576 vs 0.555 (ATR + opening range) | FIT for stops/size |

## Layout
- `SPEC.md` — frozen problem, data, features, protocol and gates (sha256 recorded before any hold-out read).
- `code/` — `pull_tv_intraday.py` (TradingView bars), `features_daily.py`, `build_d1.py` (10:00/10:30 ET datasets),
  `wf_d1.py` (walk-forward, hold-out, families, range, refit), `build_d0.py`/`wf_d0.py`/`holdout_d0.py` (open-print
  model), `d0_realism.py` (entry-delay test), `d2_orb5.py` (published breakout), `shadow_d1h.py` + `run_shadow.sh`
  (nightly shadow record), `site_page_data.py` + `site/page_json.py` (page feed for the Trading Cockpit `#intraday`).
- `docs/` — `DEV_M-030_v1.md`, `VAL_M-030_v1.md`, `OWNER_REPORT.md`, `PAGE_CONTRACT.md`.
- `research/` — literature and practitioner review (`LIT_REVIEW.md`, `FEATURE_EVIDENCE.md`).
- `validation/` — independent validator code (nothing imported from `code/`).
- `results/` — summary JSON of every stage; `experiments.log` — every configuration, written before each run.
- `MODEL_CARD.json` — Model Hub card; `DATA_MANIFEST.md` — data not committed and how to rebuild it.

## Reproduce
```bash
python3 code/pull_tv_intraday.py --specs 60r --concurrency 3 --gap 0.5      # ≤ 3 sockets (TradingView rate limits)
python3 code/build_d1.py --spec 60r --end 2026-10-30
python3 code/wf_d1.py --decision D1h --stage dev --sub-frac 0.5
python3 code/wf_d1.py --decision D1h --stage holdout
python3 code/wf_d1.py --decision D1h --stage range
python3 code/wf_d1.py --decision D1h --stage families
```
Requires the Trading Cockpit checkout beside this repo (`../sp500-dashboard/data/`: daily panel, benchmarks,
earnings ledger, universe, TradingView symbol map). Python 3.13, `requirements.txt`.

Data rules: market data from TradingView/IBKR only; no usage-billed calls; intraday bars are Cboe-venue prints — see
`DATA_MANIFEST.md`.
