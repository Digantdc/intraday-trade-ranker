# Data manifest — M-030 Intraday Trade Ranker

Nothing below is committed (sizes, licences). Rebuild with the commands shown.

| Data | Source | Coverage | Rebuild |
|---|---|---|---|
| `data/intraday/60r/` 60-min regular-session bars | TradingView anonymous chart websocket (flat-rate) | ~3,070 US names, 2023-01 → | `python3 code/pull_tv_intraday.py --specs 60r --concurrency 3 --gap 0.5` |
| `data/intraday/30r/` 30-min bars | same | top ~1,500 names, 2025-01 → | `--specs 30r --top 1500` |
| `data/intraday/60x/` 60-min extended-hours bars (pre-market) | same | top ~1,500, 2025-01 → | `--specs 60x --top 1500` |
| `data/intraday/5r/` 5-min bars | same | top ~1,500, last ~70 sessions | `--specs 5r --top 1500` |
| daily panel, benchmarks, earnings ledger | Trading Cockpit (`sp500-dashboard/data/`: TradingView/IBKR daily bars, SEC EDGAR ledger) | US 2016 → | produced by the Cockpit pipeline |
| `data/d1h_dataset.parquet`, `data/d1_dataset.parquet` | `code/build_d1.py` | 2023 → / 2025 → | `python3 code/build_d1.py --spec 60r` / `--spec 30r --pm` |
| `data/d0_dataset.parquet` | `code/build_d0.py` | 2016 → | `python3 code/build_d0.py` |

Data facts that shape every result (see SPEC.md and docs/):
- TradingView's anonymous **intraday** bars are Cboe-venue prints (~10–15% of consolidated volume). Their first print can
  sit away from the official open on small names; volume ratios (relative volume) are internally consistent.
- The Cockpit daily panel is the official consolidated tape, **dividend-adjusted back in time**; intraday bars are
  split-adjusted only. The builder never mixes the two price levels: the official open is rebuilt as the previous
  last print × (1 + official gap).
- Delisted names are not served intraday (survivorship from 2023); the daily panel includes them.
- Rate limits: ≤ 3 concurrent sockets; the pull aborts on HTTP 429 / "banned by ip".
