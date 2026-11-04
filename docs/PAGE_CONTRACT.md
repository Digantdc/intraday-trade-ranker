# M-030 page contract — `web/data/intraday_model.json` (schema 1)

The one file the Cockpit page `#intraday` (web/intraday.js + web/intraday.css) reads. Written by the model repo, never by
the page. Checker + atomic copier: `python3 code/site/page_json.py check|publish <file.json>` (publish refuses
`"mock": true` unless `--allow-mock`). Mock generator: `python3 code/site/mock_feed.py` (writes
`results/site/intraday_model.mock.json`). Size budget: < 300 KB (the equity series dominates; ~250 sessions × 6 series).

## Conventions
- Units are in the key name: `*_bp` basis points (1 bp = 0.01 %), `*_pct` percent numbers (−4.1 = −4.1 %), `hit` and
  `months_pos` are 0–100. IC values are daily Spearman correlations (0.02 = +0.02). `t` = Newey-West t (5 lags).
- `null` always means "not measured yet / not served"; the page paints "—" or a grey "pending" chip, never 0.
- Dates `YYYY-MM-DD` (US session dates, America/New_York). Date-times ISO 8601 with offset. Times `HH:MM` 24-hour.
- Every `*_bp` outcome is NET of the SPEC §5 cost model unless the key says `gross`.
- `mock: true` paints a "Sample data" ribbon on every page. Real files set `mock: false`.

## Top level (all keys required unless marked optional)
| key | type | meaning |
|---|---|---|
| `schema` | 1 | contract version (optional, default 1) |
| `model_id`, `name` | "M-030", string | |
| `mock` | bool | sample data → ribbon |
| `as_of` | date | last settled session in the file |
| `status` | string | `FIT` · `FIT WITH CONDITIONS` · `NOT FIT · SHADOW` · `IN DEVELOPMENT` (chip colour: green · amber · red · grey) |
| `verdict` | string ≤ 240 | the one-line verdict, plain English ("No intraday direction edge survives costs.") |
| `verdict_points` | string[] ≤ 5 | one line each, the evidence behind the verdict |
| `decision` | {et, sgt, bars} | decision clock: `et` "10:30", `sgt` "23:30" (EST) / "22:30" (EDT), `bars` what the model sees |
| `next_update` | date-time \| null | when the next shadow list lands |
| `shortlist` | object | the last session's list — below |
| `ledger` | object (optional) | the running shadow ledger — below |
| `timing` | object (optional) | entry-timing strip: edge at open / 09:35 / 10:00 / 10:30 |
| `costs` | object (optional) | cost-sensitivity strip: 1× / 1.5× / 2× |
| `breakout_check` | object (optional) | the published 5-min opening-range-breakout check |
| `feature_verdicts` | object[] | the "Do these inputs help?" matrix |
| `backtest` | object | hold-out books, equity curve, by-year / by-regime |
| `methods` | object[] | model families compared on dev |
| `gates` | object[] | pre-registered gates S1–S6 + V1 |
| `range_model` | object | the remaining-range (volatility) model |
| `research` | object[] | {claim, source, url} — folded "Research sources" |
| `links` | {model_hub, github} | `model_hub` "#mrm/M-030"; `github` https URL or null |

## shortlist
`{session, decision, kind, settled?, long[], short[]}` — `session` date of the list; `decision` date-time of the scoring
(e.g. "2026-11-02T10:30:00-05:00"); `kind` "shadow" | "live" ("live" only when status is FIT; anything else is a shadow
list and the page titles it "Shadow list — research record, not a trade signal"); `settled` true once outcomes are in.
Rows (≤ 50 per side, rank order):
| key | type | meaning |
|---|---|---|
| `rank` | int ≥ 1 | 1 = strongest on that side |
| `sym`, `name`, `sector` | string | cockpit symbol (NVDA); name + GICS sector may be null |
| `score` | number | model score at the decision (longs high, shorts low) |
| `px` | number | price at the decision, USD |
| `stop` | number \| null | long = low of day (LoD), short = high of day (HoD) at the decision |
| `stop_atr` | number \| null | distance px → stop in daily ATR(14) |
| `exp_range_pct` | number \| null | expected remaining high-low range to the close, % of px (V1 model if FIT, else the naive baseline) |
| `or_rvol` | number \| null | opening-range volume ÷ its 20-session mean (×) |
| `gap_pct` | number \| null | open vs prior close, % |
| `earn` | null \| "reaction" \| "tonight" | earnings reaction day today · reports after today's close |
| `ssr` | bool (short rows, optional) | SEC Rule 201 short-sale restriction in force (down ≥ 10 % vs prior close today or yesterday) |
| `out_bp` | number \| null (optional) | outcome decision → exit, bp, net, signed for the side (+ = the trade made money) |
| `exit` | "close" \| "stop" \| null (optional) | how the shadow trade ended |

## ledger (optional)
`{since, sessions, books: [{id, mean_bp, t, hit, n_days}], recent: [{session, long_bp, short_bp, ls_bp}]}` — the running
shadow record since `since`; `recent` newest first, ≤ 20 rows; all bp net.

## timing (optional)
`{model, note, rows: [{at, label, ic, ic_t, net_bp, n_days}]}` — `at` one of "open" (official opening print), "09:35",
"10:00", "10:30"; the same signal entered later. `net_bp` = LS-10 net bp/day at that entry (null if not run).

## costs (optional)
`{book, basis, gross_bp, rows: [{mult, net_bp, t}]}` — `mult` 1, 1.5, 2 (× the SPEC §5 per-side costs); `basis` one line
on what 1× is; `gross_bp` = before costs.

## breakout_check (optional)
`{rule, source, url, sessions, net_bp_lo, net_bp_hi, variants: [{label, net_bp, t}], verdict, note}` — the published
5-minute opening-range breakout re-run on our bars; `net_bp_lo..hi` the range across variants; `verdict` one of
"Helps" · "Weak" · "No edge".

## feature_verdicts[] — the "Do these inputs help?" matrix
`{family, owner_asked, lit, ic, ic_t, ko_dic, verdict, note, range_verdict?}` — the owner's six first (`owner_asked`
true: OHLC shape, ATR%, LoD%, chart patterns, candlestick patterns, pre-market gap), then platform metrics. `lit` = what
the literature says (≤ 90 chars); `ic`/`ic_t` the family's own hold-out IC and t; `ko_dic` = IC LOST when the family is
knocked out of the champion (positive = the family helps); `verdict` "Helps" · "Weak" · "No edge" · "Not measurable"
(direction); `range_verdict` the same words for the remaining-range model, or null while V1 is pending.

## backtest
`{period, books[], equity, by_year[]}` — `books[]`: `{id, kind, label?, mean_bp, t, sharpe, hit, months_pos, n_days}`,
`kind` "champion" | "variant" | "baseline" (LS-10 champion; Long-10, Short-10, LS-10 stop variant; R0–R3 baselines).
`equity`: `{dates[], series: {name: [cumulative net %]}, champion, unit: "cum_pct"}` — every series as long as `dates`.
`by_year[]`: `{label, kind: "year"|"regime", scope: "dev"|"holdout", mean_bp, t, n_days}` (champion LS-10).

## methods[], gates[], range_model, research[]
- `methods[]`: `{name, ic, t, chosen, net_bp?, trials?}` — exactly one `chosen`.
- `gates[]`: `{id, label, value, threshold, pass}` — `value`/`threshold` display strings; `pass` true | false | null.
- `range_model`: `{r2, base_r2, verdict, months_beat?, note?}` — hold-out R² of the remaining-day log range vs the naive
  baseline; `verdict` "PENDING" · "FIT" · "NOT FIT".
- `research[]`: `{claim, source, url}` — `url` https or null.

## Publishing (main session)
1. `python3 code/site/page_json.py publish results/site/intraday_model.json` → `sp500-dashboard/web/data/intraday_model.json`.
2. `build_public.sh` copies every `web/data/*.json` into the public build and content-hashes it (dfetch map); no extra step.
