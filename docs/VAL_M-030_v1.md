# M-030 Intraday Trade Ranker — Validation report v1 (2026-11-04)

**Ratings.**
- **Use 1:** D1h ranker for capital, 10:30 ET → close, long/short. **NOT FIT.**
- **Use 2:** V1 remaining-range model for stop distance and position size. **FIT WITH CONDITIONS.**
- **Use 3:** D0 open-print ranker. **NOT FIT** (decision-time realism).

## 1. Scope and as-performed record
- **Validator.** An independent lane wrote its own code under `validation/` (vlib.py, v1_books.py,
  v2_raw_replication.py, v2b_coverage.py, v3_perturb.py). It imported nothing from `code/`. The lane stopped at a usage
  limit after these tests ran.
- **Developer session's role.** It re-analysed the lane's saved outputs (validation/out/v3b_perturb_clean.json) and
  assembled this report from them. Every number below traces to a file in validation/out/ or results/.
- **Inputs.** SPEC.md §1–§5 (hash state/PREREG.sha256), the raw TradingView bars (data/intraday/60r), the Cockpit daily
  panel and benchmarks, and the developer's results/D1h_*, d0_*, D0_realism.json, D2_orb5.json.

## 2. Replication (from raw inputs, independent code)
| Check | Result | Tolerance | Status |
|---|---|---|---|
| Hold-out row set (validator vs developer) | 478,074 = 478,074; 0 only-one-side | identical | PASS |
| Label y, gap, or_ret, r5, P(10:30), close, prior last print (1,000 random name-days) | max abs/rel diff ≤ 2e-7 | 1e-4 | PASS |
| ATR% / LoD% (rel) | p99 2e-4; 11 / 22 rows up to 1.6% (Wilder ATR warm-up start differs) | 1e-4 | PASS with note |
| Opening-range RVOL | SPEC "20 sessions" vs dev "20 rows": 4.9% of rows differ > 1%; dev definition exact | — | Finding F-06 |
| Hold-out daily IC | +0.01477 = +0.01477 (t 1.83) | ±0.001 | PASS |
| Hold-out LS-10 net | −22.812 vs −22.81 bp/day (t −3.90) | ±0.5 bp | PASS |

## 3. Leakage and timing
- **Perturbation.** Bars after 10:30 ET were scrambled on 25 sessions for 167 symbols (prices × U(0.9,1.1), volume ×
  U(0.2,5)). The first read was FAIL, but the test design caused it: scrambled sessions were sometimes consecutive, so
  the next session's features legitimately moved. They use the previous session's last print, and rest_mean20 averages
  20 past days.
  - Re-analysis on 3 cleanly isolated sessions (366 rows, 72 features): 71 features unchanged and every label changed.
  - rest_mean20 changed on 5 rows. Each one's 20-row window spans 25–85 sessions back to a scrambled day (past data).
  - **No same-session lookahead → PASS.**
- **Placebo.** Hold-out scores vs the same names' next-session label: IC +0.006 (t 0.89) → PASS (S6).
- **D0.** The open print is both a feature (gap) and the entry price. Errors in O(t) enter the features and the label
  with opposite signs. Measured below (§4) → **High finding F-01**.

## 4. Performance, robustness, realism (hold-out, net of SPEC §5 costs, Newey-West t)
- **D1h LS-10:** −22.8 bp/day (t −3.9), hit 36%, 1/10 months positive.
  - Gross is −3.8 bp/day (t −0.66): long +1.3, short −9.0.
  - Round-trip costs: 14 bp on longs, 24 bp on shorts. The short picks are small names, median $23M/day.
  - Deciles are flat within ±2 bp.
- **D1h variants and baselines (bp/day):**
  - Variants: k=5 −25.8; k=20 −20.3; liquid-only −12.1; excluding Reg SHO 201 shorts −21.0.
  - Costs: ×1.5 −32.3; ×2 −41.8.
  - Stop at LoD/HoD: −22.7 (optimistic) to −83.8 (conservative).
  - Baselines R1/R2/R3: −14.9 / −16.2 / −13.6.
- **D1 (10:00 ET):** −9.8 bp/day (t −1.0), IC +0.013 (t 1.1), 148 sessions.
- **D0 entry delay, identical name-days:**
  - Open print: +7.2 bp, IC 0.048 (337 sessions).
  - 09:35: +6.8 vs +24.7 at the open on the same 64 sessions (IC 0.024).
  - 10:00: −14.7 vs +14.8 at the open.
  - 10:30: −27.7, IC −0.002.
  - So the opening-print edge does not survive a realistic entry.
- **D2:** the published 5-min breakout runs −28.9 to −2.0 bp/day over 72 sessions. It does not reproduce.
- **V1 range model:** R² 0.576 vs 0.555 for the naive ATR% + opening-range OLS, better in 9/10 months. At 10:00 ET:
  +0.018, 4/7 months.

## 5. Findings
| ID | Sev. | Finding | Owner | Due | Status |
|---|---|---|---|---|---|
| F-01 | High | D0 edge exists only at the official open print (auction bounce / shared noise); gone by 09:35 | owner | — | Accepted: NOT FIT |
| F-02 | High | D1h and D1 lose money after costs in the hold-out; gross ≈ 0 | owner | — | Accepted: NOT FIT |
| F-03 | Medium | Intraday bars are Cboe-venue prints (volume subset; first print ≠ official open) | owner | 2027-01-31 | Mitigated: official-open rebuild, stop bounds; a consolidated feed would remove it |
| F-04 | Medium | Survivorship: delisted names absent intraday 2023 → | owner | 2027-01-31 | Open (biases toward survivors, i.e. flatters long books) |
| F-05 | Medium | Cost model understates IBKR fees (pass-through, min ticket) | owner | 2026-12-31 | Sensitivity shown; makes results worse |
| F-06 | Low | Rolling baselines (or_rvol, rest_mean20) use the previous 20 rows, not 20 sessions | owner | 2026-12-31 | Open (definition drift; no leakage) |
| F-07 | Low | Perturbation test design counted legitimate past dependence | validator | — | Closed by re-analysis |
| F-08 | Low | R1 is a 60-min breakout, not the published 5-min rule (S5 softer) | owner | — | Covered by the D2 check |

## 6. Assumptions register (tested or accepted)
1. Cboe-venue prints are tradable prices for ≥ $10M/day names. Bounded by the two stop variants; the liquid-only book
   (−12.1) agrees.
2. Tier costs are 2–12 bp/side plus commission. Understated (F-05); doubling them worsens every book.
3. The official-open rebuild is exact except on ex-dividend days. Error ≈ D/P; 0.6% of name-days are excluded as qa_bad.
4. No borrow fee intraday; SSR names are flagged (4.9% of short picks); excluding them changes LS-10 by +1.8 bp.
5. US session clock in America/New_York via zoneinfo: 0 timezone/DST mismatches on 1,000 rows.

## 7. Conditions and reliance
- C1: the D1h score may be relied on only as evidence of a small cross-sectional IC at 10:30 ET (+0.015, t 1.8). It
  must not choose trades. Shadow scoring only (results/shadow/), never orders.
- C2: V1 may set stop distance and position size, as a sharper ATR. Never direction. Re-check monthly in the shadow
  ledger; suspend if its R² lead over the naive baseline falls below 0 for two consecutive months.
- C3: re-submission needs ≥ 120 shadow sessions, a consolidated intraday feed (F-03), a new hashed pre-registration and
  a fresh hold-out.

## 8. Pre-mortem (what would make this report wrong)
- **A bug hides a real edge.** Tested: replication, a sign check via deciles, and gross vs net decomposition.
- **The costs are too high.** Gross LS-10 is itself −3.8 bp/day.
- **2026 is an unusual year.** The dev period gave −14 bp/day too.
- **Hourly bars are too coarse.** The 5-min published rule also fails on 72 sessions.
