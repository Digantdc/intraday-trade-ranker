# M-030 INTRADAY TRADE RANKER — PROJECT STATE (resume: read SPEC.md §1–§5 + §9, then the first unchecked item)
Long jobs = nohup + logs under state/; fresh agents read this file, never transcripts. Pre-registration hash
state/PREREG.sha256 (unchanged; verified 2026-11-04). Mac clock may be IST or SGT — check `date`.

- [x] P0–P3 SPEC frozen; TradingView pulls (60r all, 30r/60x/5r top-1,500); datasets d1h/d1/d0 (+ SSR flags)
- [x] P4 hold-outs read once: D1h −22.8 bp/day (t −3.9) · D1 −9.8 (t −1.0) · D0 +26.7 at the print → +6.8 at 09:35,
      −27.7 at 10:30 (D0_realism.json) · D2 published 5-min ORB −28.9…−2.0 · V1 range R² 0.576 vs 0.555 PASS (10:30) /
      miss at 10:00 · families: D1h (ridge, deterministic), D0 (10 y), D1 (seed noise ±0.010 → univariate only)
- [x] P5 validation: validator code validation/ (replication exact, perturbation PASS after root cause) →
      docs/VAL_M-030_v1.md; DEV doc, OWNER_REPORT, README, DATA_MANIFEST, MODEL_CARD.json (validate_card: 1 error until
      results/shadow/picks_latest.csv exists)
- [x] P6 page: sp500-dashboard web/intraday.js/.css (committed 96a8d9a, pushed) · feed code/site_page_data.py →
      web/data/intraday_model.json (contract docs/PAGE_CONTRACT.md) · hub registry entry (model-risk-platform cceeba6)
- [x] P6 first shadow run 2026-11-04 18:49 SGT: scored 2026-11-02 (LS-10 −65.9 bp, IC −0.11, 2,272 names) → feed published
- [x] P6 hub: card 0 errors (surface Model Hub ▸ Outputs, conditions dated) · engine run → mrm_models.json 41 entries
- [x] P7 deployed 2026-11-04 (deployment aa0ac6bc; `bin/cockpit deploy verify` OK) — live #intraday + #mrm/M-030
- [x] P7 GitHub Digantdc/intraday-trade-ranker (private) pushed; cockpit 96a8d9a; model-risk-platform cceeba6
- [x] P8 shadow job INSTALLED 2026-11-06 with owner approval: launchd com.digant.m030.shadow 10:30 SGT Tue–Sat (moved from
      07:30 to clear the morning close refresh); registered with ops/launchd_tz_sync.py; first launchd run 2026-11-06 11:37
- [ ] P9 from ~2027-05 (≥ 120 shadow sessions) first shadow review → docs/MON_M-030_*.md
## Operations
- Pause: `touch state/SHADOW_OFF` · remove: `launchctl bootout gui/$(id -u)/com.digant.m030.shadow`
- Logs: state/shadow.log (one line per step), state/shadow_stdout.log, state/launchd_shadow.out
