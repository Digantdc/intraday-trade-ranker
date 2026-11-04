# M-030 INTRADAY TRADE RANKER — PROJECT STATE (resume: read SPEC.md §1–§5, then the first unchecked item)
Long jobs = nohup + logs under state/; lanes report in state/LANE_<id>.md; fresh agents read this file, never transcripts.
Pre-registration: state/PREREG.sha256 (SPEC §1–§5 frozen 2026-11-03 01:00 IST). Mac clock is IST; owner is SGT.

- [x] P0 SPEC v1.0 frozen + hashed (2026-11-03 01:00 IST)
- [x] P1a 60r pull DONE (3,073 names, 2023-01→2026-11-02). DATA FACTS: anonymous TV intraday bars are Cboe-venue prints
      (~10–15% of volume; first print ≠ official open on small names); daily panel = official + DIVIDEND-ADJUSTED. Builder
      rebuilds the official open as prev last print × (1 + official gap); conservative + optimistic stop bounds.
- [~] P1b gentle pull 30r,60x,5r top-1,500 (concurrency 3; abort-on-ban). 2026-11-03 09:52 IST TV returned "banned by ip"
      after two concurrent pulls (12 sockets) → never run two pull processes; ≤ 3 sockets.
- [x] P2 research lane DONE → research/LIT_REVIEW.md, FEATURE_EVIDENCE.md, state/LANE_R.md (costs ×1.5/×2, SSR, R1 ≠ ORB)
- [~] P2 site lane (4th attempt, 20:28 IST) → sp500-dashboard web/intraday.js/.css + mock JSON; report state/LANE_S.md
- [x] P3 d1h_dataset.parquet (1.85M rows, 960 sessions) + d1h_dataset_flags.parquet (SSR 1.45%)
- [x] P4 D1h dev (champion ridge α=100, dev IC +0.019 t 2.9, LS10 −14 bp) → HOLD-OUT READ 2026-11-03 20:28 IST: IC +0.015
      (t 1.8), LS10 net −22.8 bp/day (t −3.9), S1–S5 FAIL, S6 pass → NOT FIT; deciles flat (±2 bp). [~] range/families/refit chain
- [x] P4 D0 hold-out (read 18:21 IST): IC +0.048 t 5.7, LS10 net +26.7 bp t 1.3, NOT FIT (S1,S3). REALISM (results/D0_realism.json):
      same picks entered 09:35 → IC 0.024, +6.8 bp t 0.4; 10:30 → IC −0.002, −27.7 bp t −4.3 ⇒ open-print bounce. [~] wf_d0 family
- [x] P4 D2 published 5-min ORB (results/D2_orb5.json): 72 sessions, −29 bp/day conservative … −2 bp/day optimistic fills
- [~] P4 D1 (30r+PM, 10:00 ET): d1_dataset.parquet built (634k rows, PM 79.5%); dev grid running → then holdout
- [ ] P5 validation lane → docs/VAL_M-030_v1.md + validation/CHALLENGE_LOG.md
- [ ] P6 site data (web/data/intraday_model.json from results/*) + hub card + shadow job per verdict
- [ ] P7 deploy (owner must run `wrangler login`; expired 2026-11-02) + GitHub repo intraday-trade-ranker + push
## Open questions / owner steps
- wrangler login · deeper intraday history would need the logged-in TV Desktop (optional)
