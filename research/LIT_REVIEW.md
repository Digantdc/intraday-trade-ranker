# M-030 Intraday Trade Ranker — literature and practitioner evidence (Lane R, 2026-11-03)

Scope: the owner's question ("do OHLC, ATR, LoD%, chart patterns, candlestick patterns and pre-market gaps help an
intraday ML model; which ML do intraday traders use; were swing models built from the same data?"). Evidence base for
SPEC v1.0 §1–§5. Budget used: 35 of 35 web calls (20 searches + 15 fetches; log at the end).

**Evidence tags.** **V** = VERIFIED on a page I fetched (URL + ≤ 15-word quote). **S** = seen only in a search-engine
excerpt of the page, not fetched: sourced but UNVERIFIED. **U** = UNVERIFIED (background knowledge or not found;
every number tagged U is "not verified"). **C** = CONTRADICTED by the fetched page.
**Jargon.** bp = basis point (0.01 %). OR = opening range (first 5/30/60 min). IC = daily rank correlation between
prediction and outcome. BH = Benjamini-Hochberg false-discovery control. EW/VW = equal-/value-weighted portfolio.
LOB = limit order book. GBDT = gradient-boosted decision trees (XGBoost, LightGBM, CatBoost).

**Treated as known** (the platform's own audits on daily bars, matched controls, date-clustered CIs, US liquid names):
candlestick patterns 0/15 survive BH; chart patterns 0/36 survive BH; pre-market gap-ups ≈ 0 vs control, bigger gaps
worse; gap-down 3–8 % in an uptrend +1.1 pp 10-day alpha (candidate, not out-of-sample (OOS) validated); ATR% predicts move
size, not direction; next-day "3–10 % movers" is a volatility pick; the overnight leg carries the short-horizon signal
while open→close averages ≈ 0; same-day RVOL is a lookahead trap. The literature below agrees with all of these.

---

## Q1 — Which ML families are used intraday, on which inputs and horizons, and what survives OOS and costs?

**Bottom line.** Published intraday predictability is real but lives at **seconds-to-minutes horizons on order-flow
(trades/quotes/LOB) data**, and deep-learning LOB results **do not generalise** to new data. Competition winners
(Kaggle) use **GBDT + neural-net ensembles with frequent retraining** on very short targets, and none of those
competitions measures net-of-cost trading P&L. In this review's search I found no peer-reviewed, retail-feasible,
after-cost, bar-based (hourly) intraday ML ranker for US stocks. For M-030's hours-long, bar-based horizon, the honest
prior is "small or no edge", and trees vs linear vs small MLP is the right comparison set (as SPEC §4 has).

| Source | Inputs · horizon | Finding | Tag / credibility |
|---|---|---|---|
| Aït-Sahalia, Fan, Xue & Zhou, "How and When are High-Frequency Stock Returns Predictable?", NBER w30366 (2022); page lists a 2026 *Management Science* version — https://www.nber.org/papers/w30366 | Trades + quotes; ultra-high-frequency returns and durations; ML methods | Predictability is "large, systematic and pervasive over short horizons", in contrast to low-frequency returns, where the abstract calls it rare and inconsistent. Also prices each millisecond of data timeliness. Exact horizons and decay: U. | V · peer-reviewed version per NBER page |
| Zhang, Zohren & Roberts, "DeepLOB", IEEE Trans. Signal Processing 67(11), 2019 — https://arxiv.org/abs/1808.03668 | LOB levels; CNN + LSTM; one year of LSE quotes + a benchmark LOB set | Claims it beats prior models and "translates well to instruments which were not part of the training set". Abstract gives classification accuracy only, no net-of-cost P&L (horizon, figures: U). | V · peer-reviewed; but see LOBCAST |
| Prata et al., "LOB-Based Deep Learning Models for Stock Price Trend Prediction: A Benchmark Study" (LOBCAST), arXiv 2308.01915 (2023) — https://arxiv.org/abs/2308.01915 | 15 LOB deep-learning models re-run in one open framework | "all models exhibit a significant performance drop when exposed to new data"; authors doubt real-market use. Journal version (Artificial Intelligence Review 2024): U. | V · independent re-test, strongest generalisation evidence |
| Kaggle — Optiver "Trading at the Close" (2023–24) | Nasdaq closing-auction book; target = short-horizon closing-auction price move (S); 60 s vs a synthetic index (U) | 1st place ("hyd"): **CatBoost 0.5 + GRU 0.3 + Transformer 0.2**, the same ~300 features for all three, **online retraining every 12 days** (5 times), private MAE 5.4030. The GRU models each stock's time series; the Transformer models all ~200 stocks per time step. | S · secondary write-ups: zhuanlan.zhihu.com/p/689864294, docswell.com/s/8980249862/K6YQ3E-2024-05-23-200638 |
| Kaggle — Optiver Realized Volatility (2021) | Book + trade snapshots; target = next ~10-min realised vol (U) | 1st-place write-up not found (U). A silver-medal paper uses LightGBM + NN with KNN "similar time" features (RMSPE 0.2176) (scholars.cityu.edu.hk/en/publications/predicting-the-stock-market-volatility-based-on-deep-learning-and/); a 7th-place repo is LightGBM-based (github.com/michaelpoluektov/orvp). | S · a volatility target, not direction |
| Kaggle — Jane Street Market Prediction (2020–21) | ~130 anonymised features (U); trade/no-trade utility | Winner reported as a **supervised autoencoder + multitask MLP**; main gain from sample weighting; the supervised autoencoder is fit inside each CV fold to avoid label leakage. | S · Numerai forum account (forum.numer.ai/t/autoencoder-and-multitask-mlp-on-new-dataset-from-kaggle-jane-street/4338) |
| Kaggle — Jane Street Real-Time Market Data Forecasting (2024–25) | Anonymised features; weighted R² (U) | Winner "Team Patrick Yam" (Kaggle Winners Walkthrough video, youtube.com/watch?v=lfzzPZZyzjE); model: U. 162nd-place write-up: **online-learning TabM MLP 70 % + static LightGBM 30 %**, fine-tuned on a rolling 3–4 days. | S · kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/max-abhi-private-lb-162nd-solution |

**Families, by where the evidence sits.** Linear/LASSO on cross-stock minute returns (Chinco, Clark-Joseph & Ye 2019
JF "Sparse signals": U, the fetch failed). GBDT is the Kaggle and Qlib workhorse (Q4). RF/GBDT/DNN appear at daily
horizon (Krauss et al., Q4). LSTM/GRU: Fischer & Krauss (Q4) and the Optiver GRU. CNNs on LOB (DeepLOB) or on chart
images (Jiang-Kelly-Xiu, Q4). Transformers: an Optiver ensemble member. RL: no credible source fetched (U), so don't build it.
**Inputs.** The strong intraday results use order flow at second-to-minute horizons. M-030 has only OHLCV bars
(60/30/5-min), which puts it in the weak-predictability zone of the Aït-Sahalia contrast.
**What survives.** (i) GBDT + NN ensembles with frequent retraining (Kaggle, S). (ii) Out-of-distribution decay is the
norm (LOBCAST, V). (iii) No source above reports after-cost P&L for a retail trader.

---

## Q2 — The owner's six inputs: what the evidence says

**Bottom line.** Hand-made pattern flags (chart and candlestick) have **no reliable direction value** in US stocks,
either daily or at 5-minute frequency. ATR and LoD% are **volatility/risk tools** (stop distance, size), not direction
signals. Gaps carry direction only **conditionally**: news gaps tend to drift, while no-news, attention-driven gaps tend
to reverse intraday. OHLC bars matter as raw material, because learned image models (Q4) extract multi-day signal from them.

| Input | Evidence (source · sample · horizon) | Direction or volatility · strength | Tag |
|---|---|---|---|
| **OHLC bar shape** (body/range, wicks, close location) | No peer-reviewed test of single-bar shape → same-day direction found (U). The closest tests are candlesticks (below), and they are negative. The positive case is learned: CNNs on OHLC-volume images predict 1–12-week returns (Jiang-Kelly-Xiu, Q4). The OR bar's colour is the ORB entry signal (Q3). | Direction: weak as raw flags, useful as model inputs. Range is a volatility input. | U / see Q3–Q4 |
| **ATR / volatility** | Platform: ATR% predicts move size, not direction (known). Short-horizon volatility is forecastable enough to be a Kaggle target (Optiver RV, S). ORB practice uses ATR for the universe filter (14-day ATR over $0.50) and for the stop (a multiple of 14-day ATR): QuantConnect replication, V (URL in Q3). | **Volatility** · strong for size, none for direction | known + S/V |
| **LoD%** | Practitioner definition (TradingView "ADR/ATR LoD dist" scripts): distance of price from the regular-session low of day as a % of daily ATR. Worked example: price $152, low $148, ATR $5 → 80 %. Used (a) as a **don't-chase entry filter** (a large reading means the move already happened) and (b) as **stop distance** when the stop sits at the LoD. Script authors suggest 15–35 % ATR bands, which are unvalidated. tradingview.com/script/G17r2s0m-ADR-LoD-dist/ · tradingview.com/script/Z01tNH1E-ATR-Line-from-LoD-HoD/ | **Risk/volatility**: the stop distance in ATRs, and the share of the day's expected range already used. Direction untested; mechanically tied to OR return. No academic test found (U). | S |
| **Chart patterns** | Lo, Mamaysky & Wang, "Foundations of Technical Analysis", JF 55(4) 2000, NBER w7613 — https://www.nber.org/papers/w7613: kernel-regression pattern detection (head-and-shoulders, double bottoms…), US stocks 1962–96, daily. Conditional return *distributions* differ, and several indicators "may have some practical value". The abstract makes no after-cost profit claim. Platform: 0/36 survive BH. | Mostly distributional (shape/volatility). Direction: weak→none as flags. | V + known |
| **Candlestick patterns** | Marshall, Young & Rose, JBF 30(8) 2006: DJIA stocks 1992–2002, daily, bootstrap on OHLC; no forecasting value (S). Duvinage, Mazza & Petitjean, Quantitative Finance 13(7) 2013: **5-min intraday**, 30 DJIA stocks; after data-snooping correction no rule is profitable (S; researchgate.net/publication/256029886). Some positive results exist for Thailand (journals.sagepub.com/doi/10.1177/2158244017736799) and Taiwan (JBF 61, 2015), not assessed here (S). Platform: 0/15 survive BH. | Direction · **none** (US, daily and 5-min) | S + known |
| **Pre-market gaps** | Berkman, Koch, Tuttle & Zhang, "Paying Attention", JFQA 2012 (papers.ssrn.com/sol3/papers.cfm?abstract_id=1625495): 13 years of US intraday data, "positive returns during the overnight period followed by reversals during the trading day". The effect is concentrated in stocks that recently drew retail attention, and buying them near the open costs more than the effective half-spread (S). Chan, JFE 2003 (doi.org/10.2139/ssrn.262452), monthly horizon: **news → drift** (strongest after bad news); **no-news extreme moves → reversal** (S). "Episodic pivot" continuation (big news gap + huge volume) is a practitioner claim only (U). Platform: gap-ups ≈ 0 vs control, bigger worse; gap-down 3–8 % in an uptrend +1.1 pp over 10 days (candidate). | Direction · **conditional** (news vs no-news; attention → intraday reversal), weak–moderate. A strong volatility-day marker. | S + known |

---

## Q3 — Documented intraday effects

| Effect | Source · sample | Key numbers / finding | Tag / credibility |
|---|---|---|---|
| **Market intraday momentum** (time-series, index) | Gao, Han, Li & Zhou, JFE 2018 (researchgate.net/publication/325364670): SPY half-hours, 1993–2013. The first half-hour return predicts the last half-hour return; attributed to infrequent rebalancing and late-informed trading (S). R² size: U. Baltussen, Da, Lammers & Martens, JFE 142 (2021) 377–403 (sciencedirect.com/science/article/abs/pii/S0304405X21001598): > 60 futures markets; linked to options dealers' **gamma hedging**; stronger on negative net-gamma days (S). The Baltussen-Da-Soebhag intro (next row, V) restates both: early-day market returns predict the last half-hour. | Times the market's **last 30 min**; not a stock ranker. With SPY-excess labels it largely nets out. | S/V · peer-reviewed, replicated across markets |
| **End-of-day reversal** (cross-section) | Baltussen, Da & Soebhag, "End-of-Day Reversal", WP April 2025 (EFMA 2024) — https://academicweb.nd.edu/~zda/EOD.pdf. US stocks from 1993. The return from the prior close to 60 min before the close **negatively** predicts the last-half-hour return: t typically > 10, long-short **3.78–6.86 bp/day** (9.5–17.3 %/yr), and it holds in "the largest, most traded, or most liquid stocks" and in almost every 3-year window. Channels: attention-driven retail buying and short-sellers' end-of-day risk control, not gamma or liquidity. Net-of-cost figures not on the pages read (U). | Direction · strong statistically, but **a few bp/day ≈ one round-trip cost** for liquid names. It works *against* intraday-momentum picks held to the MOC. | V · working paper, credible authors |
| **Intraday periodicity** | Heston, Korajczyk & Sadka, JF 65 (2010) 1369–1407 (papers.ssrn.com/sol3/papers.cfm?abstract_id=1107590): returns continue at half-hour intervals that are exact multiples of a trading day, **lasting ~40 trading days**. Volume, order imbalance and volatility repeat too but do not explain it; strongest in the first and last half-hours (S). Restated in Baltussen-Da-Soebhag (V). UK and Brazil show it, China weakly (S; link.springer.com/article/10.1007/s11156-024-01319-8). | Direction · small (size in bp: U) but persistent. Supports SPEC's "20d mean rest-of-day return". | S/V · peer-reviewed, replicated |
| **OR breakout on "stocks in play"** | Zarattini, Barbon & Aziz, "A Profitable Day Trading Strategy For The U.S. Equity Market", SSRN 4729284 (Feb 2024; SFI RP 24-98) — https://concretumgroup.com/a-profitable-day-trading-strategy-for-the-u-s-equity-market/. > 7,000 US stocks, 2016–2023, **5-min** OR, top-20 stocks in play: "1,600% cumulative returns with a Sharpe ratio of 2.81", alpha 36 %/yr, vs ≈ 198 % for the S&P 500 (V). The page says costs are accounted for but gives no cost figures (U: per-share fee, stop size, leverage). **Rules** (third-party replication, https://www.quantconnect.com/research/18444/opening-range-breakout-for-stocks-in-play/, V): price > $5, 14-day ATR > $0.50, relative volume = first-5-min volume ÷ 14-day average > 1, top 20; **stop-market entry at the OR high (up bar) or OR low (down bar)**; stop = multiple of 14-day ATR; exit at the close; 1 % risk per trade. The replication covers **2016 only**: Sharpe 2.40 vs SPY 0.84, no fee model. Commenters report weak results in other years, a ~17 % win rate with stops hit on most trades, and warn that costs can erase the edge. The earlier QQQ version (Zarattini & Aziz 2023, SSRN 4416622) assumed $0.0005/share and no slippage (S). | Direction (intraday continuation on high-attention names); the payoff comes from rare big winners, and **fill quality at stops is the risk** | V (claims) · **not peer-reviewed**, practitioner co-authors; only a 1-year third-party replication |
| **Overnight vs intraday tug of war** | Lou, Polk & Skouras, JFE 134(1) 2019 (researchonline.lse.ac.uk/id/eprint/87481): 14 strategies. Momentum's abnormal return is **100 % overnight**, and its intraday component is insignificant. Other anomalies earn intraday, with the opposite sign overnight; the spread is ~2 %/month when clienteles clash (S). This matches the platform's finding (overnight carries the signal; open→close ≈ 0). | Direction · strong at daily+ horizons, **but not for the open→close leg** | S · peer-reviewed |
| **Lunch / midday reversal** | No source fetched (U). | — | U |
| **Post-publication decay** | McLean & Pontiff, JF 71(1) 2016 (papers.ssrn.com/sol3/papers.cfm?abstract_id=2156623): 97 predictors; returns **26 % lower out-of-sample and 58 % lower post-publication** (S). Haircut the 2018 (market momentum) and 2024–25 (ORB, end-of-day reversal) effects. D0 dev data from 2019 on is post-publication for the 2018 effect. | — | S · peer-reviewed |

---

## Q4 — Swing-horizon (2–20 day+) models from the same OHLCV data

**Bottom line.** Yes: OHLCV supports ML at 1-week to 1-quarter horizons, but the edge is **concentrated in small stocks
(EW ≫ VW)**, daily-rebalanced ML stat-arb **decayed to ≈ 0 after costs after 2010**, and on engineered features
**GBDT ≥ linear > deep sequence models**. The dominant signals are momentum, liquidity and volatility, not named patterns.

| Source | Data · horizon | Finding | Tag |
|---|---|---|---|
| Jiang, Kelly & Xiu, "(Re-)Imag(in)ing Price Trends", JF 2023 (SSRN 3756587) — https://www.aidf.nus.edu.sg/wp-content/uploads/2022/02/Xiu-Re-Imagining-Price-Trends.pdf | US stocks 1993–2019; CNN on images of daily OHLC, volume and a moving-average line over 5/20/60 days; P(up) at 5/20/60-day horizons | OOS accuracy > 53 % for 1-month returns. Monthly decile spread Sharpe up to **2.4 EW vs 0.5 VW**, against 1.2/0.3 for the best simple rival (1-week reversal), at near-identical turnover. Quarterly 1.3 EW / 0.5 VW. Weekly up to 7.2 EW (1.5 VW), which the authors present as a demonstration, not as achievable trading results. The learned patterns are largely distinct from momentum/reversal, and "patterns learned from US stocks predict equally well in international markets". Net-of-cost Sharpe: U. | V · top journal; signal is mostly small-cap |
| Gu, Kelly & Xiu, "Empirical Asset Pricing via Machine Learning", RFS 33(5) 2020, NBER w25398 — https://www.nber.org/papers/w25398 | US stock panel; monthly horizon (U on page) | Trees and neural nets do best, thanks to nonlinear interactions, "in some cases doubling the performance of leading regression-based strategies". All methods pick the same dominant signals: momentum, liquidity, volatility. | V · top journal |
| Krauss, Do & Huck, EJOR 259(2) 2017 (ideas.repec.org/p/zbw/iwqwdp/032016.html) | S&P 500 constituents, daily, DNN/GBDT/RF + ensemble | Ensemble OOS return > 0.45 %/day for k = 10 **before costs** (S). Post-cost results and decay: U. | S · peer-reviewed |
| Fischer & Krauss, EJOR 270(2) 2018 (ideas.repec.org/a/eee/ejores/v270y2018i2p654-669.html) | LSTM, S&P 500 constituents 1992–2015, daily | 0.46 %/day and Sharpe 5.8 before costs, beating RF, DNN and logit. **After costs, profitability ≈ 0 after 2010** ("arbitraged away"), and RF turns negative. A later secondary replication finds all three models below 0.1 %/day after 2008 (S). | S · peer-reviewed; the decay is the lesson |
| Microsoft Qlib benchmarks, Alpha158 on CSI300 (China A-shares; 20 seeds) — https://raw.githubusercontent.com/microsoft/qlib/main/examples/benchmarks/README.md | 158 OHLCV-derived daily factors; label and period not stated on page (U) | IC: DoubleEnsemble 0.0521, XGBoost 0.0498, CatBoost 0.0481, LightGBM 0.0448, Linear 0.0397, MLP 0.0376, LSTM 0.0318, GRU 0.0315, Transformer 0.0264, TabNet 0.0204. Cost settings not on page (U). | V · open benchmark, a less efficient market |

---

## Q5 — Base rates for retail day traders

| Source | Sample | Finding | Tag |
|---|---|---|---|
| Barber, Lee, Liu & Odean, "The Cross-Section of Speculator Skill: Evidence from Day Trading", J. Financial Markets 18 (2014) — faculty.haas.berkeley.edu/odean/papers/day%20traders/The%20Cross-Section%20of%20Speculator%20Skill.pdf | Every day trader on the Taiwan Stock Exchange, 1992–2006 | **< 1 %** are predictably profitable net of fees; day traders were 17 % of TSE volume | S · peer-reviewed |
| Chague, De-Losso & Giovannetti, "Day Trading for a Living?" (WP 2019) — ebicapital.nl/wp-content/uploads/2022/05/day-trading.pdf | All 19,646 individuals who began day trading Brazilian mini-index futures, 2013–2015 | Of the 1,551 who persisted > 300 days, **97 % lost money**, and only 1.1 % earned more than the minimum wage | S · working paper, full-population data |

**Reading.** The base rate for a persistent retail intraday edge is about 1–3 %. SPEC's default of "NOT FIT → shadow
only" is the right prior, and the burden of proof sits with the model.

---

## Q6 — Practicalities for an IBKR retail trader

- **Commissions (IBKR Pro).** Fixed: USD 0.005/share, minimum USD 1.00 per order, maximum 1 % of trade value, presented as
  all-in. Tiered: USD 0.0005–0.0035/share by monthly volume, **plus pass-through exchange, clearing (NSCC/DTC USD
  0.00020/share) and regulatory fees** (S; interactivebrokers.com.sg/en/index.php?f=47327. IBKR's .com pricing page
  returned 403). Tiered minimum of USD 0.35/order: U. Exchange take fees for marketable orders: U.
  *Worked numbers ($50 stock):* $0.0035/share = 0.7 bp, $0.005 = 1.0 bp, and the $1 minimum on a 100-share ($5,000) order
  = 2.0 bp. SPEC's top-tier round trip is 2×2 bp + 2×0.7 bp = 5.4 bp. With Fixed pricing at 100 shares it is 2×2 + 2×2 = 8 bp.
  Compare the best-documented intraday cross-sectional effect at 3.78–6.86 bp/day gross (Q3, V).
- **Spreads by $ADV tier.** SPEC's 2/3/5/8/12 bp per side was not verified externally in this lane (U). Calibrate it on a
  sample of IBKR bid/ask history within the ≤ 20-request cross-check.
- **Short-sale restriction (Reg SHO Rule 201), 17 CFR 242.201** — https://www.law.cornell.edu/cfr/text/17/242.201 (V).
  It triggers when a stock "decreases by 10% or more from the covered security's closing price". It then lasts the rest of
  that day **and the following day**, and short sales may not execute or display at or below the current national best bid.
  *Example:* prior close $100, trade at $89.90 → SSR for the rest of today and all of tomorrow; shorts must be offered
  above the bid.
- **Locates / hard-to-borrow.** Rule 203(b)(1) requires a locate before a short (U, not fetched). IBKR availability for
  hard-to-borrow (HTB) names: U.
- **Borrow fees.** IBKR accrues borrow interest from the short's settlement date to the buy-to-cover's settlement date
  (S; ibkb.interactivebrokers.com/node/2880). A same-day round trip therefore implies ≈ no borrow fee. IBKR does not say
  this outright (S), but it is consistent with SPEC's "no borrow fee".
- **Pattern-day-trader rule.** FINRA Regulatory Notice 26-10 (20 Apr 2026) — https://www.finra.org/rules-guidance/notices/26-10
  (V): the amendments "replace in their entirety the outdated day trading margin requirements". That removes the
  day-trade count, the PDT label and the **$25,000 minimum**. SEC approval came in Release 34-105226 (14 Apr 2026),
  **effective 4 Jun 2026**, with an optional member phase-in to 20 Oct 2027. The replacement is an intraday-margin-deficit
  standard, with a 90-day restriction for repeated unmet deficits. IBKR's "PDT Reset" page says accounts may still be
  subject to the old PDT rules during the transition to Oct 2027, and the Reg T $2,000 minimum still applies (S;
  ibkrguides.com/orgportal/messagecenter/supportpdtreset.htm). **Non-US IBKR entity (Singapore): no IBKR page found (U).**
  FINRA rules bind US broker-dealers, but whether the owner's IBKR Singapore account is carried under IBKR LLC's
  margin regime is unverified. The owner should check the PDT / day-trades-left indicator in TWS or ask IBKR.

---

## Implications for M-030

**Features worth including** (in order of evidence quality):
1. **Volatility family** (ATR14%, OR range in ATRs, prior-day range, |gap| in ATRs, LoD%/HoD%): strong for *how far*
   (the V1 remaining-range model, stops and size), not for *which way*.
2. **Gap × news interaction** (gap sign/size × earnings reaction-day flag; a no-news high-attention flag from prior-day
   RVOL): expect no-news attention gap-ups to reverse intraday (Berkman) and earnings gaps to continue (Chan, R3). Trees
   learn the interaction. Ridge needs explicit cross terms, or it will see ≈ 0.
3. **Stocks-in-play OR relative volume** (OR-window volume ÷ its 20-session mean for the same window, OR bars only),
   paired with the OR bar sign. This is the one direction claim with a large published payoff (ORB), though weakly verified.
4. **Intraday periodicity**: the same clock window's mean return over the prior 20 (up to 40) sessions (Heston).
5. **Prior close → decision-time return** (gap + OR return): the end-of-day reversal acts inside the target window, with
   an expected negative sign for the final 30 minutes.
6. **Market context** (SPY overnight + OR, SPY gamma regime if available): mostly nets out of SPY-excess labels, so keep it
   only as an interaction.
7. **Candle and chart-pattern flags**: keep them only as a tested family, to answer the owner (expect "No edge"). They
   spend multiple-testing budget and should not steer the champion.

**Model families.** Keep SPEC's Ridge / XGBoost / HistGB / MLP grid. GBDT is the consistent winner on engineered OHLCV
features (Qlib, V; Kaggle, S). LSTM/GRU/Transformer add nothing on engineered features (Qlib) and are not worth the
trial count. A CNN on daily chart images (JKX) is a credible **v2 for D0/swing**, not for intraday bars. Kaggle winners
gained from frequent retraining (S): log a rolling-retrain variant as a dev-only diagnostic. It cannot become the champion
without a SPEC change.

**Baselines.** Keep R0–R3. Optional descriptive rules: Heston periodicity (rank by the same-window 20d mean) and the
end-of-day reversal (the loser-minus-winner spread over the final 30 min), to show how much of any model IC is these
known effects.

**Pitfalls.**
- *Leakage*: build OR volume, LoD and VWAP from bars that have **closed** by the decision time. TradingView bar
  timestamps are bar-open times, so ATR and 52-week distances must come from the prior close. Earnings flags must use
  reaction_date.
- *Survivorship*: intraday bars omit delisted names, so D1/D1h are survivor-biased. D0 (daily panel) is the cleaner test.
- *Costs*: documented intraday edges (3.8–6.9 bp/day gross) are the same size as round-trip costs. Report a ×1.5 and ×2
  cost sensitivity.
- *Multiple testing*: 51 pattern flags + the model grid. Apply BH across families and log trial counts.
- *Decay*: expect hold-out IC below dev (LOBCAST drop; Fischer-Krauss post-2010; McLean-Pontiff −58 % post-publication).
  The ORB (Feb 2024) is post-publication across the D1 data and the D1h hold-out.
- *Size*: JKX-type signals live in EW/small names (2.4 EW vs 0.5 VW), so SPEC's S4 liquid-only gate is the right guard.

**Where the evidence contradicts or strains the SPEC.**
1. **Commission understated.** SPEC's "35/price bp (IBKR $0.0035/share)" is the top *Tiered* rate without pass-through fees
   (clearing $0.0002/share + exchange/regulatory). *Fixed* pricing is $0.005/share with a $1.00 per-order minimum (S). For
   100-share orders the minimum alone is 2 bp per side on a $50 stock. Record this in the challenge log and add a sensitivity row.
2. **R1 is not the published ORB.** The paper uses a 5-min OR, a stop-market entry at the OR high/low, and an ATR-multiple
   stop (V via the replication). SPEC enters at the close of a 30/60-min OR bar, with no ATR stop. R1 is a weaker
   "ORB-style" proxy, so S5 ("beats the best rule baseline") is a softer test than beating the published rule. The faithful
   version can only be checked on D2 5-min data (65 sessions, descriptive).
3. **SSR not modelled.** Rule 201 (V) bars short fills at or below the bid for names down ≥ 10 % from the prior close,
   today and tomorrow. The short-10 and LS-10 books should flag SSR names and report a variant that excludes them.
   Locates and HTB availability are also unmodelled (U).
4. **The PDT premise is outdated.** FINRA retired the $25k PDT minimum on 4 Jun 2026 (V), but IBKR may apply it until
   Oct 2027 (S). This is not a SPEC conflict, but the owner report should say it.
5. **D0 expectation.** Open→close ≈ 0 (platform) and "momentum is 100 % overnight" (LPS) imply that D0 is likely NOT
   FIT unless the news/attention conditioning carries it. This is consistent with SPEC's gates, so expect it.

---

## Budget log (35/35: 20 searches, 15 fetches)
Searches: Optiver close ×2 · Optiver RV · Jane Street 2021 · Jane Street 2024–25 · candlesticks · Berkman+Chan · LoD% ·
Gao+Baltussen · Heston+LPS · ORB paper · LPS+McLean-Pontiff · JKX · Krauss+Fischer-Krauss · Barber+Chague · IBKR PDT ·
FINRA PDT status · IBKR commissions · IBKR intraday margin · IBKR borrow fees.
Fetches: GitHub Optiver repo (no content) · arXiv DeepLOB · arXiv LOBCAST · NBER w30366 · Semantic Scholar API (429) ·
NBER w7613 · Concretum ORB · QuantConnect ORB · EOD reversal PDF (read locally) · NBER w25398 · Qlib README · JKX PDF
(read locally) · IBKR pricing (403) · Cornell 17 CFR 242.201 · FINRA RN 26-10.
