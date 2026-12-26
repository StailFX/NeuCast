# Immutable Prospective Out-of-Sample Preregistration: NeuCast V5 (6-Month Live Track Record)

- **Preregistration Lock Date (UTC):** `2026-12-26`
- **Prospective Evaluation Window (UTC):** `2026-12-26T16:00:00Z` → `2027-06-26T16:00:00Z` (6 calendar months, ~1,095 closed 4-hour bars, ~17,520 closed 15-minute OI buckets per symbol, ~15.7M 1-second Spot + USDM Perpetual L2/OFI rows per symbol)
- **Operating Regime:** Strictly `SIM-ONLY / PAPER-ONLY` on Tokyo VPS (`6-Month Silent Autopilot` + nightly verified zstd Parquet archival to Cloud.ru S3 `s3://neucast-tokyo-archive/postgres_archive/`). Zero parameter tuning is permitted on the prospective series prior to thesis defense evaluation.
- **Baseline Empirical Benchmark Artifact:** `docs/diploma/experiments/neucast_v5_deep_research_suite_20261226.json` (`report_sha256 = d1c813983676f8d1da6bbe249c0639aa9f924b6f44ff67f0603d57f1b20ea016`).

---

## 1. Filtration, Causality & Timestamp Availability Contract

Every feature $x_t$, portfolio target $w_t$, tactical execution action $a_t$, and conformal interval $C_t$ is strictly measurable with respect to:

$$\mathcal{F}_t = \sigma\Big(\text{all exchange events with } t_{\text{event}} \le t \text{ and locally persisted by } t + \ell_{\max}\Big)$$

1. **4-Hour Portfolio Rebalances (`00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC`):** Only candles satisfying `close_time_ms <= exchange_server_time_ms` are ingested; any in-flight candle is dropped unconditionally (`prefix_invariance == 0.0`).
2. **15-Minute Derivatives Positioning (`highfreq_oi_crowding_15m`):** Sampled at `:03, :18, :33, :48:30 UTC` with a 4-bucket sliding `COALESCE` upsert so delayed `takerlongshortRatio` publications settle without gaps (`settled_null_taker_24h == 0`). Only records already committed to PostgreSQL prior to rebalance timestamp $T$ enter $Q_{i,T}$ and $\text{CROWD}_{i,T}$.
3. **Online Adaptive Conformal Feedback (`Vol-Norm NexCP + ACI`):** For an $h$-step forecast issued at $t$, residual volatility $\hat{\sigma}_t$ and miscoverage parameter $\alpha_t$ are updated **only** from realized outcomes $y_{\tau}$ with $\tau + h \le t$.

---

## 2. Frozen Universe, Cost Schedules & Hyperparameters

- **47-Pair Liquid Spot + USDM Perpetual Universe:** `BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT, XRPUSDT, DOGEUSDT, ADAUSDT, AVAXUSDT, LINKUSDT, LTCUSDT, DOTUSDT, UNIUSDT, ATOMUSDT, NEARUSDT, TRXUSDT, BCHUSDT, ETCUSDT, FILUSDT, APTUSDT, ARBUSDT, OPUSDT, INJUSDT, SUIUSDT, AAVEUSDT, LDOUSDT, ICPUSDT, VETUSDT, ALGOUSDT, HBARUSDT, XLMUSDT, ZECUSDT, SUPERUSDT, WLDUSDT, GALAUSDT, POWRUSDT, ZILUSDT, JTOUSDT, FETUSDT, DASHUSDT, TIAUSDT, BATUSDT, QNTUSDT, CRVUSDT, ORDIUSDT, EGLDUSDT, PENDLEUSDT, SEIUSDT`.
- **Dual Simultaneous Transaction-Cost Schedules:**
  - *VIP Maker Tier:* `2.0 bps/side` perpetual futures, `4.0 bps/side` two-leg Spot+Perp carry.
  - *Retail Taker Tier:* `5.0 bps/side` perpetual futures, `12.5 bps/side` two-leg Spot+Perp carry.
- **Frozen V5 Portfolio Risk Geometry (`app/highfreq/portfolio_v5_risk.py`):**
  - Trailing covariance window $W = 180$ 4h bars (30 days), winsorized at $\pm 4\sigma$, Ledoit–Wolf (2020) Epanechnikov analytical nonlinear shrinkage (`h = T^{-0.35}`).
  - Return-space Marchenko–Pastur eigenfactor projection: exact dollar neutrality $\mathbf{1}^\top w = 0$, exact return-scaled market-mode neutrality $(\hat{\sigma} \odot v_1)^\top w = 0$, and hard exposure caps $|b_k^\top w| \le 0.22$ on statistically separated $k = 2 \dots \min(4, \#\{\lambda_k > \lambda_+\})$.
  - Diagonal-cost Matrix Gârleanu–Pedersen smoothing calibrated to the median covariance eigenvalue (`phi_ref = 0.12`, illiquidity weight `0.25`, deadzone `0.02`), plus causal 14-day portfolio volatility ceiling `12%`.
  - Asymmetric Crowding Tail-Risk Gate: $q_0 = 1.5, q_1 = 3.0, g_{\min} = 0.25, \kappa = 0.75$ on 15m OI state (`q_0 = 2.2, q_1 = 4.2, g_min = 0.45` on 4h basis/funding/taker state).
- **Frozen Adaptive Conformal Parameters (`app/highfreq/adaptive_conformal.py`):**
  - Target miscoverage $\alpha = 0.10$ (90% interval), Gibbs–Candès ACI learning rate $\gamma = 0.005$, EWMA residual volatility half-life `20` bars, NexCP exponential recency half-life `63` bars, rolling buffer `252` bars.
- **Frozen Tactical Execution Controller (`app/highfreq/execution_alpha.py`):**
  - Window $T_{\text{exec}} = 15$ minutes (`15` one-minute slices, hard completion in final `2` minutes), back-of-queue conservatism $\chi = 1.0$ (zero cancellation-fill credit), submission latency `1s`, toxicity veto at trailing 80th percentile $q_{0.80}(\text{TOX})$.

---

## 3. Preregistered Prospective Hypotheses & Rejection Criteria (June 2027 Evaluation)

Family-wise inference across multi-asset / multi-model hypotheses is controlled at $\alpha_{\text{FWER}} = 0.05$ using **Romano–Wolf StepM** (`2,000` circular block-bootstrap replications, block length `36` 4h bars = 6 days).

| ID | Primary / Secondary | Formal Null vs Alternative Hypothesis | Test Statistic & Success Criterion |
|---|---|---|---|
| **H1** | Primary (Execution Alpha) | $H_0: \mathbb{E}[IS_{\text{CJ-Alpha}} - IS_{\text{Taker}}] \ge 0$ vs $H_1: < 0$ (and secondary vs Blind Passive TWAP) on BTC/ETH/BNB 4h rebalances | Giacomini–White (2006) HAC Wald test rejected at $p < 0.05$ with $\Delta IS > 0$ |
| **H2** | Primary (Adaptive Conformal) | $H_0:$ Vol-Normalized NexCP + ACI 90% intervals exhibit nominal unconditional & conditional coverage across the 27-asset daily panel | Mean empirical coverage within $[88.0\%, 92.0\%]$ and $\ge 80\%$ of assets non-rejected by Kupiec POF & Christoffersen $LR_{\text{cc}}$ at 5% |
| **H3** | Primary (Crowding Tail Gate) | $H_0: ES_{95}(\text{top-decile } Q_{i,t}) = ES_{95}(\text{normal } Q_{i,t})$ and $ES_{95}^{\text{gated}} \ge ES_{95}^{\text{ungated}}$ | Top-decile $Q_{i,t}$ identifies significantly worse un-gated 4h tail loss, and causal gating reduces conditional 95% Expected Shortfall |
| **H4** | Primary (Portfolio V5 OOS) | $H_0: \text{Sharpe}_{\text{net}}(V5) \le 0$ and $\sigma_{\text{realized}}(V5) > 0.14$ over the 6-month prospective live ledger | Positive net Maker & Retail OOS Sharpe, realized annualized volatility $\le 14\%$, MaxDD $> -10\%$, White's Reality Check $p < 0.05$ |
| **H5** | Secondary (15m Positioning Factor) | $H_0: \mathbb{E}[\text{IC}_{4h/8h/24h}(\widetilde{\text{CROWD}}_t)] \le 0$ across 47 pairs | Positive cross-sectional Spearman/Pearson IC surviving Romano–Wolf stepdown adjustment across $\{4\text{h}, 8\text{h}, 24\text{h}\}$ |
