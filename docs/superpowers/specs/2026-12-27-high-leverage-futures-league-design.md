# NeuCast High-Leverage Perpetual Futures League — Design Specification

- **Date:** 2026-12-27
- **Status:** Approved for SIM-ONLY implementation
- **Mode:** Strictly `SIM-ONLY / PAPER-ONLY` (zero real exchange orders or deposits; live forward execution against real Binance USDM Perpetual klines, 8h funding, 1s L2 OFI, and 15m OI Crowding feeds).

---

## 1. Intent & Why

Retail and prop crypto traders gravitate toward high-leverage USDM perpetual futures (`10x`, `20x`, `50x`) because `1x` institutional returns (`+33%` annualized on `4h V5`) look conservative on small capital. However, naive linear scaling of `20x–50x` ignores three real exchange mechanics that destroy unguarded accounts:
1. **Intrabar Wick Liquidations:** Across `337,680` real `1h` Binance USDM candles (15 pairs, 2.5 years), intrabar adverse wicks exceed `1.6%` (`50x` liquidation threshold) on **`12.36%` of all hours** (`0.67%` on `15m` majors), and `4.6%` (`20x` liquidation threshold) on `0.67%` of `1h` candles (`0.02%` on `15m`).
2. **Fee & Slippage Leverage Amplification:** At `20x–50x` leverage, a `5 bp` taker fee per leg costs `2.0%–5.0%` of posted margin per round-trip.
3. **8h Funding Leverage Drag:** At `20x–50x`, a `0.01%` 8h funding print charges `0.20%–0.50%` of posted margin every 8 hours.

This design adds a **Two-Tier High-Leverage Perpetual Futures League** to NeuCast that models exact Binance USDM margin/liquidation physics both in an audited MacBook OOS backtest and in 24/7 live forward trading on Tokyo VPS.

---

## 2. Goals, Non-Goals & Anti-Goals

- **Goals:**
  - Run three independent `$10,000` virtual high-leverage futures accounts (`v5_cross_10x`, `sniper_20x`, `sniper_50x`) with exact intrabar `High/Low` stop-loss, take-profit, Binance Maintenance Margin (`MMR = 0.4%`), Insurance Clearance Fee (`0.5%`), fee amplification, and 8h funding accounting.
  - Validate all three bots + an **Unprotected 50x Retail Gambler Benchmark** on MacBook OOS data (`1y 15m` + `2.5y 1h` + `3y 4h V5`) before deploying to Tokyo VPS.
  - Expose live equity, open leveraged positions (entry, leverage, liquidation price, ATR SL/TP), win-rate, profit factor, and liquidation counters in **Grafana**, **Web UI (Tab 5)**, and interactive **Telegram Bot (`/futures` / `/leverage`)**.
- **Non-Goals:**
  - Connecting real money or live exchange order keys (`SIM-ONLY` invariant preserved).
- **Anti-Goals:**
  - Optimistic OHLC intrabar fills (whenever both `SL/Liq` and `TP` fall inside the same bar's `[Low, High]`, **adverse `SL/Liq` MUST always win**).
  - Cross-margin `20x–50x` exposure risking 100% of account equity on a single wick.

---

## 3. Selected Architecture (Approach A)

### Considered Approaches
- **Approach A (Selected — Dual-Engine High-Leverage League):** Combines `10x` Cross-Margin Half-Kelly on the diversified 47-pair `4h V5` portfolio with `20x` and `50x` Isolated-Margin ATR-bracketed Sniper Bots on `15m` (`BTC/ETH/BNB` Perp+L2 ML) and `1h` (`15-Pair` `PERP_15P_1h` ML + `OI Squeeze`).
- **Approach B (Rejected):** `20x/50x` Sniper only — misses the institutional `10x` Half-Kelly benchmark showing how diversification eliminates wick liquidations.
- **Approach C (Rejected):** Naive `5x/10x/20x` cross-margin multipliers on existing Arena books — unrealistic at `20x+` without isolated per-trade margin caps and intrabar `High/Low` SL/TP physics.

### Exact Account & Exchange Mechanics (`app/highfreq/high_leverage_futures.py`)

1. **`v5_cross_10x` — `4h V5 Pro Cross-Margin (10x Half-Kelly + CPPI Throttle)`**
   - Base leverage $L_0 = 10.0\times$ applied causally to the 47-pair `4h V5` book (`1x` OOS Sharpe `+2.55`, `1x` 3y MaxDD `-6.25%`).
   - **Causal CPPI Drawdown Throttle:**
     - $\text{DD} \ge -15\% \implies L_{\text{eff}} = 10.0\times$
     - $-30\% \le \text{DD} < -15\% \implies$ linear de-leveraging $10.0\times \to 4.0\times$
     - $\text{DD} < -30\% \implies L_{\text{eff}} = 2.5\times$ capital-preservation floor.
   - **Cross Maintenance Check:** Verifies every 4h bar against Binance cross maintenance margin (`MMR = 0.5%` of gross leveraged notional + `0.75%` clearance fee if breached).

2. **`sniper_20x` — `15m / 1h Isolated-Margin Sniper Bot (20x Leverage)`**
   - **Isolated Margin Allocation:** `4.0%` of current equity per trade ($M_0 = 0.04 \cdot E_t$, notional $= 0.80 \cdot E_t$), max `3` concurrent isolated positions (`12%` max total equity at risk even under simultaneous flash crashes).
   - **High-Conviction Entry Gate:** Top-decile calibrated ML probability ($|P(\text{up}) - 0.5| \ge \delta_{20x}$, selected on Validation fold) from `{BTC,ETH,BNB}_PERP_15m` + L2 ensemble or `PERP_15P_1h`, vetoed if L2 `TOX_t` is high or `OI Squeeze` opposes direction.
   - **Isolated Liquidation Boundary ($\text{MMR} = 0.4\%$, Insurance Clearance $c_{\text{ins}} = 0.5\%$):**
     - Long: $P_{\text{liq}} = P_0 \cdot (1 - 1/20 + 0.004 + 0.005) = 0.959 \cdot P_0$ (`-4.10%`).
     - Short: $P_{\text{liq}} = P_0 \cdot (1 + 1/20 - 0.004 - 0.005) = 1.041 \cdot P_0$ (`+4.10%`).
   - **ATR Bracket (`1 : 2.2` Risk:Reward) & Worst-Case Intrabar Resolution:**
     - Stop distance $d_{\text{SL}} = \min(0.029,\; \max(0.0045,\; 1.15 \cdot \text{ATR}_{14}\%))$ strictly inside $P_{\text{liq}}$; Take-Profit $d_{\text{TP}} = 2.2 \cdot d_{\text{SL}}$; time-stop `6` bars.
     - On each closed candle: apply 8h funding (`L * funding_rate * M_0`), check gap-liquidation first, then **Stop-Loss (`bar.low <= P_SL` for Long / `bar.high >= P_SL` for Short) with `5 bp` Taker fee + `1.5 bp` stop slippage BEFORE checking Take-Profit (`2 bp` Maker fee)**.

3. **`sniper_50x` — `15m Isolated-Margin Ultra-Sniper Bot (50x Leverage)`**
   - Focuses primarily on `15m` `BTC/ETH/BNB` (where adverse `>=1.6%` wicks occur on only `0.67%` of candles vs `12.36%` on `1h` altcoins!).
   - **Isolated Margin Allocation:** `2.5%` of current equity per trade ($M_0 = 0.025 \cdot E_t$, notional $= 1.25 \cdot E_t$), max `2` concurrent positions (`5.0%` max equity at risk).
   - **Isolated Liquidation Boundary ($L = 50$):** $\pm 1.10\%$ from entry ($1/50 - 0.004 - 0.005 = 0.0110$).
   - **Tight Microstructure Bracket:** $d_{\text{SL}} = \min(0.0078,\; \max(0.0030,\; 0.85 \cdot \text{ATR}_{14}\%))$, $d_{\text{TP}} = 2.2 \cdot d_{\text{SL}}$, time-stop `4` bars (`60m`), worst-case-first intrabar `High/Low` resolution + gap-liquidation handling (`-100%` of $M_0$ if candle gaps past $P_{\text{liq}}$).

---

## 4. Serving, Resource Footprint & Telegram Bot

- **Execution Model on Tokyo VPS:** Runs inside existing `neucast-arena-intraday.service` (`Type=oneshot`, every 3 minutes, `0 MB` idle RAM), persisting `/var/lib/neucast-portfolio-paper/arena/high_leverage_state.json` and `high_leverage_trades.jsonl` + Prometheus gauges (`neucast_hl_equity_usd`, `neucast_hl_return_pct`, `neucast_hl_max_dd_pct`, `neucast_hl_trades_total`, `neucast_hl_liquidations_total`, `neucast_hl_win_rate_pct`).
- **Interactive Telegram Bot (`/futures`, `/leverage`) & Alerts:**
  - Add `/futures` (alias `/leverage`) command to `app/highfreq/portfolio_telegram_bot.py` showing live `$10k` balances for `10x Cross V5`, `20x Sniper`, `50x Ultra-Sniper`, active leveraged positions (`Symbol · Side · Lev · Entry · SL · TP · LiqPx`), and recent closed sniper trades.
  - **Default operational choice:** Enable `neucast-portfolio-bot.service` on Tokyo VPS (`~28 MB` RAM out of `2.0 GiB` available, capped with `MemoryMax=64M`) so the bot responds interactively 24/7 in Telegram and sends concise notifications when new `20x/50x` sniper trades open or close. (`neucast-portfolio-web.service` remains `inactive` to keep VPS lean while Grafana serves all live charts.)
