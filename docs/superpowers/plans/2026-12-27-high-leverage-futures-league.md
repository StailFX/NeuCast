# High-Leverage Perpetual Futures League Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, OOS-audit on MacBook, and deploy a `SIM-ONLY` Two-Tier High-Leverage USDM Perpetual Futures League (`10x Cross-Kelly V5`, `20x Isolated Sniper`, `50x Isolated Ultra-Sniper`) with exact Binance intrabar `High/Low` liquidation/SL/TP physics, Grafana telemetry, Web UI table, and live interactive Telegram `/futures` bot on Tokyo VPS.

**Architecture:** A standalone causal physics and state module (`app/highfreq/high_leverage_futures.py`) models Binance USDM cross-margin CPPI scaling (`10x`) and isolated-margin ATR-bracketed sniping (`20x` and `50x`) with worst-case-first intrabar `High/Low` resolution, `MMR = 0.4%`, `0.5%` insurance clearance fees, `L * fee` amplification, and `L * funding` drag. It runs both offline in a MacBook OOS historical backtester (`tools/eval_high_leverage_futures_oos.py`) and online inside `neucast-arena-intraday.service` (`Type=oneshot`, `0 MB` idle RAM), feeding Prometheus/Grafana, `portfolio_web.py`, and an enabled `MemoryMax=64M` `neucast-portfolio-bot.service` (`/futures`, `/leverage`).

**Tech Stack:** Python 3.10+, NumPy, Pandas, CatBoost (`PortablePerpMLBundle` & `PortableHFTBundle`), FastAPI, Prometheus textfile collector, Grafana JSON, systemd, Python stdlib Telegram Bot API.

**Spec:** `docs/superpowers/specs/2026-12-27-high-leverage-futures-league-design.md`

## Global Constraints

- Strictly `SIM-ONLY / PAPER-ONLY`: zero real exchange order keys or real deposits; `$10,000.00` virtual starting equity per bot.
- Never use Codex; run all Python/pytest/ruff invocations with `-B`, `-p no:cacheprovider`, `--no-cache`.
- Preserve existing Arena contract: `snapshot["horizons_summary"]` keeps its exact 6 items `["1m", "5m", "15m", "1h", "4h", "1d"]` and `portfolio_web.py` keeps Tab 4 label `"4. Daily Forecast (27 Global Assets)"`.
- Worst-case intrabar OHLC rule: whenever both `SL/Liq` and `TP` fall inside `[bar.low, bar.high]` on the same bar, adverse `SL/Liq` MUST execute first.
- Isolated margin cap: a liquidated isolated trade can lose at most `100%` of its allocated trade margin `margin_usd` (never spilling into unallocated account cash).
- Tokyo VPS resource budget: `neucast-arena-intraday.service` remains `Type=oneshot`; `neucast-portfolio-bot.service` gets `MemoryMax=64M` (`neucast-portfolio-web.service` and `neucast-ml-live.timer` remain `inactive`).

## Review Focus

- **Same-bar `SL` and `TP` collision (`bar.low <= sl_price` and `bar.high >= tp_price`):** Resolves strictly as `STOP_LOSS` with Taker fee (`5.0 bp`) + stop slippage (`1.5 bp`), never `TAKE_PROFIT`.
- **Gap-open past liquidation (`bar.open <= liq_price` on Long) or unprotected `use_stop_loss=False` wick (`bar.low <= liq_price`):** Resolves as `LIQUIDATED`, losing `-100%` of isolated `margin_usd` while leaving the remaining `96%–97.5%` account equity intact.
- **Duplicate / re-entrant live timer tick (`bar_sec <= last_bar_sec`):** Must be 100% idempotent — zero duplicate entries, zero double funding charges, zero double PnL mutations.
- **8h funding settlement crossed while holding at `20x/50x`:** Deducts `-side * funding_rate * leverage * margin_usd` and clamps total position loss at `-margin_usd`.
- **Malformed candle (`NaN`, `high <= 0`, `high < low`) or empty 4h ledger on cold start:** Invalid candles are skipped without NaN state corruption; `v5_cross_10x` cold-starts at `$10,000.00` with `0` liquidations.

---

### Task 1: Binance USDM High-Leverage Margin, Liquidation & Sniper Engine

**Files:**
- Create: `app/highfreq/high_leverage_futures.py`
- Test: `tests/test_high_leverage_futures.py`

**Interfaces:**
- Consumes: `app.highfreq.portfolio_live_runner.load_paper_state`, `app.highfreq.portfolio_live_runner._atomic_write_text`
- Produces:
  - `SniperBotConfig(bot_id: str, label: str, leverage: float, margin_fraction: float, max_concurrent: int, min_prob_edge: float, sl_atr_mult: float, sl_min_pct: float, sl_max_frac_of_liq: float, tp_rr_ratio: float, max_hold_bars: int, use_stop_loss: bool = True, mmr: float = 0.004, clearance_fee: float = 0.005, entry_fee_bps: float = 2.0, tp_fee_bps: float = 2.0, sl_fee_bps: float = 5.0, sl_slip_bps: float = 1.5)`
  - `SNIPER_20X_CONFIG: SniperBotConfig`, `SNIPER_50X_CONFIG: SniperBotConfig`, `GAMBLER_50X_NO_SL_CONFIG: SniperBotConfig`
  - `compute_isolated_liquidation_price(entry_price: float, side: int, leverage: float, mmr: float = 0.004, clearance_fee: float = 0.005) -> float`
  - `resolve_isolated_position_bar(pos: dict[str, Any], *, bar_open: float, bar_high: float, bar_low: float, bar_close: float, bar_sec: int, funding_rate: float = 0.0, cfg: SniperBotConfig) -> tuple[dict[str, Any] | None, dict[str, Any] | None]` (returns `(updated_open_pos_or_None, closed_trade_event_or_None)`)
  - `compute_v5_cross_10x_from_ledger(paper_root: Path, *, base_leverage: float = 10.0, mmr_cross: float = 0.005) -> dict[str, Any]`
  - `simulate_sniper_on_historical_bars(bars_by_symbol: dict[str, pd.DataFrame], probs_by_symbol: dict[str, np.ndarray], *, bar_seconds: int, cfg: SniperBotConfig, tox_veto_by_symbol: dict[str, np.ndarray] | None = None) -> dict[str, Any]`
  - `load_high_leverage_state(arena_dir: Path) -> dict[str, Any]`
  - `step_high_leverage_live_league(arena_dir: Path, *, paper_root: Path, klines_15m: dict[str, pd.DataFrame], probs_15m: dict[str, dict[int, float]], tox_15m: dict[str, dict[int, bool]], klines_1h: dict[str, pd.DataFrame], probs_1h: dict[str, dict[int, float]], oi_map: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]`
  - `format_high_leverage_prometheus_metrics(hl_state: dict[str, Any]) -> str`
  - `format_high_leverage_telegram_report(hl_state: dict[str, Any]) -> str`

- [x] **Step 1: Write failing physics & edge-case tests in `tests/test_high_leverage_futures.py`**

Cover all 5 `Review Focus` cases:
1. `test_isolated_liquidation_price_20x_and_50x`: verifies Long `20x` `P_liq == 95.9` on `P_0 = 100.0` (`-4.10%`) and Long `50x` `P_liq == 98.9` (`-1.10%`).
2. `test_same_bar_sl_and_tp_collision_always_picks_adverse_sl`: candle hits both `sl_price` and `tp_price` -> `exit_reason == "STOP_LOSS"`, negative `net_pnl_usd` including `5.0 + 1.5 = 6.5 bp` exit friction.
3. `test_gap_liquidation_and_unprotected_50x_cap_loss_at_isolated_margin`: gap below `liq_price` on `sniper_50x` (`2.5%` margin = `$250` on `$10,000`) loses exactly `$250.00` (`equity == $9,750.00`, `n_liquidations == 1`), never more.
4. `test_8h_funding_drag_and_idempotent_duplicate_live_tick`: crossing `bar_close_sec % 28800 == 0` applies `L * funding_rate * margin_usd`, and re-running `step_high_leverage_live_league` at the same `bar_sec` produces `0` new events and identical equity.
5. `test_malformed_candle_and_v5_cross_10x_cppi_throttle`: `NaN` / `high < low` bar is ignored cleanly; `compute_v5_cross_10x_from_ledger` cold-starts at `$10,000.00` on missing ledger and throttles effective leverage `< 10.0` after a `>-15%` drawdown sequence.

- [x] **Step 2: Run `pytest` to verify failure**

Run: `PYTHONPATH=. python3 -B -m pytest -p no:cacheprovider -q tests/test_high_leverage_futures.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.highfreq.high_leverage_futures'`

- [x] **Step 3: Implement `app/highfreq/high_leverage_futures.py`**

Implement the exact dataclasses, isolated liquidation boundary, conservative intrabar `High/Low` bracket resolver, `10x` CPPI cross-margin ledger replay, live JSON/JSONL persistence (`high_leverage_state.json`, `high_leverage_trades.jsonl`), Prometheus formatter, and HTML Telegram `/futures` report formatter.

- [x] **Step 4: Run `ruff` and `pytest` to verify Task 1 passes**

Run: `python3 -B -m ruff check --no-cache app/highfreq/high_leverage_futures.py tests/test_high_leverage_futures.py && PYTHONPATH=. python3 -B -m pytest -p no:cacheprovider -q tests/test_high_leverage_futures.py`
Expected: `All checks passed!` and `5 passed`.

---

### Task 2: MacBook OOS Historical Stress-Test (`10x Cross V5` vs `20x/50x Sniper` vs `50x Retail Gambler`)

**Files:**
- Create: `tools/eval_high_leverage_futures_oos.py`
- Create (generated report): `docs/diploma/experiments/high_leverage_futures_oos_20261227.json`

**Interfaces:**
- Consumes: `app.highfreq.high_leverage_futures` (`SNIPER_20X_CONFIG`, `SNIPER_50X_CONFIG`, `GAMBLER_50X_NO_SL_CONFIG`, `simulate_sniper_on_historical_bars`), `app.highfreq.portable_perp_bundle` (`PortablePerpMLBundle`, `attach_funding_and_spot_to_perp_bars`, `build_perp_intraday_features`), cached `/Users/stailfx/Desktop/unik/Диплом/artifacts/exports/binance_perp_15m_1h_dataset_20261227.json.gz`, and `/Users/stailfx/Desktop/unik/Диплом/artifacts/weights/perp_intraday_live/`.
- Produces: `docs/diploma/experiments/high_leverage_futures_oos_20261227.json` containing untouched OOS Holdout equity, CAGR/total return %, MaxDD %, Win-Rate, Profit Factor, Stop-Loss count, Take-Profit count, and Exchange Liquidation count across all 4 benchmarks.

- [x] **Step 1: Implement `tools/eval_high_leverage_futures_oos.py`

Evaluate strictly on the untouched final `20%` OOS Holdout split (`i_val:`) of `15m` (`BTCUSDT, ETHUSDT, BNBUSDT`, `~6,870` 15m bars = ~71.5 days OOS) and `1h` (`15` USDM Perps, `~4,280` 1h bars = ~178 days OOS), plus 3-year `4h V5` `10x` Half-Kelly CPPI simulation from `neucast_50_universe.json.gz` using `PORTFOLIO_LIVE_V5_CONFIG`. Select any probability threshold strictly on the Validation fold (`65%..80%`), never Holdout.

- [x] **Step 2: Run MacBook OOS stress-test and inspect audited metrics**

Run: `PYTHONPATH=. python3 -B tools/eval_high_leverage_futures_oos.py`
Expected: Exits `0`, prints comparative OOS summary table (`v5_cross_10x`, `sniper_20x`, `sniper_50x`, `gambler_50x_no_sl`), and writes SHA-256 signed `docs/diploma/experiments/high_leverage_futures_oos_20261227.json`.

---

### Task 3: Wire High-Leverage League into Arena, Grafana, Web UI, and Telegram Bot

**Files:**
- Modify: `app/highfreq/multi_horizon_arena.py`
- Modify: `app/highfreq/portfolio_telegram_bot.py`
- Modify: `app/highfreq/portfolio_web.py`
- Modify: `deploy/grafana/neucast-multi-horizon-arena.json`
- Modify: `tests/test_high_leverage_futures.py`

**Interfaces:**
- Consumes: Task 1 functions from `app.highfreq.high_leverage_futures`
- Produces:
  - `snapshot["high_leverage_league"]` in `arena_state.json`
  - Prometheus gauges `neucast_hl_equity_usd{bot="..."}`, `neucast_hl_return_pct{bot="..."}`, `neucast_hl_max_dd_pct{bot="..."}`, `neucast_hl_trades_total{bot="..."}`, `neucast_hl_liquidations_total{bot="..."}`, `neucast_hl_win_rate_pct{bot="..."}` in `neucast_arena.prom`
  - Telegram commands `/futures` and `/leverage` in `build_command_reply(...)` + push alert via `send_telegram_notification(...)` when new live `20x/50x` sniper trades open or close
  - High-Leverage Futures League panel in `portfolio_web.py` (Tab 5) and dedicated row in `deploy/grafana/neucast-multi-horizon-arena.json`

- [x] **Step 1: Add integration tests to `tests/test_high_leverage_futures.py`

Add `test_arena_telegram_futures_command_and_web_integration(tmp_path)` asserting:
- `build_unified_arena_snapshot` keeps `len(snap["horizons_summary"]) == 6` AND populates `snap["high_leverage_league"]` with `v5_cross_10x`, `sniper_20x`, `sniper_50x`.
- `format_arena_prometheus_metrics(snap)` includes `neucast_hl_equity_usd{bot="v5_cross_10x"}`, `bot="sniper_20x"`, `bot="sniper_50x"`.
- `build_command_reply("/futures", state_dir=tmp_path)` and `build_command_reply("/leverage", state_dir=tmp_path)` render all 3 high-leverage bots, active positions, and liquidation counters.

- [x] **Step 2: Run `pytest` to verify the new integration test fails**

Run: `PYTHONPATH=. python3 -B -m pytest -p no:cacheprovider -q tests/test_high_leverage_futures.py -k integration`
Expected: FAIL (`"high_leverage_league" not in snap` / `"Unknown command"` for `/futures`).

- [x] **Step 3: Wire `multi_horizon_arena.py`, `portfolio_telegram_bot.py`, `portfolio_web.py`, and `deploy/grafana/neucast-multi-horizon-arena.json`**

Update `step_hft_horizons` / `step_1h_crypto_swing` or a clean collector hook in `multi_horizon_arena.py` to pass the closed `15m` and `1h` OHLCV + calibrated ML probabilities + L2 toxicity + OI radar into `step_high_leverage_live_league(...)`, include `high_leverage_league` in `build_unified_arena_snapshot` and `format_arena_prometheus_metrics`, add `/futures` & `/leverage` to `portfolio_telegram_bot.py`, add the High-Leverage table to `portfolio_web.py` Tab 5, and add Row 300 (`High-Leverage Perpetual Futures League: 10x Cross V5 · 20x Sniper · 50x Ultra-Sniper`) to `deploy/grafana/neucast-multi-horizon-arena.json`.

Current status: snapshot, Prometheus, Telegram, Web UI, Grafana, and the transient live collector hook are wired. The deterministic validation gate remains false, so no VPS deployment or order path is enabled.

- [x] **Step 4: Run `ruff` and full backend `pytest` suite**

Run: `python3 -B -m ruff check --no-cache app/highfreq/ tools/eval_high_leverage_futures_oos.py tests/test_high_leverage_futures.py && PYTHONPATH=. python3 -B -m pytest -p no:cacheprovider -q tests/`
Expected: `All checks passed!` and `1246+ passed, 1 skipped`.

---

### Task 4: Independent Review, Tokyo VPS Deployment, Live Telegram Bot Activation & Git Push

**Files:**
- Remote VPS (`ssh -p 3178 root@69.8.143.35`):
  - `/opt/neucast/app/highfreq/{high_leverage_futures.py,multi_horizon_arena.py,portfolio_telegram_bot.py,portfolio_web.py}`
  - `/var/lib/grafana/dashboards/neucast-multi-horizon-arena.json`
  - `/etc/systemd/system/neucast-portfolio-bot.service.d/memory.conf` (`MemoryMax=64M`)

**Interfaces:**
- Consumes: Tested local modules from Tasks 1–3
- Produces: Live running `neucast-portfolio-bot.service` (`active`, `<40 MB` RSS), updated `neucast_arena.prom` & `high_leverage_state.json` on Tokyo VPS, and clean commit pushed to `origin/main`.

- [ ] **Step 1: Run independent `code-reviewer` subagent check on `git status` / `git diff`**

Dispatch `code-reviewer` subagent to verify causal intrabar OHLC ordering, isolated margin loss capping, idempotency, and zero regressions.

- [ ] **Step 2: Deploy to Tokyo VPS, enable `neucast-portfolio-bot.service` (`MemoryMax=64M`), and trigger live Arena tick**

Copy updated modules and Grafana JSON via `scp -P 3178`, create `/etc/systemd/system/neucast-portfolio-bot.service.d/memory.conf` (`MemoryMax=64M`), `systemctl daemon-reload && systemctl enable --now neucast-portfolio-bot.service`, run `systemctl start neucast-arena-intraday.service`, and verify `high_leverage_state.json`, `neucast_arena.prom`, bot RSS (`systemctl status neucast-portfolio-bot.service`), and `free -h` (`>= 1.9 GiB` available RAM).

- [ ] **Step 3: Commit and push to `origin/main`**

Run: `git diff --cached --check && git commit && git push origin main`
Expected: Clean working tree synchronized with `origin/main`.
