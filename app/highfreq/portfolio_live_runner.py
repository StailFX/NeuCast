"""Live 4-Hour Forward Paper-Trading Runner for the 15-Pair Multi-Sleeve Portfolio.

Strictly SIM-ONLY / PAPER-ONLY (uses ONLY public Binance REST market-data
endpoints — zero API keys, zero live exchange orders).

Execution contract (runs every 4h shortly after UTC bar close, e.g. 00:02 UTC):
  1. Fetch the latest 75 days of strictly CLOSED 4h Spot + USDT-M Perpetual
     klines and exact 8h funding settlements across the 15-pair liquid universe.
  2. Drop any in-flight candle whose close_time > exchange serverTime.
  3. Idempotency: if ``latest_closed_bar_ts <= state.last_bar_ts``, exit 0
     with zero mutations (safe to re-run at any time or after restarts).
  4. Mark-to-market previously open ``(w_perp, w_carry)`` over all elapsed
     closed 4h bars since ``last_bar_ts``, settling exact price returns,
     spot-perp basis changes, and exact 8h funding cashflows.
  5. Compute strictly causal target weights via :mod:`app.highfreq.portfolio_engine`,
     apply Garleanu-Pedersen continuous smoothing against persisted live weights,
     and account fees simultaneously under Retail Taker (5 / 12.5 bps) and
     VIP Maker (2 / 4 bps) schedules alongside configured and realistic fees.
  6. Atomically persist ``portfolio_paper_state.json`` (tmp + fsync + replace),
     append an immutable audit line to ``portfolio_paper_ledger.jsonl``, and
     write Prometheus metrics to ``portfolio_paper.prom``.
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import logging
import math
import os
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from app.highfreq.portfolio_engine import (
    PORTFOLIO_V52_FULL_MAKER_CONFIG,
    PORTFOLIO_V52_PURE_PERP_CONFIG,
    PortfolioEngineConfig,
    _cap_perp,
    _portfolio_targets,
    _step_perp,
    portfolio_stress,
)

logger = logging.getLogger("neucast.portfolio_live")

DEFAULT_UNIVERSE_15: tuple[str, ...] = (
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    "DOTUSDT", "UNIUSDT", "ATOMUSDT", "NEARUSDT", "TRXUSDT",
)

DEFAULT_UNIVERSE_30: tuple[str, ...] = DEFAULT_UNIVERSE_15 + (
    "BCHUSDT", "ETCUSDT", "FILUSDT", "APTUSDT", "ARBUSDT",
    "OPUSDT", "INJUSDT", "SUIUSDT", "AAVEUSDT", "LDOUSDT",
    "ICPUSDT", "VETUSDT", "ALGOUSDT", "HBARUSDT", "XLMUSDT",
)

DEFAULT_UNIVERSE_47: tuple[str, ...] = DEFAULT_UNIVERSE_30 + (
    "ZECUSDT", "SUPERUSDT", "WLDUSDT", "GALAUSDT", "POWRUSDT",
    "ZILUSDT", "JTOUSDT", "FETUSDT", "DASHUSDT", "TIAUSDT",
    "BATUSDT", "QNTUSDT", "CRVUSDT", "ORDIUSDT", "EGLDUSDT",
    "PENDLEUSDT", "SEIUSDT",
)

FAPI_BASE = "https://fapi.binance.com"
SPOT_BASE = "https://api.binance.com"

PORTFOLIO_LIVE_V5_CONFIG = PortfolioEngineConfig(
    use_eigenfactor_mn=True,
    secondary_pc_cap=0.22,
    use_matrix_gp=True,
    matrix_gp_target_trace_phi=0.12,
    matrix_gp_illiq_weight=0.25,
    use_4h_crowding_gate=True,
    crowding_gate_q0=2.2,
    crowding_gate_q1=4.2,
    crowding_gate_gmin=0.45,
    cov_reestimate_bars=6,
)


@dataclass
class PortfolioPaperState:
    """Durable crash-safe state of the 4h forward paper-trading engine."""

    schema_version: str = "2026-12-25.v4"
    engine_version: str = "v4_47pair_volcap_beta_neutral"
    is_paper_only: bool = True
    initial_capital_usd: float = 10_000.0
    equity_retail_usd: float = 10_000.0
    peak_retail_usd: float = 10_000.0
    max_dd_retail_pct: float = 0.0
    equity_maker_usd: float = 10_000.0
    peak_maker_usd: float = 10_000.0
    max_dd_maker_pct: float = 0.0
    cum_gross_pnl_pct: float = 0.0
    cum_funding_pnl_pct: float = 0.0
    cum_fees_retail_pct: float = 0.0
    cum_fees_maker_pct: float = 0.0
    cum_turnover: float = 0.0
    n_bars_processed: int = 0
    started_at_utc: str = ""
    last_bar_ts: str | None = None
    last_updated_utc: str = ""
    symbols: list[str] = field(default_factory=lambda: list(DEFAULT_UNIVERSE_47))
    w_perp: dict[str, float] = field(default_factory=dict)
    w_carry: dict[str, float] = field(default_factory=dict)
    carry_hold_age: dict[str, int] = field(default_factory=dict)
    gross_perp_leverage: float = 0.0
    gross_spot_exposure: float = 0.0
    net_market_beta: float = 0.0
    equity_config_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PortfolioPaperState:
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_paper_state(state_path: Path, *, initial_capital_usd: float = 10_000.0) -> PortfolioPaperState:
    if state_path.exists():
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        return PortfolioPaperState.from_dict(raw)
    now_iso = datetime.now(timezone.utc).isoformat()
    return PortfolioPaperState(
        initial_capital_usd=initial_capital_usd,
        equity_retail_usd=initial_capital_usd,
        peak_retail_usd=initial_capital_usd,
        equity_maker_usd=initial_capital_usd,
        peak_maker_usd=initial_capital_usd,
        started_at_utc=now_iso,
        last_updated_utc=now_iso,
    )


def _default_http_get_json(url: str, timeout: float = 15.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "NeuCast-PortfolioPaper/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_live_universe_4h(
    symbols: tuple[str, ...] | list[str] = DEFAULT_UNIVERSE_47,
    *,
    lookback_days: int = 75,
    http_get_json: Callable[[str], Any] | None = None,
    sleep_sec: float = 0.05,
) -> tuple[dict[str, pd.DataFrame], pd.DatetimeIndex, int]:
    """Fetch strictly CLOSED 4h Spot + Perp klines + 8h funding from Binance REST.

    Returns ``(aligned_frames, common_closed_index, exchange_server_time_ms)``.
    """
    fetcher = http_get_json or _default_http_get_json
    srv_ms = int(fetcher(f"{FAPI_BASE}/fapi/v1/time")["serverTime"])
    start_ms = srv_ms - int(lookback_days * 86_400 * 1000)

    frames: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        # 75 days * 6 bars/day = 450 bars (fits comfortably in a single limit=1000 call!)
        q_k = urllib.parse.urlencode({
            "symbol": sym, "interval": "4h", "startTime": start_ms, "endTime": srv_ms, "limit": 1000,
        })
        fk_raw = fetcher(f"{FAPI_BASE}/fapi/v1/klines?{q_k}")
        sk_raw = fetcher(f"{SPOT_BASE}/api/v3/klines?{q_k}")
        q_f = urllib.parse.urlencode({
            "symbol": sym, "startTime": start_ms, "endTime": srv_ms, "limit": 1000,
        })
        fr_raw = fetcher(f"{FAPI_BASE}/fapi/v1/fundingRate?{q_f}")

        # CRITICAL CAUSALITY: drop any candle whose close_time (index 6) > srv_ms (still in-flight!)
        fk_closed = [x for x in fk_raw if int(x[6]) <= srv_ms]
        sk_closed = [x for x in sk_raw if int(x[6]) <= srv_ms]
        if not fk_closed or not sk_closed:
            raise RuntimeError(f"Empty closed klines for {sym}")

        fk = pd.DataFrame(
            [
                [int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]),
                 float(x[7] or 0) if len(x) > 7 else 0.0, float(x[9] or 0) if len(x) > 9 else 0.0]
                for x in fk_closed
            ],
            columns=["open_ms", "open", "high", "low", "close", "vol", "qvol", "taker_buy_base"],
        )
        fk["ts"] = pd.to_datetime(fk["open_ms"], unit="ms", utc=True)
        fk = fk.drop_duplicates("ts").sort_values("ts").set_index("ts")

        sk = pd.DataFrame(
            [[int(x[0]), *(float(v) for v in x[1:5])] for x in sk_closed],
            columns=["open_ms", "spot_open", "spot_high", "spot_low", "spot_close"],
        )
        sk["ts"] = pd.to_datetime(sk["open_ms"], unit="ms", utc=True)
        sk = sk.drop_duplicates("ts").sort_values("ts").set_index("ts")

        if fr_raw:
            fr = pd.DataFrame(
                [[int(x["fundingTime"]), float(x["fundingRate"])] for x in fr_raw],
                columns=["fund_ms", "funding_rate"],
            )
            fr["ts"] = pd.to_datetime(fr["fund_ms"], unit="ms", utc=True).dt.round("h")
            fr = fr.drop_duplicates("ts").sort_values("ts").set_index("ts")
            fund_s = fr["funding_rate"]
        else:
            fund_s = pd.Series(dtype=float)

        df = fk.join(sk.drop(columns="open_ms"), how="inner")
        # Funding settled at the close of bar t (timestamp t + 4h) is KNOWN once bar t closes!
        df["funding_at_close"] = fund_s.reindex(df.index + pd.Timedelta(hours=4)).fillna(0.0).to_numpy()
        df["funding_obs"] = df["funding_at_close"]
        df["funding_next"] = fund_s.reindex(df.index + pd.Timedelta(hours=8)).fillna(0.0).to_numpy()
        df["basis_bps"] = ((df["close"] / df["spot_close"]) - 1.0) * 1e4
        frames[sym] = df

        if sleep_sec > 0.0:
            time.sleep(sleep_sec)

    common_idx: pd.DatetimeIndex | None = None
    for df in frames.values():
        common_idx = df.index if common_idx is None else common_idx.intersection(df.index)
    if common_idx is None or len(common_idx) < 200:
        raise RuntimeError(
            f"Insufficient overlapping closed 4h bars across {len(symbols)} symbols: "
            f"{0 if common_idx is None else len(common_idx)}"
        )
    common_idx = common_idx.sort_values()

    aligned: dict[str, pd.DataFrame] = {}
    for sym, df in frames.items():
        d = df.reindex(common_idx).copy()
        d["fut_ret_bar"] = (d["close"] / d["close"].shift(1)) - 1.0
        d["spot_ret_bar"] = (d["spot_close"] / d["spot_close"].shift(1)) - 1.0
        # For volatility targeting in target-weight calculation (historical bar returns):
        next_c = d["close"].reindex(common_idx + pd.Timedelta(hours=4))
        next_c.index = common_idx
        d["fut_ret_next"] = (next_c / d["close"]) - 1.0
        next_spot = d["spot_close"].reindex(common_idx + pd.Timedelta(hours=4))
        next_spot.index = common_idx
        d["spot_ret_next"] = (next_spot / d["spot_close"]) - 1.0
        aligned[sym] = d

    return aligned, common_idx, srv_ms


def _compute_target_signals_at_bar(
    aligned: dict[str, pd.DataFrame],
    idx: pd.DatetimeIndex,
    bar_pos: int,
    cfg: PortfolioEngineConfig,
    history: dict[str, Any] | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    """Compute strictly causal sleeve targets ``(w_mn_now, w_cta_now, ann_fund, basis_bps, beta_now)``
    using ONLY history ``[:bar_pos + 1]``."""
    if history is None:
        end = bar_pos + 1
        history = _portfolio_targets({s: d.iloc[:end] for s, d in aligned.items()}, idx[:end], cfg)

    def at(key: str, scale: float | np.ndarray = 1.0) -> dict[str, float]:
        values = history[key][bar_pos] * scale
        return dict(zip(history["symbols"], values.tolist()))

    mult = history["signal_mult"][bar_pos]
    return (at("w_mn_aim", mult), at("w_cta_aim", mult),
            at("ann_fund"), at("basis"), at("beta_matrix"))


def _cross_stress_bounds(
    state: PortfolioPaperState, aligned: dict[str, pd.DataFrame], idx: pd.DatetimeIndex, pos: int,
) -> tuple[float | None, float | None]:
    """Upper bounds on loss (bp) and gross perp notional / initial NAV.

    Stress the PRE-rebalance net perp and carry spot legs against independent
    adverse OHLC extremes. Extremes need not be simultaneous. This is a stress
    scenario on traded prices, not a reconstruction of exchange mark prices.
    A hole in the held interval makes coverage unknown.
    """
    if not state.last_bar_ts or pos == 0:
        return None, None
    previous = pd.Timestamp(state.last_bar_ts)
    if previous.tzinfo is None:
        previous = previous.tz_localize("UTC")
    if idx[pos - 1] != previous or idx[pos] - previous != pd.Timedelta(hours=4):
        return None, None
    loss = gross = 0.0
    for sym in state.w_perp.keys() | state.w_carry.keys():
        carry = state.w_carry.get(sym, 0.0)
        perp = state.w_perp.get(sym, 0.0) - carry
        if not (carry or perp):
            continue
        if sym not in aligned:
            return None, None
        df = aligned[sym]
        row, prev = df.iloc[pos], df.iloc[pos - 1]
        funding = float(row["funding_at_close"])
        if not all(math.isfinite(x) for x in (carry, perp, funding)):
            return None, None
        loss += max(0.0, perp * funding)
        for prefix, weight in (("", perp), ("spot_", carry)):
            if not weight:
                continue
            prices = [prev.get(prefix + "close"), *(row.get(prefix + k) for k in ("open", "high", "low", "close"))]
            if any(pd.isna(v) or not math.isfinite(v) or v <= 0 for v in prices):
                return None, None
            start, op, high, low, close = prices
            if low > min(op, close) or high < max(op, close):
                return None, None
            adverse = low if weight > 0 else high
            loss += max(0.0, weight * (1.0 - adverse / start))
            if not prefix:
                gross += abs(weight) * max(1.0, high / start)
    return float(loss * 1e4), float(gross)


def step_paper_portfolio(
    state: PortfolioPaperState,
    aligned: dict[str, pd.DataFrame],
    idx: pd.DatetimeIndex,
    *,
    config: PortfolioEngineConfig | None = None,
) -> tuple[PortfolioPaperState, list[dict[str, Any]]]:
    """Advance ``state`` forward across all newly closed 4h bars since ``state.last_bar_ts``.

    Completely idempotent: if ``idx[-1] <= state.last_bar_ts``, returns
    ``(state, [])`` with zero changes.
    """
    cfg = config or PortfolioEngineConfig()
    syms = sorted(aligned.keys())
    n_s = len(syms)

    if state.last_bar_ts is not None:
        last_ts = pd.Timestamp(state.last_bar_ts)
        if last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize("UTC")
        new_positions = [i for i, ts in enumerate(idx) if ts > last_ts]
    else:
        # First ever live tick: initialize positions cleanly at the latest closed bar!
        new_positions = [len(idx) - 1]

    if not new_positions:
        return state, []

    ledger_entries: list[dict[str, Any]] = []
    cur_p = {s: float(state.w_perp.get(s, 0.0)) for s in syms}
    cur_c = {s: float(state.w_carry.get(s, 0.0)) for s in syms}
    age_c = {s: int(state.carry_hold_age.get(s, 0)) for s in syms}

    top_k = min(cfg.carry_top_k, n_s)
    carry_slot = cfg.portfolio_scale * cfg.w_carry * cfg.carry_notional_mult * (cfg.carry_notional_budget / max(1, top_k))
    # One causal pass for the entire catch-up batch, including the covariance cache.
    history = _portfolio_targets(aligned, idx, cfg) if n_s >= 2 or cfg.use_matrix_gp else None

    for pos_i in new_positions:
        bar_ts = idx[pos_i]
        # 1) Mark-to-market & settle funding on EXISTING positions over bar (pos_i - 1 -> pos_i)
        gross_perp_r = 0.0
        gross_carry_r = 0.0
        funding_r = 0.0
        if state.last_bar_ts is not None:
            for s in syms:
                d = aligned[s]
                fr = float(d["fut_ret_bar"].iloc[pos_i])
                sr = float(d["spot_ret_bar"].iloc[pos_i])
                fnd = float(d["funding_at_close"].iloc[pos_i])
                if not math.isfinite(fr):
                    fr = 0.0
                if not math.isfinite(sr):
                    sr = 0.0
                if not math.isfinite(fnd):
                    fnd = 0.0
                gross_perp_r += cur_p[s] * (fr - fnd)
                gross_carry_r += cur_c[s] * (fnd + sr - fr)
                funding_r += (-cur_p[s] + cur_c[s]) * fnd

        gross_r = gross_perp_r + gross_carry_r
        stress_loss, stress_gross = _cross_stress_bounds(state, aligned, idx, pos_i)

        # 2) Compute new target signals at close of bar_ts (strictly causal <= pos_i)
        w_mn_now, w_cta_now, ann_fund_now, basis_now, beta_now = _compute_target_signals_at_bar(
            aligned, idx, pos_i, cfg, history,
        )

        # Update Delta-Neutral Carry hysteresis book first so idle carry can be redeployed cleanly
        new_c = dict(cur_c) if cfg.w_carry else dict.fromkeys(syms, 0.0)
        for s in syms:
            if new_c[s] > 0.0:
                age_c[s] += 1
                if ann_fund_now[s] < cfg.carry_emergency_exit_ann_pct or (
                    age_c[s] >= cfg.carry_min_hold_bars and ann_fund_now[s] < cfg.carry_exit_ann_pct
                ):
                    new_c[s] = 0.0
                    age_c[s] = 0

        active_cnt = sum(1 for v in new_c.values() if v > 0.0)
        if carry_slot > 0 and active_cnt < top_k:
            for s in sorted(syms, key=lambda x: -ann_fund_now[x]):
                if active_cnt >= top_k:
                    break
                if (
                    new_c[s] == 0.0
                    and ann_fund_now[s] >= cfg.carry_enter_ann_pct
                    and basis_now[s] > cfg.carry_min_basis_bps
                ):
                    new_c[s] = float(carry_slot)
                    age_c[s] = 0
                    active_cnt += 1

        dc_sum = sum(abs(new_c[s] - cur_c[s]) for s in syms)

        # Dynamic idle-Carry capital redeployment to Beta-Neutral MN + CTA (V3/V4 proportional)
        active_sum = max(1e-9, cfg.w_market_neutral + cfg.w_trend_cta)
        mn_frac = cfg.w_market_neutral / active_sum
        cta_frac = cfg.w_trend_cta / active_sum
        max_carry_scaled = carry_slot * max(1, top_k)
        if cfg.redeploy_idle_carry and max_carry_scaled > 0.0:
            u_carry = min(1.0, max(0.0, sum(new_c.values()) / max_carry_scaled))
            idle_share = cfg.w_carry * (1.0 - u_carry)
            w_mn_eff = cfg.w_market_neutral + mn_frac * idle_share
            w_cta_eff = cfg.w_trend_cta + cta_frac * idle_share
        else:
            w_mn_eff = cfg.w_market_neutral
            w_cta_eff = cfg.w_trend_cta

        # Update Garleanu-Pedersen netted perpetual book (Scalar V4 or Matrix V5)
        target_vec = np.array([
            cfg.portfolio_scale * (w_mn_eff * w_mn_now[s] + w_cta_eff * w_cta_now[s]) for s in syms
        ])
        cur_vec = np.array([cur_p[s] for s in syms])
        carry_vec = np.array([cur_c[s] for s in syms])
        new_vec = _step_perp(
            cur_vec, _cap_perp(target_vec, cfg.max_symbol_weight), cfg,
            history["cov_cache"][pos_i] if history else None,
            history["illiq"][pos_i] if history else np.ones(n_s),
        )
        new_p = dict(zip(syms, new_vec.tolist()))
        dp_sum = float(np.abs(new_vec - cur_vec).sum())

        # The return and stress refer to the prior book, not the new targets.
        def wick_return(column: str) -> np.ndarray:
            return np.array([
                0.0 if cur_vec[j] == 0.0
                else aligned[s][column].iloc[pos_i] / aligned[s]["close"].iloc[pos_i - 1] - 1.0
                for j, s in enumerate(syms)
            ])

        low = wick_return("low") if stress_loss is not None else np.zeros(n_s)
        high = wick_return("high") if stress_loss is not None else np.zeros(n_s)
        stress = portfolio_stress(syms, cur_vec, carry_vec, low, high)
        if stress_loss is None and (cur_vec.any() or carry_vec.any()):
            for field_name in ("sync_stress_loss_bps", "real_stress_loss_bps", "active_indep_stress_loss_bps"):
                stress[field_name] = None

        fee_config = dp_sum * cfg.futures_fee_bps_per_side + dc_sum * cfg.carry_two_leg_fee_bps_per_side
        net_config_bps = gross_r * 1e4 - fee_config
        if state.equity_config_usd is None:
            # Legacy snapshots have no configured-fee history. Start a new series.
            state.equity_config_usd = state.initial_capital_usd
        state.equity_config_usd *= 1.0 + max(-0.95, net_config_bps / 1e4)
        fee_retail_r = dp_sum * (5.0 / 1e4) + dc_sum * (12.5 / 1e4)
        fee_maker_r = dp_sum * (2.0 / 1e4) + dc_sum * (4.0 / 1e4)

        net_retail_r = gross_r - fee_retail_r
        net_maker_r = gross_r - fee_maker_r

        state.equity_retail_usd *= 1.0 + max(-0.95, net_retail_r)
        state.peak_retail_usd = max(state.peak_retail_usd, state.equity_retail_usd)
        dd_ret = ((state.equity_retail_usd / state.peak_retail_usd) - 1.0) * 100.0
        state.max_dd_retail_pct = min(state.max_dd_retail_pct, dd_ret)

        state.equity_maker_usd *= 1.0 + max(-0.95, net_maker_r)
        state.peak_maker_usd = max(state.peak_maker_usd, state.equity_maker_usd)
        dd_mak = ((state.equity_maker_usd / state.peak_maker_usd) - 1.0) * 100.0
        state.max_dd_maker_pct = min(state.max_dd_maker_pct, dd_mak)

        state.cum_gross_pnl_pct += gross_r * 100.0
        state.cum_funding_pnl_pct += funding_r * 100.0
        state.cum_fees_retail_pct += fee_retail_r * 100.0
        state.cum_fees_maker_pct += fee_maker_r * 100.0
        state.cum_turnover += dp_sum + dc_sum
        state.n_bars_processed += 1
        state.last_bar_ts = bar_ts.isoformat()
        state.last_updated_utc = datetime.now(timezone.utc).isoformat()
        state.symbols = list(syms)
        state.w_perp = new_p
        state.w_carry = new_c
        state.carry_hold_age = dict(age_c)
        version = "v52" if cfg.max_symbol_weight is not None else "v5"
        state.engine_version = (
            f"{version}_{len(syms)}pair_nls_mp_matrixgp"
            if (cfg.use_eigenfactor_mn or cfg.use_matrix_gp)
            else f"v4_{len(syms)}pair_volcap_beta_neutral"
        )
        state.gross_perp_leverage = float(sum(abs(new_p[s] - new_c[s]) for s in syms))
        state.gross_spot_exposure = float(sum(abs(new_c[s]) for s in syms))
        state.net_market_beta = float(sum(new_p[s] * beta_now[s] for s in syms))

        ledger_entries.append({
            "bar_ts": bar_ts.isoformat(),
            "processed_at_utc": state.last_updated_utc,
            "gross_ret_bps": round(gross_r * 1e4, 4),
            "cross_stress_loss_bps": stress_loss,
            "cross_stress_gross": stress_gross,
            "funding_ret_bps": round(funding_r * 1e4, 4),
            "fee_retail_bps": round(fee_retail_r * 1e4, 4),
            "fee_maker_bps": round(fee_maker_r * 1e4, 4),
            "net_retail_bps": round(net_retail_r * 1e4, 4),
            "net_maker_bps": round(net_maker_r * 1e4, 4),
            "turnover_perp": round(dp_sum, 6),
            "turnover_carry": round(dc_sum, 6),
            "equity_retail_usd": round(state.equity_retail_usd, 4),
            "equity_maker_usd": round(state.equity_maker_usd, 4),
            **stress,
            "post_rebalance_net_perp_leverage": state.gross_perp_leverage,
            "perp_gross_bps": gross_perp_r * 1e4,
            "carry_gross_bps": gross_carry_r * 1e4,
            "fee_config_bps": fee_config,
            "net_config_bps": net_config_bps,
            "equity_config_usd": state.equity_config_usd,
            "net_retail_real_bps": gross_r * 1e4 - (5 * dp_sum + 15 * dc_sum),
            "net_maker_real_bps": gross_r * 1e4 - (2 * dp_sum + 6 * dc_sum),
            "gross_spot_exposure": round(state.gross_spot_exposure, 4),
            "net_market_beta": round(state.net_market_beta, 4),
            "active_carry_coins": sorted(s for s, v in new_c.items() if v > 0.0),
        })

        cur_p = new_p
        cur_c = new_c

    return state, ledger_entries


def format_prometheus_metrics(state: PortfolioPaperState) -> str:
    """Render Prometheus textfile metrics for scraping or node_exporter."""
    last_ts_epoch = 0.0
    if state.last_bar_ts:
        last_ts_epoch = float(pd.Timestamp(state.last_bar_ts).timestamp())
    active_carry = sum(1 for v in state.w_carry.values() if v > 0.0)
    lines = [
        "# HELP neucast_portfolio_equity_usd Forward paper equity in USD",
        "# TYPE neucast_portfolio_equity_usd gauge",
        f'neucast_portfolio_equity_usd{{tier="retail_taker_5bp"}} {state.equity_retail_usd:.4f}',
        f'neucast_portfolio_equity_usd{{tier="vip_maker_2bp"}} {state.equity_maker_usd:.4f}',
        "# HELP neucast_portfolio_max_drawdown_pct Maximum realized drawdown percentage",
        "# TYPE neucast_portfolio_max_drawdown_pct gauge",
        f'neucast_portfolio_max_drawdown_pct{{tier="retail_taker_5bp"}} {state.max_dd_retail_pct:.4f}',
        f'neucast_portfolio_max_drawdown_pct{{tier="vip_maker_2bp"}} {state.max_dd_maker_pct:.4f}',
        "# HELP neucast_portfolio_cum_gross_pnl_pct Cumulative gross PnL percentage before fees",
        "# TYPE neucast_portfolio_cum_gross_pnl_pct gauge",
        f"neucast_portfolio_cum_gross_pnl_pct {state.cum_gross_pnl_pct:.6f}",
        "# HELP neucast_portfolio_cum_funding_pnl_pct Cumulative 8h funding yield percentage harvested",
        "# TYPE neucast_portfolio_cum_funding_pnl_pct gauge",
        f"neucast_portfolio_cum_funding_pnl_pct {state.cum_funding_pnl_pct:.6f}",
        "# HELP neucast_portfolio_cum_fees_pct Cumulative execution fees percentage by fee tier",
        "# TYPE neucast_portfolio_cum_fees_pct gauge",
        f'neucast_portfolio_cum_fees_pct{{tier="retail_taker_5bp"}} {state.cum_fees_retail_pct:.6f}',
        f'neucast_portfolio_cum_fees_pct{{tier="vip_maker_2bp"}} {state.cum_fees_maker_pct:.6f}',
        "# HELP neucast_portfolio_cum_turnover Cumulative portfolio turnover multiple",
        "# TYPE neucast_portfolio_cum_turnover gauge",
        f"neucast_portfolio_cum_turnover {state.cum_turnover:.6f}",
        "# HELP neucast_portfolio_active_carry_coins Number of active delta-neutral funding carry positions",
        "# TYPE neucast_portfolio_active_carry_coins gauge",
        f"neucast_portfolio_active_carry_coins {active_carry}",
        "# HELP neucast_portfolio_universe_size Number of liquid pairs in the active V4 portfolio universe",
        "# TYPE neucast_portfolio_universe_size gauge",
        f"neucast_portfolio_universe_size {len(state.symbols)}",
        "# HELP neucast_portfolio_gross_perp_leverage Netted perpetual gross leverage multiple",
        "# TYPE neucast_portfolio_gross_perp_leverage gauge",
        f"neucast_portfolio_gross_perp_leverage {state.gross_perp_leverage:.6f}",
        "# HELP neucast_portfolio_gross_spot_exposure Delta-neutral spot carry exposure multiple",
        "# TYPE neucast_portfolio_gross_spot_exposure gauge",
        f"neucast_portfolio_gross_spot_exposure {state.gross_spot_exposure:.6f}",
        "# HELP neucast_portfolio_net_market_beta Net directional market exposure",
        "# TYPE neucast_portfolio_net_market_beta gauge",
        f"neucast_portfolio_net_market_beta {state.net_market_beta:.6f}",
        "# HELP neucast_portfolio_bars_processed_total Closed 4h bars processed",
        "# TYPE neucast_portfolio_bars_processed_total counter",
        f"neucast_portfolio_bars_processed_total {state.n_bars_processed}",
        "# HELP neucast_portfolio_last_bar_timestamp_seconds UTC epoch of last processed closed 4h bar",
        "# TYPE neucast_portfolio_last_bar_timestamp_seconds gauge",
        f"neucast_portfolio_last_bar_timestamp_seconds {last_ts_epoch:.0f}",
        "",
    ]
    return "\n".join(lines)


_MSK_TZ = timezone(timedelta(hours=3))


def _format_msk_ts(raw_ts: Any) -> str:
    """Format an ISO UTC timestamp as readable Moscow time (e.g. '31.12 07:00 МСК')."""
    text = str(raw_ts or "").strip()
    if not text or text.lower() in ("initializing", "none", "null"):
        return "инициализация"
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        msk = dt.astimezone(_MSK_TZ)
        return msk.strftime("%d.%m %H:%M МСК")
    except Exception:
        return html_lib.escape(text[:16])


def _format_msk_4h_window(raw_ts: Any) -> str:
    """Format a 4h bar open timestamp as readable Moscow interval ('31.12 07:00–11:00 МСК')."""
    text = str(raw_ts or "").strip()
    if not text or text.lower() in ("initializing", "none", "null"):
        return "инициализация"
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        start = dt.astimezone(_MSK_TZ)
        end = start + timedelta(hours=4)
        return f"{start.strftime('%d.%m %H:%M')}–{end.strftime('%H:%M')} МСК"
    except Exception:
        return html_lib.escape(text[:16])


def _fmt_signed_usd(value: float) -> str:
    if value > 0.005:
        return f"+${value:,.2f}"
    if value < -0.005:
        return f"−${abs(value):,.2f}"
    return "$0.00"


def _fmt_signed_pct(value: float, digits: int = 2) -> str:
    if value > 0:
        return f"+{value:.{digits}f}%"
    if value < 0:
        return f"−{abs(value):.{digits}f}%"
    return f"0.{'0' * digits}%"


def _describe_market_beta(beta: float) -> str:
    if abs(beta) <= 0.10:
        return "нейтральный"
    if beta > 0.25:
        return "сильный в рост"
    if beta > 0.10:
        return "умеренный в рост"
    if beta < -0.25:
        return "сильный в падение"
    return "умеренный в падение"


_HORIZON_META: dict[str, tuple[str, str, str, bool]] = {
    "1m": ("1м", "скальпинг стакана · 3 пары", "только фонд", True),
    "5m": ("5м", "интрадей стакана · 3 пары", "только фонд", True),
    "15m": ("15м", "фьюч+стакан · 3 пары", "только фонд", True),
    "1h": ("1ч", "свинг · 15 фьючерсов", "рабочий", False),
    "4h": ("4ч", "главный портфель · 47 пар", "главный", False),
    "1d": ("1д", "мультиактив · 27 активов", "тест", False),
}
_HORIZON_ORDER: tuple[str, ...] = ("1m", "5m", "15m", "1h", "4h", "1d")


def _safe_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


def load_arena_horizons_summary(state_dir: Path | None) -> list[dict[str, Any]]:
    """Read latest multi-horizon summary rows from ``<state_dir>/arena/arena_state.json``."""
    if state_dir is None:
        return []
    path = state_dir / "arena" / "arena_state.json"
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return []
    if not isinstance(raw, dict):
        return []
    rows = raw.get("horizons_summary")
    if not isinstance(rows, list):
        return []
    return [r for r in rows if isinstance(r, dict) and isinstance(r.get("horizon"), str)]


def load_v52_live_summary(state_dir: Path | None) -> dict[str, Any] | None:
    """Read latest V5.2 Guarded live parallel summary from ``<state_dir>/v52_live_summary.json``."""
    if state_dir is None:
        return None
    path = state_dir / "v52_live_summary.json"
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return raw if isinstance(raw, dict) else None


def _sanitize_guarded_ledger_row(row: dict[str, Any]) -> dict[str, Any]:
    """Drop optional None stress keys so compute_guarded_v52_cross_from_ledger validates cleanly."""
    clean = dict(row)
    for opt in ("sync_stress_loss_bps", "real_stress_loss_bps", "carry_stress_loss_bps", "active_indep_stress_loss_bps"):
        if opt in clean and clean[opt] is None:
            del clean[opt]
    return clean


def step_v52_parallel_tracks(
    state_dir: Path,
    aligned: dict[str, pd.DataFrame],
    idx: pd.DatetimeIndex,
    *,
    initial_capital_usd: float = 10_000.0,
) -> dict[str, Any]:
    """Advance both verified V5.2 Guarded SIM tracks (Retail 2x PurePerp + Fund 3x Cross)."""
    from app.highfreq.high_leverage_futures import (
        V52_AGGRESSIVE_FUND_3X,
        V52_CONSERVATIVE_RETAIL_2X,
        _replay_guarded_account,
        compute_guarded_v52_cross_from_ledger,
    )

    v52_root = state_dir / "v52"
    v52_root.mkdir(parents=True, exist_ok=True)
    tracks = (
        ("retail_2x", PORTFOLIO_V52_PURE_PERP_CONFIG, V52_CONSERVATIVE_RETAIL_2X),
        ("fund_3x", PORTFOLIO_V52_FULL_MAKER_CONFIG, V52_AGGRESSIVE_FUND_3X),
    )
    summary: dict[str, Any] = {
        "schema": "neucast.v52.live_summary.v1",
        "is_paper_only": True,
        "initial_capital_usd": float(initial_capital_usd),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    for track_key, eng_cfg, guard_cfg in tracks:
        tdir = v52_root / f"v52_{track_key}"
        tdir.mkdir(parents=True, exist_ok=True)
        st_path = tdir / "state.json"
        led_path = tdir / "ledger.jsonl"

        st = load_paper_state(st_path, initial_capital_usd=initial_capital_usd)
        st, new_rows = step_paper_portfolio(st, aligned, idx, config=eng_cfg)
        if new_rows:
            with open(led_path, "a", encoding="utf-8") as lf:
                for r in new_rows:
                    lf.write(json.dumps(r, ensure_ascii=False) + "\n")
                lf.flush()
                os.fsync(lf.fileno())
            _atomic_write_text(st_path, json.dumps(st.to_dict(), indent=2, ensure_ascii=False) + "\n")

        ledger_rows: list[dict[str, Any]] = []
        if led_path.exists():
            for ln in led_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    ledger_rows.append(_sanitize_guarded_ledger_row(json.loads(ln)))

        replay = compute_guarded_v52_cross_from_ledger(
            ledger_rows,
            guard_cfg,
            initial_capital_usd=initial_capital_usd,
        )
        raw_perp = pd.Series([r["perp_gross_bps"] for r in ledger_rows], dtype=float) / 1e4
        rv14 = (raw_perp.shift(1).rolling(14 * 6, min_periods=18).std().fillna(0) * math.sqrt(365 * 6)).to_numpy()
        gross_acc = _replay_guarded_account(ledger_rows, guard_cfg, initial_capital_usd, 0.0, 0.0, rv14)
        eq_gross = float(gross_acc["equity_usd"])
        eq_ret = float(replay["equity_retail_usd"])
        eq_mak = float(replay["equity_maker_usd"])
        eq_fund = float(replay["equity_fund_usd"])
        cap = float(initial_capital_usd)
        summary[track_key] = {
            "profile_id": guard_cfg.profile_id,
            "n_bars_processed": int(st.n_bars_processed),
            "last_bar_ts": st.last_bar_ts,
            "equity_gross_usd": round(eq_gross, 4),
            "equity_retail_usd": round(eq_ret, 4),
            "equity_maker_usd": round(eq_mak, 4),
            "equity_fund_usd": round(eq_fund, 4),
            "return_gross_pct": round((eq_gross / cap - 1.0) * 100.0, 4),
            "return_retail_pct": round((eq_ret / cap - 1.0) * 100.0, 4),
            "return_maker_pct": round((eq_mak / cap - 1.0) * 100.0, 4),
            "return_fund_pct": round((eq_fund / cap - 1.0) * 100.0, 4),
            "max_dd_pct": round(float(replay["max_dd_pct"]), 4),
            "effective_leverage": round(float(replay["effective_leverage"]), 4),
            "carry_leverage": round(float(replay["carry_leverage"]), 4),
            "kill_switch_active": bool(replay["kill_switch_active"]),
            "n_liquidations": int(replay["n_liquidations"]),
        }

    _atomic_write_text(
        state_dir / "v52_live_summary.json",
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
    )
    return summary


def _format_v52_live_block(v52_summary: dict[str, Any] | None) -> str:
    if not isinstance(v52_summary, dict):
        return ""
    r2 = v52_summary.get("retail_2x")
    f3 = v52_summary.get("fund_3x")
    lines: list[str] = []
    if isinstance(r2, dict):
        eq_r = _safe_finite_float(r2.get("equity_retail_usd"))
        rg = _safe_finite_float(r2.get("return_gross_pct"))
        rr = _safe_finite_float(r2.get("return_retail_pct"))
        lev = _safe_finite_float(r2.get("effective_leverage"))
        nb = int(r2.get("n_bars_processed") or 0)
        if eq_r is not None:
            lev_str = f"{lev:.2f}×" if lev is not None else "н/д"
            lines.append(
                f"• <b>Розница 2× (PurePerp)</b> [{nb} св.]: <b>${eq_r:,.2f}</b> "
                f"(0 б.п. {_fmt_signed_pct(rg) if rg is not None else 'н/д'} · "
                f"5 б.п. {_fmt_signed_pct(rr) if rr is not None else 'н/д'}, плечо {lev_str})"
            )
    if isinstance(f3, dict):
        eq_f = _safe_finite_float(f3.get("equity_fund_usd"))
        rg = _safe_finite_float(f3.get("return_gross_pct"))
        rf = _safe_finite_float(f3.get("return_fund_pct"))
        lev = _safe_finite_float(f3.get("effective_leverage"))
        nb = int(f3.get("n_bars_processed") or 0)
        if eq_f is not None:
            lev_str = f"{lev:.2f}×" if lev is not None else "н/д"
            lines.append(
                f"• <b>Фонд/VIP 3× (Cross)</b> [{nb} св.]: <b>${eq_f:,.2f}</b> "
                f"(0 б.п. {_fmt_signed_pct(rg) if rg is not None else 'н/д'} · "
                f"Фонд {_fmt_signed_pct(rf) if rf is not None else 'н/д'}, плечо {lev_str})"
            )
    if not lines:
        return ""
    return "🚀 <b>Живые профили V5.2 Guarded (4ч · 2× / 3×):</b>\n" + "\n".join(lines)


def _format_all_horizons_block(
    horizons: list[dict[str, Any]],
    *,
    live_4h_gross_pct: float | None = None,
    live_4h_ret_pct: float | None = None,
    live_4h_mak_pct: float | None = None,
) -> str:
    by_h: dict[str, dict[str, Any]] = {}
    for row in horizons:
        key = str(row.get("horizon", "")).strip().lower()
        if key in _HORIZON_META and key not in by_h:
            by_h[key] = row
    if not by_h:
        return ""

    lines = ["⏱ <b>Срез по всем 6 горизонтам сейчас (старт $10,000):</b>"]
    for key in _HORIZON_ORDER:
        row = by_h.get(key)
        if row is None:
            continue
        tf_ru, desc, tag, show_mm = _HORIZON_META[key]
        if key == "4h" and live_4h_ret_pct is not None and live_4h_mak_pct is not None:
            gross_pct = live_4h_gross_pct
            ret_pct = live_4h_ret_pct
            alt_pct = live_4h_mak_pct
            alt_label = "Мейк"
        else:
            eq_gross = _safe_finite_float(row.get("equity_gross_usd"))
            gross_pct = _safe_finite_float(row.get("return_gross_pct"))
            if gross_pct is None and eq_gross is not None:
                gross_pct = (eq_gross / 10_000.0 - 1.0) * 100.0
            ret_pct = _safe_finite_float(row.get("return_retail_pct"))
            alt_pct = _safe_finite_float(
                row.get("return_mm_rebate_pct") if show_mm else row.get("return_maker_pct")
            )
            alt_label = "Фонд/ММ" if show_mm else "Мейк"

        gross_str = _fmt_signed_pct(gross_pct) if gross_pct is not None else "н/д"
        ret_str = _fmt_signed_pct(ret_pct) if ret_pct is not None else "н/д"
        alt_str = _fmt_signed_pct(alt_pct) if alt_pct is not None else "н/д"
        lines.append(
            f"• <b>{tf_ru}</b> ({desc}): "
            f"0 б.п. <b>{gross_str}</b> · {alt_label} <b>{alt_str}</b> · Розн <b>{ret_str}</b> <i>[{tag}]</i>"
        )

    lines.append(
        "<i>Автоотчёт приходит каждые 4ч по закрытию свечи 4ч + срез всех горизонтов. "
        "Детали: /arena · /futures</i>"
    )
    return "\n".join(lines)


def format_telegram_report(
    state: PortfolioPaperState,
    last_entry: dict[str, Any],
    *,
    arena_horizons: list[dict[str, Any]] | None = None,
    v52_summary: dict[str, Any] | None = None,
) -> str:
    """Build a human-friendly Russian HTML Telegram summary for a closed 4h bar + all horizons."""
    init_cap = float(state.initial_capital_usd or 10_000.0)
    eq_ret = float(state.equity_retail_usd)
    eq_mak = float(state.equity_maker_usd)
    gross_pnl_pct = float(state.cum_gross_pnl_pct)
    eq_gross = init_cap * (1.0 + gross_pnl_pct / 100.0)
    gross_diff_usd = eq_gross - init_cap
    ret_diff_usd = eq_ret - init_cap
    mak_diff_usd = eq_mak - init_cap
    ret_pnl_pct = (ret_diff_usd / init_cap) * 100.0
    mak_pnl_pct = (mak_diff_usd / init_cap) * 100.0

    bar_ret_bps = float(last_entry.get("net_retail_bps", 0.0) or 0.0)
    bar_mak_bps = float(last_entry.get("net_maker_bps", 0.0) or 0.0)
    bar_fund_bps = float(last_entry.get("funding_ret_bps", 0.0) or 0.0)

    # Recover exact bar USD change from post-bar equity and bar return.
    denom_ret = 1.0 + bar_ret_bps / 10_000.0
    prev_ret_eq = eq_ret / denom_ret if denom_ret > 0 else eq_ret
    bar_ret_usd = eq_ret - prev_ret_eq
    denom_mak = 1.0 + bar_mak_bps / 10_000.0
    prev_mak_eq = eq_mak / denom_mak if denom_mak > 0 else eq_mak
    bar_mak_usd = eq_mak - prev_mak_eq
    bar_fund_usd = prev_ret_eq * (bar_fund_bps / 10_000.0)

    if bar_ret_usd > 0.05:
        badge = "🟢"
    elif bar_ret_usd < -0.05:
        badge = "🔴"
    else:
        badge = "⚪️"

    top_longs = sorted(
        [(s, v) for s, v in state.w_perp.items() if v > 0.005],
        key=lambda kv: -kv[1],
    )[:3]
    top_shorts = sorted(
        [(s, v) for s, v in state.w_perp.items() if v < -0.005],
        key=lambda kv: kv[1],
    )[:3]
    carry_coins = list(last_entry.get("active_carry_coins") or [])
    long_str = ", ".join(f"{s[:-4]} (+{v*100:.1f}%)" for s, v in top_longs) or "нет открытых"
    short_str = ", ".join(f"{s[:-4]} (−{abs(v)*100:.1f}%)" for s, v in top_shorts) or "нет открытых"
    carry_str = ", ".join(s[:-4] for s in carry_coins) or "в кэше"

    bar_time = _format_msk_4h_window(last_entry.get("bar_ts"))
    beta_desc = _describe_market_beta(float(state.net_market_beta))
    beta_sign = f"+{state.net_market_beta:.2f}×" if state.net_market_beta > 0 else (
        f"−{abs(state.net_market_beta):.2f}×" if state.net_market_beta < 0 else "0.00×"
    )
    dd_ret = f"−{abs(state.max_dd_retail_pct):.2f}%" if state.max_dd_retail_pct < 0 else "0.00%"
    dd_mak = f"−{abs(state.max_dd_maker_pct):.2f}%" if state.max_dd_maker_pct < 0 else "0.00%"

    report = (
        f"{badge} <b>Портфель NeuCast · Горизонт 4ч ({len(state.symbols)} пар · симуляция)</b>\n"
        f"📅 Закрыта 4ч свеча #{state.n_bars_processed} · {bar_time}\n\n"
        f"💰 <b>За последние 4 часа (горизонт 4ч):</b> <b>{_fmt_signed_usd(bar_ret_usd)}</b> ({_fmt_signed_pct(bar_ret_bps / 100.0)})\n"
        f"<i>С комиссией мейкера: {_fmt_signed_usd(bar_mak_usd)} · из них фандинг: {_fmt_signed_usd(bar_fund_usd)}</i>\n\n"
        f"📊 <b>Баланс 4ч портфеля (старт ${init_cap:,.0f}):</b>\n"
        f"• Без комиссии (0 б.п.): <b>${eq_gross:,.2f}</b> ({_fmt_signed_usd(gross_diff_usd)} / {_fmt_signed_pct(gross_pnl_pct)})\n"
        f"• Тариф мейкера (2 б.п.): <b>${eq_mak:,.2f}</b> ({_fmt_signed_usd(mak_diff_usd)} / {_fmt_signed_pct(mak_pnl_pct)}, просадка {dd_mak})\n"
        f"• Обычный тариф (5 б.п.): <b>${eq_ret:,.2f}</b> ({_fmt_signed_usd(ret_diff_usd)} / {_fmt_signed_pct(ret_pnl_pct)}, просадка {dd_ret})\n\n"
        f"🛡 <b>Нагрузка и риск (4ч портфель):</b>\n"
        f"• Фьючерсы: <b>{state.gross_perp_leverage:.2f}×</b> · Арбитраж фандинга: <b>{state.gross_spot_exposure:.2f}×</b>\n"
        f"• Перекос к рынку: <b>{beta_desc}</b> ({beta_sign})\n\n"
        f"📈 <b>Ставки на рост (4ч):</b> {html_lib.escape(long_str)}\n"
        f"📉 <b>Ставки на падение (4ч):</b> {html_lib.escape(short_str)}\n"
        f"💵 <b>Фандинг-корзина ({len(carry_coins)}):</b> {html_lib.escape(carry_str)}"
    )
    v52_block = _format_v52_live_block(v52_summary)
    if v52_block:
        report += "\n\n" + v52_block
    horizons_block = _format_all_horizons_block(
        arena_horizons or [],
        live_4h_gross_pct=gross_pnl_pct,
        live_4h_ret_pct=ret_pnl_pct,
        live_4h_mak_pct=mak_pnl_pct,
    )
    if horizons_block:
        report += "\n\n" + horizons_block
    return report


def send_telegram_notification(
    text: str,
    *,
    bot_token: str | None = None,
    chat_id: str | None = None,
    timeout: float = 10.0,
) -> bool:
    """Send HTML notification via Telegram Bot API (best-effort, never raises)."""
    token = (bot_token if bot_token is not None else os.environ.get("TELEGRAM_BOT_TOKEN", "")).strip()
    cid = (chat_id if chat_id is not None else os.environ.get("TELEGRAM_CHAT_ID", "")).strip()
    if not token or not cid:
        return False
    try:
        payload = urllib.parse.urlencode({
            "chat_id": cid,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": "true",
        }).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data=payload,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception as exc:
        logger.warning("Telegram notification failed (non-fatal): %s", exc)
        return False


def run_once(
    state_dir: Path,
    *,
    symbols: tuple[str, ...] = DEFAULT_UNIVERSE_47,
    initial_capital_usd: float = 10_000.0,
    lookback_days: int = 75,
    prom_out: Path | None = None,
    notify_telegram: bool = False,
    http_get_json: Callable[[str], Any] | None = None,
    telegram_sender: Callable[[str], bool] | None = None,
) -> tuple[PortfolioPaperState, list[dict[str, Any]]]:
    """Execute one atomic, idempotent forward paper-trading tick."""
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "portfolio_paper_state.json"
    ledger_path = state_dir / "portfolio_paper_ledger.jsonl"
    prom_path = state_dir / "portfolio_paper.prom"

    state = load_paper_state(state_path, initial_capital_usd=initial_capital_usd)
    live_cfg = PORTFOLIO_LIVE_V5_CONFIG if len(symbols) >= 15 else PortfolioEngineConfig()
    state.engine_version = (
        f"v5_{len(symbols)}pair_nls_mp_matrixgp"
        if (live_cfg.use_eigenfactor_mn or live_cfg.use_matrix_gp)
        else f"v4_{len(symbols)}pair_volcap_beta_neutral"
    )
    aligned, idx, _ = fetch_live_universe_4h(
        symbols=symbols,
        lookback_days=lookback_days,
        http_get_json=http_get_json,
    )
    state, new_entries = step_paper_portfolio(state, aligned, idx, config=live_cfg)

    v52_summary: dict[str, Any] | None = None
    try:
        v52_summary = step_v52_parallel_tracks(
            state_dir,
            aligned,
            idx,
            initial_capital_usd=initial_capital_usd,
        )
    except Exception as exc:
        logger.warning("V5.2 parallel SIM tracks skipped (non-fatal): %s", exc)
        v52_summary = load_v52_live_summary(state_dir)

    if new_entries:
        with open(ledger_path, "a", encoding="utf-8") as lf:
            for row in new_entries:
                lf.write(json.dumps(row, ensure_ascii=False) + "\n")
            lf.flush()
            os.fsync(lf.fileno())
        _atomic_write_text(state_path, json.dumps(state.to_dict(), indent=2, ensure_ascii=False) + "\n")

        if notify_telegram:
            msg = format_telegram_report(
                state,
                new_entries[-1],
                arena_horizons=load_arena_horizons_summary(state_dir),
                v52_summary=v52_summary,
            )
            sender = telegram_sender or send_telegram_notification
            sender(msg)

    prom_text = format_prometheus_metrics(state)
    _atomic_write_text(prom_path, prom_text)
    if prom_out is not None:
        _atomic_write_text(prom_out, prom_text)
    return state, new_entries


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="NeuCast 47-Pair V4 4h Forward Paper-Trader (SIM-ONLY)")
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=Path("/var/lib/neucast-portfolio-paper"),
        help="Directory for durable JSON state, JSONL ledger, and Prometheus .prom output",
    )
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--lookback-days", type=int, default=75)
    parser.add_argument("--prom-out", type=Path, default=None, help="Optional extra Prometheus textfile_collector output path")
    parser.add_argument("--notify-telegram", action="store_true", help="Send 4h summary via TELEGRAM_BOT_TOKEN/CHAT_ID")
    parser.add_argument("--send-status-now", action="store_true", help="Force-send current state snapshot to Telegram")
    args = parser.parse_args()

    state, entries = run_once(
        args.state_dir,
        initial_capital_usd=args.initial_capital,
        lookback_days=args.lookback_days,
        prom_out=args.prom_out,
        notify_telegram=args.notify_telegram,
    )
    if entries:
        last = entries[-1]
        logger.info(
            "Processed %d bar(s) | last=%s | eq_retail=$%.2f | eq_maker=$%.2f | "
            "perp_lev=%.2fx | spot_carry=%.2fx | net_beta=%+.2fx | carry_coins=%s",
            len(entries),
            last["bar_ts"],
            state.equity_retail_usd,
            state.equity_maker_usd,
            state.gross_perp_leverage,
            state.gross_spot_exposure,
            state.net_market_beta,
            last["active_carry_coins"],
        )
    else:
        logger.info(
            "Idempotent no-op: latest closed bar already processed (%s) | eq_retail=$%.2f",
            state.last_bar_ts,
            state.equity_retail_usd,
        )
        if args.send_status_now:
            ledger_path = args.state_dir / "portfolio_paper_ledger.jsonl"
            last_entry: dict[str, Any] = {
                "bar_ts": state.last_bar_ts or "",
                "net_retail_bps": 0.0,
                "net_maker_bps": 0.0,
                "funding_ret_bps": 0.0,
                "active_carry_coins": sorted(s for s, v in state.w_carry.items() if v > 0.0),
            }
            if ledger_path.exists():
                lines = [ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if lines:
                    last_entry = json.loads(lines[-1])
            ok = send_telegram_notification(
                format_telegram_report(
                    state,
                    last_entry,
                    arena_horizons=load_arena_horizons_summary(args.state_dir),
                    v52_summary=load_v52_live_summary(args.state_dir),
                )
            )
            logger.info("Sent manual Telegram status snapshot: ok=%s", ok)


if __name__ == "__main__":
    main()
