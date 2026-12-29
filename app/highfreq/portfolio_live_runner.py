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
     VIP Maker (2 / 4 bps) schedules.
  6. Atomically persist ``portfolio_paper_state.json`` (tmp + fsync + replace),
     append an immutable audit line to ``portfolio_paper_ledger.jsonl``, and
     write Prometheus metrics to ``portfolio_paper.prom``.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from app.highfreq.portfolio_engine import (
    BARS_PER_DAY_4H,
    BARS_PER_YEAR_4H,
    PortfolioEngineConfig,
    _cross_sectional_zscore,
    beta_neutralize_weights,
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
                [int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])]
                for x in fk_closed
            ],
            columns=["open_ms", "open", "high", "low", "close", "vol"],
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
        df["funding_obs"] = fund_s.reindex(df.index).fillna(0.0).to_numpy()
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
        d["funding_next"] = d["funding_at_close"]
        aligned[sym] = d

    return aligned, common_idx, srv_ms


def _compute_target_signals_at_bar(
    aligned: dict[str, pd.DataFrame],
    idx: pd.DatetimeIndex,
    bar_pos: int,
    cfg: PortfolioEngineConfig,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    """Compute strictly causal sleeve targets ``(w_mn_now, w_cta_now, ann_fund, basis_bps, beta_now)``
    using ONLY history ``[:bar_pos + 1]``."""
    syms = sorted(aligned.keys())
    n_t = bar_pos + 1
    n_s = len(syms)
    sub_idx = idx[:n_t]

    rv_m = np.zeros((n_t, n_s), dtype=float)
    ann_vol_m = np.zeros((n_t, n_s), dtype=float)
    beta_m = np.ones((n_t, n_s), dtype=float)
    f_carry = np.zeros((n_t, n_s), dtype=float)
    f_mom = np.zeros((n_t, n_s), dtype=float)
    f_bab = np.zeros((n_t, n_s), dtype=float)
    cta_sig = np.zeros((n_t, n_s), dtype=float)
    ret_hist_m = np.zeros((n_t, n_s), dtype=float)
    fund_hist_m = np.zeros((n_t, n_s), dtype=float)

    ann_fund_now: dict[str, float] = {}
    basis_now: dict[str, float] = {}
    beta_now: dict[str, float] = {}

    ref_sym = cfg.beta_reference_symbol if cfg.beta_reference_symbol in aligned else syms[0]
    ref_c = aligned[ref_sym].iloc[:n_t]["close"].astype(float)
    ref_r = (ref_c / ref_c.shift(1) - 1.0).fillna(0.0)
    ref_var30 = ref_r.rolling(30 * BARS_PER_DAY_4H, min_periods=24).var().clip(lower=1e-8)

    for j, s in enumerate(syms):
        d = aligned[s].iloc[:n_t]
        c = d["close"].astype(float)
        h = d["high"].astype(float)
        lo = d["low"].astype(float)
        r = (c / c.shift(1) - 1.0).fillna(0.0)

        rv14 = r.rolling(14 * BARS_PER_DAY_4H, min_periods=12).std().clip(lower=1e-4)
        rv30 = r.rolling(30 * BARS_PER_DAY_4H, min_periods=24).std().clip(lower=1e-4)
        rv_m[:, j] = rv14.fillna(0.015).to_numpy()
        ann_vol_m[:, j] = (rv14 * math.sqrt(BARS_PER_YEAR_4H)).fillna(0.65).clip(0.20, 2.50).to_numpy()
        cov_ref = r.rolling(30 * BARS_PER_DAY_4H, min_periods=24).cov(ref_r)
        beta_s = (cov_ref / ref_var30).fillna(1.0).clip(0.2, 3.0)
        beta_m[:, j] = beta_s.to_numpy()
        beta_now[s] = float(beta_s.iloc[-1])

        # Use funding_at_close (already realized at close of bar t <= bar_pos)
        f_realized = d["funding_at_close"].astype(float)
        f5d = f_realized.rolling(30, min_periods=6).sum() * (365.0 / 5.0) * 100.0
        f2d = f_realized.rolling(12, min_periods=3).sum() * (365.0 / 2.0) * 100.0
        ann_fund_now[s] = float((0.40 * f2d.iloc[-1] + 0.60 * f5d.iloc[-1]))
        basis_now[s] = float(d["basis_bps"].iloc[-1])

        if cfg.normalize_funding_carry_daily:
            f3d = f_realized.rolling(18, min_periods=3).sum() / 3.0
            f7d = f_realized.rolling(42, min_periods=6).sum() / 7.0
        else:
            f3d = f_realized.rolling(18, min_periods=3).sum()
            f7d = f_realized.rolling(42, min_periods=6).sum()
        f_carry[:, j] = -(0.50 * f3d + 0.50 * f7d).fillna(0.0).to_numpy()

        m7 = (c / c.shift(7 * BARS_PER_DAY_4H) - 1.0) / (rv14 * math.sqrt(7 * BARS_PER_DAY_4H))
        m21 = (c / c.shift(21 * BARS_PER_DAY_4H) - 1.0) / (rv14 * math.sqrt(21 * BARS_PER_DAY_4H))
        m60 = (c / c.shift(60 * BARS_PER_DAY_4H) - 1.0) / (rv30 * math.sqrt(60 * BARS_PER_DAY_4H))
        if cfg.use_residual_momentum:
            r_resid = (r - beta_s.shift(1).fillna(1.0) * ref_r).fillna(0.0)
            rv_res14 = r_resid.rolling(14 * BARS_PER_DAY_4H, min_periods=12).std().clip(lower=1e-4)
            rv_res30 = r_resid.rolling(30 * BARS_PER_DAY_4H, min_periods=24).std().clip(lower=1e-4)
            rm7 = r_resid.rolling(7 * BARS_PER_DAY_4H, min_periods=12).sum() / (rv_res14 * math.sqrt(7 * BARS_PER_DAY_4H))
            rm21 = r_resid.rolling(21 * BARS_PER_DAY_4H, min_periods=24).sum() / (rv_res14 * math.sqrt(21 * BARS_PER_DAY_4H))
            rm60 = r_resid.rolling(60 * BARS_PER_DAY_4H, min_periods=48).sum() / (rv_res30 * math.sqrt(60 * BARS_PER_DAY_4H))
            f_mom[:, j] = (0.35 * rm7 + 0.40 * rm21 + 0.25 * rm60).fillna(0.0).to_numpy()
        else:
            f_mom[:, j] = (0.35 * m7 + 0.40 * m21 + 0.25 * m60).fillna(0.0).to_numpy()
        f_bab[:, j] = -np.log(rv30.clip(lower=1e-4)).fillna(0.0).to_numpy()

        s_7 = np.tanh(m7 * 0.8)
        s_14 = np.tanh(
            ((c / c.shift(14 * BARS_PER_DAY_4H) - 1.0) / (rv14 * math.sqrt(14 * BARS_PER_DAY_4H))) * 0.8
        )
        s_30 = np.tanh(
            ((c / c.shift(30 * BARS_PER_DAY_4H) - 1.0) / (rv14 * math.sqrt(30 * BARS_PER_DAY_4H))) * 0.8
        )
        s_60 = np.tanh(m60 * 0.8)
        hi20 = h.rolling(20 * BARS_PER_DAY_4H, min_periods=12).max()
        lo20 = lo.rolling(20 * BARS_PER_DAY_4H, min_periods=12).min()
        don20 = (2.0 * (c - lo20) / (hi20 - lo20).clip(lower=1e-9) - 1.0).clip(-1.0, 1.0)
        e5 = c.ewm(span=5 * BARS_PER_DAY_4H, adjust=False).mean()
        e25 = c.ewm(span=25 * BARS_PER_DAY_4H, adjust=False).mean()
        s_ema = np.tanh(((e5 / e25 - 1.0) / (rv14 * math.sqrt(10 * BARS_PER_DAY_4H))) * 1.2)
        cta_sig[:, j] = (
            0.15 * s_7 + 0.25 * s_14 + 0.25 * s_30 + 0.15 * s_60 + 0.10 * don20 + 0.10 * s_ema
        ).fillna(0.0).to_numpy()

        # Realized bar returns for causal trailing unit-portfolio volatility (bars 1..n_t-1)
        ret_hist_m[:, j] = r.fillna(0.0).to_numpy()
        fund_hist_m[:, j] = f_realized.fillna(0.0).to_numpy()

    # Cross-sectional MN raw unit-gross weights (True Beta-Neutral + Residual Momentum in V3)
    z_aqr = (
        _cross_sectional_zscore(f_carry)
        + _cross_sectional_zscore(f_mom)
        + _cross_sectional_zscore(f_bab)
    ) / 3.0
    mn_raw = z_aqr / np.clip(rv_m, 0.005, 0.08)
    if cfg.use_eigenfactor_mn and n_s >= 3:
        from app.highfreq.portfolio_v5_risk import (
            analytical_nonlinear_shrinkage_cov,
            eigenfactor_neutralize_and_cap,
        )

        cov_win = max(24, int(cfg.cov_window_days) * BARS_PER_DAY_4H)
        mn_aim = beta_neutralize_weights(mn_raw, beta_m)
        spec_last = analytical_nonlinear_shrinkage_cov(ret_hist_m[max(1, n_t - cov_win) :])
        mn_aim[-1] = eigenfactor_neutralize_and_cap(
            mn_raw[-1],
            spec_last["eigvals_raw"],
            spec_last["eigvecs"],
            spec_last["mp_upper"],
            vol=spec_last["vol"],
            secondary_pc_cap=cfg.secondary_pc_cap,
            max_pcs=cfg.max_neutral_pcs,
        )
    elif cfg.beta_neutral_mn:
        mn_aim = beta_neutralize_weights(mn_raw, beta_m)
    else:
        mn_raw = mn_raw - np.mean(mn_raw, axis=1, keepdims=True)
        mn_l1 = np.sum(np.abs(mn_raw), axis=1, keepdims=True)
        mn_aim = np.where(mn_l1 > 1e-9, mn_raw / np.maximum(mn_l1, 1e-9), 0.0)

    # Realized trailing 30d vol of unit-gross MN portfolio: weight[t-1] * (ret[t] - fund[t])
    if n_t > 2:
        mn_prev = mn_aim[:-1]
        mn_u_ret = np.sum(mn_prev * (ret_hist_m[1:] - fund_hist_m[1:]), axis=1)
        tail_mn = mn_u_ret[-30 * BARS_PER_DAY_4H:]
        mn_vol = float(np.std(tail_mn, ddof=1) * math.sqrt(BARS_PER_YEAR_4H)) if len(tail_mn) >= 24 else 0.15
    else:
        mn_vol = 0.15
    mn_vol = float(np.clip(mn_vol, 0.05, 0.60))
    w_mn_now = mn_aim[-1] * min(cfg.mn_max_leverage, cfg.mn_target_vol / mn_vol)

    # CTA Trend unit-gross weights
    cta_raw = cta_sig / ann_vol_m
    cta_l1 = np.sum(np.abs(cta_raw), axis=1, keepdims=True)
    cta_aim = np.where(cta_l1 > 1e-9, cta_raw / np.maximum(cta_l1, 1e-9), 0.0)
    if n_t > 2:
        cta_prev = cta_aim[:-1]
        cta_u_ret = np.sum(cta_prev * (ret_hist_m[1:] - fund_hist_m[1:]), axis=1)
        tail_cta = cta_u_ret[-30 * BARS_PER_DAY_4H:]
        cta_vol = float(np.std(tail_cta, ddof=1) * math.sqrt(BARS_PER_YEAR_4H)) if len(tail_cta) >= 24 else 0.45
    else:
        cta_vol = 0.45
    cta_vol = float(np.clip(cta_vol, 0.15, 1.50))
    w_cta_now = cta_aim[-1] * min(cfg.cta_max_leverage, cfg.cta_target_vol / cta_vol)

    # Realized trailing 14d vol of active book for V4 causal volatility ceiling
    vol_cap_mult = 1.0
    if cfg.portfolio_vol_cap is not None and cfg.portfolio_vol_cap > 0.0 and n_t > 2:
        # Approximate trailing 14d realized vol of the scaled MN+CTA portfolio strictly causally
        comb_prev = cfg.portfolio_scale * (
            cfg.w_market_neutral * (mn_aim[:-1] * min(cfg.mn_max_leverage, cfg.mn_target_vol / mn_vol))
            + cfg.w_trend_cta * (cta_aim[:-1] * min(cfg.cta_max_leverage, cfg.cta_target_vol / cta_vol))
        )
        comb_u_ret = np.sum(comb_prev * (ret_hist_m[1:] - fund_hist_m[1:]), axis=1)
        tail_14d = comb_u_ret[-14 * BARS_PER_DAY_4H:]
        if len(tail_14d) >= 18:
            rv14_p = float(np.std(tail_14d, ddof=1) * math.sqrt(BARS_PER_YEAR_4H))
            vol_cap_mult = float(
                np.clip(min(1.0, cfg.portfolio_vol_cap / max(rv14_p, 1e-6)), cfg.portfolio_vol_cap_floor, 1.0)
            )

    _ = sub_idx  # explicit reference
    return (
        {s: float(w_mn_now[j] * vol_cap_mult) for j, s in enumerate(syms)},
        {s: float(w_cta_now[j] * vol_cap_mult) for j, s in enumerate(syms)},
        ann_fund_now,
        basis_now,
        beta_now,
    )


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
    latest_ts = idx[-1]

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
    dz_per_asset = (cfg.gp_deadzone * cfg.portfolio_scale) / n_s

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
            aligned, idx, pos_i, cfg,
        )

        # Update Delta-Neutral Carry hysteresis book first so idle carry can be redeployed cleanly
        new_c = dict(cur_c)
        for s in syms:
            if new_c[s] > 0.0:
                age_c[s] += 1
                if ann_fund_now[s] < cfg.carry_emergency_exit_ann_pct or (
                    age_c[s] >= cfg.carry_min_hold_bars and ann_fund_now[s] < cfg.carry_exit_ann_pct
                ):
                    new_c[s] = 0.0
                    age_c[s] = 0

        active_cnt = sum(1 for v in new_c.values() if v > 0.0)
        if active_cnt < top_k:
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
        new_p: dict[str, float] = {}
        dp_sum = 0.0
        target_vec = np.array(
            [cfg.portfolio_scale * (w_mn_eff * w_mn_now[s] + w_cta_eff * w_cta_now[s]) for s in syms],
            dtype=float,
        )
        cur_vec = np.array([cur_p[s] for s in syms], dtype=float)
        if cfg.use_matrix_gp and n_s >= 3 and pos_i >= 12:
            from app.highfreq.portfolio_v5_risk import (
                analytical_nonlinear_shrinkage_cov,
                matrix_garleanu_pedersen_step,
            )

            cov_win = max(24, int(cfg.cov_window_days) * BARS_PER_DAY_4H)
            ret_win = np.column_stack([
                aligned[s]["fut_ret_bar"].iloc[max(1, pos_i + 1 - cov_win) : pos_i + 1].fillna(0.0).to_numpy(dtype=float)
                for s in syms
            ])
            spec_gp = analytical_nonlinear_shrinkage_cov(ret_win)
            cov_t = spec_gp["cov"]
            phi_ref = min(max(float(cfg.matrix_gp_target_trace_phi), 0.01), 0.80)
            med_eig = max(float(np.median(np.linalg.eigvalsh(cov_t))), 1e-8)
            om_base = med_eig * ((1.0 - phi_ref) / phi_ref)
            new_vec = matrix_garleanu_pedersen_step(
                cur_vec,
                target_vec,
                cov_t,
                omega_base=om_base,
                risk_aversion_gamma=1.0,
                deadzone_per_asset=dz_per_asset,
            )
            for j_s, s in enumerate(syms):
                nw = float(new_vec[j_s])
                dp_sum += abs(nw - cur_p[s])
                new_p[s] = nw
        else:
            for j_s, s in enumerate(syms):
                target_s = float(target_vec[j_s])
                proposed = (1.0 - cfg.gp_phi) * cur_p[s] + cfg.gp_phi * target_s
                nw = proposed if abs(proposed - cur_p[s]) >= dz_per_asset else cur_p[s]
                dp_sum += abs(nw - cur_p[s])
                new_p[s] = float(nw)

        # Dual fee schedule accounting (Retail Taker 5/12.5 bps & VIP Maker 2/4 bps)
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
        state.engine_version = (
            f"v5_{len(syms)}pair_nls_mp_matrixgp"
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
            "gross_perp_leverage": round(state.gross_perp_leverage, 4),
            "gross_spot_exposure": round(state.gross_spot_exposure, 4),
            "net_market_beta": round(state.net_market_beta, 4),
            "active_carry_coins": sorted(s for s, v in new_c.items() if v > 0.0),
        })

        cur_p = new_p
        cur_c = new_c

    _ = latest_ts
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


def format_telegram_report(state: PortfolioPaperState, last_entry: dict[str, Any]) -> str:
    """Build a concise HTML Telegram summary for a newly closed 4h bar."""
    ret_pnl = ((state.equity_retail_usd / state.initial_capital_usd) - 1.0) * 100.0
    mak_pnl = ((state.equity_maker_usd / state.initial_capital_usd) - 1.0) * 100.0
    top_longs = sorted(
        [(s, v) for s, v in state.w_perp.items() if v > 0.005],
        key=lambda kv: -kv[1],
    )[:3]
    top_shorts = sorted(
        [(s, v) for s, v in state.w_perp.items() if v < -0.005],
        key=lambda kv: kv[1],
    )[:3]
    carry_coins = last_entry.get("active_carry_coins", [])
    long_str = ", ".join(f"{s[:-4]} +{v*100:.1f}%" for s, v in top_longs) or "flat"
    short_str = ", ".join(f"{s[:-4]} {v*100:.1f}%" for s, v in top_shorts) or "flat"
    carry_str = ", ".join(s[:-4] for s in carry_coins) or "cash"

    return (
        f"<b>NeuCast Portfolio V4 ({len(state.symbols)}p Vol-Capped Beta-Neutral, SIM)</b>\n"
        f"Bar: <code>{last_entry['bar_ts'][:16]}Z</code> (#{state.n_bars_processed})\n"
        f"Bar PnL: <b>{last_entry['net_retail_bps']:+.2f} bps</b> retail "
        f"(<code>{last_entry['net_maker_bps']:+.2f} bps</code> maker | fund <code>{last_entry['funding_ret_bps']:+.2f} bps</code>)\n"
        f"Equity Retail (5bp): <b>${state.equity_retail_usd:,.2f}</b> ({ret_pnl:+.2f}%, DD {state.max_dd_retail_pct:.2f}%)\n"
        f"Equity Maker (2bp): <b>${state.equity_maker_usd:,.2f}</b> ({mak_pnl:+.2f}%, DD {state.max_dd_maker_pct:.2f}%)\n"
        f"Risk: Perp <code>{state.gross_perp_leverage:.2f}x</code> | Carry <code>{state.gross_spot_exposure:.2f}x</code> | Beta <code>{state.net_market_beta:+.2f}x</code>\n"
        f"Top Long: <code>{long_str}</code>\n"
        f"Top Short: <code>{short_str}</code>\n"
        f"Carry ({len(carry_coins)}): <code>{carry_str}</code>"
    )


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

    if new_entries:
        with open(ledger_path, "a", encoding="utf-8") as lf:
            for row in new_entries:
                lf.write(json.dumps(row, ensure_ascii=False) + "\n")
            lf.flush()
            os.fsync(lf.fileno())
        _atomic_write_text(state_path, json.dumps(state.to_dict(), indent=2, ensure_ascii=False) + "\n")

        if notify_telegram:
            msg = format_telegram_report(state, new_entries[-1])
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
            ok = send_telegram_notification(format_telegram_report(state, last_entry))
            logger.info("Sent manual Telegram status snapshot: ok=%s", ok)


if __name__ == "__main__":
    main()
