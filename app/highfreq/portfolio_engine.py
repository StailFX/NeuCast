"""Institutional Multi-Strategy Crypto Portfolio Engine (strictly causal).

Implements three economically grounded, low-correlation crypto alpha sleeves
over a multi-asset Binance Spot + USDT-M Perpetual universe with exact 8-hour
funding cashflows, internal netting before exchange execution, Garleanu-Pedersen
continuous turnover control, inverse-volatility targeting, and built-in
prefix-invariance & block-bootstrap validation:

1. **Sleeve 1 — Delta-Neutral Funding Carry** (Spot Long + Perp Short):
   Harvests positive 8-hour perpetual funding rates with entry/exit hysteresis
   and basis mark-to-market accounting; exits to cash during negative funding.
2. **Sleeve 2 — Cross-Sectional Market-Neutral Factor Portfolio (AQR-style)**:
   Dollar-neutral (sum(w) == 0) blend of three orthogonal crypto premia:
   Funding Carry (-trailing funding), Direct Multi-Horizon Momentum (7d/21d/60d),
   and Low-Volatility / Betting-Against-Beta (-log realized vol).
3. **Sleeve 3 — Diversified Multi-Speed Trend CTA (Long/Short)**:
   Vol-targeted blend of multi-horizon TSMOM (7d/14d/30d/60d), Donchian 20d
   breakout, and EMA(5d/25d) slope across all assets — captures both bull trends
   and bear crashes (crisis alpha).

All signals and volatility estimators are strictly causal (verified by
:func:`verify_portfolio_prefix_invariance` achieving ``max_prefix_diff == 0.0``).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.highfreq.meta_allocator import _is_real_number

BARS_PER_DAY_4H: int = 6
BARS_PER_YEAR_4H: float = 365.0 * BARS_PER_DAY_4H


@dataclass(frozen=True)
class PortfolioEngineConfig:
    """Immutable configuration for the Multi-Strategy Crypto Portfolio Engine (V4)."""

    # Sleeve allocation weights (25% Carry + 75% active split 60/40 Beta-Neutral MN / CTA)
    w_carry: float = 0.25
    carry_notional_mult: float = 1.50
    w_market_neutral: float = 0.45
    w_trend_cta: float = 0.30
    portfolio_scale: float = 1.50

    # V3/V4 structural enhancements (Dev-verified across 15-, 30-, and 47-pair universes):
    # - Idiosyncratic BTC-hedged residual momentum (Blitz, Huij & Martens 2011)
    # - Dynamic idle-Carry budget redeployment to MN+CTA when Carry sits in cash
    # - Equal daily-rate normalization of 3d & 7d funding carry windows
    # - Strictly causal 14-day portfolio volatility ceiling (throttles only vol spikes)
    use_residual_momentum: bool = True
    redeploy_idle_carry: bool = True
    normalize_funding_carry_daily: bool = True
    portfolio_vol_cap: float | None = 0.12
    portfolio_vol_cap_floor: float = 0.45

    # Sleeve 1: Delta-Neutral Carry parameters (top-10 across 47 pairs, auto-capped by n_s)
    carry_top_k: int = 10
    carry_notional_budget: float = 0.80
    carry_enter_ann_pct: float = 6.0
    carry_exit_ann_pct: float = 1.5
    carry_emergency_exit_ann_pct: float = -5.0
    carry_min_hold_bars: int = 24
    carry_min_basis_bps: float = -15.0

    # Sleeve 2 & 3: Volatility targeting, beta neutrality & leverage caps
    beta_neutral_mn: bool = True
    beta_reference_symbol: str = "BTCUSDT"
    mn_target_vol: float = 0.14
    mn_max_leverage: float = 2.0
    cta_target_vol: float = 0.14
    cta_max_leverage: float = 1.5

    # Garleanu-Pedersen continuous turnover control on netted perpetual book
    gp_phi: float = 0.12
    gp_deadzone: float = 0.02

    # V5 risk-geometry upgrades (opt-in so V4 configs stay 100% bit-identical):
    # - Ledoit-Wolf (2020) analytical nonlinear shrinkage covariance
    # - Marchenko-Pastur PC1 neutrality + secondary PC2..PC4 exposure caps
    # - Diagonal-cost Matrix Garleanu-Pedersen multi-asset smoothing
    # - Causal 4h Basis/Funding/Taker-Imbalance crowding tail de-risking gate
    use_eigenfactor_mn: bool = False
    cov_window_days: int = 30
    cov_reestimate_bars: int = 6
    secondary_pc_cap: float = 0.18
    max_neutral_pcs: int = 4
    use_matrix_gp: bool = False
    matrix_gp_target_trace_phi: float = 0.12
    matrix_gp_illiq_weight: float = 0.25
    use_4h_crowding_gate: bool = False
    crowding_gate_q0: float = 2.0
    crowding_gate_q1: float = 4.0
    crowding_gate_gmin: float = 0.35

    # Transaction cost assumptions (bps per side)
    futures_fee_bps_per_side: float = 5.0
    carry_two_leg_fee_bps_per_side: float = 12.5

    # Execution delay stress parameter (0 = bar close, 1 = +4h delay)
    extra_lag_bars: int = 0

    # Warmup & holdout evaluation windows
    warmup_days: int = 65
    holdout_days: int = 365

    max_symbol_weight: float | None = None

    def __post_init__(self) -> None:
        cap = self.max_symbol_weight
        if cap is not None and (not _is_real_number(cap) or cap <= 0):
            raise ValueError("max_symbol_weight must be finite and positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PORTFOLIO_V52_PURE_PERP_CONFIG = PortfolioEngineConfig(
    w_carry=0.0, w_market_neutral=0.60, w_trend_cta=0.40, redeploy_idle_carry=False,
    gp_deadzone=0.038, max_symbol_weight=0.060, use_eigenfactor_mn=True,
    secondary_pc_cap=0.22, use_matrix_gp=True, matrix_gp_target_trace_phi=0.12,
    matrix_gp_illiq_weight=0.25, use_4h_crowding_gate=True, crowding_gate_q0=2.2,
    crowding_gate_q1=4.2, crowding_gate_gmin=0.45, cov_reestimate_bars=6,
    futures_fee_bps_per_side=5.0, carry_two_leg_fee_bps_per_side=15.0,
)
PORTFOLIO_V52_FULL_MAKER_CONFIG = replace(
    PORTFOLIO_V52_PURE_PERP_CONFIG,
    w_carry=0.25, w_market_neutral=0.45, w_trend_cta=0.30, redeploy_idle_carry=True,
    futures_fee_bps_per_side=2.0, carry_two_leg_fee_bps_per_side=6.0,
)


def _cross_sectional_zscore(mat: np.ndarray, *, clip: float = 2.5) -> np.ndarray:
    """Row-wise cross-sectional z-score (strictly contemporaneous across assets)."""
    mu = np.nanmean(mat, axis=1, keepdims=True)
    sd = np.nanstd(mat, axis=1, keepdims=True)
    z = np.where(sd > 1e-12, (mat - mu) / np.maximum(sd, 1e-12), 0.0)
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), -clip, clip)


def beta_neutralize_weights(raw_w: np.ndarray, beta_m: np.ndarray) -> np.ndarray:
    """Project each row of ``raw_w`` onto the orthogonal complement of ``span([1, beta_t])``.

    Enforces exact dollar neutrality ``sum(w) == 0`` AND exact market-beta
    neutrality ``sum(w * beta) == 0``, then normalizes L1 gross leverage to 1.0.
    """
    n_t, n_s = raw_w.shape
    out = np.zeros_like(raw_w, dtype=float)
    ones = np.ones(n_s, dtype=float)
    for t in range(n_t):
        w = raw_w[t].astype(float).copy()
        b = np.clip(np.nan_to_num(beta_m[t], nan=1.0, posinf=3.0, neginf=0.2), 0.2, 3.0)
        a_mat = np.column_stack([ones, b])
        ata = a_mat.T @ a_mat
        if n_s >= 3 and abs(float(np.linalg.det(ata))) > 1e-10:
            coeff = np.linalg.solve(ata, a_mat.T @ w)
            w = w - a_mat @ coeff
        else:
            w = w - float(np.mean(w))
        l1 = float(np.sum(np.abs(w)))
        out[t] = (w / l1) if l1 > 1e-9 else 0.0
    return out


def load_universe_from_json_gz(
    path: str | Path,
) -> tuple[dict[str, pd.DataFrame], pd.DatetimeIndex, str]:
    """Load a multi-asset 4h Spot+Perp+Funding universe archive and return
    ``(aligned_frames, common_index, file_sha256)``."""
    p = Path(path)
    raw_bytes = p.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw = json.loads(gzip.decompress(raw_bytes).decode("utf-8"))

    frames: dict[str, pd.DataFrame] = {}
    for sym, payload in raw["symbols"].items():
        fk = pd.DataFrame(
            payload["fut_4h"],
            columns=[
                "open_ms", "open", "high", "low", "close",
                "vol", "qvol", "n_trades", "taker_buy_base",
            ],
        )
        fk["ts"] = pd.to_datetime(fk["open_ms"], unit="ms", utc=True)
        fk = fk.drop_duplicates("ts").sort_values("ts").set_index("ts")

        s_raw = payload["spot_4h"]
        if s_raw and len(s_raw[0]) >= 4:
            sk = pd.DataFrame(
                [row[:4] for row in s_raw],
                columns=["open_ms", "spot_close", "spot_qvol", "spot_taker_buy_base"],
            )
        else:
            sk = pd.DataFrame(s_raw, columns=["open_ms", "spot_close", "spot_qvol"])
            sk["spot_taker_buy_base"] = np.nan
        sk["ts"] = pd.to_datetime(sk["open_ms"], unit="ms", utc=True)
        sk = sk.drop_duplicates("ts").sort_values("ts").set_index("ts")

        fr = pd.DataFrame(payload["funding"], columns=["fund_ms", "funding_rate"])
        fr["ts"] = pd.to_datetime(fr["fund_ms"], unit="ms", utc=True).dt.round("h")
        fr = fr.drop_duplicates("ts").sort_values("ts").set_index("ts")

        df = fk.join(sk[["spot_close", "spot_qvol"]], how="left")
        # Entering at t+4h earns the settlement at t+8h.
        df["funding_next"] = (
            fr["funding_rate"].reindex(df.index + pd.Timedelta(hours=8)).fillna(0.0).to_numpy()
        )
        # The settlement at the signal close is already known.
        df["funding_obs"] = fr["funding_rate"].reindex(df.index + pd.Timedelta(hours=4)).fillna(0.0).to_numpy()
        df["basis_bps"] = ((df["close"] / df["spot_close"]) - 1.0) * 1e4
        frames[sym] = df

    common_idx: pd.DatetimeIndex | None = None
    for df in frames.values():
        common_idx = df.index if common_idx is None else common_idx.intersection(df.index)
    if common_idx is None or len(common_idx) == 0:
        raise ValueError("Universe archive contains no overlapping 4h timestamps")
    common_idx = common_idx.sort_values()

    aligned: dict[str, pd.DataFrame] = {}
    for sym, df in frames.items():
        d = df.reindex(common_idx).copy()
        next_close = d["close"].reindex(common_idx + pd.Timedelta(hours=4))
        next_close.index = common_idx
        d["fut_ret_next"] = (next_close / d["close"]) - 1.0

        next_spot = d["spot_close"].reindex(common_idx + pd.Timedelta(hours=4))
        next_spot.index = common_idx
        d["spot_ret_next"] = (next_spot / d["spot_close"]) - 1.0
        aligned[sym] = d

    return aligned, common_idx, file_sha256


def compute_portfolio_metrics(
    bar_rets: np.ndarray,
    turn_per_bar: np.ndarray,
    *,
    gross_rets: np.ndarray | None = None,
    idx: pd.DatetimeIndex | None = None,
    bars_per_year: float = BARS_PER_YEAR_4H,
) -> dict[str, float]:
    """Compute compounded CAGR, Sharpe, Sortino, Calmar, MaxDD, Win-Months, and Break-Even bps."""
    n = len(bar_rets)
    if n < 2:
        return {
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "calmar": 0.0,
            "max_drawdown_pct": 0.0,
            "ann_vol_pct": 0.0,
            "breakeven_bps_per_side": 0.0,
            "win_months_pct": float("nan"),
            "ann_turnover": 0.0,
        }

    eq = np.cumprod(1.0 + np.clip(bar_rets, -0.95, 5.0))
    total_ret = float((eq[-1] - 1.0) * 100.0)
    years = n / bars_per_year
    cagr = (
        float((eq[-1] ** (1.0 / years) - 1.0) * 100.0)
        if (years > 0.0 and eq[-1] > 0.0)
        else -100.0
    )

    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    max_dd = float(np.min(eq / peak - 1.0) * 100.0)

    mu = float(np.mean(bar_rets))
    sd = float(np.std(bar_rets, ddof=1))
    sharpe = float((mu / sd) * math.sqrt(bars_per_year)) if sd > 1e-12 else 0.0

    down = bar_rets[bar_rets < 0.0]
    down_sd = float(np.sqrt(np.mean(down ** 2))) if len(down) > 0 else 1e-12
    sortino = float((mu / down_sd) * math.sqrt(bars_per_year)) if down_sd > 1e-12 else 0.0
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-6 else 0.0
    ann_vol = float(sd * math.sqrt(bars_per_year) * 100.0)

    total_turn = float(np.sum(turn_per_bar))
    be_bps = (
        float((np.sum(gross_rets) * 1e4) / total_turn)
        if (gross_rets is not None and total_turn > 0.0)
        else 0.0
    )

    win_mo_pct = float("nan")
    if idx is not None:
        s = pd.Series(bar_rets, index=idx)
        mo = (1.0 + s).resample("M").prod() - 1.0
        if len(mo) > 0:
            win_mo_pct = float((mo > 0.0).mean() * 100.0)

    return {
        "total_return_pct": total_ret,
        "cagr_pct": cagr,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown_pct": max_dd,
        "ann_vol_pct": ann_vol,
        "breakeven_bps_per_side": be_bps,
        "win_months_pct": win_mo_pct,
        "ann_turnover": float(total_turn / years) if years > 0.0 else 0.0,
    }


def circular_block_bootstrap_sharpe(
    bar_rets: np.ndarray,
    *,
    block_len: int = 36,
    n_resamples: int = 2000,
    seed: int = 42,
    bars_per_year: float = BARS_PER_YEAR_4H,
) -> dict[str, float]:
    """Circular block-bootstrap 95% CI and one-sided p-value for annualized Sharpe > 0."""
    n = len(bar_rets)
    if n < 2:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value_one_sided": 1.0}
    rng = np.random.default_rng(seed)
    sd_pt = float(np.std(bar_rets, ddof=1))
    point = float((np.mean(bar_rets) / sd_pt) * math.sqrt(bars_per_year)) if sd_pt > 1e-12 else 0.0

    bl = max(1, min(block_len, n))
    n_blocks = int(math.ceil(n / bl))
    boot = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        starts = rng.integers(0, n, size=n_blocks)
        idx_arr = np.concatenate([(s + np.arange(bl)) % n for s in starts])[:n]
        sample = bar_rets[idx_arr]
        sd = float(np.std(sample, ddof=1))
        boot[b] = (float(np.mean(sample)) / sd) * math.sqrt(bars_per_year) if sd > 1e-12 else 0.0

    lo, hi = np.quantile(boot, [0.025, 0.975])
    p_val = float((np.sum(boot <= 0.0) + 1) / (n_resamples + 1))
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value_one_sided": p_val,
        "block_len": int(bl),
        "n_resamples": int(n_resamples),
    }


def _portfolio_targets(
    aligned: dict[str, pd.DataFrame], idx: pd.DatetimeIndex, cfg: PortfolioEngineConfig,
) -> dict[str, Any]:
    """Shared causal signal history for paper execution and archive replay."""
    syms = sorted(aligned.keys())
    n_t, n_s = len(idx), len(syms)

    ret1_m = np.column_stack([aligned[s]["fut_ret_next"].fillna(0.0).to_numpy(dtype=float) for s in syms])
    spot1_m = np.column_stack([aligned[s]["spot_ret_next"].fillna(0.0).to_numpy(dtype=float) for s in syms])
    fund_next_m = np.column_stack([aligned[s]["funding_next"].fillna(0.0).to_numpy(dtype=float) for s in syms])
    basis_m = np.column_stack([aligned[s]["basis_bps"].fillna(0.0).to_numpy(dtype=float) for s in syms])
    ret_obs_m = np.zeros((n_t, n_s), dtype=float)
    pti_4h_m = np.zeros((n_t, n_s), dtype=float)
    illiq_m = np.ones((n_t, n_s), dtype=float)

    ann_fund_m = np.zeros((n_t, n_s), dtype=float)
    rv_m = np.zeros((n_t, n_s), dtype=float)
    ann_vol_m = np.zeros((n_t, n_s), dtype=float)
    beta_m = np.ones((n_t, n_s), dtype=float)
    f_carry = np.zeros((n_t, n_s), dtype=float)
    f_mom = np.zeros((n_t, n_s), dtype=float)
    f_bab = np.zeros((n_t, n_s), dtype=float)
    cta_sig = np.zeros((n_t, n_s), dtype=float)

    # Strictly causal benchmark return series for 30-day rolling OLS beta
    ref_sym = cfg.beta_reference_symbol if cfg.beta_reference_symbol in aligned else syms[0]
    ref_c = aligned[ref_sym]["close"].astype(float)
    ref_r = (ref_c / ref_c.shift(1) - 1.0).fillna(0.0)
    ref_var30 = ref_r.rolling(30 * BARS_PER_DAY_4H, min_periods=24).var().clip(lower=1e-8)

    for j, s in enumerate(syms):
        d = aligned[s]
        c = d["close"].astype(float)
        h = d["high"].astype(float)
        lo = d["low"].astype(float)
        r = (c / c.shift(1) - 1.0).fillna(0.0)
        ret_obs_m[:, j] = r.to_numpy(dtype=float)

        if "taker_buy_base" in d.columns and "vol" in d.columns:
            v_tot = d["vol"].astype(float).clip(lower=1e-9)
            tb = d["taker_buy_base"].astype(float).fillna(0.5 * v_tot)
            ti_4h = ((2.0 * tb - v_tot) / v_tot).clip(-1.0, 1.0)
            pti_4h_m[:, j] = ti_4h.ewm(span=3, adjust=False).mean().fillna(0.0).to_numpy(dtype=float)
        if "qvol" in d.columns:
            qv = d["qvol"].astype(float).rolling(30, min_periods=6).mean().clip(lower=1e3)
            # Cross-sectionally comparable Amihud-like relative cost proxy (1 / sqrt(dollar_volume))
            illiq_m[:, j] = (1.0 / np.sqrt(qv)).ffill().fillna(1e-3).to_numpy(dtype=float)

        rv14 = r.rolling(14 * BARS_PER_DAY_4H, min_periods=12).std().clip(lower=1e-4)
        rv30 = r.rolling(30 * BARS_PER_DAY_4H, min_periods=24).std().clip(lower=1e-4)
        rv_m[:, j] = rv14.fillna(0.015).to_numpy()
        ann_vol_m[:, j] = (rv14 * math.sqrt(BARS_PER_YEAR_4H)).fillna(0.65).clip(0.20, 2.50).to_numpy()

        cov_ref = r.rolling(30 * BARS_PER_DAY_4H, min_periods=24).cov(ref_r)
        beta_s = (cov_ref / ref_var30).fillna(1.0).clip(0.2, 3.0)
        beta_m[:, j] = beta_s.to_numpy()

        # Sleeve 1 trailing funding rate (strictly causal funding_obs)
        f5d = d["funding_obs"].rolling(30, min_periods=6).sum() * (365.0 / 5.0) * 100.0
        f2d = d["funding_obs"].rolling(12, min_periods=3).sum() * (365.0 / 2.0) * 100.0
        ann_fund_m[:, j] = (0.40 * f2d + 0.60 * f5d).fillna(0.0).to_numpy()

        # Sleeve 2 orthogonal cross-sectional factors (Carry, Residual Momentum, Low-Vol BAB)
        if cfg.normalize_funding_carry_daily:
            f3d = d["funding_obs"].rolling(18, min_periods=3).sum() / 3.0
            f7d = d["funding_obs"].rolling(42, min_periods=6).sum() / 7.0
        else:
            f3d = d["funding_obs"].rolling(18, min_periods=3).sum()
            f7d = d["funding_obs"].rolling(42, min_periods=6).sum()
        f_carry[:, j] = -(0.50 * f3d + 0.50 * f7d).fillna(0.0).to_numpy()

        m7 = (c / c.shift(7 * BARS_PER_DAY_4H) - 1.0) / (rv14 * math.sqrt(7 * BARS_PER_DAY_4H))
        m21 = (c / c.shift(21 * BARS_PER_DAY_4H) - 1.0) / (rv14 * math.sqrt(21 * BARS_PER_DAY_4H))
        m60 = (c / c.shift(60 * BARS_PER_DAY_4H) - 1.0) / (rv30 * math.sqrt(60 * BARS_PER_DAY_4H))
        if cfg.use_residual_momentum:
            # Strictly causal BTC-hedged idiosyncratic return (lagged beta avoids lookahead)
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

        # Sleeve 3 multi-speed Trend CTA (TSMOM + Donchian + EMA)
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

    # ── Sleeve 1: Delta-Neutral Funding Carry state machine ──
    top_k = min(cfg.carry_top_k, n_s)
    slot_w = cfg.carry_notional_budget / max(1, top_k)
    w_carry = np.zeros((n_t, n_s), dtype=float)
    cur_c = np.zeros(n_s, dtype=float)
    age_c = np.zeros(n_s, dtype=int)
    for t in range(n_t):
        sc = ann_fund_m[t]
        for j in range(n_s):
            if cur_c[j] > 0.0:
                age_c[j] += 1
                if sc[j] < cfg.carry_emergency_exit_ann_pct or (
                    age_c[j] >= cfg.carry_min_hold_bars and sc[j] < cfg.carry_exit_ann_pct
                ):
                    cur_c[j] = 0.0
                    age_c[j] = 0
        cnt = int(np.sum(cur_c > 0.0))
        if cnt < top_k:
            for j in np.argsort(-sc):
                if cnt >= top_k:
                    break
                if (
                    cur_c[j] == 0.0
                    and sc[j] >= cfg.carry_enter_ann_pct
                    and basis_m[t, j] > cfg.carry_min_basis_bps
                ):
                    cur_c[j] = slot_w
                    age_c[j] = 0
                    cnt += 1
        w_carry[t] = cur_c

    # ── V5 Nonlinear Shrinkage Covariance & MP Spectrum (cached every cov_reestimate_bars) ──
    cov_cache: list[dict[str, Any] | None] = [None] * n_t
    if cfg.use_eigenfactor_mn or cfg.use_matrix_gp:
        from app.highfreq.portfolio_v5_risk import analytical_nonlinear_shrinkage_cov

        cov_win = max(24, int(cfg.cov_window_days) * BARS_PER_DAY_4H)
        reest = max(1, int(cfg.cov_reestimate_bars))
        last_spec: dict[str, Any] | None = None
        for t in range(n_t):
            if last_spec is None or (t % reest == 0):
                start_w = max(1, t + 1 - cov_win)
                win_slice = ret_obs_m[start_w : t + 1]
                last_spec = analytical_nonlinear_shrinkage_cov(win_slice)
            cov_cache[t] = last_spec

    # ── Sleeve 2: Cross-Sectional Market-Neutral (Carry + Momentum + Low-Vol BAB) ──
    z_aqr = (_cross_sectional_zscore(f_carry) + _cross_sectional_zscore(f_mom) + _cross_sectional_zscore(f_bab)) / 3.0
    mn_raw = z_aqr / np.clip(rv_m, 0.005, 0.08)
    if cfg.use_eigenfactor_mn:
        from app.highfreq.portfolio_v5_risk import eigenfactor_neutralize_and_cap

        mn_aim = np.zeros_like(mn_raw, dtype=float)
        for t in range(n_t):
            spec_t = cov_cache[t]
            assert spec_t is not None
            if n_s < 3 or t < 12:
                mn_aim[t] = beta_neutralize_weights(mn_raw[t:t+1], beta_m[t:t+1])[0]
                continue
            mn_aim[t] = eigenfactor_neutralize_and_cap(
                mn_raw[t],
                spec_t["eigvals_raw"],
                spec_t["eigvecs"],
                spec_t["mp_upper"],
                vol=spec_t["vol"],
                secondary_pc_cap=cfg.secondary_pc_cap,
                max_pcs=cfg.max_neutral_pcs,
            )
    elif cfg.beta_neutral_mn:
        mn_aim = beta_neutralize_weights(mn_raw, beta_m)
    else:
        mn_raw = mn_raw - np.mean(mn_raw, axis=1, keepdims=True)
        mn_l1 = np.sum(np.abs(mn_raw), axis=1, keepdims=True)
        mn_aim = np.where(mn_l1 > 1e-9, mn_raw / np.maximum(mn_l1, 1e-9), 0.0)

    # Strictly causal 1-bar-shifted realized portfolio volatility for vol targeting
    mn_unit_ret = np.sum(mn_aim * (ret1_m - fund_next_m), axis=1)
    mn_unit_vol = (
        pd.Series(mn_unit_ret).shift(1).rolling(30 * BARS_PER_DAY_4H, min_periods=24).std()
        * math.sqrt(BARS_PER_YEAR_4H)
    ).fillna(0.15).clip(0.05, 0.60).to_numpy()
    w_mn_aim = mn_aim * np.minimum(cfg.mn_max_leverage, cfg.mn_target_vol / mn_unit_vol)[:, None]

    # ── Sleeve 3: Diversified 15-Pair Trend CTA ──
    cta_raw = cta_sig / ann_vol_m
    cta_l1 = np.sum(np.abs(cta_raw), axis=1, keepdims=True)
    cta_aim = np.where(cta_l1 > 1e-9, cta_raw / np.maximum(cta_l1, 1e-9), 0.0)

    cta_unit_ret = np.sum(cta_aim * (ret1_m - fund_next_m), axis=1)
    cta_unit_vol = (
        pd.Series(cta_unit_ret).shift(1).rolling(30 * BARS_PER_DAY_4H, min_periods=24).std()
        * math.sqrt(BARS_PER_YEAR_4H)
    ).fillna(0.45).clip(0.15, 1.50).to_numpy()
    w_cta_aim = cta_aim * np.minimum(cfg.cta_max_leverage, cfg.cta_target_vol / cta_unit_vol)[:, None]

    # ── Optional V5 4h Basis/Funding/Taker-Flow Crowding Tail Gate on CTA & Carry ──
    if cfg.use_4h_crowding_gate:
        from app.highfreq.crowding_risk_gate import _causal_positive_ts_zscore

        win_q = 42 * BARS_PER_DAY_4H
        q_4h = (
            _causal_positive_ts_zscore(np.abs(basis_m), window=win_q, min_periods=24)
            + _causal_positive_ts_zscore(np.abs(ann_fund_m), window=win_q, min_periods=24)
            + _causal_positive_ts_zscore(np.abs(pti_4h_m), window=win_q, min_periods=24)
        )
        dq = max(1e-6, cfg.crowding_gate_q1 - cfg.crowding_gate_q0)
        g_4h = np.clip(1.0 - 0.75 * ((q_4h - cfg.crowding_gate_q0) / dq), cfg.crowding_gate_gmin, 1.0)
        same_dir = (np.sign(w_cta_aim) == np.sign(ret_obs_m)) & (np.abs(ret_obs_m) > 0.0)
        w_cta_aim = np.where(same_dir, g_4h * w_cta_aim, w_cta_aim)

    # ── Internal Netting of Perpetual Sleeves + Idle-Carry Redeployment + Causal Vol Ceiling ──
    active_sum = max(1e-9, cfg.w_market_neutral + cfg.w_trend_cta)
    mn_frac = cfg.w_market_neutral / active_sum
    cta_frac = cfg.w_trend_cta / active_sum
    if cfg.redeploy_idle_carry and cfg.carry_notional_budget > 0.0:
        u_carry = np.clip(np.sum(w_carry, axis=1) / cfg.carry_notional_budget, 0.0, 1.0)
        idle_share = cfg.w_carry * (1.0 - u_carry)
        w_mn_eff = (cfg.w_market_neutral + mn_frac * idle_share)[:, None]
        w_cta_eff = (cfg.w_trend_cta + cta_frac * idle_share)[:, None]
    else:
        w_mn_eff = cfg.w_market_neutral
        w_cta_eff = cfg.w_trend_cta
    w_perp_target = cfg.portfolio_scale * (w_mn_eff * w_mn_aim + w_cta_eff * w_cta_aim)
    w_carry_scaled = cfg.portfolio_scale * (cfg.w_carry * cfg.carry_notional_mult * w_carry)

    cap_mult = np.ones(n_t)
    if cfg.portfolio_vol_cap is not None and cfg.portfolio_vol_cap > 0.0:
        # Strictly causal 1-bar-shifted 14-day realized portfolio volatility ceiling:
        # throttles exposure ONLY when short-term realized vol exceeds the ceiling.
        raw_p_ret = (
            np.sum(w_perp_target * (ret1_m - fund_next_m), axis=1)
            + np.sum(w_carry_scaled * (fund_next_m + spot1_m - ret1_m), axis=1)
        )
        rv14_p = (
            pd.Series(raw_p_ret).shift(1).rolling(14 * BARS_PER_DAY_4H, min_periods=18).std()
            * math.sqrt(BARS_PER_YEAR_4H)
        ).fillna(cfg.portfolio_vol_cap).to_numpy()
        cap_mult = np.clip(
            np.minimum(1.0, cfg.portfolio_vol_cap / np.maximum(rv14_p, 1e-6)),
            cfg.portfolio_vol_cap_floor,
            1.0,
        )
        w_perp_target = w_perp_target * cap_mult[:, None]

    capped = _cap_perp(w_perp_target, cfg.max_symbol_weight)
    # Share the net cap across both contributions without clipping the raw
    # (pre-allocation) MN and CTA signals independently.
    signal_mult = cap_mult[:, None]
    if cfg.max_symbol_weight is not None:
        signal_mult = signal_mult * np.divide(
            capped, w_perp_target, out=np.ones_like(capped), where=w_perp_target != 0,
        )
    return {
        "symbols": syms, "w_perp_target": capped,
        "w_carry": w_carry_scaled, "w_mn_aim": w_mn_aim, "w_cta_aim": w_cta_aim,
        "beta_matrix": beta_m, "ann_fund": ann_fund_m, "basis": basis_m,
        "signal_mult": signal_mult, "cov_cache": cov_cache, "illiq": illiq_m,
        "ret1": ret1_m, "spot1": spot1_m, "fund_next": fund_next_m,
    }


def _cap_perp(weights: np.ndarray, cap: float | None) -> np.ndarray:
    if cap is None:
        return weights
    w = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    # Preserve dollar and factor neutrality on neutral books. A blended CTA
    # book is directional by design, so clip its outliers individually.
    neutral = np.abs(w.sum(axis=-1, keepdims=True)) < 1e-12
    scale = cap / np.maximum(cap, np.max(np.abs(w), axis=-1, keepdims=True))
    return np.clip(np.where(neutral, w * scale, w), -cap, cap)


def portfolio_stress(
    symbols: list[str], perp: np.ndarray, carry: np.ndarray,
    low_return: np.ndarray, high_return: np.ndarray,
) -> dict[str, float]:
    """SIM scenarios on held weights. Keep carry basis stress separate for scaling."""
    if not np.isfinite(low_return).all() or not np.isfinite(high_return).all() or (low_return > high_return).any():
        raise ValueError("invalid intrabar stress range")
    # Static simulation buckets. Use blended 1% for mid-caps and unknown assets.
    majors = {"BTCUSDT", "ETHUSDT"}
    small = {"POWRUSDT", "SUPERUSDT", "ZILUSDT", "BATUSDT", "JTOUSDT", "DASHUSDT", "GALAUSDT"}
    rates = np.array([0.005 if s in majors else 0.015 if s in small else 0.01 for s in symbols])
    down, up = perp * low_return, perp * high_return
    sync = max(0.0, -down.sum(), -up.sum())
    adverse = np.maximum(0.0, -np.minimum(down, up))
    real = max(sync, np.sort(adverse)[-3:].sum())
    gross_carry = float(np.abs(carry).sum())
    shock = gross_carry * 50.0
    return {
        "gross_perp_leverage": float(np.abs(perp).sum()),
        "gross_carry_leverage": gross_carry,
        "tiered_mmr_req": float(np.abs(perp) @ rates),
        "carry_mmr_req": float(np.abs(carry) @ rates),
        "carry_stress_loss_bps": shock,
        "sync_stress_loss_bps": float(sync * 1e4 + shock),
        "real_stress_loss_bps": float(real * 1e4 + shock),
        "active_indep_stress_loss_bps": float(adverse.sum() * 1e4),
    }


def _step_perp(
    cur_p: np.ndarray, target: np.ndarray, cfg: PortfolioEngineConfig,
    spec_t: dict[str, Any] | None, illiq: np.ndarray,
) -> np.ndarray:
    dz_per_asset = (cfg.gp_deadzone * cfg.portfolio_scale) / len(cur_p)
    if cfg.use_matrix_gp:
        from app.highfreq.portfolio_v5_risk import matrix_garleanu_pedersen_step

        assert spec_t is not None
        phi_ref = min(max(float(cfg.matrix_gp_target_trace_phi), 0.01), 0.80)
        cov_t = spec_t["cov"]
        # Calibrate baseline Omega to the MEDIAN covariance eigenvalue (not mean(diag),
        # which is 3x inflated by PC1!) so cross-sectional MN directions trade at phi_ref
        # while PC1/PC2 unhedged factor drift closes rapidly!
        cov_eigs = np.linalg.eigvalsh(cov_t)
        med_eig = max(float(np.median(cov_eigs)), 1e-8)
        om_base = med_eig * ((1.0 - phi_ref) / phi_ref)
        illiq_row = illiq / max(float(np.median(illiq)), 1e-9) - 1.0
        illiq_row = np.clip(illiq_row, 0.0, 4.0)
        cur_p = matrix_garleanu_pedersen_step(
            cur_p,
            target,
            cov_t,
            omega_base=om_base * (1.0 - 0.25 * cfg.matrix_gp_illiq_weight),
            omega_illiquidity_mult=om_base * cfg.matrix_gp_illiq_weight,
            illiquidity_ratio=illiq_row,
            risk_aversion_gamma=1.0,
            deadzone_per_asset=dz_per_asset,
        )
    else:
        proposed = (1.0 - cfg.gp_phi) * cur_p + cfg.gp_phi * target
        cur_p = np.where(np.abs(proposed - cur_p) >= dz_per_asset, proposed, cur_p)
    return _cap_perp(cur_p, cfg.max_symbol_weight)


def run_multi_sleeve_portfolio(
    aligned: dict[str, pd.DataFrame],
    idx: pd.DatetimeIndex,
    *,
    config: PortfolioEngineConfig | None = None,
) -> dict[str, Any]:
    """Run the strictly causal 3-sleeve netted crypto portfolio simulation.

    Returns exact executed weight matrices, gross/net bar returns, turnover,
    leverage/exposure diagnostics, and per-sleeve components.
    """
    cfg = config or PortfolioEngineConfig()
    n_s, n_t = len(aligned), len(idx)
    if n_s < 2 or n_t < 10:
        raise ValueError(f"Need at least 2 symbols and 10 bars, got n_s={n_s}, n_t={n_t}")
    signals = _portfolio_targets(aligned, idx, cfg)
    syms = signals["symbols"]
    ret1_m, spot1_m, fund_next_m = signals["ret1"], signals["spot1"], signals["fund_next"]
    w_carry_scaled = signals["w_carry"]
    beta_m = signals["beta_matrix"]
    w_perp = np.zeros_like(w_carry_scaled)
    cur_p = np.zeros(n_s)
    for t, target in enumerate(signals["w_perp_target"]):
        cur_p = _step_perp(cur_p, target, cfg, signals["cov_cache"][t], signals["illiq"][t])
        w_perp[t] = cur_p

    lag = max(0, int(cfg.extra_lag_bars))
    if lag > 0:
        w_perp_exec = np.vstack([np.zeros((lag, n_s)), w_perp[:-lag]])
        w_carry_exec = np.vstack([np.zeros((lag, n_s)), w_carry_scaled[:-lag]])
    else:
        w_perp_exec = w_perp
        w_carry_exec = w_carry_scaled

    prev_p = np.vstack([np.zeros((1, n_s)), w_perp_exec[:-1]])
    prev_c = np.vstack([np.zeros((1, n_s)), w_carry_exec[:-1]])
    dp = np.abs(w_perp_exec - prev_p)
    dc = np.abs(w_carry_exec - prev_c)

    gross_perp = np.sum(w_perp_exec * (ret1_m - fund_next_m), axis=1)
    gross_carry = np.sum(w_carry_exec * (fund_next_m + spot1_m - ret1_m), axis=1)
    fee_perp = np.sum(dp, axis=1) * (cfg.futures_fee_bps_per_side / 1e4)
    fee_carry = np.sum(dc, axis=1) * (cfg.carry_two_leg_fee_bps_per_side / 1e4)

    gross_tot = gross_perp + gross_carry
    net_tot = gross_tot - fee_perp - fee_carry
    turn_tot = np.sum(dp, axis=1) + np.sum(dc, axis=1)

    net_perp_book = w_perp_exec - w_carry_exec
    return {
        "symbols": syms,
        "index": idx,
        "net_returns": net_tot,
        "gross_returns": gross_tot,
        "turnover": turn_tot,
        "net_perp_returns": gross_perp - fee_perp,
        "net_carry_returns": gross_carry - fee_carry,
        "w_perp": w_perp_exec,
        "w_carry": w_carry_exec,
        "w_mn_aim": signals["w_mn_aim"],
        "w_cta_aim": signals["w_cta_aim"],
        "w_perp_target": signals["w_perp_target"],
        "gross_perp_returns": gross_perp,
        "gross_carry_returns": gross_carry,
        "turnover_perp": dp.sum(axis=1),
        "turnover_carry": dc.sum(axis=1),
        "beta_matrix": beta_m,
        "gross_perp_leverage": np.sum(np.abs(net_perp_book), axis=1),
        "gross_spot_exposure": np.sum(np.abs(w_carry_exec), axis=1),
        "net_market_exposure": np.sum(w_perp_exec * beta_m, axis=1),
    }


def verify_portfolio_prefix_invariance(
    aligned: dict[str, pd.DataFrame],
    idx: pd.DatetimeIndex,
    *,
    config: PortfolioEngineConfig | None = None,
    tail_fraction: float = 0.25,
    seed: int = 123,
) -> dict[str, Any]:
    """Perturb all prices, volumes, and funding in the final ``tail_fraction`` of
    the universe and assert exact 0.0 change on all strictly earlier weights."""
    base = run_multi_sleeve_portfolio(aligned, idx, config=config)
    cut = max(1, int(len(idx) * (1.0 - tail_fraction)))
    rng = np.random.default_rng(seed)
    perturbed: dict[str, pd.DataFrame] = {}
    for sym, df in aligned.items():
        d = df.copy()
        for col in ("open", "high", "low", "close", "spot_close", "vol", "qvol", "taker_buy_base"):
            if col in d.columns:
                mult = rng.uniform(0.5, 2.0, size=len(d) - cut)
                d[col] = d[col].astype(float)
                d.iloc[cut:, d.columns.get_loc(col)] = d.iloc[cut:][col].to_numpy() * mult
        if "funding_obs" in d.columns:
            d.iloc[cut:, d.columns.get_loc("funding_obs")] = d.iloc[cut:]["funding_obs"].to_numpy() + 0.005
        if "basis_bps" in d.columns:
            tail_basis = ((d["close"].iloc[cut:].to_numpy() / d["spot_close"].iloc[cut:].to_numpy()) - 1.0) * 1e4
            d.iloc[cut:, d.columns.get_loc("basis_bps")] = tail_basis
        # Include the last prefix bar: its holding-period outcome is still unknown.
        for src, dst in (("close", "fut_ret_next"), ("spot_close", "spot_ret_next"), ("funding_obs", "funding_next")):
            nxt = d[src].reindex(d.index + pd.Timedelta(hours=4))
            nxt.index = d.index
            values = nxt.fillna(0.0) if src == "funding_obs" else nxt / d[src] - 1.0
            d.loc[d.index[cut - 1:], dst] = values.iloc[cut - 1:]
        perturbed[sym] = d

    pert = run_multi_sleeve_portfolio(perturbed, idx, config=config)
    # Note: bar `cut - 1` uses fut_ret_next (which touches bar `cut`) ONLY inside
    # shift(1) starting at bar `cut`; therefore weights at `[:cut]` MUST be bit-identical!
    max_diff_perp = float(np.max(np.abs(base["w_perp"][:cut] - pert["w_perp"][:cut])))
    max_diff_carry = float(np.max(np.abs(base["w_carry"][:cut] - pert["w_carry"][:cut])))
    return {
        "passed": (max_diff_perp == 0.0 and max_diff_carry == 0.0),
        "cut_index": int(cut),
        "max_diff_w_perp": max_diff_perp,
        "max_diff_w_carry": max_diff_carry,
    }
