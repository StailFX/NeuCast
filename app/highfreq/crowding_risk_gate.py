"""Causal 15-Minute Derivatives Positioning Composite & Liquidation Tail-Risk Gate.

Implements Workstream 1 of the NeuCast V5 architecture:
  1. Four low-DOF 15-minute derivatives positioning primitives across the 47-pair
     universe (``highfreq_oi_crowding_15m``):
       * ``D_ls``  — Robust cross-sectional z-score of ``log(top_ls_ratio / global_ls_ratio)``
       * ``POI``   — Robust cross-sectional z-score of ``r_4h * d_log_OI_4h``
       * ``LEV``   — Open-interest persistence relative to 4h USD turnover
       * ``PTI``   — Exponentially weighted taker buy/sell pressure (1h half-life)
  2. Single ridge-residualized cross-sectional positioning factor ``CROWD_{i,t}``
     (orthogonal to intercept and log-liquidity proxy, zero optimized weights).
  3. Asymmetric nonlinear de-risking gate ``g_{i,t} in [g_min, 1.0]`` driven by
     tail crowding score ``Q_{i,t}``, throttling ONLY positions aligned with
     crowded leverage buildup (`sign(w) == sign(r_4h)` and `dOI > 0`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CrowdingGateConfig:
    """Preregistered, zero-tuned parameters for the V5 crowding factor & tail gate."""

    horizon_15m_bars: int = 16          # 16 * 15m = 4 hours
    pti_halflife_minutes: float = 60.0  # lambda = 2^(-15/60) ~= 0.8409
    ts_zscore_window_bars: int = 252    # trailing causal window for z^+(.)
    q0_threshold: float = 1.5
    q1_threshold: float = 3.0
    g_min: float = 0.25
    kappa: float = 0.75
    sign_d_ls: float = 1.0
    sign_poi: float = -1.0
    sign_lev: float = -1.0
    sign_pti: float = 1.0
    ridge_eta: float = 1e-3


def robust_cross_sectional_zscore(mat: np.ndarray, *, clip: float = 3.5) -> np.ndarray:
    """Row-wise median/MAD cross-sectional z-score (strictly contemporaneous)."""
    x = np.asarray(mat, dtype=float)
    med = np.nanmedian(x, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(x - med), axis=1, keepdims=True)
    scale = 1.4826 * np.where(np.isfinite(mad), mad, 0.0)
    fallback_sd = np.nanstd(x, axis=1, keepdims=True)
    denom = np.where(scale > 1e-9, scale, np.maximum(fallback_sd, 1e-9))
    z = np.where(denom > 1e-9, (x - med) / denom, 0.0)
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), -clip, clip)


def _causal_positive_ts_zscore(mat: np.ndarray, window: int = 252, min_periods: int = 24) -> np.ndarray:
    """Strictly causal column-wise trailing z-score truncated at zero: ``max(0, z_ts)``."""
    df = pd.DataFrame(mat)
    mu = df.rolling(window, min_periods=min_periods).mean()
    sd = df.rolling(window, min_periods=min_periods).std().clip(lower=1e-8)
    z = ((df - mu) / sd).fillna(0.0).to_numpy(dtype=float)
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=5.0, neginf=0.0), 0.0, 5.0)


def residualize_cross_section(
    raw_factor: np.ndarray,
    log_liq_proxy: np.ndarray,
    *,
    market_mode: np.ndarray | None = None,
    eta: float = 1e-3,
) -> np.ndarray:
    """Project each cross-section onto orthogonal complement of ``[1, log_liq, pc1]``."""
    n_t, n_s = raw_factor.shape
    out = np.zeros_like(raw_factor, dtype=float)
    ones = np.ones(n_s, dtype=float)

    for t in range(n_t):
        f_t = np.nan_to_num(raw_factor[t], nan=0.0)
        liq_t = np.nan_to_num(log_liq_proxy[t], nan=0.0)
        liq_z = (liq_t - np.mean(liq_t)) / max(float(np.std(liq_t)), 1e-6)
        cols = [ones, liq_z]
        if market_mode is not None:
            cols.append(np.nan_to_num(market_mode[t], nan=0.0))
        x_mat = np.column_stack(cols)
        k = x_mat.shape[1]
        proj = x_mat @ np.linalg.solve(x_mat.T @ x_mat + eta * np.eye(k), x_mat.T @ f_t)
        res = f_t - proj
        res = res - float(np.mean(res))
        out[t] = res
    return out


def compute_15m_crowding_state(
    oi_panel_df: pd.DataFrame,
    *,
    basis_bps_df: pd.DataFrame | None = None,
    funding_3bar_df: pd.DataFrame | None = None,
    config: CrowdingGateConfig | None = None,
) -> dict[str, Any]:
    """Compute strictly causal 15m positioning primitives, composite factor & tail gate.

    Parameters
    ----------
    oi_panel_df:
        Long-format DataFrame from ``highfreq_oi_crowding_15m`` containing
        ``ts, symbol, open_interest_coins, open_interest_usd, top_ls_ratio,
        global_ls_ratio, taker_buy_vol, taker_sell_vol`` (and optional ``close``).
    """
    cfg = config or CrowdingGateConfig()
    if oi_panel_df.empty:
        raise ValueError("oi_panel_df must not be empty")

    d = oi_panel_df.copy()
    d["ts"] = pd.to_datetime(d["ts"], utc=True)
    d = d.drop_duplicates(["ts", "symbol"]).sort_values(["ts", "symbol"])

    syms = sorted(d["symbol"].unique().tolist())
    idx = pd.DatetimeIndex(sorted(d["ts"].unique()))
    n_t, n_s = len(idx), len(syms)

    def _pivot(col: str, fill_val: float = np.nan) -> np.ndarray:
        if col not in d.columns:
            return np.full((n_t, n_s), fill_val, dtype=float)
        p = d.pivot(index="ts", columns="symbol", values=col).reindex(index=idx, columns=syms)
        p = p.ffill()
        if not np.isnan(fill_val):
            p = p.fillna(fill_val)
        return p.to_numpy(dtype=float)

    oi_usd = np.maximum(_pivot("open_interest_usd", 1.0), 1.0)
    oi_coins = np.maximum(_pivot("open_interest_coins", 1e-6), 1e-6)
    if "close" in d.columns:
        px = np.maximum(_pivot("close", 1.0), 1e-8)
    else:
        # Implied contract mark price directly from Binance openInterestValue / sumOpenInterest
        px = np.maximum(oi_usd / oi_coins, 1e-8)

    top_ls = np.clip(_pivot("top_ls_ratio", 1.0), 0.05, 20.0)
    glob_ls = np.clip(_pivot("global_ls_ratio", 1.0), 0.05, 20.0)
    tb_vol = np.maximum(_pivot("taker_buy_vol", 0.0), 0.0)
    ts_vol = np.maximum(_pivot("taker_sell_vol", 0.0), 0.0)

    h = max(1, int(cfg.horizon_15m_bars))
    log_oi = np.log(oi_usd)
    log_px = np.log(px)

    d_oi = np.zeros((n_t, n_s), dtype=float)
    r_h = np.zeros((n_t, n_s), dtype=float)
    if n_t > h:
        d_oi[h:] = log_oi[h:] - log_oi[:-h]
        r_h[h:] = log_px[h:] - log_px[:-h]

    # 1. Crowding divergence D_ls
    d_ls = robust_cross_sectional_zscore(np.log(top_ls / np.maximum(glob_ls, 1e-6)))

    # 2. Price-OI buildup state POI
    poi = robust_cross_sectional_zscore(r_h * d_oi)

    # 3. Open-interest persistence relative to trailing H-bar USD taker turnover
    usd_turn_15m = (tb_vol + ts_vol) * px
    roll_turn = (
        pd.DataFrame(usd_turn_15m)
        .rolling(h, min_periods=1)
        .sum()
        .to_numpy(dtype=float)
    )
    lev_raw = np.log(oi_usd / np.maximum(roll_turn, oi_usd * 1e-3))
    lev = robust_cross_sectional_zscore(lev_raw)

    # 4. Persistent taker imbalance PTI (1h half-life EWMA)
    ti = (tb_vol - ts_vol) / np.maximum(tb_vol + ts_vol, 1e-9)
    lam = 2.0 ** (-15.0 / max(5.0, float(cfg.pti_halflife_minutes)))
    pti = np.zeros((n_t, n_s), dtype=float)
    for t in range(n_t):
        if t == 0:
            pti[t] = ti[t]
        else:
            pti[t] = (1.0 - lam) * ti[t] + lam * pti[t - 1]
    pti_cs = robust_cross_sectional_zscore(pti)

    # Low-DOF equal-weighted composite positioning factor, residualized against size
    crowd_raw = 0.25 * (
        cfg.sign_d_ls * d_ls
        + cfg.sign_poi * poi
        + cfg.sign_lev * lev
        + cfg.sign_pti * pti_cs
    )
    crowd_factor = residualize_cross_section(crowd_raw, log_oi, eta=cfg.ridge_eta)

    # Tail-risk score Q_{i,t}
    if basis_bps_df is not None:
        b_mat = basis_bps_df.reindex(index=idx, columns=syms).ffill().fillna(0.0).to_numpy(dtype=float)
    else:
        b_mat = np.zeros((n_t, n_s), dtype=float)

    if funding_3bar_df is not None:
        f_mat = funding_3bar_df.reindex(index=idx, columns=syms).ffill().fillna(0.0).to_numpy(dtype=float)
    else:
        f_mat = np.zeros((n_t, n_s), dtype=float)

    win = max(24, int(cfg.ts_zscore_window_bars))
    min_p = min(24, max(6, n_t // 4))
    q_tail = (
        _causal_positive_ts_zscore(lev_raw, window=win, min_periods=min_p)
        + _causal_positive_ts_zscore(np.abs(b_mat), window=win, min_periods=min_p)
        + _causal_positive_ts_zscore(np.abs(f_mat), window=win, min_periods=min_p)
        + _causal_positive_ts_zscore(np.abs(pti), window=win, min_periods=min_p)
        + _causal_positive_ts_zscore(np.abs(d_oi), window=win, min_periods=min_p)
    )

    denom_q = max(1e-6, cfg.q1_threshold - cfg.q0_threshold)
    g_mult = np.clip(
        1.0 - cfg.kappa * ((q_tail - cfg.q0_threshold) / denom_q),
        cfg.g_min,
        1.0,
    )

    return {
        "index": idx,
        "symbols": syms,
        "d_ls": d_ls,
        "poi": poi,
        "lev": lev,
        "pti": pti,
        "d_oi_4h": d_oi,
        "ret_4h": r_h,
        "crowd_factor": crowd_factor,
        "q_tail_score": q_tail,
        "gate_multiplier": g_mult,
    }


def apply_crowding_tail_gate(
    raw_weights: np.ndarray,
    ret_4h: np.ndarray,
    d_oi_4h: np.ndarray,
    gate_multiplier: np.ndarray,
) -> np.ndarray:
    """Cut ONLY crowded trend-following exposure (`sign(w) == sign(r_4h)` & `dOI > 0`)."""
    w = np.asarray(raw_weights, dtype=float)
    r = np.asarray(ret_4h, dtype=float)
    doi = np.asarray(d_oi_4h, dtype=float)
    g = np.asarray(gate_multiplier, dtype=float)

    same_dir_crowded = (np.sign(w) == np.sign(r)) & (np.abs(r) > 0.0) & (doi > 0.0)
    return np.where(same_dir_crowded, g * w, w)
