"""Volatility-Normalized Exponentially Weighted Adaptive Conformal Inference (NexCP + ACI).

Combines:
  1. Causal EWMA residual volatility normalization ``s_t = |y_t - y_hat_t| / sigma_t``
     so prediction intervals expand/contract immediately with heteroscedastic regimes.
  2. Non-Exchangeable Exponentially Weighted Conformal Quantiles (NexCP, Barber,
     Candès, Ramdas & Tibshirani 2023) with recency half-life ``H``.
  3. Adaptive Conformal Inference online feedback (ACI, Gibbs & Candès 2021)
     ``alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - err_t), 1e-3, 0.999)``
     updated strictly after the forecast horizon ``horizon_bars`` matures.

Requires ZERO retraining of immutable CatBoost/Ridge bundles and satisfies strict
prefix invariance (`max_prefix_diff == 0.0`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.highfreq.econometric_tests import christoffersen_cc_test


@dataclass(frozen=True)
class AdaptiveConformalConfig:
    """Hyperparameters frozen prior to out-of-sample evaluation."""

    alpha_target: float = 0.10
    gamma: float = 0.005
    vol_halflife: float = 20.0
    ew_halflife: float | None = 63.0
    window_size: int = 252
    horizon_bars: int = 1
    use_vol_norm: bool = True
    include_infinity_atom: bool = True


def weighted_conformal_quantile(
    scores: np.ndarray,
    *,
    level: float,
    ew_halflife: float | None = 63.0,
    include_infinity_atom: bool = True,
) -> float:
    """Compute Barber et al. (2023) NexCP weighted empirical quantile of ``scores``."""
    s = np.asarray(scores, dtype=float)
    if len(s) == 0:
        return 1.0
    q_lvl = min(max(float(level), 1e-4), 1.0 - 1e-4)

    n = len(s)
    if ew_halflife is not None and ew_halflife > 0.0:
        rho = 2.0 ** (-1.0 / float(ew_halflife))
        ages = np.arange(n - 1, -1, -1, dtype=float)
        w = rho ** ages
    else:
        w = np.ones(n, dtype=float)

    w_sum = float(np.sum(w))
    denom = (w_sum + 1.0) if include_infinity_atom else max(w_sum, 1e-12)
    w_norm = w / denom

    # If requested quantile falls into the +infinity conformal atom, apply finite-sample cap
    if include_infinity_atom and q_lvl > float(np.sum(w_norm)):
        return float(np.max(s) * (1.0 + 1.0 / max(n, 5)))

    order = np.argsort(s)
    s_sorted = s[order]
    cdf = np.cumsum(w_norm[order])
    idx = int(np.searchsorted(cdf, q_lvl, side="left"))
    idx = min(max(idx, 0), n - 1)
    return float(s_sorted[idx])


def run_online_conformal(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    val_y_true: np.ndarray,
    val_y_pred: np.ndarray,
    config: AdaptiveConformalConfig | None = None,
) -> dict[str, Any]:
    """Run strictly causal online Vol-Normalized NexCP + ACI on OOS predictions.

    Enforces ``config.horizon_bars`` maturity lag: the residual and miscoverage
    indicator of prediction ``t`` become observable only before step ``t + h``.
    """
    cfg = config or AdaptiveConformalConfig()
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    v_yt = np.asarray(val_y_true, dtype=float)
    v_yp = np.asarray(val_y_pred, dtype=float)

    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred must have equal length")
    if len(v_yt) < 5 or len(v_yt) != len(v_yp):
        raise ValueError("Validation seed arrays must have equal length >= 5")

    lam_vol = 2.0 ** (-1.0 / max(1.0, float(cfg.vol_halflife)))
    val_err = v_yt - v_yp
    sigma2 = float(np.mean(val_err[: min(10, len(val_err))] ** 2))
    sigma2 = max(sigma2, 1e-12)

    score_buf: deque[float] = deque(maxlen=max(20, int(cfg.window_size)))
    for e_v in val_err:
        sig = float(np.sqrt(max(sigma2, 1e-12))) if cfg.use_vol_norm else 1.0
        score_buf.append(abs(float(e_v)) / max(sig, 1e-9))
        if cfg.use_vol_norm:
            sigma2 = (1.0 - lam_vol) * (float(e_v) ** 2) + lam_vol * sigma2

    n = len(yt)
    h = max(1, int(cfg.horizon_bars))
    alpha_t = float(cfg.alpha_target)

    lower = np.empty(n, dtype=float)
    upper = np.empty(n, dtype=float)
    alpha_path = np.empty(n, dtype=float)
    sigma_path = np.empty(n, dtype=float)

    # Queue of in-flight predictions (mature_step, y_actual, y_hat, lo_hat, hi_hat)
    inflight: deque[tuple[int, float, float, float, float]] = deque()

    for t in range(n):
        # 1. Absorb ONLY predictions whose horizon has strictly matured by step t
        while inflight and inflight[0][0] <= t:
            _, obs_y, obs_p, obs_lo, obs_hi = inflight.popleft()
            if np.isfinite(obs_y) and np.isfinite(obs_p):
                e_obs = obs_y - obs_p
                sig_obs = float(np.sqrt(max(sigma2, 1e-12))) if cfg.use_vol_norm else 1.0
                score_buf.append(abs(e_obs) / max(sig_obs, 1e-9))
                if cfg.use_vol_norm:
                    sigma2 = (1.0 - lam_vol) * (e_obs ** 2) + lam_vol * sigma2
                err_ind = 1.0 if (obs_y < obs_lo or obs_y > obs_hi) else 0.0
                if cfg.gamma > 0.0:
                    alpha_t = float(
                        np.clip(alpha_t + cfg.gamma * (cfg.alpha_target - err_ind), 1e-3, 0.999)
                    )

        # 2. Form interval C_t strictly from F_t-measurable state
        sig_now = float(np.sqrt(max(sigma2, 1e-12))) if cfg.use_vol_norm else 1.0
        q_now = weighted_conformal_quantile(
            np.fromiter(score_buf, dtype=float),
            level=1.0 - alpha_t,
            ew_halflife=cfg.ew_halflife,
            include_infinity_atom=cfg.include_infinity_atom,
        )
        half_w = q_now * sig_now
        lo_t = float(yp[t] - half_w)
        hi_t = float(yp[t] + half_w)

        lower[t] = lo_t
        upper[t] = hi_t
        alpha_path[t] = alpha_t
        sigma_path[t] = sig_now

        # 3. Schedule outcome realization at t + h
        inflight.append((t + h, float(yt[t]), float(yp[t]), lo_t, hi_t))

    valid = np.isfinite(yt) & np.isfinite(yp)
    violations = ((yt[valid] < lower[valid]) | (yt[valid] > upper[valid])).astype(int)
    cc_stats = christoffersen_cc_test(violations, alpha=cfg.alpha_target)
    widths = upper[valid] - lower[valid]

    return {
        "lower": lower,
        "upper": upper,
        "alpha_path": alpha_path,
        "sigma_path": sigma_path,
        "violations": violations,
        "coverage_pct": cc_stats["empirical_coverage_pct"],
        "mean_width": round(float(np.mean(widths)) if len(widths) else 0.0, 6),
        "median_width": round(float(np.median(widths)) if len(widths) else 0.0, 6),
        "final_half_width": round(float((upper[-1] - lower[-1]) * 0.5) if n else 0.0, 6),
        "final_alpha_t": round(float(alpha_path[-1]) if n else cfg.alpha_target, 6),
        "final_sigma_t": round(float(sigma_path[-1]) if n else 1.0, 6),
        "christoffersen": cc_stats,
    }


def verify_conformal_prefix_invariance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    val_y_true: np.ndarray,
    val_y_pred: np.ndarray,
    config: AdaptiveConformalConfig | None = None,
    tail_fraction: float = 0.30,
) -> dict[str, Any]:
    """Assert bit-exact invariance of intervals ``[:cut]`` under future shock."""
    base = run_online_conformal(
        y_true, y_pred, val_y_true=val_y_true, val_y_pred=val_y_pred, config=config,
    )
    cut = max(2, int(len(y_true) * (1.0 - tail_fraction)))
    yt_p = np.array(y_true, dtype=float, copy=True)
    yp_p = np.array(y_pred, dtype=float, copy=True)
    yt_p[cut:] = yt_p[cut:] * 8.0 + 0.25
    yp_p[cut:] = yp_p[cut:] * -3.0 - 0.15

    pert = run_online_conformal(
        yt_p, yp_p, val_y_true=val_y_true, val_y_pred=val_y_pred, config=config,
    )
    # Note: y_true[cut] is scheduled to mature at cut + h > cut, AND y_pred[cut] is used at step cut.
    # Therefore steps strictly before `cut` (0 .. cut - 1) MUST be bit-identical!
    diff_lo = float(np.max(np.abs(base["lower"][:cut] - pert["lower"][:cut])))
    diff_hi = float(np.max(np.abs(base["upper"][:cut] - pert["upper"][:cut])))
    return {
        "passed": diff_lo == 0.0 and diff_hi == 0.0,
        "cut_index": cut,
        "max_diff_lower": diff_lo,
        "max_diff_upper": diff_hi,
    }
