"""Econometric & Statistical Defense Battery for Quantitative Trading & Forecasting.

Implements the canonical post-selection and time-series statistical tests:
  1. **Deflated Sharpe Ratio (DSR)** — Bailey & López de Prado (2014), correcting
     for non-Normal skewness/kurtosis and multiple testing across N trials.
  2. **CSCV / Probability of Backtest Overfitting (PBO)** — Bailey, Borwein,
     López de Prado & Zhu (2017), exact combinatorially symmetric cross-validation.
  3. **White's Reality Check & Romano–Wolf StepM** — White (2000) & Romano–Wolf
     (2005), circular block-bootstrap FWER-adjusted p-values across M models.
  4. **Giacomini–White Conditional Predictive Ability (CPA)** — Giacomini &
     White (2006), Wald test with Newey–West HAC covariance.
  5. **Pesaran–Timmermann Directional Accuracy Test** — Pesaran & Timmermann (1992).
  6. **Kupiec POF & Christoffersen Conditional Coverage (`LR_uc`, `LR_ind`, `LR_cc`)**
     — Kupiec (1995) & Christoffersen (1998) for conformal interval validation.
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
from scipy import stats

EULER_MASCHERONI: float = 0.5772156649015329


def deflated_sharpe_ratio(
    returns: np.ndarray,
    *,
    n_trials: int = 1,
    sr_variance_across_trials_ann: float | None = None,
    bars_per_year: float = 2190.0,
) -> dict[str, float]:
    """Compute Bailey & López de Prado (2014) Deflated Sharpe Ratio.

    Note on unit consistency: the skewness/kurtosis asymptotic variance of the
    sample Sharpe estimator ``(1 - g3 * SR + (g4 - 1)/4 * SR^2) / (T - 1)``
    applies strictly to the **per-bar (non-annualized)** Sharpe ratio ``SR_bar``.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 5:
        return {
            "sharpe_ann": 0.0,
            "sr0_threshold_ann": 0.0,
            "dsr_probability": 0.0,
            "skewness": 0.0,
            "kurtosis": 3.0,
            "n_obs": float(n),
            "n_trials": float(max(1, n_trials)),
        }

    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return {
            "sharpe_ann": 0.0,
            "sr0_threshold_ann": 0.0,
            "dsr_probability": 0.0,
            "skewness": 0.0,
            "kurtosis": 3.0,
            "n_obs": float(n),
            "n_trials": float(max(1, n_trials)),
        }

    mu = float(np.mean(r))
    sr_bar = mu / sd
    sr_ann = sr_bar * math.sqrt(bars_per_year)

    skew = float(stats.skew(r, bias=False))
    # Pearson kurtosis (Normal = 3.0)
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))

    eff_n = max(1, int(n_trials))
    if eff_n <= 1:
        sr0_bar = 0.0
    else:
        if sr_variance_across_trials_ann is not None and sr_variance_across_trials_ann > 0.0:
            var_sr_bar = float(sr_variance_across_trials_ann) / bars_per_year
        else:
            # Conservative theoretical null variance across trials: 1 / (T - 1) per bar
            var_sr_bar = 1.0 / max(1.0, float(n - 1))
        z1 = float(stats.norm.ppf(1.0 - 1.0 / eff_n))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (eff_n * math.e)))
        sr0_bar = math.sqrt(var_sr_bar) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)

    denom_sq = max(1e-9, 1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar ** 2))
    z_dsr = ((sr_bar - sr0_bar) * math.sqrt(float(n - 1))) / math.sqrt(denom_sq)
    dsr_prob = float(stats.norm.cdf(z_dsr))

    return {
        "sharpe_ann": round(sr_ann, 4),
        "sr0_threshold_ann": round(sr0_bar * math.sqrt(bars_per_year), 4),
        "dsr_probability": round(dsr_prob, 6),
        "z_score": round(z_dsr, 4),
        "skewness": round(skew, 4),
        "kurtosis": round(kurt, 4),
        "n_obs": int(n),
        "n_trials": eff_n,
    }


def cscv_probability_of_backtest_overfitting(
    returns_matrix: np.ndarray,
    *,
    n_slices: int = 10,
    bars_per_year: float = 2190.0,
) -> dict[str, Any]:
    """Bailey et al. (2017) Combinatorially Symmetric Cross-Validation (CSCV / PBO).

    ``returns_matrix`` has shape ``(T, M)`` for ``M >= 2`` candidate strategies.
    """
    mat = np.asarray(returns_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[1] < 2:
        raise ValueError("returns_matrix must be 2D (T, M) with M >= 2 strategies")
    s_even = int(n_slices)
    if s_even < 4 or s_even % 2 != 0:
        raise ValueError("n_slices must be an even integer >= 4")
    n_t, n_m = mat.shape
    if n_t < s_even * 4:
        raise ValueError(f"Too few rows ({n_t}) for {s_even} CSCV slices")

    # Partition into S equal contiguous chronological blocks
    trim_t = (n_t // s_even) * s_even
    slices = np.split(mat[:trim_t], s_even, axis=0)
    half = s_even // 2
    all_idx = set(range(s_even))

    logits: list[float] = []
    is_best_sharpes: list[float] = []
    oos_of_best_sharpes: list[float] = []
    sqrt_ann = math.sqrt(bars_per_year)

    for train_tuple in itertools.combinations(range(s_even), half):
        test_tuple = tuple(sorted(all_idx - set(train_tuple)))
        j_is = np.vstack([slices[i] for i in train_tuple])
        j_oos = np.vstack([slices[i] for i in test_tuple])

        sd_is = np.maximum(np.std(j_is, axis=0, ddof=1), 1e-12)
        sr_is = (np.mean(j_is, axis=0) / sd_is) * sqrt_ann

        sd_oos = np.maximum(np.std(j_oos, axis=0, ddof=1), 1e-12)
        sr_oos = (np.mean(j_oos, axis=0) / sd_oos) * sqrt_ann

        best_m = int(np.argmax(sr_is))
        is_best_sharpes.append(float(sr_is[best_m]))
        oos_of_best_sharpes.append(float(sr_oos[best_m]))

        # Rank 1..M (1 = worst OOS, M = best OOS)
        rank = int(np.sum(sr_oos <= sr_oos[best_m]))
        omega = float(rank) / float(n_m + 1)
        omega = min(max(omega, 1e-6), 1.0 - 1e-6)
        logits.append(math.log(omega / (1.0 - omega)))

    logits_arr = np.asarray(logits, dtype=float)
    oos_arr = np.asarray(oos_of_best_sharpes, dtype=float)
    pbo = float(np.mean(logits_arr < 0.0))
    prob_loss_oos = float(np.mean(oos_arr <= 0.0))

    return {
        "pbo": round(pbo, 4),
        "prob_oos_loss": round(prob_loss_oos, 4),
        "median_logit": round(float(np.median(logits_arr)), 4),
        "mean_is_best_sharpe": round(float(np.mean(is_best_sharpes)), 4),
        "mean_oos_chosen_sharpe": round(float(np.mean(oos_arr)), 4),
        "n_combinations": len(logits),
        "n_strategies": int(n_m),
        "n_slices": s_even,
    }


def whites_reality_check_and_romano_wolf(
    diff_matrix: np.ndarray,
    *,
    block_len: int = 36,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """White (2000) Reality Check + Romano & Wolf (2005) StepM FWER-adjusted p-values.

    ``diff_matrix`` has shape ``(T, M)`` where ``diff_matrix[t, m]`` is strategy ``m``'s
    excess return (or loss reduction ``L_bench - L_m``) over the benchmark at bar ``t``.
    """
    f = np.asarray(diff_matrix, dtype=float)
    if f.ndim == 1:
        f = f[:, None]
    n_t, n_m = f.shape
    if n_t < 8:
        raise ValueError("Need at least 8 observations for bootstrap reality check")

    sqrt_t = math.sqrt(float(n_t))
    f_bar = np.mean(f, axis=0)
    sd_m = np.maximum(np.std(f, axis=0, ddof=1), 1e-12)

    # White RC unstudentized statistic V_T = max_m sqrt(T) * f_bar_m
    v_obs = float(np.max(sqrt_t * f_bar))
    # Romano-Wolf studentized t-statistics t_m = sqrt(T) * f_bar_m / sd_m
    t_obs = (sqrt_t * f_bar) / sd_m

    rng = np.random.default_rng(seed)
    bl = max(1, min(int(block_len), n_t))
    n_blocks = int(math.ceil(n_t / bl))

    v_boot = np.empty(n_boot, dtype=float)
    t_boot_mat = np.empty((n_boot, n_m), dtype=float)
    f_centered = f - f_bar[None, :]

    for b in range(n_boot):
        starts = rng.integers(0, n_t, size=n_blocks)
        idx = np.concatenate([(s + np.arange(bl)) % n_t for s in starts])[:n_t]
        sample_c = f_centered[idx]
        mean_c = np.mean(sample_c, axis=0)
        v_boot[b] = float(np.max(sqrt_t * mean_c))
        t_boot_mat[b] = (sqrt_t * mean_c) / sd_m

    white_pval = float((np.sum(v_boot >= v_obs) + 1) / (n_boot + 1))

    # Romano-Wolf stepdown procedure enforcing monotonicity
    order = list(np.argsort(-t_obs))
    rw_pvals = np.ones(n_m, dtype=float)
    remaining = list(order)
    prev_p = 0.0
    while remaining:
        max_boot = np.max(t_boot_mat[:, remaining], axis=1)
        m_top = remaining[0]
        raw_p = float((np.sum(max_boot >= t_obs[m_top]) + 1) / (n_boot + 1))
        adj_p = max(prev_p, raw_p)
        rw_pvals[m_top] = adj_p
        prev_p = adj_p
        remaining.pop(0)

    return {
        "white_rc_stat": round(v_obs, 4),
        "white_rc_pvalue": round(white_pval, 6),
        "studentized_t_stats": [round(float(v), 4) for v in t_obs],
        "romano_wolf_pvalues": [round(float(v), 6) for v in rw_pvals],
        "n_obs": int(n_t),
        "n_models": int(n_m),
        "block_len": bl,
    }


def giacomini_white_cpa_test(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    *,
    instruments: np.ndarray | None = None,
    hac_lags: int = 1,
) -> dict[str, float]:
    """Giacomini & White (2006) Conditional Predictive Ability Wald test.

    Tests ``H_0: E[h_t * (L_{a,t+1} - L_{b,t+1})] = 0``. Negative ``mean_loss_diff``
    means model ``A`` outperforms model ``B`` (lower loss).
    """
    la = np.asarray(loss_a, dtype=float)
    lb = np.asarray(loss_b, dtype=float)
    dl = la - lb
    n = len(dl)
    if n < 15:
        raise ValueError("Need at least 15 observations for Giacomini-White test")

    if instruments is None:
        # Default instruments: constant + lagged loss differential
        h = np.column_stack([np.ones(n - 1), dl[:-1]])
        dl_eff = dl[1:]
    else:
        h_raw = np.asarray(instruments, dtype=float)
        if h_raw.ndim == 1:
            h_raw = h_raw[:, None]
        h = np.column_stack([np.ones(len(h_raw)), h_raw])
        dl_eff = dl

    n_eff, q = h.shape
    z = h * dl_eff[:, None]
    z_bar = np.mean(z, axis=0)
    z_c = z - z_bar[None, :]

    # Newey-West Bartlett HAC covariance
    omega = (z_c.T @ z_c) / float(n_eff)
    max_l = max(0, min(int(hac_lags), n_eff // 4))
    for lag in range(1, max_l + 1):
        w_l = 1.0 - lag / float(max_l + 1)
        gamma_l = (z_c[lag:].T @ z_c[:-lag]) / float(n_eff)
        omega = omega + w_l * (gamma_l + gamma_l.T)

    omega_reg = omega + np.eye(q) * 1e-10
    stat = float(n_eff * (z_bar.T @ np.linalg.solve(omega_reg, z_bar)))
    stat = max(0.0, stat)
    pval = float(1.0 - stats.chi2.cdf(stat, df=q))

    return {
        "gw_wald_stat": round(stat, 4),
        "df": int(q),
        "p_value": round(pval, 6),
        "mean_loss_diff_a_minus_b": round(float(np.mean(dl_eff)), 6),
        "a_better_than_b": float(np.mean(dl_eff)) < 0.0,
    }


def pesaran_timmermann_test(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Pesaran & Timmermann (1992) non-parametric directional predictability test."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp) & (yt != 0.0)
    yt = yt[mask]
    yp = yp[mask]
    n = len(yt)
    if n < 10:
        return {"pt_stat": 0.0, "p_value_one_sided": 1.0, "hit_rate": 0.5, "expected_indep_rate": 0.5}

    y_pos = (yt > 0.0).astype(float)
    x_pos = (yp > 0.0).astype(float)

    p_hat = float(np.mean(y_pos == x_pos))
    py = float(np.mean(y_pos))
    px = float(np.mean(x_pos))
    p_star = py * px + (1.0 - py) * (1.0 - px)

    var_p = (p_star * (1.0 - p_star)) / float(n)
    var_p_star = (
        ((2.0 * py - 1.0) ** 2) * px * (1.0 - px) / float(n)
        + ((2.0 * px - 1.0) ** 2) * py * (1.0 - py) / float(n)
        + 4.0 * py * px * (1.0 - py) * (1.0 - px) / float(n * n)
    )
    denom = math.sqrt(max(1e-12, var_p - var_p_star))
    pt = (p_hat - p_star) / denom
    pval = float(1.0 - stats.norm.cdf(pt))

    return {
        "pt_stat": round(pt, 4),
        "p_value_one_sided": round(pval, 6),
        "hit_rate": round(p_hat, 4),
        "expected_indep_rate": round(p_star, 4),
        "n_obs": int(n),
    }


def kupiec_pof_test(violations: np.ndarray, *, alpha: float = 0.10) -> dict[str, Any]:
    """Kupiec (1995) Proportion of Failures (unconditional interval coverage) test."""
    v = np.asarray(violations, dtype=int)
    n = len(v)
    if n == 0:
        return {"lr_uc": 0.0, "p_value": 1.0, "empirical_coverage_pct": 0.0, "n_violations": 0, "n_obs": 0}
    x = int(np.sum(v != 0))
    p = float(alpha)
    p_hat = min(max(x / float(n), 1e-9), 1.0 - 1e-9)

    ll_null = (n - x) * math.log(1.0 - p) + x * math.log(p)
    ll_alt = (n - x) * math.log(1.0 - p_hat) + x * math.log(p_hat)
    lr_uc = max(0.0, -2.0 * (ll_null - ll_alt))
    pval = float(1.0 - stats.chi2.cdf(lr_uc, df=1))

    return {
        "lr_uc": round(lr_uc, 4),
        "p_value": round(pval, 6),
        "reject_5pct": bool(lr_uc > 3.8414588),
        "empirical_coverage_pct": round((1.0 - x / float(n)) * 100.0, 2),
        "target_coverage_pct": round((1.0 - p) * 100.0, 2),
        "n_violations": x,
        "n_obs": int(n),
    }


def christoffersen_cc_test(violations: np.ndarray, *, alpha: float = 0.10) -> dict[str, Any]:
    """Christoffersen (1998) Independence + Conditional Coverage test (`LR_cc = LR_uc + LR_ind`)."""
    v = (np.asarray(violations, dtype=int) != 0).astype(int)
    uc = kupiec_pof_test(v, alpha=alpha)
    if len(v) < 3:
        return {**uc, "lr_ind": 0.0, "p_value_ind": 1.0, "lr_cc": uc["lr_uc"], "p_value_cc": uc["p_value"], "reject_cc_5pct": False}

    v_prev = v[:-1]
    v_curr = v[1:]
    n00 = int(np.sum((v_prev == 0) & (v_curr == 0)))
    n01 = int(np.sum((v_prev == 0) & (v_curr == 1)))
    n10 = int(np.sum((v_prev == 1) & (v_curr == 0)))
    n11 = int(np.sum((v_prev == 1) & (v_curr == 1)))

    def _safe_ll(k0: int, k1: int, prob: float) -> float:
        pr = min(max(prob, 1e-9), 1.0 - 1e-9)
        return k0 * math.log(1.0 - pr) + k1 * math.log(pr)

    tot_trans = max(1, n00 + n01 + n10 + n11)
    pi = (n01 + n11) / float(tot_trans)
    pi01 = n01 / float(max(1, n00 + n01))
    pi11 = n11 / float(max(1, n10 + n11))

    ll_ind_null = _safe_ll(n00 + n10, n01 + n11, pi)
    ll_ind_alt = _safe_ll(n00, n01, pi01) + _safe_ll(n10, n11, pi11)
    lr_ind = max(0.0, -2.0 * (ll_ind_null - ll_ind_alt))
    lr_cc = float(uc["lr_uc"]) + lr_ind

    p_ind = float(1.0 - stats.chi2.cdf(lr_ind, df=1))
    p_cc = float(1.0 - stats.chi2.cdf(lr_cc, df=2))

    return {
        **uc,
        "lr_ind": round(lr_ind, 4),
        "p_value_ind": round(p_ind, 6),
        "lr_cc": round(lr_cc, 4),
        "p_value_cc": round(p_cc, 6),
        "reject_cc_5pct": bool(lr_cc > 5.9914645),
        "transitions": {"n00": n00, "n01": n01, "n10": n10, "n11": n11},
    }
