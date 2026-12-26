"""NeuCast V5 Portfolio Risk Geometry: Analytical Nonlinear Shrinkage,
Marchenko–Pastur Eigenfactor Control, and Matrix Gârleanu–Pedersen Smoothing.

Implements the three low-DOF covariance & execution-smoothing upgrades from
Workstream 1:
  1. **Analytical Nonlinear Shrinkage (Ledoit & Wolf 2020, Annals of Statistics)**:
     Closed-form Hilbert-transform Epanechnikov kernel shrinkage of sample
     correlation eigenvalues, scaled by causal marginal volatilities.
  2. **Marchenko–Pastur Eigenfactor Control**:
     Exact orthogonalization against ``[1, PC1]`` (empirical crypto market mode)
     and L1-relative exposure caps on statistically separated ``PC2..PC4``
     (`lambda_k > (1 + sqrt(N/T))^2`).
  3. **Diagonal-Cost Matrix Gârleanu–Pedersen Smoothing**:
     ``w_t = w_{t-1} + K_t (w_t^{aim} - w_{t-1})`` with
     ``K_t = (gamma * Sigma_t^{NLS} + Omega_t)^{-1} (gamma * Sigma_t^{NLS})``,
     closing high-variance common factor risk rapidly while suppressing noisy
     idiosyncratic churn.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def marchenko_pastur_upper_edge(n_assets: int, n_obs: int) -> float:
    """Upper bulk boundary ``(1 + sqrt(N / T))^2`` for standardized noise."""
    q = float(n_assets) / max(1.0, float(n_obs))
    return (1.0 + math.sqrt(q)) ** 2


def analytical_nonlinear_shrinkage_cov(
    returns_window: np.ndarray,
    *,
    winsor_z: float = 4.0,
) -> dict[str, Any]:
    """Compute Ledoit & Wolf (2020) analytical nonlinear-shrunk covariance & spectrum.

    Operates on the winsorized sample correlation matrix so the Marchenko–Pastur
    bulk edge ``(1 + sqrt(N/T))^2`` applies on a unit-variance scale, then
    rescales by marginal volatilities ``D * Corr_NLS * D``.
    """
    r_raw = np.nan_to_num(np.asarray(returns_window, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    n_obs, n_assets = r_raw.shape
    if n_obs < 12:
        sd = np.maximum(np.std(r_raw, axis=0, ddof=1) if n_obs > 1 else np.full(n_assets, 0.015), 1e-4)
        return {
            "cov": np.diag(sd ** 2),
            "corr": np.eye(n_assets),
            "eigvals_raw": np.ones(n_assets),
            "eigvals_shrunk": np.ones(n_assets),
            "eigvecs": np.eye(n_assets),
            "mp_upper": marchenko_pastur_upper_edge(n_assets, max(n_obs, 1)),
            "vol": sd,
        }

    # Winsorize extreme single-bar wicks strictly within the trailing window
    mu = np.mean(r_raw, axis=0, keepdims=True)
    sd_raw = np.maximum(np.std(r_raw, axis=0, ddof=1, keepdims=True), 1e-5)
    z = np.clip((r_raw - mu) / sd_raw, -winsor_z, winsor_z)
    z = z - np.mean(z, axis=0, keepdims=True)
    sd_z = np.maximum(np.std(z, axis=0, ddof=1, keepdims=True), 1e-6)
    z_std = z / sd_z

    t_eff = float(n_obs - 1)
    corr_sample = (z_std.T @ z_std) / t_eff
    corr_sample = 0.5 * (corr_sample + corr_sample.T)
    np.fill_diagonal(corr_sample, 1.0)

    eigvals_asc, eigvecs_asc = np.linalg.eigh(corr_sample)
    # Sort descending (PC1 first) and canonicalize eigenvector signs for cross-CPU determinism
    order = np.argsort(eigvals_asc)[::-1]
    lam = np.maximum(eigvals_asc[order], 1e-6)
    vecs = eigvecs_asc[:, order].copy()
    for k in range(n_assets):
        dom_idx = int(np.argmax(np.abs(vecs[:, k])))
        if vecs[dom_idx, k] < 0.0:
            vecs[:, k] = -vecs[:, k]

    c = float(n_assets) / t_eff
    if c >= 0.98:
        # High-concentration fallback: convex linear shrinkage toward identity
        alpha_lin = min(0.50, c * 0.35)
        lam_shrunk = (1.0 - alpha_lin) * lam + alpha_lin * 1.0
    else:
        # Ledoit & Wolf (2020) Epanechnikov kernel analytical nonlinear shrinkage
        h = t_eff ** (-0.35)
        sqrt5 = math.sqrt(5.0)
        # x[i, j] = (lam[i] - lam[j]) / (h * lam[j])
        hj = h * lam[None, :]
        x = (lam[:, None] - lam[None, :]) / hj

        # Density term: pi * f_tilde(lam_i)
        dens_k = np.maximum(0.0, 1.0 - (x ** 2) / 5.0) * (3.0 / (4.0 * sqrt5))
        pi_f = np.mean(dens_k / hj, axis=1)

        # Hilbert transform term: H_f_tilde(lam_i)
        abs_diff = np.abs(x - sqrt5)
        abs_sum = np.abs(x + sqrt5)
        ratio = np.maximum(abs_sum, 1e-12) / np.maximum(abs_diff, 1e-12)
        # Note exact sign: -(3x)/(10*pi) - 3/(4*sqrt(5)*pi)*(1 - x^2/5)*ln|(sqrt5+x)/(sqrt5-x)| -> +1/(pi*(lam_j - lam_i)) as |x|->inf
        log_term = (1.0 - (x ** 2) / 5.0) * np.log(ratio)
        log_term = np.where(abs_diff < 1e-9, 0.0, log_term)
        hilb_num = (-3.0 * x / (10.0 * math.pi)) - (3.0 / (4.0 * sqrt5 * math.pi)) * log_term
        h_f = np.mean(hilb_num / hj, axis=1)

        real_part = 1.0 - c - c * lam * math.pi * h_f
        imag_part = c * lam * pi_f
        denom = np.maximum(real_part ** 2 + imag_part ** 2, 1e-8)
        d_raw = lam / denom
        # Trace-preserve correlation eigenvalues (sum == n_assets) and enforce positive floor
        d_pos = np.maximum(d_raw, 0.05)
        lam_shrunk = d_pos * (float(n_assets) / float(np.sum(d_pos)))

    corr_nls = (vecs * lam_shrunk[None, :]) @ vecs.T
    corr_nls = 0.5 * (corr_nls + corr_nls.T)
    diag_scale = np.sqrt(np.maximum(np.diag(corr_nls), 1e-8))
    corr_nls = corr_nls / np.outer(diag_scale, diag_scale)

    vol = sd_raw.ravel()
    cov_nls = corr_nls * np.outer(vol, vol)

    return {
        "cov": cov_nls,
        "corr": corr_nls,
        "eigvals_raw": lam,
        "eigvals_shrunk": lam_shrunk,
        "eigvecs": vecs,
        "mp_upper": marchenko_pastur_upper_edge(n_assets, n_obs - 1),
        "vol": vol,
    }


def eigenfactor_neutralize_and_cap(
    raw_w: np.ndarray,
    eigvals_raw: np.ndarray,
    eigvecs: np.ndarray,
    mp_upper: float,
    *,
    vol: np.ndarray | None = None,
    secondary_pc_cap: float = 0.25,
    max_pcs: int = 4,
) -> np.ndarray:
    """Enforce ``1^T w == 0``, return-space ``(vol * PC1)^T w == 0``, and cap ``PC2..PC4``.

    Crucial scaling note: ``eigvecs`` are eigenvectors of the **correlation** matrix
    (standardized returns ``z_i = r_i / sigma_i``). Portfolio return is
    ``w^T r = (sigma * w)^T z``, so exposure to correlation mode ``v_k`` in return
    space is ``(sigma * v_k)^T w`` (when ``vol`` is supplied; unit ``vol`` reduces
    to ``v_k^T w``).
    """
    w = np.nan_to_num(np.asarray(raw_w, dtype=float).copy(), nan=0.0, posinf=0.0, neginf=0.0)
    n_s = len(w)
    if n_s < 3 or float(np.sum(np.abs(w))) <= 1e-12:
        return np.zeros(n_s, dtype=float)

    ones = np.ones(n_s, dtype=float)
    if vol is not None:
        sig = np.maximum(np.asarray(vol, dtype=float), 1e-6)
        sig_norm = sig / max(float(np.mean(sig)), 1e-6)
    else:
        sig_norm = np.ones(n_s, dtype=float)

    # Return-space loading vector for correlation PC_k: b_k = (sigma_i / mean_sigma) * v_{k,i}
    b1 = sig_norm * eigvecs[:, 0]

    def _project_dollar_and_pc1(vec: np.ndarray) -> np.ndarray:
        a = np.column_stack([ones, b1])
        ata = a.T @ a
        if abs(float(np.linalg.det(ata))) > 1e-10:
            return vec - a @ np.linalg.solve(ata, a.T @ vec)
        return vec - float(np.mean(vec))

    w = _project_dollar_and_pc1(w)
    l1 = float(np.sum(np.abs(w)))
    if l1 <= 1e-12:
        return np.zeros(n_s, dtype=float)
    w = w / l1

    # Cap statistically significant secondary narrative/alt-spread modes (PC2..PC4)
    # in return-risk space without re-inflating L1 leverage > 1.0.
    n_sig = int(np.sum(eigvals_raw > mp_upper))
    k_lim = min(int(max_pcs), n_sig, n_s - 1)
    if k_lim >= 2 and secondary_pc_cap > 0.0:
        for _ in range(3):
            changed = False
            for k in range(1, k_lim):
                bk = sig_norm * eigvecs[:, k]
                bk_unit = bk / max(float(np.linalg.norm(bk)), 1e-9)
                loading = float(bk_unit @ w)
                if abs(loading) > secondary_pc_cap + 1e-12:
                    bk_orth = _project_dollar_and_pc1(bk_unit)
                    denom = float(bk_unit @ bk_orth)
                    if denom > 1e-10:
                        excess = loading - math.copysign(secondary_pc_cap, loading)
                        w = w - (excess / denom) * bk_orth
                        changed = True
            if not changed:
                break
        l1_post = float(np.sum(np.abs(w)))
        if l1_post > 1.0:
            w = w / l1_post

    return w


def matrix_garleanu_pedersen_step(
    prev_w: np.ndarray,
    aim_w: np.ndarray,
    cov_nls: np.ndarray,
    *,
    omega_base: float = 0.0018,
    omega_illiquidity_mult: float = 0.0,
    illiquidity_ratio: np.ndarray | None = None,
    risk_aversion_gamma: float = 1.0,
    deadzone_per_asset: float = 0.0,
) -> np.ndarray:
    """One discrete Matrix Gârleanu–Pedersen step ``w_t = w_{t-1} + K_t (aim_t - w_{t-1})``.

    ``K_t = (gamma * Sigma_t + Omega_t)^{-1} (gamma * Sigma_t)``.
    Note calibration equivalence: if ``Sigma_t = sigma^2 I`` and ``Omega_t = omega I``,
    scalar ``phi = gamma * sigma^2 / (gamma * sigma^2 + omega)``.
    """
    cur = np.asarray(prev_w, dtype=float)
    aim = np.asarray(aim_w, dtype=float)
    n_s = len(cur)

    diag_om = np.full(n_s, max(1e-8, float(omega_base)), dtype=float)
    if illiquidity_ratio is not None and omega_illiquidity_mult > 0.0:
        diag_om = diag_om + float(omega_illiquidity_mult) * np.maximum(
            np.asarray(illiquidity_ratio, dtype=float), 0.0,
        )

    g_sig = float(risk_aversion_gamma) * cov_nls
    lhs = g_sig + np.diag(diag_om)
    # Solve (gamma*Sigma + Omega) * delta = gamma*Sigma * (aim - cur) directly (faster & more stable than inv!)
    rhs = g_sig @ (aim - cur)
    delta = np.linalg.solve(lhs, rhs)
    proposed = cur + delta

    if deadzone_per_asset > 0.0:
        move = np.abs(proposed - cur) >= deadzone_per_asset
        return np.where(move, proposed, cur)
    return proposed
