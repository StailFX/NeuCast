from __future__ import annotations

import numpy as np
import pandas as pd

from app.highfreq.crowding_risk_gate import (
    CrowdingGateConfig,
    apply_crowding_tail_gate,
    compute_15m_crowding_state,
)
from app.highfreq.portfolio_engine import (
    PortfolioEngineConfig,
    verify_portfolio_prefix_invariance,
)
from app.highfreq.portfolio_v5_risk import (
    analytical_nonlinear_shrinkage_cov,
    eigenfactor_neutralize_and_cap,
    matrix_garleanu_pedersen_step,
)


def test_ledoit_wolf_nonlinear_shrinkage_collapses_mp_dispersion_on_identity() -> None:
    rng = np.random.default_rng(42)
    # True correlation = Identity (all population eigenvalues == 1.0)
    # At N=30, T=120 (c=0.25), sample eigenvalues spread across [0.25, 2.25]
    z = rng.normal(0.0, 0.02, size=(120, 30))
    res = analytical_nonlinear_shrinkage_cov(z)

    raw_disp = float(np.std(res["eigvals_raw"]))
    shrunk_disp = float(np.std(res["eigvals_shrunk"]))
    assert raw_disp > 0.40
    # Analytical nonlinear shrinkage pulls sample Marchenko-Pastur spread strongly toward 1.0!
    assert shrunk_disp < raw_disp * 0.45
    assert np.all(np.linalg.eigvalsh(res["cov"]) > 0.0)


def test_eigenfactor_neutralize_and_matrix_gp_risk_speed() -> None:
    rng = np.random.default_rng(99)
    n_t, n_s = 180, 12
    f_mkt = rng.normal(0.0, 0.03, size=n_t)
    f_alt = rng.normal(0.0, 0.02, size=n_t)
    load_alt = np.array([1.0] * 6 + [-1.0] * 6)
    rets = f_mkt[:, None] + 0.8 * np.outer(f_alt, load_alt) + rng.normal(0.0, 0.008, size=(n_t, n_s))

    spec = analytical_nonlinear_shrinkage_cov(rets)
    raw_w = load_alt + 0.5 * np.ones(n_s)
    w_neut = eigenfactor_neutralize_and_cap(
        raw_w,
        spec["eigvals_raw"],
        spec["eigvecs"],
        spec["mp_upper"],
        secondary_pc_cap=0.15,
        max_pcs=4,
    )
    assert abs(float(np.sum(w_neut))) < 1e-10
    assert abs(float(spec["eigvecs"][:, 0] @ w_neut)) < 1e-10
    assert abs(float(spec["eigvecs"][:, 1] @ w_neut)) <= 0.15 + 1e-6
    assert 0.0 < float(np.sum(np.abs(w_neut))) <= 1.0 + 1e-9

    # Matrix GP trades along high-variance PC1 faster than along low-variance PC_last
    pc1 = spec["eigvecs"][:, 0]
    pc_last = spec["eigvecs"][:, -1]
    avg_var = float(np.mean(np.diag(spec["cov"])))
    step_pc1 = matrix_garleanu_pedersen_step(np.zeros(n_s), pc1, spec["cov"], omega_base=avg_var * 5.0)
    step_last = matrix_garleanu_pedersen_step(np.zeros(n_s), pc_last, spec["cov"], omega_base=avg_var * 5.0)
    speed_pc1 = float(np.linalg.norm(step_pc1))
    speed_last = float(np.linalg.norm(step_last))
    assert speed_pc1 > speed_last * 2.0


def test_v5_portfolio_and_15m_crowding_gate_strict_prefix_invariance() -> None:
    rng = np.random.default_rng(1234)
    idx = pd.date_range("2025-01-01", periods=240, freq="4h", tz="UTC")
    syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT"]
    aligned = {}
    mkt = rng.normal(0.0, 0.015, size=len(idx))
    for j, s in enumerate(syms):
        r = mkt * (0.8 + 0.1 * j) + rng.normal(0.0, 0.01, size=len(idx))
        px = 100.0 * np.exp(np.cumsum(r))
        spot = px * (1.0 - rng.normal(0.0005, 0.0003, size=len(idx)))
        vol = rng.uniform(1000.0, 5000.0, size=len(idx))
        df = pd.DataFrame(
            {
                "open": px * 0.999,
                "high": px * 1.008,
                "low": px * 0.992,
                "close": px,
                "spot_close": spot,
                "vol": vol,
                "qvol": vol * px,
                "taker_buy_base": vol * rng.uniform(0.4, 0.6, size=len(idx)),
                "funding_obs": rng.normal(0.0001, 0.0002, size=len(idx)),
                "funding_next": rng.normal(0.0001, 0.0002, size=len(idx)),
                "basis_bps": ((px / spot) - 1.0) * 1e4,
            },
            index=idx,
        )
        df["fut_ret_next"] = (df["close"].shift(-1) / df["close"] - 1.0).fillna(0.0)
        df["spot_ret_next"] = (df["spot_close"].shift(-1) / df["spot_close"] - 1.0).fillna(0.0)
        aligned[s] = df

    v5_cfg = PortfolioEngineConfig(
        use_eigenfactor_mn=True,
        use_matrix_gp=True,
        use_4h_crowding_gate=True,
        cov_reestimate_bars=3,
    )
    inv = verify_portfolio_prefix_invariance(aligned, idx, config=v5_cfg)
    assert inv["passed"]
    assert inv["max_diff_w_perp"] == 0.0
    assert inv["max_diff_w_carry"] == 0.0

    # Verify 15m Crowding Gate prefix invariance & asymmetric de-risking
    idx15 = pd.date_range("2026-12-01", periods=120, freq="15min", tz="UTC")
    rows = []
    for s in syms:
        oi_u = 5e7 * np.exp(np.cumsum(rng.normal(0.001, 0.01, size=len(idx15))))
        oi_c = oi_u / (100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.005, size=len(idx15)))))
        for t_i, ts in enumerate(idx15):
            rows.append({
                "ts": ts,
                "symbol": s,
                "open_interest_coins": float(oi_c[t_i]),
                "open_interest_usd": float(oi_u[t_i]),
                "top_ls_ratio": float(rng.uniform(0.8, 2.4)),
                "global_ls_ratio": float(rng.uniform(0.7, 2.2)),
                "taker_buy_vol": float(rng.uniform(500.0, 2500.0)),
                "taker_sell_vol": float(rng.uniform(500.0, 2500.0)),
            })
    panel = pd.DataFrame(rows)
    st_base = compute_15m_crowding_state(panel, config=CrowdingGateConfig())

    panel_pert = panel.copy()
    cut_ts = idx15[85]
    m_tail = panel_pert["ts"] >= cut_ts
    panel_pert.loc[m_tail, "open_interest_usd"] *= 4.0
    panel_pert.loc[m_tail, "top_ls_ratio"] *= 2.5
    st_pert = compute_15m_crowding_state(panel_pert, config=CrowdingGateConfig())

    assert np.max(np.abs(st_base["crowd_factor"][:85] - st_pert["crowd_factor"][:85])) == 0.0
    assert np.max(np.abs(st_base["gate_multiplier"][:85] - st_pert["gate_multiplier"][:85])) == 0.0

    # Asymmetric gate shrinks crowded same-direction positions, leaves opposite untouched
    w_raw = np.array([[0.5, -0.5]])
    r_4h = np.array([[0.03, 0.03]])
    doi = np.array([[0.10, 0.10]])
    g_m = np.array([[0.40, 0.40]])
    gated = apply_crowding_tail_gate(w_raw, r_4h, doi, g_m)
    assert np.isclose(gated[0, 0], 0.20)
    assert np.isclose(gated[0, 1], -0.50)
