from __future__ import annotations

import numpy as np

from app.highfreq.adaptive_conformal import (
    AdaptiveConformalConfig,
    run_online_conformal,
    verify_conformal_prefix_invariance,
)
from app.highfreq.econometric_tests import (
    christoffersen_cc_test,
    cscv_probability_of_backtest_overfitting,
    deflated_sharpe_ratio,
    giacomini_white_cpa_test,
    kupiec_pof_test,
    pesaran_timmermann_test,
    whites_reality_check_and_romano_wolf,
)


def test_vol_norm_nexcp_aci_recovers_90pct_coverage_under_vol_explosion() -> None:
    rng = np.random.default_rng(2026)
    # Validation regime: low volatility (sigma = 0.01)
    val_y_pred = np.zeros(120)
    val_y_true = rng.normal(0.0, 0.01, size=120)

    # OOS Holdout regime: 3.5x volatility jump + regime shift (like SLV / USO!)
    n_oos = 400
    oos_pred = np.zeros(n_oos)
    sig_regime = np.where(np.arange(n_oos) < 150, 0.025, 0.045)
    oos_true = rng.normal(0.0, sig_regime)

    # Static split conformal collapses under 3.5x volatility shift
    q90_static = float(np.quantile(np.abs(val_y_true - val_y_pred), 0.90))
    static_cov = float(np.mean(np.abs(oos_true - oos_pred) <= q90_static) * 100.0)
    assert static_cov < 60.0

    # Vol-Normalized NexCP + ACI adapts causally back to ~90% without retraining!
    cfg = AdaptiveConformalConfig(
        alpha_target=0.10,
        gamma=0.005,
        vol_halflife=20.0,
        ew_halflife=63.0,
        horizon_bars=1,
    )
    res = run_online_conformal(
        oos_true, oos_pred, val_y_true=val_y_true, val_y_pred=val_y_pred, config=cfg,
    )
    assert 86.0 <= res["coverage_pct"] <= 94.0
    assert not res["christoffersen"]["reject_5pct"]

    # Prefix invariance MUST be bit-exact (0.0) for both h=1 and overlapping h=6
    inv_h1 = verify_conformal_prefix_invariance(
        oos_true, oos_pred, val_y_true=val_y_true, val_y_pred=val_y_pred, config=cfg,
    )
    assert inv_h1["passed"]
    assert inv_h1["max_diff_lower"] == 0.0
    assert inv_h1["max_diff_upper"] == 0.0

    cfg_h6 = AdaptiveConformalConfig(alpha_target=0.10, gamma=0.005, horizon_bars=6)
    inv_h6 = verify_conformal_prefix_invariance(
        oos_true, oos_pred, val_y_true=val_y_true, val_y_pred=val_y_pred, config=cfg_h6,
    )
    assert inv_h6["passed"]


def test_econometric_defense_battery_statistical_properties() -> None:
    rng = np.random.default_rng(7)
    # 1. Strong genuine alpha passes Deflated Sharpe Ratio (> 0.95) even after 15 trials
    strong_rets = rng.normal(0.0009, 0.007, size=2190)
    dsr_good = deflated_sharpe_ratio(strong_rets, n_trials=15, bars_per_year=2190.0)
    assert dsr_good["sharpe_ann"] > 3.0
    assert dsr_good["dsr_probability"] > 0.95

    # Pure noise fails DSR under multiple trials
    noise_rets = rng.normal(0.0, 0.01, size=500)
    dsr_noise = deflated_sharpe_ratio(noise_rets, n_trials=30, bars_per_year=2190.0)
    assert dsr_noise["dsr_probability"] < 0.50

    # 2. CSCV / PBO detects pure noise overfitting (~0.50) vs genuine signal (< 0.15)
    pure_noise_mat = rng.normal(0.0, 0.01, size=(600, 8))
    pbo_noise = cscv_probability_of_backtest_overfitting(pure_noise_mat, n_slices=6)
    assert 0.20 <= pbo_noise["pbo"] <= 0.85

    genuine_mat = np.column_stack([
        rng.normal(0.0005 * (m + 1), 0.008, size=600) for m in range(6)
    ])
    pbo_gen = cscv_probability_of_backtest_overfitting(genuine_mat, n_slices=6)
    assert pbo_gen["pbo"] < 0.15

    # 3. White's Reality Check + Romano-Wolf StepM rejects null on true positive model
    diff_mat = np.column_stack([
        rng.normal(0.0012, 0.008, size=600),
        rng.normal(0.0, 0.008, size=600),
        rng.normal(-0.0003, 0.008, size=600),
    ])
    rc = whites_reality_check_and_romano_wolf(diff_mat, block_len=12, n_boot=500, seed=42)
    assert rc["white_rc_pvalue"] < 0.05
    assert rc["romano_wolf_pvalues"][0] < 0.05
    assert rc["romano_wolf_pvalues"][1] > 0.10

    # 4. Giacomini-White CPA & Pesaran-Timmermann directional test
    y_true = rng.normal(0.0, 1.0, size=300)
    y_pred_good = 0.45 * y_true + rng.normal(0.0, 0.8, size=300)
    y_pred_bad = rng.normal(0.0, 1.0, size=300)

    pt = pesaran_timmermann_test(y_true, y_pred_good)
    assert pt["pt_stat"] > 2.5
    assert pt["p_value_one_sided"] < 0.01

    gw = giacomini_white_cpa_test(
        (y_true - y_pred_good) ** 2,
        (y_true - y_pred_bad) ** 2,
        hac_lags=1,
    )
    assert gw["a_better_than_b"]
    assert gw["p_value"] < 0.05

    # 5. Kupiec POF & Christoffersen clustered violations detection
    unclustered = np.zeros(200, dtype=int)
    unclustered[::10] = 1  # exact 10% unclustered
    k_ok = kupiec_pof_test(unclustered, alpha=0.10)
    assert not k_ok["reject_5pct"]
    assert k_ok["empirical_coverage_pct"] == 90.0

    clustered = np.zeros(200, dtype=int)
    clustered[:20] = 1  # 20 consecutive misses = severe clustering!
    cc_bad = christoffersen_cc_test(clustered, alpha=0.10)
    assert not cc_bad["reject_5pct"]  # marginal rate is 10%
    assert cc_bad["reject_cc_5pct"]   # conditional coverage strongly rejected!
