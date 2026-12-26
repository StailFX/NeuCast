from __future__ import annotations

import numpy as np
import pandas as pd

from app.highfreq.execution_alpha import (
    ExecutionAlphaConfig,
    apply_ridge_integrated_ofi,
    compute_multilevel_ofi_from_l2,
    compute_spot_perp_v3_microstructure,
    fit_ridge_integrated_ofi,
    simulate_conservative_passive_l2_order,
    simulate_rebalance_execution_window,
)


def test_conservative_l2_simulator_never_fills_on_cancellations() -> None:
    # Displayed bid starts at 10.0 BTC; drops to 1.0 BTC via CANCELLATION (agg_sell_vol == 0!)
    n = 10
    bid = np.full(n, 50000.0)
    bid_q = np.array([10.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    ask = np.full(n, 50001.0)
    ask_q = np.full(n, 8.0)
    agg_sell_zero = np.zeros(n)
    agg_buy_zero = np.zeros(n)

    res_cancel = simulate_conservative_passive_l2_order(
        side=1,
        order_qty=2.0,
        submit_idx=0,
        max_wait_steps=8,
        best_bid=bid,
        best_bid_qty=bid_q,
        best_ask=ask,
        best_ask_qty=ask_q,
        agg_sell_vol=agg_sell_zero,
        agg_buy_vol=agg_buy_zero,
        latency_steps=1,
        chi_queue_ahead=1.0,
    )
    # Anti-bias rule: depth drop without aggressive trade prints MUST yield 0.0 fill!
    assert res_cancel["filled_qty"] == 0.0

    # Now 11.5 BTC of real aggressive sell trades execute -> 10.0 queue ahead depleted + 1.5 filled!
    agg_sell_real = np.array([0.0, 0.0, 4.0, 4.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    res_trade = simulate_conservative_passive_l2_order(
        side=1,
        order_qty=2.0,
        submit_idx=0,
        max_wait_steps=8,
        best_bid=bid,
        best_bid_qty=bid_q,
        best_ask=ask,
        best_ask_qty=ask_q,
        agg_sell_vol=agg_sell_real,
        agg_buy_vol=agg_buy_zero,
        latency_steps=1,
        chi_queue_ahead=1.0,
    )
    assert np.isclose(res_trade["filled_qty"], 1.5)
    assert res_trade["fill_price"] == 50000.0


def test_mlofi_ridge_spot_perp_v3_and_cartea_jaimungal_execution() -> None:
    rng = np.random.default_rng(2026)
    # 1. Multi-level OFI extraction & Ridge integration
    rows = []
    for i in range(60):
        b0 = 49000.0 + 0.5 * (i // 5)
        rows.append({
            "ts_epoch_ms": 1_766_700_000_000 + i * 250,
            "bids_price": [b0 - k * 0.5 for k in range(20)],
            "bids_qty": [1.0 + 0.2 * (i % 4) for _ in range(20)],
            "asks_price": [b0 + 0.5 + k * 0.5 for k in range(20)],
            "asks_qty": [1.0 for _ in range(20)],
        })
    ml_df = compute_multilevel_ofi_from_l2(pd.DataFrame(rows), n_levels=20)
    assert len(ml_df) == 15
    ml_cols = [f"mlofi_{k+1}" for k in range(20)]
    mat = ml_df[ml_cols].to_numpy()
    y_ret = (ml_df["midprice"].shift(-1) / ml_df["midprice"] - 1.0).fillna(0.0).to_numpy() * 1e4
    rmod = fit_ridge_integrated_ofi(mat[:10], y_ret[:10], ridge_lambda=50.0)
    ofi_r = apply_ridge_integrated_ofi(mat, rmod)
    assert len(ofi_r) == len(ml_df)

    # 2. Spot-Perp v3 synchronized microstructure & toxicity
    ts = np.arange(1_766_700_000, 1_766_700_120)
    spot = pd.DataFrame({
        "ts_sec": ts,
        "ofi": rng.normal(0.0, 2.0, size=len(ts)),
        "microprice": 49000.0 + np.cumsum(rng.normal(0.0, 1.5, size=len(ts))),
        "spread_bps": np.full(len(ts), 0.5),
    })
    perp = pd.DataFrame({
        "ts_sec": ts,
        "ofi": spot["ofi"] + rng.normal(0.5, 1.0, size=len(ts)),
        "microprice": spot["microprice"] * 1.0003,
        "spread_bps": np.full(len(ts), 0.4),
    })
    v3 = compute_spot_perp_v3_microstructure(spot, perp)
    assert len(v3) == 120
    assert np.all(np.isfinite(v3["toxicity_score"]))

    # 3. Cartea-Jaimungal execution saves Implementation Shortfall vs Immediate Taker
    # and avoids toxic adverse selection vs Blind TWAP!
    k = 15
    # Toxic adverse drop at minute 2 (-12 bps) predicted by negative alpha + high toxicity,
    # allowing alpha-aware BUY controller to veto toxic early fill and buy cheaper afterward!
    mids = np.array([100.0, 100.0, 99.88, 99.86, 99.85, 99.86, 99.87, 99.87, 99.88, 99.88, 99.89, 99.89, 99.90, 99.90, 99.90])
    spr = np.full(k, 1.0)
    depth = np.full(k, 5.0)
    opp_vol = np.full(k, 12.0)  # enough flow to fill resting passive slices
    alpha_bps = np.array([-3.0, -4.0, -0.5, 0.2, 0.4, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0])
    tox = np.array([2.5, 3.0, 0.5, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])

    sim = simulate_rebalance_execution_window(
        side=1,
        parent_qty=10.0,
        minute_mid=mids,
        minute_spread_bps=spr,
        minute_disp_depth=depth,
        minute_opp_agg_vol=opp_vol,
        minute_alpha_bps=alpha_bps,
        minute_toxicity=tox,
        tox_veto_threshold=1.8,
        config=ExecutionAlphaConfig(),
    )
    assert sim["savings_vs_immediate_taker_bps"] > 3.0
    assert sim["savings_vs_blind_twap_bps"] > 0.0
