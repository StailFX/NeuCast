"""Unit & causality tests for portfolio_engine, feature_pipeline_hybrid,
and Garleanu-Pedersen hysteresis execution."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.highfreq.execution_simulator import simulate_hysteresis_positions
from app.highfreq.feature_pipeline_hybrid import (
    HYBRID_BASE_COLUMNS,
    build_hybrid_microstructure_features,
)
from app.highfreq.portfolio_engine import (
    PortfolioEngineConfig,
    circular_block_bootstrap_sharpe,
    compute_portfolio_metrics,
    load_universe_from_json_gz,
    run_multi_sleeve_portfolio,
    verify_portfolio_prefix_invariance,
)


def _synthetic_universe(n_bars: int = 600, n_syms: int = 6, seed: int = 7) -> tuple[dict[str, pd.DataFrame], pd.DatetimeIndex]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01 00:00:00+00:00", periods=n_bars, freq="4h", tz="UTC")
    aligned: dict[str, pd.DataFrame] = {}
    for j in range(n_syms):
        sym = f"COIN{j}USDT"
        drift = 0.0002 * (1 if j % 2 == 0 else -1)
        vol = 0.012 + 0.004 * j
        rets = rng.normal(drift, vol, size=n_bars)
        close = 100.0 * np.cumprod(1.0 + rets)
        open_p = np.concatenate([[100.0], close[:-1]])
        high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.001, 0.01, size=n_bars))
        low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.001, 0.01, size=n_bars))
        spot_close = close * (1.0 - rng.normal(0.0002, 0.0003, size=n_bars))
        # Funding settles every 2 bars (8h)
        is_fund = (np.arange(n_bars) % 2 == 0).astype(float)
        base_f = 0.00015 if j < 3 else -0.00008
        fund_obs = is_fund * (base_f + rng.normal(0.0, 0.00003, size=n_bars))
        fund_next = np.concatenate([fund_obs[1:], [0.0]])
        next_close = np.concatenate([close[1:], [np.nan]])
        next_spot = np.concatenate([spot_close[1:], [np.nan]])
        aligned[sym] = pd.DataFrame({
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "vol": rng.uniform(1e4, 5e4, size=n_bars),
            "spot_close": spot_close,
            "funding_obs": fund_obs,
            "funding_next": fund_next,
            "basis_bps": ((close / spot_close) - 1.0) * 1e4,
            "fut_ret_next": (next_close / close) - 1.0,
            "spot_ret_next": (next_spot / spot_close) - 1.0,
        }, index=idx)
    return aligned, idx


def test_portfolio_prefix_invariance_is_exact_zero() -> None:
    aligned, idx = _synthetic_universe(n_bars=500, n_syms=6)
    audit = verify_portfolio_prefix_invariance(aligned, idx, tail_fraction=0.25)
    assert audit["passed"] is True
    assert audit["max_diff_w_perp"] == 0.0
    assert audit["max_diff_w_carry"] == 0.0


def test_market_neutral_sleeve_is_strictly_dollar_and_beta_neutral() -> None:
    aligned, idx = _synthetic_universe(n_bars=400, n_syms=6)
    res = run_multi_sleeve_portfolio(aligned, idx)
    row_sums = np.abs(np.sum(res["w_mn_aim"], axis=1))
    beta_sums = np.abs(np.sum(res["w_mn_aim"] * res["beta_matrix"], axis=1))
    assert float(np.max(row_sums)) < 1e-11
    assert float(np.max(beta_sums)) < 1e-11


def test_carry_exits_to_cash_when_funding_turns_negative() -> None:
    aligned, idx = _synthetic_universe(n_bars=300, n_syms=4)
    # Force all funding strongly negative in second half
    for df in aligned.values():
        df.iloc[150:, df.columns.get_loc("funding_obs")] = -0.0005
    res = run_multi_sleeve_portfolio(aligned, idx)
    # After funding turns strongly negative, emergency exit clears carry positions
    assert float(np.max(res["w_carry"][200:])) == 0.0


def test_v3_idle_carry_redeployment_increases_active_exposure_when_carry_empty() -> None:
    aligned, idx = _synthetic_universe(n_bars=300, n_syms=6)
    for df in aligned.values():
        df["funding_obs"] = -0.0005  # Carry stays 100% in cash
    r_fixed = run_multi_sleeve_portfolio(
        aligned, idx, config=PortfolioEngineConfig(redeploy_idle_carry=False, portfolio_vol_cap=None),
    )
    r_redep = run_multi_sleeve_portfolio(
        aligned, idx, config=PortfolioEngineConfig(redeploy_idle_carry=True, portfolio_vol_cap=None),
    )
    assert float(np.max(r_redep["w_carry"])) == 0.0
    # Redeploying idle 25% carry lifts MN+CTA weight from 0.75 to 1.00 -> strictly larger active perp gross
    assert float(np.mean(r_redep["gross_perp_leverage"][100:])) > float(np.mean(r_fixed["gross_perp_leverage"][100:])) * 1.15


def test_v3_residual_momentum_preserves_exact_causality_and_beta_neutrality() -> None:
    aligned, idx = _synthetic_universe(n_bars=450, n_syms=6)
    cfg_v4 = PortfolioEngineConfig(use_residual_momentum=True, redeploy_idle_carry=True, portfolio_vol_cap=0.12)
    audit = verify_portfolio_prefix_invariance(aligned, idx, config=cfg_v4, tail_fraction=0.25)
    assert audit["passed"] is True
    assert audit["max_diff_w_perp"] == 0.0
    assert audit["max_diff_w_carry"] == 0.0
    r_v4 = run_multi_sleeve_portfolio(aligned, idx, config=cfg_v4)
    r_v2 = run_multi_sleeve_portfolio(
        aligned,
        idx,
        config=PortfolioEngineConfig(
            use_residual_momentum=False,
            redeploy_idle_carry=False,
            normalize_funding_carry_daily=False,
            portfolio_vol_cap=None,
        ),
    )
    assert float(np.max(np.abs(np.sum(r_v4["w_mn_aim"] * r_v4["beta_matrix"], axis=1)))) < 1e-11
    assert float(np.max(np.abs(r_v4["w_mn_aim"] - r_v2["w_mn_aim"]))) > 1e-3


def test_v4_causal_vol_cap_throttles_leverage_under_high_vol() -> None:
    aligned, idx = _synthetic_universe(n_bars=350, n_syms=6, seed=31)
    r_uncapped = run_multi_sleeve_portfolio(aligned, idx, config=PortfolioEngineConfig(portfolio_vol_cap=None))
    r_capped = run_multi_sleeve_portfolio(aligned, idx, config=PortfolioEngineConfig(portfolio_vol_cap=0.06))
    # Tight 6% vol ceiling must strictly throttle perpetual gross leverage vs uncapped book
    assert float(np.mean(r_capped["gross_perp_leverage"][120:])) < float(np.mean(r_uncapped["gross_perp_leverage"][120:]))
    # Prefix invariance stays bit-exact 0.0 even under aggressive vol cap
    audit = verify_portfolio_prefix_invariance(
        aligned, idx, config=PortfolioEngineConfig(portfolio_vol_cap=0.06), tail_fraction=0.25,
    )
    assert audit["passed"] is True
    assert audit["max_diff_w_perp"] == 0.0


def test_higher_fees_monotonically_reduce_net_return() -> None:
    aligned, idx = _synthetic_universe(n_bars=450, n_syms=6)
    r_low = run_multi_sleeve_portfolio(
        aligned, idx, config=PortfolioEngineConfig(futures_fee_bps_per_side=2.0, carry_two_leg_fee_bps_per_side=4.0),
    )
    r_mid = run_multi_sleeve_portfolio(
        aligned, idx, config=PortfolioEngineConfig(futures_fee_bps_per_side=5.0, carry_two_leg_fee_bps_per_side=12.5),
    )
    r_hi = run_multi_sleeve_portfolio(
        aligned, idx, config=PortfolioEngineConfig(futures_fee_bps_per_side=15.0, carry_two_leg_fee_bps_per_side=25.0),
    )
    assert float(np.sum(r_low["net_returns"])) > float(np.sum(r_mid["net_returns"])) > float(np.sum(r_hi["net_returns"]))


def test_extra_lag_bars_shifts_weights_strictly_forward() -> None:
    aligned, idx = _synthetic_universe(n_bars=300, n_syms=4)
    r0 = run_multi_sleeve_portfolio(aligned, idx, config=PortfolioEngineConfig(extra_lag_bars=0))
    r1 = run_multi_sleeve_portfolio(aligned, idx, config=PortfolioEngineConfig(extra_lag_bars=1))
    assert np.allclose(r1["w_perp"][0], 0.0)
    assert np.allclose(r1["w_perp"][1:], r0["w_perp"][:-1])
    assert np.allclose(r1["w_carry"][1:], r0["w_carry"][:-1])


def test_block_bootstrap_and_metrics_contracts() -> None:
    rng = np.random.default_rng(99)
    pos_rets = rng.normal(0.0008, 0.004, size=1000)
    idx = pd.date_range("2025-01-01", periods=1000, freq="4h", tz="UTC")
    st = compute_portfolio_metrics(pos_rets, np.full(1000, 0.05), gross_rets=pos_rets + 0.00005, idx=idx)
    assert st["sharpe"] > 2.0
    assert st["max_drawdown_pct"] <= 0.0
    assert 0.0 <= st["win_months_pct"] <= 100.0
    boot = circular_block_bootstrap_sharpe(pos_rets, block_len=24, n_resamples=400, seed=1)
    assert boot["ci_low"] < boot["point"] < boot["ci_high"]
    assert boot["p_value_one_sided"] < 0.05


def test_load_universe_from_json_gz_roundtrip(tmp_path: Path) -> None:
    base_ms = int(pd.Timestamp("2025-01-01 00:00:00+00:00").value // 10**6)
    step_ms = 4 * 3600 * 1000
    payload = {"symbols": {}}
    for sym in ("BTCUSDT", "ETHUSDT"):
        fut = [[base_ms + i * step_ms, 100 + i, 101 + i, 99 + i, 100.5 + i, 1000.0, 1e5, 500, 520.0] for i in range(20)]
        spot = [[base_ms + i * step_ms, 100.4 + i, 9e4] for i in range(20)]
        fund = [[base_ms + i * step_ms, 0.0001] for i in range(0, 20, 2)]
        payload["symbols"][sym] = {"fut_4h": fut, "spot_4h": spot, "funding": fund}
    fp = tmp_path / "u.json.gz"
    with gzip.open(fp, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    aligned, idx, sha = load_universe_from_json_gz(fp)
    assert len(sha) == 64
    assert len(idx) == 20
    assert set(aligned.keys()) == {"BTCUSDT", "ETHUSDT"}
    # Funding at bar 0 (00:00) is observed at bar 0; bar 1 (04:00->08:00) settles funding_next from 08:00
    assert aligned["BTCUSDT"]["funding_obs"].iloc[0] == pytest.approx(0.0001)
    assert aligned["BTCUSDT"]["funding_next"].iloc[1] == pytest.approx(0.0001)


def _synthetic_bars(n: int = 120, sym: str = "ETHUSDT", seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-12-10 00:00:00+00:00", periods=n, freq="1min", tz="UTC")
    close = 3000.0 * np.cumprod(1.0 + rng.normal(0.0, 0.0005, size=n))
    open_p = np.concatenate([[3000.0], close[:-1]])
    return pd.DataFrame({
        "symbol": sym,
        "minute": idx,
        "microprice_open": open_p,
        "microprice_high": np.maximum(open_p, close) * 1.0003,
        "microprice_low": np.minimum(open_p, close) * 0.9997,
        "microprice_close": close,
        "ofi_sum": rng.normal(0.0, 10.0, size=n),
        "ofi_mean": rng.normal(0.0, 0.2, size=n),
        "depth_imb_last": rng.uniform(-1.0, 1.0, size=n),
        "depth_imb_mean": rng.uniform(-1.0, 1.0, size=n),
        "trade_imb_sum": rng.normal(0.0, 5.0, size=n),
        "trade_imb_abs_sum": rng.uniform(1.0, 20.0, size=n),
        "spread_bps_mean": rng.uniform(0.05, 0.5, size=n),
        "n_updates_sum": rng.integers(50, 600, size=n),
    })


def test_hybrid_feature_pipeline_prefix_invariance() -> None:
    eth = _synthetic_bars(120, sym="ETHUSDT", seed=1)
    btc = _synthetic_bars(120, sym="BTCUSDT", seed=2)
    f_base = build_hybrid_microstructure_features(eth, peer_bars={"BTCUSDT": btc})
    assert list(f_base.columns[: len(HYBRID_BASE_COLUMNS)]) == HYBRID_BASE_COLUMNS
    assert "btc_ret1" in f_base.columns

    # Mutate last 30 bars on BOTH target and peer -> prefix [:90] must be bit-identical
    eth_p = eth.copy()
    btc_p = btc.copy()
    eth_p.iloc[90:, eth_p.columns.get_loc("microprice_close")] *= 1.5
    eth_p.iloc[90:, eth_p.columns.get_loc("ofi_sum")] += 999.0
    btc_p.iloc[90:, btc_p.columns.get_loc("microprice_close")] *= 0.6
    f_pert = build_hybrid_microstructure_features(eth_p, peer_bars={"BTCUSDT": btc_p})
    diff = float(np.max(np.abs(f_base.iloc[:90].to_numpy() - f_pert.iloc[:90].to_numpy())))
    assert diff == 0.0


def test_hysteresis_simulator_slashes_turnover_on_persistent_signal() -> None:
    # 10 consecutive bullish bars -> hysteresis opens ONCE (turnover=1.0) instead of 10 round-trips (20.0)!
    proba = [0.62] * 10
    rets = [4.0] * 10  # +4 bps/bar
    res = simulate_hysteresis_positions(
        proba, rets, bar_minutes=1, enter_threshold=0.56, exit_threshold=0.48, fee_bps_per_side=2.0,
    )
    assert res["n_entries"] == 1
    assert res["turnover_units"] == pytest.approx(1.0)
    # Gross = 40 bps = $4.00 on $1000 notional; Fee = 1 entry * 2 bps = $0.20 -> Net = $3.80
    assert res["gross_pnl_usd"] == pytest.approx(4.0)
    assert res["fees_usd"] == pytest.approx(0.2)
    assert res["net_pnl_usd"] == pytest.approx(3.8)


def test_hysteresis_respects_long_flat_and_validates_thresholds() -> None:
    res = simulate_hysteresis_positions(
        [0.30, 0.35, 0.40], [-10.0, -10.0, -10.0], allow_short=False,
    )
    assert res["n_entries"] == 0
    assert res["net_pnl_usd"] == 0.0
    assert math.isnan(res["sharpe_periodic_annualised"])

    with pytest.raises(ValueError, match="exit_threshold"):
        simulate_hysteresis_positions([0.6], [1.0], enter_threshold=0.55, exit_threshold=0.60)
