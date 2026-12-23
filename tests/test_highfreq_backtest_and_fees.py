"""TDD regression suite for NC-009A (F10 + F11 + F16):
- F11: unified versioned FeePolicy across fee_policy, paper_trader, fee_tiers,
       backtest, and execution_simulator.
- F10: causal post-latency execution simulator (frictionless_reference vs
       realistic_taker vs conservative_maker; depth walking, lot/notional
       constraints, partial fills, no time travel, spot long/flat vs synthetic
       long/short, no touch=fill, no overlapping positions, no fabricated exit).
- F16: periodic portfolio equity Sharpe including inactive periods,
       capital-anchored max drawdown, turnover, and overlap accounting.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from app.highfreq.backtest import (
    FeeModel,
    StrategyConfig,
    build_trade_ledger,
    run_backtest,
    simulate,
)
from app.highfreq.fee_tiers import FEE_TIERS
from app.highfreq.paper_trader import PaperTraderConfig


# ────────────────────────────────────────────────────────────────────────────
# F11: Unified versioned FeePolicy
# ────────────────────────────────────────────────────────────────────────────


def test_f11_fee_policy_registry_version_and_validation():
    from app.highfreq.fee_policy import (
        FEE_POLICIES,
        FEE_POLICY_VERSION,
        FeePolicy,
        default_fee_policy,
    )

    assert isinstance(FEE_POLICY_VERSION, str) and len(FEE_POLICY_VERSION) > 0
    spot = default_fee_policy("spot")
    fut = default_fee_policy("futures")
    free = FEE_POLICIES["frictionless_reference"]

    assert spot.policy_id == "binance_spot_retail_bnb"
    assert spot.maker_fee_bps == pytest.approx(7.5)
    assert spot.taker_fee_bps == pytest.approx(7.5)
    assert spot.is_historical_assumption is True
    assert spot.version == FEE_POLICY_VERSION

    assert fut.policy_id == "binance_futures_standard"
    assert fut.maker_fee_bps == pytest.approx(2.0)
    assert fut.taker_fee_bps == pytest.approx(5.0)

    assert free.maker_fee_bps == 0.0
    assert free.taker_fee_bps == 0.0

    with pytest.raises(ValueError, match="venue"):
        default_fee_policy("margin")
    with pytest.raises(ValueError, match="maker_fee_bps"):
        FeePolicy("bad", "spot", float("nan"), 10.0)
    with pytest.raises(ValueError, match="taker_fee_bps"):
        FeePolicy("bad", "spot", 1.0, True)  # type: ignore[arg-type]


def test_f11_fee_policy_synced_across_paper_trader_fee_tiers_and_backtest():
    from app.highfreq.fee_policy import FEE_POLICIES, default_fee_policy

    spot_policy = default_fee_policy("spot")
    fut_policy = default_fee_policy("futures")

    pt_spot = PaperTraderConfig(venue="spot")
    pt_fut = PaperTraderConfig(venue="futures")
    pt_vip5 = PaperTraderConfig(venue="spot", fee_policy_id="binance_spot_vip5")

    assert pt_spot.maker_fee_bps_per_side == pytest.approx(spot_policy.maker_fee_bps)
    assert pt_fut.maker_fee_bps_per_side == pytest.approx(fut_policy.maker_fee_bps)
    assert pt_vip5.maker_fee_bps_per_side == pytest.approx(
        FEE_POLICIES["binance_spot_vip5"].maker_fee_bps,
    )
    assert pt_spot.fee_policy().policy_id == spot_policy.policy_id
    assert pt_fut.fee_policy().policy_id == fut_policy.policy_id

    # Explicit 7.5 override must NOT be clobbered on futures or VIP policies.
    pt_fut_custom = PaperTraderConfig(venue="futures", maker_fee_bps_per_side=7.5)
    assert pt_fut_custom.maker_fee_bps_per_side == pytest.approx(7.5)
    assert pt_fut_custom.fee_policy().policy_id == "custom_futures"
    pt_vip5_custom = PaperTraderConfig(
        venue="spot", fee_policy_id="binance_spot_vip5", maker_fee_bps_per_side=7.5,
    )
    assert pt_vip5_custom.maker_fee_bps_per_side == pytest.approx(7.5)
    assert pt_vip5_custom.fee_policy().policy_id == "binance_spot_vip5_override"

    assert FEE_TIERS["retail"] == pytest.approx(FEE_POLICIES["binance_spot_retail_bnb"].maker_fee_bps)
    assert FEE_TIERS["vip5"] == pytest.approx(FEE_POLICIES["binance_spot_vip5"].maker_fee_bps)
    assert FEE_TIERS["vip9"] == pytest.approx(FEE_POLICIES["binance_spot_vip9"].maker_fee_bps)
    assert FEE_TIERS["mm_rebate"] == pytest.approx(FEE_POLICIES["binance_spot_mm_rebate"].maker_fee_bps)

    bt_model = FeeModel.from_policy(spot_policy)
    assert bt_model.maker_fee_bps == pytest.approx(7.5)
    assert bt_model.taker_fee_bps == pytest.approx(7.5)
    assert bt_model.roundtrip_bps(0.0) == pytest.approx(15.0)
    assert bt_model.roundtrip_bps(1.0) == pytest.approx(15.0)


# ────────────────────────────────────────────────────────────────────────────
# F10: Causal Execution Simulator
# ────────────────────────────────────────────────────────────────────────────


def _quote_row(
    ts_str: str,
    *,
    bids: list[tuple[float, float]],
    asks: list[tuple[float, float]],
    symbol: str = "BTCUSDT",
    microprice: float | None = None,
) -> dict:
    bp = [float(p) for p, _ in bids]
    bq = [float(q) for _, q in bids]
    ap = [float(p) for p, _ in asks]
    aq = [float(q) for _, q in asks]
    mp = microprice if microprice is not None else 0.5 * (bp[0] + ap[0])
    return {
        "ts": pd.Timestamp(ts_str, tz="UTC"),
        "symbol": symbol,
        "bid_price": bp[0],
        "bid_qty": bq[0],
        "ask_price": ap[0],
        "ask_qty": aq[0],
        "bids_price": bp,
        "bids_qty": bq,
        "asks_price": ap,
        "asks_qty": aq,
        "microprice": float(mp),
    }


def test_f10_simulator_enforces_post_latency_quotes_and_walks_depth():
    """Entry must NEVER use pre-latency quote (decision_ts + 100ms < 250ms);
    realistic_taker walks multi-level asks/bids and accounts for spread once."""
    from app.highfreq.execution_simulator import (
        ExecutionConfig,
        simulate_execution,
    )
    from app.highfreq.fee_policy import FEE_POLICIES

    signals = pd.DataFrame([
        {
            "decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"),
            "proba": 0.85,
        },
    ])
    quotes = pd.DataFrame([
        # Pre-latency quote with tempting fake cheap ask 50.0 -> MUST NOT BE USED!
        _quote_row(
            "2026-05-01T00:01:00.100Z",
            bids=[(49.90, 20.0)],
            asks=[(50.00, 20.0)],
        ),
        # First eligible post-latency entry quote (>= 00:01:00.250Z):
        # 5 units @ 100.10 + 5 units @ 100.30 -> VWAP = 100.20 for qty=10.0.
        _quote_row(
            "2026-05-01T00:01:00.300Z",
            bids=[(99.90, 10.0)],
            asks=[(100.10, 5.0), (100.30, 10.0)],
        ),
        # Exit decision is entry_fill_ts (00:01:00.300Z) + 60s = 00:02:00.300Z
        # Exit eligible is +250ms = 00:02:00.550Z.
        # Pre-exit-latency quote with fake high bid 200.0 -> MUST NOT BE USED!
        _quote_row(
            "2026-05-01T00:02:00.400Z",
            bids=[(200.00, 20.0)],
            asks=[(200.10, 20.0)],
        ),
        # First eligible exit quote:
        _quote_row(
            "2026-05-01T00:02:00.600Z",
            bids=[(101.20, 15.0)],
            asks=[(101.40, 15.0)],
        ),
    ])

    cfg = ExecutionConfig(
        mode="realistic_taker",
        position_mode="spot_long_flat",
        fee_policy=FEE_POLICIES["binance_spot_standard"],  # 10 bps taker
        initial_capital_usd=10_000.0,
        notional_per_trade_usd=1001.0,  # 1001.0 / 100.10 = 10.0 units requested
        confidence_threshold=0.55,
        horizon_seconds=60,
        decision_latency_ms=250,
        qty_step=0.01,
    )
    report, ledger = simulate_execution(signals, quotes, config=cfg)

    assert report.n_trades == 1
    row = ledger.iloc[0]
    assert row["order_eligible_ts"] == pd.Timestamp("2026-05-01T00:01:00.250Z")
    assert row["entry_fill_ts"] == pd.Timestamp("2026-05-01T00:01:00.300Z")
    assert row["exit_order_eligible_ts"] == pd.Timestamp("2026-05-01T00:02:00.550Z")
    assert row["exit_fill_ts"] == pd.Timestamp("2026-05-01T00:02:00.600Z")
    assert row["filled_qty"] == pytest.approx(10.0)
    assert row["entry_fill_price"] == pytest.approx(100.20)  # walked both ask levels!
    assert row["exit_fill_price"] == pytest.approx(101.20)   # sold at eligible bid!
    # Gross = 10 * (101.20 - 100.20) = $10.00
    # Fees = 10 bps * (1002.0 + 1012.0) = $2.014
    assert row["gross_pnl_usd"] == pytest.approx(10.0)
    assert row["fees_usd"] == pytest.approx((1002.0 + 1012.0) * 10.0 / 1e4)
    assert row["net_pnl_usd"] == pytest.approx(10.0 - (1002.0 + 1012.0) * 10.0 / 1e4)
    assert report.final_capital_usd == pytest.approx(
        cfg.initial_capital_usd + float(ledger["net_pnl_usd"].sum()),
    )


def test_f10_simulator_partial_fills_and_min_size_constraints():
    from app.highfreq.execution_simulator import (
        ExecutionConfig,
        simulate_execution,
    )
    from app.highfreq.fee_policy import FEE_POLICIES

    signals = pd.DataFrame([
        {"decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"), "proba": 0.85},
    ])
    quotes = pd.DataFrame([
        # Only 3.0 units of ask depth available, while $1000 requests 10.0 units.
        _quote_row("2026-05-01T00:01:00.300Z", bids=[(99.9, 10.0)], asks=[(100.0, 3.0)]),
        _quote_row("2026-05-01T00:02:00.600Z", bids=[(101.0, 10.0)], asks=[(101.1, 10.0)]),
    ])

    # Partial fills enabled -> fills 3.0 units.
    cfg_partial = ExecutionConfig(
        mode="realistic_taker",
        fee_policy=FEE_POLICIES["frictionless_reference"],
        notional_per_trade_usd=1000.0,
        decision_latency_ms=250,
        qty_step=0.1,
        allow_partial_fills=True,
    )
    rep_p, led_p = simulate_execution(signals, quotes, config=cfg_partial)
    assert rep_p.n_trades == 1
    assert rep_p.n_partial_fills == 1
    assert led_p.iloc[0]["filled_qty"] == pytest.approx(3.0)
    assert led_p.iloc[0]["fill_ratio"] == pytest.approx(0.3)

    # Partial fills disabled -> rejected due to insufficient liquidity.
    cfg_fok = ExecutionConfig(
        mode="realistic_taker",
        fee_policy=FEE_POLICIES["frictionless_reference"],
        notional_per_trade_usd=1000.0,
        decision_latency_ms=250,
        qty_step=0.1,
        allow_partial_fills=False,
    )
    rep_fok, led_fok = simulate_execution(signals, quotes, config=cfg_fok)
    assert rep_fok.n_trades == 0
    assert rep_fok.n_rejected_insufficient_liquidity == 1
    assert led_fok.empty

    # Below min_notional_usd -> rejected.
    cfg_tiny = ExecutionConfig(
        mode="realistic_taker",
        fee_policy=FEE_POLICIES["frictionless_reference"],
        notional_per_trade_usd=5.0,
        min_notional_usd=10.0,
        decision_latency_ms=250,
    )
    rep_tiny, _ = simulate_execution(signals, quotes, config=cfg_tiny)
    assert rep_tiny.n_trades == 0
    assert rep_tiny.n_rejected_min_size == 1


def test_f10_spot_long_flat_vs_synthetic_long_short():
    from app.highfreq.execution_simulator import (
        ExecutionConfig,
        simulate_execution,
    )
    from app.highfreq.fee_policy import FEE_POLICIES

    signals = pd.DataFrame([
        {"decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"), "proba": 0.15},  # bearish
    ])
    quotes = pd.DataFrame([
        _quote_row("2026-05-01T00:01:00.300Z", bids=[(100.0, 20.0)], asks=[(100.1, 20.0)]),
        _quote_row("2026-05-01T00:02:00.600Z", bids=[(99.0, 20.0)], asks=[(99.1, 20.0)]),
    ])

    cfg_spot = ExecutionConfig(
        mode="realistic_taker",
        position_mode="spot_long_flat",
        fee_policy=FEE_POLICIES["frictionless_reference"],
        notional_per_trade_usd=1000.0,
        decision_latency_ms=250,
    )
    rep_spot, _ = simulate_execution(signals, quotes, config=cfg_spot)
    assert rep_spot.n_trades == 0
    assert rep_spot.n_skipped_short_disallowed == 1
    assert rep_spot.is_synthetic_shorting is False

    cfg_synth = ExecutionConfig(
        mode="realistic_taker",
        position_mode="synthetic_long_short",
        fee_policy=FEE_POLICIES["frictionless_reference"],
        notional_per_trade_usd=1000.0,
        decision_latency_ms=250,
    )
    rep_synth, led_synth = simulate_execution(signals, quotes, config=cfg_synth)
    assert rep_synth.n_trades == 1
    assert rep_synth.is_synthetic_shorting is True
    # Short sells bid (100.0) and buys back ask (99.1) -> gross +0.9 per unit * 10 = +$9.0.
    assert led_synth.iloc[0]["direction"] == -1
    assert led_synth.iloc[0]["entry_fill_price"] == pytest.approx(100.0)
    assert led_synth.iloc[0]["exit_fill_price"] == pytest.approx(99.1)
    assert led_synth.iloc[0]["gross_pnl_usd"] == pytest.approx(9.0)


def test_f10_conservative_maker_requires_strict_trade_through_not_touch():
    from app.highfreq.execution_simulator import (
        ExecutionConfig,
        simulate_execution,
    )
    from app.highfreq.fee_policy import FEE_POLICIES

    signals = pd.DataFrame([
        {"decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"), "proba": 0.85},
    ])
    # Touch only: resting buy at bid=100.00; later ask touches 100.00 (NOT < 100.00).
    quotes_touch_only = pd.DataFrame([
        _quote_row("2026-05-01T00:01:00.300Z", bids=[(100.00, 10.0)], asks=[(100.10, 10.0)]),
        _quote_row("2026-05-01T00:01:05.000Z", bids=[(99.90, 10.0)], asks=[(100.00, 10.0)]),
        _quote_row("2026-05-01T00:02:05.500Z", bids=[(101.00, 10.0)], asks=[(101.10, 10.0)]),
    ])
    cfg = ExecutionConfig(
        mode="conservative_maker",
        fee_policy=FEE_POLICIES["binance_spot_vip5"],  # maker 1 bp, taker 3 bp
        notional_per_trade_usd=1000.0,
        decision_latency_ms=250,
        maker_timeout_ms=15_000,
    )
    rep_touch, _ = simulate_execution(signals, quotes_touch_only, config=cfg)
    assert rep_touch.n_trades == 0
    assert rep_touch.n_unfilled_maker == 1
    assert rep_touch.maker_queue_caveat != ""

    # Strict trade-through: ask drops to 99.95 < limit 100.00 -> fills at limit 100.00!
    quotes_through = pd.DataFrame([
        _quote_row("2026-05-01T00:01:00.300Z", bids=[(100.00, 10.0)], asks=[(100.10, 10.0)]),
        _quote_row("2026-05-01T00:01:05.000Z", bids=[(99.90, 10.0)], asks=[(99.95, 10.0)]),
        _quote_row("2026-05-01T00:02:05.500Z", bids=[(101.00, 10.0)], asks=[(101.10, 10.0)]),
    ])
    rep_fill, led_fill = simulate_execution(signals, quotes_through, config=cfg)
    assert rep_fill.n_trades == 1
    assert led_fill.iloc[0]["entry_fill_price"] == pytest.approx(100.00)
    assert led_fill.iloc[0]["entry_role"] == "maker"
    assert led_fill.iloc[0]["entry_fee_bps"] == pytest.approx(1.0)


def test_f10_no_overlapping_positions_no_fabricated_exit_and_deterministic_comparison():
    from app.highfreq.execution_simulator import (
        ExecutionConfig,
        compare_execution_scenarios,
        simulate_execution,
    )
    from app.highfreq.fee_policy import FEE_POLICIES

    # Signal 1 at 00:01 (holds 60s), Signal 2 at 00:01:30 (overlaps -> skipped),
    # Signal 3 at 00:05 (after quote stream ends -> unclosed, NOT fabricated!).
    signals = pd.DataFrame([
        {"decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"), "proba": 0.85},
        {"decision_ts": pd.Timestamp("2026-05-01T00:01:30Z"), "proba": 0.90},
        {"decision_ts": pd.Timestamp("2026-05-01T00:05:00Z"), "proba": 0.85},
    ])
    quotes = pd.DataFrame([
        _quote_row("2026-05-01T00:01:00.300Z", bids=[(100.0, 20.0)], asks=[(100.2, 20.0)]),
        _quote_row("2026-05-01T00:01:30.300Z", bids=[(100.1, 20.0)], asks=[(100.3, 20.0)]),
        _quote_row("2026-05-01T00:02:00.600Z", bids=[(100.5, 20.0)], asks=[(100.7, 20.0)]),
        # Entry exists for signal 3 at 00:05:00.300, but NO quote at/after 00:06:00.550!
        _quote_row("2026-05-01T00:05:00.300Z", bids=[(100.5, 20.0)], asks=[(100.7, 20.0)]),
    ])
    cfg = ExecutionConfig(
        mode="realistic_taker",
        fee_policy=FEE_POLICIES["binance_spot_retail_bnb"],
        notional_per_trade_usd=1000.0,
        horizon_seconds=60,
        decision_latency_ms=250,
    )
    rep1, led1 = simulate_execution(signals, quotes, config=cfg)
    rep2, led2 = simulate_execution(signals, quotes, config=cfg)
    assert rep1.n_trades == 1
    assert rep1.n_skipped_position_open == 1
    assert rep1.n_unclosed_positions == 1
    assert rep1.to_dict() == rep2.to_dict()
    pd.testing.assert_frame_equal(led1, led2)

    # Scenario comparison: frictionless beats realistic_taker on identical stream.
    cmp = compare_execution_scenarios(
        signals.iloc[:1],
        quotes.iloc[:3],
        fee_policy=FEE_POLICIES["binance_spot_retail_bnb"],
        notional_per_trade_usd=1000.0,
        decision_latency_ms=250,
    )
    assert set(cmp.keys()) == {
        "frictionless_reference",
        "realistic_taker",
        "conservative_maker",
    }
    assert cmp["frictionless_reference"]["net_pnl_usd"] > cmp["realistic_taker"]["net_pnl_usd"]


def test_f10_simulator_rejects_crossed_or_nonpositive_quotes():
    from app.highfreq.execution_simulator import (
        ExecutionConfig,
        simulate_execution,
    )

    signals = pd.DataFrame([
        {"decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"), "proba": 0.85},
    ])
    crossed = pd.DataFrame([
        _quote_row("2026-05-01T00:01:00.300Z", bids=[(101.0, 5.0)], asks=[(100.0, 5.0)]),
    ])
    with pytest.raises(ValueError, match="crossed|invalid"):
        simulate_execution(signals, crossed, config=ExecutionConfig())


# ────────────────────────────────────────────────────────────────────────────
# F16: Periodic Sharpe, Capital-Anchored Drawdown, Turnover & Overlap
# ────────────────────────────────────────────────────────────────────────────


def test_f16_periodic_sharpe_penalizes_inactivity_and_anchors_drawdown_to_capital():
    """1000-minute timeline with only 10 active trades: active-only Sharpe
    inflates by ~10x, whereas periodic Sharpe includes the 990 flat minutes.
    First-trade loss of -$900 on $10,000 capital gives -0.09 drawdown, not -900."""
    minutes = pd.date_range("2026-05-01 00:00:00", periods=1000, freq="1min", tz="UTC")
    probas = np.full(1000, 0.50)
    rets = np.zeros(1000)
    rng = np.random.default_rng(7)
    active_idx = np.arange(0, 1000, 100)  # 10 sparse trades (1% activity)
    probas[active_idx] = 0.90
    rets[active_idx] = rng.normal(loc=40.0, scale=5.0, size=10)

    preds = pd.DataFrame({"minute": minutes, "proba": probas, "return_bps": rets})
    cfg = StrategyConfig(
        confidence_threshold=0.60,
        notional_per_trade=10_000.0,
        initial_capital_usd=10_000.0,
    )
    rep, _ = simulate(preds, strategy=cfg, maker_fill_rate=0.0)

    assert rep.n_trades == 10
    assert rep.n_total_periods == 1000
    assert rep.activity_rate == pytest.approx(0.01)
    assert rep.turnover_multiple == pytest.approx(20.0)  # 2 * 10 * 10k / 10k
    assert math.isfinite(rep.sharpe_periodic_annualised)
    # Periodic Sharpe must be dramatically smaller than naive active-only Sharpe!
    assert rep.sharpe_periodic_annualised < rep.sharpe_annualised * 0.25

    # First-trade loss of -$900 on $10k capital:
    preds_loss = pd.DataFrame({
        "minute": pd.date_range("2026-05-01 00:00:00", periods=3, freq="1min", tz="UTC"),
        "proba": [0.9, 0.5, 0.5],
        "return_bps": [-880.0, 0.0, 0.0],  # -880 - 20 taker fee = -900 bps = -$900
    })
    rep_loss, _ = simulate(preds_loss, strategy=cfg, maker_fill_rate=0.0)
    assert rep_loss.net_pnl_dollars == pytest.approx(-900.0)
    assert rep_loss.max_drawdown_capital_pct == pytest.approx(-0.09)


def test_f16_backtest_detects_and_optionally_enforces_non_overlapping_trades():
    minutes = pd.date_range("2026-05-01 00:00:00", periods=10, freq="1min", tz="UTC")
    preds = pd.DataFrame({
        "minute": minutes,
        "proba": [0.9] * 10,
        "return_bps": [30.0] * 10,
    })

    # horizon_bars=3 with signals every minute -> overlaps detected!
    cfg_allow = StrategyConfig(horizon_bars=3, enforce_non_overlapping=False)
    rep_allow, _ = simulate(preds, strategy=cfg_allow, maker_fill_rate=0.0)
    assert rep_allow.n_trades == 10
    assert rep_allow.n_overlapping_trades > 0

    # enforce_non_overlapping=True -> entries at 0, 3, 6, 9 only (4 non-overlapping trades)!
    cfg_strict = StrategyConfig(horizon_bars=3, enforce_non_overlapping=True)
    rep_strict, led_strict = simulate(preds, strategy=cfg_strict, maker_fill_rate=0.0)
    assert rep_strict.n_trades == 4
    assert rep_strict.n_overlapping_trades == 0
    assert led_strict["minute"].dt.minute.tolist() == [0, 3, 6, 9]


def test_f10_f16_backtest_combined_report_carries_analytical_label_and_rfc7159_json():
    from app.highfreq.fee_policy import default_fee_policy

    minutes = pd.date_range("2026-05-01 00:00:00", periods=10, freq="1min", tz="UTC")
    preds = pd.DataFrame({
        "minute": minutes,
        "proba": [0.9, 0.5] * 5,
        "return_bps": [25.0, 0.0] * 5,
    })
    policy = default_fee_policy("spot")
    cfg = StrategyConfig.from_fee_policy(policy, confidence_threshold=0.6)
    combined = run_backtest(preds, strategy=cfg)

    assert combined.methodology == "analytical_microprice_upper_bound"
    assert combined.fee_policy_id == policy.policy_id
    assert combined.taker["methodology"] == "analytical_microprice_upper_bound"
    assert combined.taker["fee_policy_id"] == policy.policy_id

    parsed = json.loads(combined.to_json())
    assert parsed["methodology"] == "analytical_microprice_upper_bound"
    assert parsed["taker"]["activity_rate"] == pytest.approx(0.5)
    assert "sharpe_periodic_annualised" in parsed["taker"]
    assert "max_drawdown_capital_pct" in parsed["taker"]


def test_f10_stale_exit_gap_unclosed_and_maker_single_resting_slot():
    """A multi-hour data gap after exit_order_eligible_ts must NOT be filled as
    a 60s trade (counted as unclosed), and an unfilled resting maker order must
    block concurrent overlapping orders until maker_timeout_ms expires."""
    from app.highfreq.execution_simulator import (
        ExecutionConfig,
        simulate_execution,
    )
    from app.highfreq.fee_policy import FEE_POLICIES

    # 1. Stale exit gap (4 hours later) -> unclosed, NOT realized; later signal
    # after feed recovery still works.
    signals_gap = pd.DataFrame([
        {"decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"), "proba": 0.90},
        {"decision_ts": pd.Timestamp("2026-05-01T04:01:00Z"), "proba": 0.90},
    ])
    quotes_gap = pd.DataFrame([
        _quote_row("2026-05-01T00:01:00.300Z", bids=[(100.0, 20.0)], asks=[(100.1, 20.0)]),
        # 4-hour feed outage: next quote is at 04:01:00.300 (>> 5s staleness)
        _quote_row("2026-05-01T04:01:00.300Z", bids=[(120.0, 20.0)], asks=[(120.1, 20.0)]),
        _quote_row("2026-05-01T04:02:00.600Z", bids=[(121.0, 20.0)], asks=[(121.1, 20.0)]),
    ])
    cfg_gap = ExecutionConfig(
        mode="realistic_taker",
        fee_policy=FEE_POLICIES["frictionless_reference"],
        notional_per_trade_usd=1000.0,
        decision_latency_ms=250,
        max_quote_staleness_ms=5_000,
    )
    rep_gap, led_gap = simulate_execution(signals_gap, quotes_gap, config=cfg_gap)
    assert rep_gap.n_unclosed_positions == 1
    assert rep_gap.n_trades == 1
    assert led_gap.iloc[0]["decision_ts"] == pd.Timestamp("2026-05-01T04:01:00Z")

    # 2. Unfilled maker order blocks concurrent signal during resting window,
    # AND duplicate-timestamp quote cannot satisfy strict causal trade-through.
    signals_maker = pd.DataFrame([
        {"decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"), "proba": 0.90},
        {"decision_ts": pd.Timestamp("2026-05-01T00:01:05Z"), "proba": 0.90},
    ])
    quotes_maker = pd.DataFrame([
        _quote_row("2026-05-01T00:01:00.300Z", bids=[(100.0, 10.0)], asks=[(100.1, 10.0)]),
        # Duplicate timestamp with lower ask must NOT count as post-posting fill.
        _quote_row("2026-05-01T00:01:00.300Z", bids=[(99.8, 10.0)], asks=[(99.9, 10.0)]),
        _quote_row("2026-05-01T00:01:05.300Z", bids=[(100.2, 10.0)], asks=[(100.3, 10.0)]),
    ])
    cfg_maker = ExecutionConfig(
        mode="conservative_maker",
        fee_policy=FEE_POLICIES["binance_spot_vip5"],
        notional_per_trade_usd=1000.0,
        decision_latency_ms=250,
        maker_timeout_ms=15_000,
    )
    rep_m, _ = simulate_execution(signals_maker, quotes_maker, config=cfg_maker)
    assert rep_m.n_trades == 0
    assert rep_m.n_unfilled_maker == 1
    assert rep_m.n_skipped_position_open == 1


def test_f10_f16_edge_validation_and_neutral_half_proba():
    """Verify strict input validation (bools, out-of-range proba, pd.NA book
    arrays, eval_start > eval_end, NaT minute) and unbiased proba==0.5 skip."""
    from app.highfreq.execution_simulator import (
        ExecutionConfig,
        compute_periodic_risk_metrics,
        simulate_execution,
    )
    from app.highfreq.fee_policy import FEE_POLICIES

    # Neutral proba == 0.5 at threshold == 0.5 must NOT have arbitrary long bias.
    signals_half = pd.DataFrame([
        {"decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"), "proba": 0.5},
    ])
    quotes_na_book = pd.DataFrame([
        {
            "ts": pd.Timestamp("2026-05-01T00:01:00.300Z", tz="UTC"),
            "bid_price": 100.0,
            "ask_price": 100.1,
            "bid_qty": 10.0,
            "ask_qty": 10.0,
            "asks_price": pd.NA,
            "asks_qty": pd.NA,
        },
        {
            "ts": pd.Timestamp("2026-05-01T00:02:00.600Z", tz="UTC"),
            "bid_price": 101.0,
            "ask_price": 101.1,
            "bid_qty": 10.0,
            "ask_qty": 10.0,
            "asks_price": pd.NA,
            "asks_qty": pd.NA,
        },
    ])
    cfg_half = ExecutionConfig(
        mode="realistic_taker",
        fee_policy=FEE_POLICIES["frictionless_reference"],
        confidence_threshold=0.5,
        notional_per_trade_usd=1000.0,
    )
    rep_half, _ = simulate_execution(signals_half, quotes_na_book, config=cfg_half)
    assert rep_half.n_trades == 0

    # pd.NA in asks_price falls back cleanly to top-of-book on an active signal.
    signals_active = pd.DataFrame([
        {"decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"), "proba": 0.8},
    ])
    rep_na, _ = simulate_execution(signals_active, quotes_na_book, config=cfg_half)
    assert rep_na.n_trades == 1

    # Bool / out-of-range proba and reversed eval window raise ValueError.
    with pytest.raises(ValueError, match="proba"):
        simulate_execution(
            pd.DataFrame([{"decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"), "proba": True}]),
            quotes_na_book,
            config=cfg_half,
        )
    with pytest.raises(ValueError, match="proba"):
        simulate_execution(
            pd.DataFrame([{"decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"), "proba": 1.5}]),
            quotes_na_book,
            config=cfg_half,
        )
    with pytest.raises(ValueError, match="eval_start"):
        compute_periodic_risk_metrics(
            eval_start=pd.Timestamp("2026-05-02T00:00:00Z"),
            eval_end=pd.Timestamp("2026-05-01T00:00:00Z"),
            trade_ts=[],
            trade_net_pnl_usd=[],
            total_traded_notional_usd=0.0,
            initial_capital_usd=10_000.0,
        )

    # build_trade_ledger rejects NaT timestamps and non-finite traded return_bps.
    with pytest.raises(ValueError, match="minute"):
        build_trade_ledger(
            pd.DataFrame({"minute": [pd.NaT], "proba": [0.9], "return_bps": [5.0]}),
            strategy=StrategyConfig(),
            maker_fill_rate=0.0,
        )
    with pytest.raises(ValueError, match="return_bps"):
        build_trade_ledger(
            pd.DataFrame({
                "minute": [pd.Timestamp("2026-05-01T00:00:00Z")],
                "proba": [0.9],
                "return_bps": [float("inf")],
            }),
            strategy=StrategyConfig(),
            maker_fill_rate=0.0,
        )


def test_f10_minute_bar_open_derives_window_close_and_enforces_causality():
    """Reviewer finding #1 (P0): bar-open `minute` signals must NOT enter before
    `window_close_ts = minute + period_minutes`, and explicit `window_close_ts >
    decision_ts` must fail closed."""
    from app.highfreq.execution_simulator import (
        ExecutionConfig,
        simulate_execution,
    )
    from app.highfreq.fee_policy import FEE_POLICIES

    # Bar opens at 00:00:00Z (1m bar -> closes at 00:01:00Z).
    preds_minute_only = pd.DataFrame([
        {"minute": pd.Timestamp("2026-05-01T00:00:00Z"), "proba": 0.95},
    ])
    quotes = pd.DataFrame([
        # Inside bar [00:00, 00:01) — MUST NOT BE USED!
        _quote_row("2026-05-01T00:00:01.000Z", bids=[(90.0, 50.0)], asks=[(90.1, 50.0)]),
        # Post-close + post-latency (>= 00:01:00.250Z) — FIRST eligible quote!
        _quote_row("2026-05-01T00:01:00.300Z", bids=[(100.0, 50.0)], asks=[(100.1, 50.0)]),
        _quote_row("2026-05-01T00:02:00.600Z", bids=[(101.0, 50.0)], asks=[(101.1, 50.0)]),
    ])
    cfg = ExecutionConfig(
        mode="realistic_taker",
        fee_policy=FEE_POLICIES["frictionless_reference"],
        decision_latency_ms=250,
        period_minutes=1,
    )
    rep, led = simulate_execution(preds_minute_only, quotes, config=cfg)
    assert rep.n_trades == 1
    row = led.iloc[0]
    assert row["window_close_ts"] == pd.Timestamp("2026-05-01T00:01:00Z")
    assert row["decision_ts"] == pd.Timestamp("2026-05-01T00:01:00Z")
    assert row["entry_fill_ts"] == pd.Timestamp("2026-05-01T00:01:00.300Z")
    assert row["entry_fill_price"] == pytest.approx(100.1)

    # Explicit window_close_ts > decision_ts -> ValueError (time travel blocked).
    bad_sig = pd.DataFrame([{
        "window_close_ts": pd.Timestamp("2026-05-01T00:01:00Z"),
        "decision_ts": pd.Timestamp("2026-05-01T00:00:30Z"),
        "proba": 0.95,
    }])
    with pytest.raises(ValueError, match="window_close_ts|decision_ts"):
        simulate_execution(bad_sig, quotes, config=cfg)


def test_f10_parquet_microsecond_quotes_preserve_ns_alignment():
    """Reviewer finding #2 (P0): non-nanosecond UTC timestamps (datetime64[us, UTC]
    from PyArrow/Parquet) must align cleanly with nanosecond decision_ts."""
    from app.highfreq.execution_simulator import (
        ExecutionConfig,
        simulate_execution,
    )
    from app.highfreq.fee_policy import FEE_POLICIES

    quotes_us = pd.DataFrame({
        "ts": pd.Series(
            [
                pd.Timestamp("2026-05-01T00:01:00.300Z"),
                pd.Timestamp("2026-05-01T00:02:00.600Z"),
            ],
            dtype="datetime64[us, UTC]",
        ),
        "bid_price": [100.0, 101.0],
        "ask_price": [100.1, 101.1],
        "bid_qty": [20.0, 20.0],
        "ask_qty": [20.0, 20.0],
    })
    sig = pd.DataFrame([
        {"decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"), "proba": 0.9},
    ])
    rep, led = simulate_execution(
        sig,
        quotes_us,
        config=ExecutionConfig(fee_policy=FEE_POLICIES["frictionless_reference"]),
    )
    assert rep.n_trades == 1
    assert rep.n_rejected_stale_quote == 0
    assert led.iloc[0]["entry_fill_ts"] == pd.Timestamp("2026-05-01T00:01:00.300Z")


def test_f11_paper_trader_rejects_negative_rebate_policy_and_preserves_venue():
    """Reviewer finding #3 (P1): PaperTraderConfig must fail closed on negative
    rebate policies instead of silently zeroing fees, and keep futures venue on
    frictionless_reference."""
    with pytest.raises(ValueError, match="negative|rebate|maker_fee_bps_per_side"):
        PaperTraderConfig(venue="spot", fee_policy_id="binance_spot_mm_rebate")
    with pytest.raises(ValueError, match="negative|rebate|maker_fee_bps_per_side"):
        PaperTraderConfig(venue="spot", maker_fee_bps_per_side=-0.4)

    cfg_fut_free = PaperTraderConfig(
        venue="futures", fee_policy_id="frictionless_reference",
    )
    assert cfg_fut_free.maker_fee_bps_per_side == pytest.approx(0.0)
    assert cfg_fut_free.fee_policy().venue == "futures"
    assert PaperTraderConfig(maker_fee_bps_per_side=None).maker_fee_bps_per_side == pytest.approx(7.5)


def test_f10_lot_rounding_fok_slippage_dup_exit_and_nan_depth():
    """Reviewer findings #4, #5, #6 (P1): exact step rounding at 1e-5, FOK never
    emits partial fills, extra_slippage_bps < 10_000, duplicate exit timestamps
    cannot double liquidity, and NaN top-of-book depth fails closed."""
    from app.highfreq.execution_simulator import (
        ExecutionConfig,
        _round_down_step,
        _walk_order_book,
        compute_periodic_risk_metrics,
        simulate_execution,
    )
    from app.highfreq.fee_policy import FEE_POLICIES

    # #4a: exact multiple at default qty_step=1e-5
    assert _round_down_step(10.0, 1e-5) == pytest.approx(10.0, abs=0.0)
    assert _round_down_step(9.999999, 1e-5) == pytest.approx(9.99999, abs=1e-12)

    sig = pd.DataFrame([
        {"decision_ts": pd.Timestamp("2026-05-01T00:01:00Z"), "proba": 0.9},
    ])
    q_exact = pd.DataFrame([
        {"ts": pd.Timestamp("2026-05-01T00:01:00.300Z"), "bid_price": 1.0, "ask_price": 1.0, "bid_qty": 100.0, "ask_qty": 100.0},
        {"ts": pd.Timestamp("2026-05-01T00:02:00.600Z"), "bid_price": 1.1, "ask_price": 1.1, "bid_qty": 100.0, "ask_qty": 100.0},
    ])
    rep_ex, led_ex = simulate_execution(
        sig,
        q_exact,
        config=ExecutionConfig(
            fee_policy=FEE_POLICIES["frictionless_reference"],
            notional_per_trade_usd=10.0,
            min_notional_usd=10.0,
            qty_step=1e-5,
        ),
    )
    assert rep_ex.n_trades == 1
    assert led_ex.iloc[0]["filled_qty"] == pytest.approx(10.0)

    # #4b: FOK with 100 x 0.1 levels fills exact 10.0 (never partial 9.99999)
    filled, _ = _walk_order_book(
        [(100.0, 0.1)] * 100,
        requested_qty=10.0,
        qty_step=1e-5,
        allow_partial_fills=False,
        side="buy",
        extra_slippage_bps=0.0,
    )
    assert filled == pytest.approx(10.0)

    # #5: unbounded extra_slippage_bps rejected
    with pytest.raises(ValueError, match="extra_slippage_bps"):
        ExecutionConfig(extra_slippage_bps=10_000.0)
    with pytest.raises(ValueError, match="extra_slippage_bps"):
        ExecutionConfig(extra_slippage_bps=15_000.0)

    # #6a: duplicate exit timestamps cannot fabricate 2x liquidity
    q_dup = pd.DataFrame([
        {"ts": pd.Timestamp("2026-05-01T00:01:00.300Z"), "bid_price": 100.0, "ask_price": 100.0, "bid_qty": 10.0, "ask_qty": 10.0},
        {"ts": pd.Timestamp("2026-05-01T00:02:00.600Z"), "bid_price": 101.0, "ask_price": 101.1, "bid_qty": 5.0, "ask_qty": 5.0},
        {"ts": pd.Timestamp("2026-05-01T00:02:00.600Z"), "bid_price": 101.0, "ask_price": 101.1, "bid_qty": 5.0, "ask_qty": 5.0},
    ])
    rep_dup, _ = simulate_execution(
        sig,
        q_dup,
        config=ExecutionConfig(
            fee_policy=FEE_POLICIES["frictionless_reference"],
            notional_per_trade_usd=1000.0,
            qty_step=0.1,
        ),
    )
    assert rep_dup.n_trades == 0
    assert rep_dup.n_unclosed_positions == 1

    # #6b: NaN ask_qty fails closed instead of substituting infinite liquidity
    q_nan = pd.DataFrame([
        {"ts": pd.Timestamp("2026-05-01T00:01:00.300Z"), "bid_price": 100.0, "ask_price": 100.0, "bid_qty": 10.0, "ask_qty": float("nan")},
        {"ts": pd.Timestamp("2026-05-01T00:02:00.600Z"), "bid_price": 101.0, "ask_price": 101.1, "bid_qty": 10.0, "ask_qty": 10.0},
    ])
    with pytest.raises(ValueError, match="ask_qty"):
        simulate_execution(
            sig,
            q_nan,
            config=ExecutionConfig(fee_policy=FEE_POLICIES["frictionless_reference"]),
        )

    # Cleanup checks: np.bool_ rejection & one-sided eval_start preserved
    with pytest.raises(ValueError, match="trade_net_pnl_usd|bool"):
        compute_periodic_risk_metrics(
            eval_start=pd.Timestamp("2026-05-01T00:00:00Z"),
            eval_end=pd.Timestamp("2026-05-01T00:05:00Z"),
            trade_ts=[pd.Timestamp("2026-05-01T00:01:00Z")],
            trade_net_pnl_usd=[np.bool_(True)],  # type: ignore[list-item]
            total_traded_notional_usd=100.0,
            initial_capital_usd=1000.0,
        )
    risk_one_sided = compute_periodic_risk_metrics(
        eval_start=pd.Timestamp("2026-05-01T00:00:00Z"),
        eval_end=None,
        trade_ts=[pd.Timestamp("2026-05-01T00:09:00Z")],
        trade_net_pnl_usd=[10.0],
        total_traded_notional_usd=100.0,
        initial_capital_usd=1000.0,
    )
    assert risk_one_sided.n_total_periods == 10
