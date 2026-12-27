"""Unit tests for Binance USDM High-Leverage Perpetual Futures League (10x Cross, 20x/50x Isolated Sniper)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.highfreq.high_leverage_futures import (
    GAMBLER_50X_NO_SL_CONFIG,
    SNIPER_20X_CONFIG,
    SNIPER_50X_CONFIG,
    compute_isolated_liquidation_price,
    compute_v5_cross_10x_from_ledger,
    load_high_leverage_state,
    open_isolated_position,
    resolve_isolated_position_bar,
    simulate_sniper_on_historical_bars,
    step_high_leverage_live_league,
)


def test_isolated_liquidation_price_20x_and_50x() -> None:
    # Long 20x: 100 * (1 - 0.05 + 0.004 + 0.005) = 95.9 (-4.10%)
    assert compute_isolated_liquidation_price(100.0, 1, 20.0, mmr=0.004, clearance_fee=0.005) == pytest.approx(95.9)
    # Short 20x: 100 * (1 + 0.05 - 0.004 - 0.005) = 104.1 (+4.10%)
    assert compute_isolated_liquidation_price(100.0, -1, 20.0, mmr=0.004, clearance_fee=0.005) == pytest.approx(104.1)
    # Long 50x: 100 * (1 - 0.02 + 0.004 + 0.005) = 98.9 (-1.10%)
    assert compute_isolated_liquidation_price(100.0, 1, 50.0, mmr=0.004, clearance_fee=0.005) == pytest.approx(98.9)
    # Short 50x: 100 * (1 + 0.02 - 0.004 - 0.005) = 101.1 (+1.10%)
    assert compute_isolated_liquidation_price(100.0, -1, 50.0, mmr=0.004, clearance_fee=0.005) == pytest.approx(101.1)


def test_same_bar_sl_and_tp_collision_always_picks_adverse_sl() -> None:
    pos = open_isolated_position(
        symbol="BTCUSDT",
        horizon="15m",
        side=1,
        entry_price=100.0,
        entry_sec=1_766_800_000,
        equity_usd=10_000.0,
        atr_pct=0.008,
        prob_up=0.62,
        cfg=SNIPER_20X_CONFIG,
    )
    # Candle reaches BOTH stop-loss (low=98.5) AND take-profit (high=103.0)!
    # Conservative worst-case rule MUST trigger STOP_LOSS, never TAKE_PROFIT.
    new_pos, ev = resolve_isolated_position_bar(
        pos,
        bar_open=100.0,
        bar_high=103.0,
        bar_low=98.5,
        bar_close=102.5,
        bar_sec=1_766_800_900,
        funding_rate=0.0,
        cfg=SNIPER_20X_CONFIG,
    )
    assert new_pos is None
    assert ev is not None
    assert ev["exit_reason"] == "STOP_LOSS"
    assert ev["net_pnl_usd"] < 0.0


def test_gap_liquidation_and_unprotected_50x_cap_loss_at_isolated_margin() -> None:
    # 50x isolated sniper allocates 2.5% of $10,000 = $250.00 isolated margin
    pos_50 = open_isolated_position(
        symbol="ETHUSDT",
        horizon="15m",
        side=1,
        entry_price=2_000.0,
        entry_sec=1_766_800_000,
        equity_usd=10_000.0,
        atr_pct=0.005,
        prob_up=0.64,
        cfg=SNIPER_50X_CONFIG,
    )
    assert pos_50["margin_usd"] == pytest.approx(250.0)
    # Flash gap-open below P_liq (1978.0) -> exchange liquidation, loss strictly capped at -$250.00!
    rem, ev_gap = resolve_isolated_position_bar(
        pos_50,
        bar_open=1_960.0,
        bar_high=1_990.0,
        bar_low=1_950.0,
        bar_close=1_985.0,
        bar_sec=1_766_800_900,
        funding_rate=0.0,
        cfg=SNIPER_50X_CONFIG,
    )
    assert rem is None
    assert ev_gap is not None
    assert ev_gap["exit_reason"] == "LIQUIDATED"
    assert ev_gap["net_pnl_usd"] == pytest.approx(-250.0)

    # Unprotected 50x benchmark (use_stop_loss=False): ordinary -1.3% wick hits P_liq (-1.10%)!
    pos_gamb = open_isolated_position(
        symbol="BTCUSDT",
        horizon="15m",
        side=1,
        entry_price=100.0,
        entry_sec=1_766_800_000,
        equity_usd=10_000.0,
        atr_pct=0.005,
        prob_up=0.60,
        cfg=GAMBLER_50X_NO_SL_CONFIG,
    )
    _, ev_wick = resolve_isolated_position_bar(
        pos_gamb,
        bar_open=100.0,
        bar_high=101.5,
        bar_low=98.7,
        bar_close=101.2,
        bar_sec=1_766_800_900,
        funding_rate=0.0,
        cfg=GAMBLER_50X_NO_SL_CONFIG,
    )
    assert ev_wick is not None
    assert ev_wick["exit_reason"] == "LIQUIDATED"


def test_8h_funding_drag_and_idempotent_duplicate_live_tick(tmp_path: Path) -> None:
    # Align bar_sec so bar_sec + 900 crosses an exact 8h (28800s) funding boundary
    f_boundary = (1_766_800_000 // 28_800 + 1) * 28_800
    entry_sec = f_boundary - 1800
    next_sec = f_boundary - 900  # close of next_sec is f_boundary (divisible by 28800!)

    pos = open_isolated_position(
        symbol="BTCUSDT",
        horizon="15m",
        side=1,
        entry_price=100.0,
        entry_sec=entry_sec,
        equity_usd=10_000.0,
        atr_pct=0.010,
        prob_up=0.62,
        cfg=SNIPER_20X_CONFIG,
    )
    # Positive funding (+0.05% = 0.0005) hurts Longs by 0.0005 * 20 * $400 = $4.00
    still_open, ev = resolve_isolated_position_bar(
        pos,
        bar_open=100.0,
        bar_high=100.3,
        bar_low=99.8,
        bar_close=100.1,
        bar_sec=next_sec,
        funding_rate=0.0005,
        cfg=SNIPER_20X_CONFIG,
    )
    assert ev is None
    assert still_open is not None
    assert still_open["cum_funding_usd"] == pytest.approx(-4.0)

    # Test live step idempotency on duplicate tick
    arena_dir = tmp_path / "arena"
    arena_dir.mkdir(parents=True)
    osecs = [1_766_800_800 + i * 900 for i in range(25)]
    k15 = {
        "BTCUSDT": pd.DataFrame({
            "open_sec": osecs,
            "open": np.full(25, 95_000.0),
            "high": np.full(25, 95_300.0),
            "low": np.full(25, 94_800.0),
            "close": np.full(25, 95_100.0),
            "funding_obs": np.zeros(25),
        })
    }
    p15 = {"BTCUSDT": {s: (0.66 if s == osecs[-1] else 0.50) for s in osecs}}
    st1, evs1 = step_high_leverage_live_league(
        arena_dir,
        paper_root=tmp_path,
        klines_15m=k15,
        probs_15m=p15,
        tox_15m={},
        klines_1h={},
        probs_1h={},
        oi_map={},
    )
    assert len(st1["bots"]["sniper_20x"]["open_positions"]) == 1
    assert len(evs1) >= 1

    # Duplicate tick at exact same closed bar MUST produce zero new trades/mutations!
    st2, evs2 = step_high_leverage_live_league(
        arena_dir,
        paper_root=tmp_path,
        klines_15m=k15,
        probs_15m=p15,
        tox_15m={},
        klines_1h={},
        probs_1h={},
        oi_map={},
    )
    assert evs2 == []
    assert st2["bots"]["sniper_20x"]["open_positions"] == st1["bots"]["sniper_20x"]["open_positions"]
    assert load_high_leverage_state(arena_dir)["bots"]["sniper_20x"]["equity_usd"] == pytest.approx(10_000.0)


def test_malformed_candle_and_v5_cross_10x_cppi_throttle(tmp_path: Path) -> None:
    # Cold start with missing ledger -> $10,000.00, 0 liquidations
    cold = compute_v5_cross_10x_from_ledger(tmp_path)
    assert cold["equity_maker_usd"] == pytest.approx(10_000.0)
    assert cold["n_liquidations"] == 0

    # Deep drawdown sequence (> -15% on 10x) throttles effective_leverage below 10.0x without liquidation
    rows = [
        {"gross_ret_bps": -220.0, "net_maker_bps": -225.0, "net_retail_bps": -235.0},
        {"gross_ret_bps": 40.0, "net_maker_bps": 36.0, "net_retail_bps": 30.0},
    ]
    (tmp_path / "portfolio_paper_ledger.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8",
    )
    throttled = compute_v5_cross_10x_from_ledger(tmp_path)
    assert throttled["effective_leverage"] < 10.0
    assert throttled["n_liquidations"] == 0

    # Historical sniper simulation skips malformed NaN / inverted high<low bars safely
    osecs = np.arange(40) * 900 + 1_766_800_000
    df = pd.DataFrame({
        "open_sec": osecs,
        "open": np.linspace(100.0, 104.0, 40),
        "high": np.linspace(100.6, 104.6, 40),
        "low": np.linspace(99.5, 103.5, 40),
        "close": np.linspace(100.2, 104.2, 40),
        "funding_obs": np.zeros(40),
    })
    df.loc[25, "high"] = np.nan
    df.loc[26, "low"] = 999.0  # inverted high < low
    probs = np.full(40, 0.50)
    probs[20] = 0.65
    res = simulate_sniper_on_historical_bars({"BTCUSDT": df}, {"BTCUSDT": probs}, bar_seconds=900, cfg=SNIPER_20X_CONFIG)
    assert np.isfinite(res["final_equity_usd"])
    assert res["final_equity_usd"] > 0.0


def test_arena_telegram_futures_command_and_web_integration(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from app.highfreq.multi_horizon_arena import (
        build_unified_arena_snapshot,
        format_arena_prometheus_metrics,
        load_arena_state,
    )
    from app.highfreq.portfolio_telegram_bot import build_command_reply
    from app.highfreq.portfolio_web import create_portfolio_web_app

    arena_dir = tmp_path / "arena"
    arena_dir.mkdir(parents=True)
    st = load_arena_state(arena_dir)

    snap = build_unified_arena_snapshot(st, paper_root=tmp_path)
    assert len(snap["horizons_summary"]) == 6
    assert "high_leverage_league" in snap
    bot_ids = [b["bot_id"] for b in snap["high_leverage_league"]]
    assert bot_ids == ["v5_cross_10x", "sniper_20x", "sniper_50x"]

    prom = format_arena_prometheus_metrics(snap)
    assert 'neucast_hl_equity_usd{bot="v5_cross_10x"}' in prom
    assert 'neucast_hl_equity_usd{bot="sniper_20x"}' in prom
    assert 'neucast_hl_equity_usd{bot="sniper_50x"}' in prom

    tg_fut = build_command_reply("/futures", state_dir=tmp_path)
    tg_lev = build_command_reply("/leverage", state_dir=tmp_path)
    assert "High-Leverage Futures League" in tg_fut
    assert "v5_cross_10x" in tg_fut
    assert "sniper_20x" in tg_fut
    assert "sniper_50x" in tg_lev

    (arena_dir / "arena_state.json").write_text(json.dumps(snap), encoding="utf-8")
    client = TestClient(create_portfolio_web_app(state_dir=tmp_path))
    assert client.get("/api/arena").json()["high_leverage_league"][0]["bot_id"] == "v5_cross_10x"
    assert "High-Leverage Perpetual Futures League" in client.get("/").text


def test_collector_hook_accepts_transient_inputs_and_is_idempotent(tmp_path: Path) -> None:
    from app.highfreq.multi_horizon_arena import advance_high_leverage_collector_hook

    arena_dir = tmp_path / "arena"
    arena_dir.mkdir(parents=True)
    osecs = [1_766_800_800 + i * 900 for i in range(25)]
    bars = pd.DataFrame({
        "open_sec": osecs,
        "open": np.full(25, 95_000.0),
        "high": np.full(25, 95_300.0),
        "low": np.full(25, 94_800.0),
        "close": np.full(25, 95_100.0),
        "funding_obs": np.zeros(25),
    })
    inputs = {
        "klines_15m": {"BTCUSDT": bars},
        "probs_15m": {"BTCUSDT": {s: (0.66 if s == osecs[-1] else 0.50) for s in osecs}},
        "tox_15m": {},
        "klines_1h": {},
        "probs_1h": {},
    }

    state1, events1 = advance_high_leverage_collector_hook(
        arena_dir, paper_root=tmp_path, collector_inputs=inputs, oi_map={}
    )
    state2, events2 = advance_high_leverage_collector_hook(
        arena_dir, paper_root=tmp_path, collector_inputs=inputs, oi_map={}
    )
    assert events1
    assert events2 == []
    assert state2["bots"]["sniper_20x"]["open_positions"] == state1["bots"]["sniper_20x"]["open_positions"]
    saved = json.loads((arena_dir / "high_leverage_state.json").read_text(encoding="utf-8"))
    assert "collector_inputs" not in saved


def test_collector_hook_skips_empty_or_malformed_inputs_without_equity_mutation(tmp_path: Path) -> None:
    from app.highfreq.multi_horizon_arena import advance_high_leverage_collector_hook

    arena_dir = tmp_path / "arena"
    arena_dir.mkdir(parents=True)
    malformed = pd.DataFrame({
        "open_sec": [1_766_800_800],
        "open": [100.0],
        "high": [99.0],
        "low": [100.0],
        "close": [float("nan")],
        "funding_obs": [0.0],
    })
    state, events = advance_high_leverage_collector_hook(
        arena_dir,
        paper_root=tmp_path,
        collector_inputs={
            "klines_15m": {
                "BTCUSDT": malformed,
                "ETHUSDT": pd.DataFrame({"open_sec": [1_766_800_800], "close": [100.0]}),
            },
            "probs_15m": {
                "BTCUSDT": {1_766_800_800: 0.9},
                "ETHUSDT": {1_766_800_800: 0.9},
            },
            "tox_15m": {},
            "klines_1h": {},
            "probs_1h": {},
        },
        oi_map={},
    )
    assert events == []
    assert state["bots"]["sniper_20x"]["equity_usd"] == pytest.approx(10_000.0)
    assert state["bots"]["sniper_50x"]["equity_usd"] == pytest.approx(10_000.0)


def test_deployment_gate_rejects_negative_holdout_and_accepts_strong_paper_result() -> None:
    from tools.eval_high_leverage_futures_oos import deployment_eligibility_gate

    rejected = deployment_eligibility_gate({
        "sniper_20x_15m": {"total_return_pct": -5.0, "max_dd_pct": -30.0, "profit_factor": 0.9, "n_liquidations": 0},
    })
    assert rejected["deployment_eligible"] is False
    assert rejected["reasons"]

    accepted = deployment_eligibility_gate({
        "sniper_20x_15m": {"total_return_pct": 8.0, "max_dd_pct": -12.0, "profit_factor": 1.2, "n_liquidations": 0},
    })
    assert accepted["deployment_eligible"] is True
    assert accepted["reasons"] == []
