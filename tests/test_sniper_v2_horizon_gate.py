"""Tests for Sniper V2 multi-bar horizon cost-gate calibration."""

import json
import math
from types import SimpleNamespace

import pytest

from app.highfreq.high_leverage_futures import SNIPER_20X_CONFIG, SNIPER_50X_CONFIG
from app.highfreq.sniper_v2 import effective_horizon_pred_bps, step_sniper

T = 1_800_000_000
BNB = "BNBUSDT"


def signal(**kw):
    return dict(
        {
            "symbol": BNB,
            "horizon": "15m",
            "close_sec": T,
            "decision_sec": T + 10,
            "prob_up": 0.58,
            "pred_bps": 8.5,
            "atr_pct": 0.0035,
            "tox": False,
            "squeeze": "NORMAL",
        },
        **kw,
    )


def tick(offset=11, price=600.0, **kw):
    return dict(
        {
            "symbol": BNB,
            "ts_sec": T + offset,
            "microprice": price,
            "spread_bps": 0.5,
            "mark_price": price,
            "funding_rate": 0.0001,
            "next_funding_ms": (T + 20_000) * 1000,
        },
        **kw,
    )


def test_effective_horizon_pred_bps_scales_caps_and_preserves_sign():
    s_long = signal(prob_up=0.58, pred_bps=8.5, atr_pct=0.0035)
    assert effective_horizon_pred_bps(s_long, SNIPER_50X_CONFIG) == pytest.approx(17.0)
    assert effective_horizon_pred_bps(s_long, SNIPER_20X_CONFIG) == pytest.approx(8.5 * math.sqrt(6))

    s_short = signal(prob_up=0.42, pred_bps=-8.5, atr_pct=0.0035)
    assert effective_horizon_pred_bps(s_short, SNIPER_50X_CONFIG) == pytest.approx(-17.0)

    # Ultra-flat ATR regime caps scaled expectation by TP EV.
    s_flat = signal(prob_up=0.58, pred_bps=9.0, atr_pct=0.0006)
    tp_mult_50x = SNIPER_50X_CONFIG.tp_rr_ratio * SNIPER_50X_CONFIG.sl_atr_mult
    assert effective_horizon_pred_bps(s_flat, SNIPER_50X_CONFIG) == pytest.approx(tp_mult_50x * 6.0 * 0.58)

    custom_cfg = SimpleNamespace(max_hold_bars=4, tp_atr_mult=3.0)
    assert effective_horizon_pred_bps(s_flat, custom_cfg) == pytest.approx(3.0 * 6.0 * 0.58)

    # Wrong-sign or non-positive directional pred_bps is never flipped or rescued.
    assert effective_horizon_pred_bps(signal(prob_up=0.59, pred_bps=-30.0), SNIPER_50X_CONFIG) == pytest.approx(-30.0)
    assert effective_horizon_pred_bps(signal(prob_up=0.59, pred_bps=0.0), SNIPER_50X_CONFIG) == pytest.approx(0.0)
    assert effective_horizon_pred_bps(signal(prob_up=0.41, pred_bps=15.0), SNIPER_50X_CONFIG) == pytest.approx(15.0)


def test_horizon_cost_gate_unlocks_bnb_15m_with_isolated_risk_budget():
    sig = signal(prob_up=0.58, pred_bps=8.5, atr_pct=0.0035)
    q = tick(11, spread_bps=0.5)  # round-trip costs = 2*(5+1) + 0.5 = 12.5 bps

    legacy_state = {}
    assert step_sniper(legacy_state, [sig], [q]) == []
    assert all(b["rejects"]["cost"] == 1 for b in legacy_state["bots"].values())

    horizon_state = {}
    events = step_sniper(horizon_state, [sig], [q], horizon_cost_gate=True)
    assert {e["bot_id"] for e in events} == {"sniper_v2_20x", "sniper_v2_50x"}
    by_bot = {e["bot_id"]: e for e in events}

    for bot_id, event in by_bot.items():
        assert event["event"] == "OPEN"
        assert event["symbol"] == BNB
        assert event["pred_bps"] == pytest.approx(8.5)
        assert event["cost_bps"] == pytest.approx(12.5)
        assert event["risk_usd"] <= 25.001
        assert event["margin_usd"] <= 400.0
        pos = horizon_state["bots"][bot_id]["open_positions"][BNB]
        assert pos["pred_bps"] == pytest.approx(8.5)
        assert pos["eff_pred_bps"] == pytest.approx(event["eff_pred_bps"])

    assert by_bot["sniper_v2_50x"]["eff_pred_bps"] == pytest.approx(17.0)
    assert by_bot["sniper_v2_20x"]["eff_pred_bps"] == pytest.approx(8.5 * math.sqrt(6))


def test_horizon_cost_gate_unlocks_symmetric_short():
    sig = signal(prob_up=0.42, pred_bps=-8.5, atr_pct=0.0035)
    q = tick(11, spread_bps=0.5)

    assert step_sniper({}, [sig], [q]) == []
    events = step_sniper({}, [sig], [q], horizon_cost_gate=True)
    by_bot = {e["bot_id"]: e for e in events}
    assert set(by_bot) == {"sniper_v2_20x", "sniper_v2_50x"}
    assert by_bot["sniper_v2_50x"]["side"] == -1
    assert by_bot["sniper_v2_50x"]["pred_bps"] == pytest.approx(-8.5)
    assert by_bot["sniper_v2_50x"]["eff_pred_bps"] == pytest.approx(-17.0)
    assert by_bot["sniper_v2_50x"]["risk_usd"] <= 25.001


def test_horizon_cost_gate_rejects_ultra_low_atr_regime():
    # 6 bps ATR: TP EV cap is <= 8.80 bps (20x) / 6.51 bps (50x), below 12.5 bps taker cost.
    sig = signal(prob_up=0.58, pred_bps=9.0, atr_pct=0.0006)
    q = tick(11, spread_bps=0.5)

    state = {}
    assert step_sniper(state, [sig], [q], horizon_cost_gate=True) == []
    assert all(b["rejects"]["cost"] == 1 for b in state["bots"].values())


@pytest.mark.parametrize(
    "prob_up,pred_bps",
    [
        (0.59, -30.0),
        (0.59, 0.0),
        (0.41, 25.0),
        (0.41, 0.0),
    ],
)
def test_horizon_cost_gate_rejects_wrong_sign_and_zero_pred_bps(prob_up, pred_bps):
    state = {}
    assert step_sniper(state, [signal(prob_up=prob_up, pred_bps=pred_bps)], [tick(11)], horizon_cost_gate=True) == []
    assert all(b["rejects"]["cost"] == 1 for b in state["bots"].values())


def test_default_horizon_cost_gate_false_preserves_legacy_state_and_events():
    sig = signal(prob_up=0.59, pred_bps=20.0, atr_pct=0.004)
    q = tick(11, spread_bps=1.0)

    state_default, state_explicit = {}, {}
    ev_default = step_sniper(state_default, [sig], [q])
    ev_explicit = step_sniper(state_explicit, [sig], [q], horizon_cost_gate=False)

    assert ev_default == ev_explicit
    assert len(ev_default) == 2
    assert all("eff_pred_bps" not in e for e in ev_default)
    assert json.dumps(state_default, sort_keys=True) == json.dumps(state_explicit, sort_keys=True)
