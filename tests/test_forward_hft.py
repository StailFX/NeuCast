import json

import pytest

from app.highfreq.forward_hft import step_hft


def signal(close=120, weight=0.3, pred=20.0):
    return dict(symbol="BTCUSDT", horizon="1m", close_sec=close, decision_sec=close + 10,
                weight=weight, pred_bps=pred)


def tick(t, price=100, **kw):
    return dict(symbol="BTCUSDT", ts_sec=t, microprice=price, spread_bps=2, **kw)


def test_fill_only_after_decision_overlap_and_fixed_fee_counterfactuals():
    state = {}
    assert step_hft(state, [signal()], [tick(129, 80), tick(130, 90)]) == []
    state = json.loads(json.dumps(state))
    ticks = [tick(130, 90), tick(131), tick(132, 101)]
    fills = step_hft(state, [signal()], ticks)
    assert len(fills) == 2  # one per strategy, shared across all fees
    assert {f["fill_sec"] for f in fills} == {131}
    assert fills[0]["fill_price"] == pytest.approx(100.02)
    b = state["books"]["1m"]
    assert b["positions"] == {"BTCUSDT": 0.3}
    assert b["gross_pnl_usd"] == pytest.approx(30)
    assert b["turnover_usd"] == pytest.approx(3000.6)
    assert b["spread_usd"] == pytest.approx(0.30)
    assert b["slippage_usd"] == pytest.approx(0.30)
    for name, fee in dict(rebate=-0.5, zero=0, maker=2, retail=5).items():
        assert b["equity_usd"][name] == pytest.approx(10029.4 - fee * 3000.6 / 10000)
    snapshot = json.loads(json.dumps(state))
    assert step_hft(state, [signal()], ticks) == []
    assert state == snapshot
    assert step_hft(state, [signal(180)], [tick(191, 110)]) == []  # same weight, no phantom turnover
    assert b["gross_pnl_usd"] == pytest.approx(300)
    assert b["n_fills"] == 1


def test_reject_stale_and_invalid_decisions_ignore_bad_ticks():
    state = {}
    assert not step_hft(state, [signal()], [tick(131, float("nan")), tick(146)])
    assert state["books"]["1m"]["n_expired"] == 1
    assert not step_hft(state, [dict(signal(180), decision_sec=239)], [tick(240)])
    assert not step_hft(state, [dict(signal(240), decision_sec=239)], [tick(242)])
    assert not step_hft(state, [signal(300, weight=float("inf"))], [tick(311)])
    assert step_hft(state, [signal(360)], [tick(371, 0), tick(385)])[0]["fill_sec"] == 385
    json.dumps(state, allow_nan=False)


def test_cost_gate_only_blocks_increased_risk_and_charges_reversals():
    state = {}
    step_hft(state, [signal()], [tick(131)])
    step_hft(state, [signal(180, -0.3, -7)], [tick(191)])
    raw, gated = state["books"]["1m"], state["gated"]["1m"]
    assert raw["positions"] == {"BTCUSDT": -0.3}
    assert raw["turnover_usd"] == pytest.approx(3000.6 + 5998.8)
    assert gated["positions"] == {}
    assert gated["turnover_usd"] == pytest.approx(6000)
    assert gated["n_blocked"] == 1
    assert gated["equity_usd"]["maker"] == pytest.approx(9997.6)
    assert gated["max_dd_pct"]["maker"] == pytest.approx(-0.024)


def test_funding_schedule_applies_once_to_existing_units_before_exit():
    state = {}
    step_hft(state, [signal()], [tick(131, funding_rate=0.001, next_funding_ms=191000)])
    step_hft(state, [signal(180, 0)], [tick(191, mark_price=105, funding_rate=0.1, next_funding_ms=191000)])
    step_hft(state, [], [tick(192)])
    b = state["books"]["1m"]
    assert b["funding_usd"] == pytest.approx(-3.15)
    assert b["equity_usd"]["zero"] == pytest.approx(10000 - 3.15 - 1.2)
    assert b["positions"] == {}
    assert state["books"]["15m"]["equity_usd"]["maker"] == 10000


def test_feed_outage_keeps_only_unexpired_orders_and_no_retroactive_fills():
    state = {}
    step_hft(state, [signal()], [])
    step_hft(state, [signal(180)], [])
    assert state["books"]["1m"]["n_expired"] == 1
    assert len(state["pending"]["BTCUSDT"]) == 1
    assert not step_hft(state, [], [tick(131)])
    assert step_hft(state, [], [tick(191)])


def test_delayed_batch_settles_pending_signal_before_new_decision():
    state = {}
    step_hft(state, [signal()], [])
    fills = step_hft(state, [signal(180, 0)], [tick(131), tick(191)])
    assert [f["fill_sec"] for f in fills] == [131, 131, 191, 191]
    assert state["books"]["1m"]["positions"] == {}


def test_blocked_gated_entry_stays_flat_in_hysteresis_dead_zone_after_restart():
    state = {}
    step_hft(state, [dict(signal(pred=3), gated_weight=0.3)], [tick(131)])
    assert state["gated"]["1m"]["n_blocked"] == 1
    # Baseline holds. Gated has no previous exposure to hold, even if costs fell.
    step_hft(state, [dict(signal(180), gated_weight=0.0)], [])
    state = json.loads(json.dumps(state))
    assert step_hft(state, [], [tick(191)]) == []
    assert state["books"]["1m"]["positions"] == {"BTCUSDT": 0.3}
    assert state["gated"]["1m"]["positions"] == {}
    fills = step_hft(state, [dict(signal(240, 0), gated_weight=0.2)], [tick(251)])
    assert [(f["variant"], f["weight"]) for f in fills] == [("books", 0), ("gated", 0.2)]


def test_pending_legacy_decision_uses_original_target_for_both_books():
    state = {}
    step_hft(state, [signal()], [])
    state["pending"]["BTCUSDT"][0].pop("gated_weight", None)
    fills = step_hft(state, [], [tick(131)])
    assert [f["weight"] for f in fills] == [0.3, 0.3]


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), -0.5])
def test_malformed_gated_weight_does_not_enter_queue(weight):
    state = {}
    step_hft(state, [dict(signal(), gated_weight=weight)], [])
    assert not state["pending"]
    assert not state["seen"]
    json.dumps(state, allow_nan=False)
