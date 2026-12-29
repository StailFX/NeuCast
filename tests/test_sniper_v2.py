import json

import pytest

from app.highfreq.sniper_v2 import step_sniper


T = 1800000000
BTC = "BTCUSDT"


def signal(**kw):
    return dict(
        {
            "symbol": BTC,
            "horizon": "15m",
            "close_sec": T,
            "decision_sec": T + 10,
            "prob_up": 0.59,
            "pred_bps": 20.0,
            "atr_pct": 0.004,
            "tox": False,
            "squeeze": "NORMAL",
        },
        **kw,
    )


def tick(offset, price=100, **kw):
    return dict(
        {
            "symbol": BTC,
            "ts_sec": T + offset,
            "microprice": price,
            "spread_bps": 1.0,
            "mark_price": price,
            "funding_rate": 0.0001,
            "next_funding_ms": (T + 20000) * 1000,
        },
        **kw,
    )


def test_next_valid_only_pending_restart_and_no_replay():
    s = {}
    assert step_sniper(s, [signal()], [tick(9), tick(10), tick(11, float("nan"))]) == []
    s = json.loads(json.dumps(s, allow_nan=False))
    ticks = [tick(10), tick(11, 0), tick(12), tick(13)]
    events = step_sniper(s, [signal()], ticks)
    assert {e["bot_id"] for e in events} == {"sniper_v2_20x", "sniper_v2_50x"}
    for e in events:
        assert e["event"] == "OPEN"
        assert e["entry_sec"] == T + 12
        assert e["entry_price"] == pytest.approx(100.015)
        assert e["margin_usd"] <= 400
        assert e["risk_usd"] <= 25.001
        assert s["bots"][e["bot_id"]]["mtm_usd"] < 10000
    before = json.dumps(s, sort_keys=True)
    assert step_sniper(s, [signal()], ticks) == []
    assert json.dumps(s, sort_keys=True) == before


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"prob_up": 0.567}, "confidence"),
        ({"pred_bps": 12}, "cost"),
        ({"pred_bps": -30}, "cost"),
        ({"atr_pct": 0.05}, "volatility"),
        ({"squeeze": "LONG_SQUEEZE_RISK"}, "squeeze"),
        ({"tox": True}, "tox"),
        ({"decision_sec": T + 61}, "stale"),
        ({"decision_sec": T - 1}, "stale"),
        ({"pred_bps": float("nan")}, "invalid"),
        ({"prob_up": 1.01}, "invalid"),
    ],
)
def test_gates(changes, reason):
    s = {}
    assert step_sniper(s, [signal(**changes)], [tick(11)]) == []
    for b in s["bots"].values():
        assert b["rejects"][reason] == 1
    json.dumps(s, allow_nan=False)


def test_timeout_and_own_thresholds():
    s = {}
    assert step_sniper(s, [signal()], [tick(26)]) == []
    assert all(b["rejects"]["expired"] == 1 for b in s["bots"].values())
    for hz, p in [("1h", 0.56), ("15m", 0.57)]:
        events = step_sniper({}, [signal(horizon=hz, prob_up=p)], [tick(11)])
        assert [e["bot_id"] for e in events] == ["sniper_v2_20x"]


def test_funding_charged_once_short_and_exit_costs():
    s = {}
    events = step_sniper(
        s,
        [signal(prob_up=0.41, pred_bps=-25)],
        [tick(11, next_funding_ms=(T + 12) * 1000), tick(12, mark_price=None), tick(13), tick(14, 98)],
    )
    assert len(events) == 4
    for e in events[2:]:
        assert e["exit_reason"] == "TAKE_PROFIT"
        assert e["funding_usd"] == pytest.approx(e["notional_usd"] * 0.0001)
        assert e["exit_price"] > 98
        ratio = e["exit_price"] / e["entry_price"]
        expected = e["notional_usd"] * (1 - ratio + 0.0001 - 0.0005 * (1 + ratio))
        assert e["net_pnl_usd"] == pytest.approx(expected)
        assert s["bots"][e["bot_id"]]["equity_usd"] == pytest.approx(10000 + expected)


def test_mark_liquidation_and_gap():
    s = {}
    events = step_sniper(s, [signal()], [tick(11), tick(12, mark_price=90)])
    for e in events[2:]:
        assert e["exit_reason"] == "LIQUIDATED"
        assert e["net_pnl_usd"] == -e["margin_usd"]
        assert s["bots"][e["bot_id"]]["n_liquidations"] == 1
    events = step_sniper({}, [signal()], [tick(11), tick(100, 103)])
    assert [e["exit_reason"] for e in events[2:]] == ["DATA_GAP"] * 2
    assert all(e["net_pnl_usd"] < 0 for e in events[2:])


def test_cluster_limit_slippage_and_cooldown():
    s = {}
    events = step_sniper(
        s,
        [signal(), signal(symbol="ETHUSDT", prob_up=0.58)],
        [tick(11), tick(11, symbol="ETHUSDT"), tick(12, 99)],
    )
    assert len(events) == 4
    assert all(e["symbol"] == BTC for e in events)
    for e in events[2:]:
        assert e["exit_reason"] == "STOP_LOSS"
        assert e["exit_price"] < 99
    assert not step_sniper(s, [signal(close_sec=T + 900, decision_sec=T + 902)], [tick(903)])
    for b in s["bots"].values():
        assert b["rejects"] == {"cluster": 1, "cooldown": 1}
        assert b["max_dd_pct"] < 0


def test_time_exit_uses_elapsed_seconds_and_never_charges_twice():
    s = {}
    ticks = [tick(i) for i in range(11, 5412, 15)]
    events = step_sniper(s, [signal()], ticks)
    assert [e["exit_sec"] - e["entry_sec"] for e in events[2:]] == [3600, 5400]
    assert [e["bars_held"] for e in events[2:]] == [4, 6]
    assert all(e["exit_reason"] == "TIME_EXIT" for e in events[2:])
    assert not step_sniper(s, [signal()], ticks)


def test_require_known_radar_and_valid_funding_schedule():
    assert not step_sniper({}, [signal(squeeze="unexpected")], [tick(11)])
    assert not step_sniper({}, [signal()], [tick(11, funding_rate=None)])
    assert not step_sniper(
        {}, [signal(pred_bps=14)], [tick(11, funding_rate=0.0002, next_funding_ms=(T + 100) * 1000)]
    )


def test_late_signal_cannot_trade_using_replayed_ticks():
    s = {}
    assert not step_sniper(s, [], [tick(13)])
    assert not step_sniper(s, [signal()], [tick(11), tick(13), tick(14)])


def test_new_signal_does_not_replace_pending_fill_before_tick_replay():
    s = {}
    second = signal(close_sec=T + 900, decision_sec=T + 910)
    ticks = [tick(11), tick(12, 101.5), tick(911)]
    assert not step_sniper(s, [signal()], [])
    replay = step_sniper(s, [second], ticks)
    assert [e["entry_sec"] - T for e in replay if e["event"] == "OPEN"] == [11, 11, 911, 911]
    assert [e["exit_sec"] - T for e in replay if e["event"] == "CLOSE"] == [12, 12]
    assert not s["pending"]
    assert step_sniper({}, [second, signal()], ticks) == replay
    assert not step_sniper(s, [second], ticks)


def test_funding_uses_units_times_mark_at_boundary():
    events = step_sniper(
        {},
        [signal()],
        [tick(11, next_funding_ms=(T + 12) * 1000), tick(12, mark_price=100.25), tick(13, 101.5)],
    )
    assert len(events) == 4
    for e in events[2:]:
        assert e["funding_usd"] == pytest.approx(-e["notional_usd"] / e["entry_price"] * 100.25 * 0.0001)
