import json

import pytest

from app.highfreq.stream.metrics import format_stream_metrics
from app.highfreq.stream.sim_accounting import compute_native_pnl
from app.highfreq.stream.store import SCHEMA, open_db
from tools.stream_day_report import build_day_report

SYM = "ETHUSDT"
DUE = 8 * 3600 * 1000


def fill(ms, price=1001, old=0., new=1., **kwargs):
    return dict(type="sim_execution", status="filled", symbol=SYM, horizon="1m",
                recv_ms=ms, close_sec=ms // 1000, weight=new / 10, old_units=old, new_units=new,
                delta_units=new - old, fill_price=price, turnover_usd=abs(new - old) * price) | kwargs


def quote(ms, price, **kwargs):
    return dict(ts_ms=ms, symbol=SYM, mark_price=price, **kwargs)


def test_native_round_trip_vwap_only_and_fee_sensitivities():
    rows = [fill(10), fill(11, status="expired"), fill(20, 1005, 1, 0)]
    pnl = compute_native_pnl(rows)
    assert pnl["fee_tier_sensitivity_only"] is True
    assert pnl["by_horizon"]["5m"]["n_fills"] == 0
    assert pnl["by_horizon"]["15m"]["equity_usd"]["retail"] == 10_000
    for book in [pnl, pnl["by_horizon"]["1m"]]:
        assert book["n_fills"] == 2
        assert book["open_units"] == {}
        assert book["gross_pnl_usd"] == 4
        assert book["turnover_usd"] == 2006
        fees = {"rebate": -0.1003, "zero": 0, "maker": 0.4012, "retail": 1.003}
        assert book["fees_usd"] == pytest.approx(fees)
        for tier, fee in fees.items():
            assert book["net_pnl_usd"][tier] == pytest.approx(4 - fee)
            assert book["equity_usd"][tier] == pytest.approx(10_004 - fee)
        assert book["max_dd_pct"]["retail"] == pytest.approx(-0.005005)


def test_cross_horizon_marks_funding_once_at_announced_rate_and_drawdown():
    rows = [fill(10, 1000), fill(20, 1000, new=-2, horizon="5m")]
    marks = [dict(symbol=SYM, ts_sec=1, microprice=1100, next_funding_ms=DUE, funding_rate=.002),
             quote(DUE - 1, 1100, next_funding_ms=DUE, funding_rate=.001),
             quote(DUE, 1000, next_funding_ms=2 * DUE, funding_rate=-.002),
             quote(DUE, 1000), quote(2 * DUE, 1050), quote(2 * DUE + 1, 1050)]
    pnl = compute_native_pnl(rows, marks)
    long = pnl["by_horizon"]["1m"]
    assert long["funding_usd"] == pytest.approx(1.1)
    assert long["max_dd_pct"]["zero"] == pytest.approx(-101 / 10100 * 100)
    assert pnl["by_horizon"]["5m"]["funding_usd"] == pytest.approx(-2.2)
    assert pnl["open_units"] == {SYM: -1}
    assert pnl["gross_pnl_usd"] == -50
    assert pnl["net_pnl_usd"]["zero"] == pytest.approx(-51.1)
    assert pnl["max_dd_pct"]["zero"] == pytest.approx(-1)


def test_delayed_settlement_uses_position_before_boundary_even_if_closed():
    marks = [quote(1, 1000, next_funding_ms=DUE, funding_rate=.01), quote(DUE + 50, 900)]
    pnl = compute_native_pnl([fill(2), fill(DUE + 1, 1005, 1, 0)], marks)
    assert pnl["funding_usd"] == -9
    assert pnl["gross_pnl_usd"] == 4


def test_gate_rejects_marginal_entry_without_phantom_exit_and_can_flatten_flip():
    rows = [fill(1000), fill(2000, 1005, 1, 0), fill(3000, 1000, new=-1), fill(4000, 995, -1, 1)]
    signals = [dict(symbol=SYM, horizon="1m", close_sec=i, pred_bps=pred, spread_bps=1)
               for i, pred in enumerate([7, 0, -8, 1], 1)]
    pnl = compute_native_pnl(rows, signals=signals)
    assert pnl["n_fills"] == 4
    gated = pnl["gated"]
    assert gated["n_blocked"] == 2
    assert gated["n_fills"] == 2
    assert gated["open_units"] == {}
    assert gated["turnover_usd"] == 1995
    assert gated["gross_pnl_usd"] == 5


def test_report_uses_quote_times_and_window_inventory_and_exports_optional_gauges(tmp_path):
    with open_db(tmp_path / "stream.sqlite3") as db:
        db.execute("INSERT INTO snapshot VALUES(1,?)",
                   (json.dumps(dict(schema=SCHEMA, is_paper_only=True)),))
        for event in [dict(event="OPEN", entry_sec=2, symbol=SYM, microprice=1002),
                      dict(event="HFT_FILL", ts_sec=3, symbol=SYM, mark_price=1004,
                           funding_rate=.01, next_funding_ms=4000),
                      dict(event="HFT_FILL", ts_sec=3, symbol=SYM, fill_price=9999)]:
            db.execute("INSERT INTO events(payload) VALUES (?)", (json.dumps(event),))
    rows = [fill(1000), fill(5000, 1100, 1, 0, close_sec=4)]
    (tmp_path / "sim_execution.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = build_day_report(tmp_path, start_sec=2, end_sec=5,
                              marks=[quote(4000, 1010), quote(5000, 2000)])
    pnl = report["native_pnl"]
    assert report["native_outcomes"]["total"] == 1
    assert pnl["n_fills"] == 0
    assert pnl["gross_pnl_usd"] == 9
    assert pnl["funding_usd"] == pytest.approx(-10.1)
    assert pnl["open_units"] == {SYM: 1}
    assert "native_" not in format_stream_metrics({})
    metrics = format_stream_metrics(report)
    for name in ("native_equity_usd", "native_turnover_usd"):
        assert f"# HELP neucast_stream_{name} " in metrics
        assert f"# TYPE neucast_stream_{name} gauge" in metrics
    assert 'neucast_stream_native_equity_usd{horizon="1m",tier="zero"} 9998.900000' in metrics
    assert 'neucast_stream_native_turnover_usd{horizon="1m"} 0' in metrics


def test_gate_uses_latest_causal_spread_and_known_signal_only():
    rows = [fill(1000), fill(2000, 1005, 1, 0), fill(3000)]
    signals = [dict(symbol=SYM, horizon="1m", close_sec=1, pred_bps=8),
               dict(symbol=SYM, horizon="1m", close_sec=3, pred_bps=1, decision_ms=3010)]
    marks = [quote(900, 1000, spread_bps=3), quote(1100, 1002, spread_bps=.1)]
    pnl = compute_native_pnl(rows, marks, signals)
    assert pnl["gated"]["n_blocked"] == 1
    assert pnl["gated"]["n_fills"] == 1
    assert pnl["gated"]["open_units"] == {SYM: 1}


def test_mark_only_carry_and_close_sec_fill_fallback():
    row = fill(1000, 1002, old=1, new=0)
    del row["recv_ms"]
    pnl = compute_native_pnl([row], [quote(900, 990)])
    assert pnl["open_units"] == {}
    assert pnl["gross_pnl_usd"] == 12


def test_same_timestamp_mark_takes_precedence_over_snapshot_mid_for_funding_and_dd():
    marks = [quote(20, 1000, next_funding_ms=DUE, funding_rate=.001),
             dict(ts_ms=DUE, symbol=SYM, microprice=500), quote(DUE, 1000)]
    pnl = compute_native_pnl([fill(10, 1000)], marks)
    assert pnl["funding_usd"] == -1
    assert pnl["max_dd_pct"]["zero"] == pytest.approx(-.01)


def test_late_proxy_spread_cannot_gate_earlier_native_execution(tmp_path):
    with open_db(tmp_path / "stream.sqlite3") as db:
        state = dict(schema=SCHEMA, is_paper_only=True,
                     hft=dict(quotes={SYM: dict(ts_sec=3, mid=1004)}))
        db.execute("INSERT INTO snapshot VALUES(1,?)", (json.dumps(state),))
        db.execute("INSERT INTO signals VALUES(?,?,?,?)",
                   (SYM, "1m", 1, json.dumps(dict(pred_bps=8, decision_ms=1010))))
        event = dict(event="HFT_FILL", ts_sec=1, observed_ms=1500, symbol=SYM, spread_bps=8)
        db.execute("INSERT INTO events(payload) VALUES (?)", (json.dumps(event),))
    (tmp_path / "sim_execution.jsonl").write_text(json.dumps(fill(1100)) + "\n")
    pnl = build_day_report(tmp_path, start_sec=1, end_sec=4,
                           marks=[quote(990, 1000, spread_bps=.5)])["native_pnl"]
    assert pnl["gated"]["n_fills"] == 1
    assert pnl["gated"]["gross_pnl_usd"] == 3
