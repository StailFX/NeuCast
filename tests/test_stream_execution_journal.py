"""Native SIM gate parity, durable recovery, and wire compatibility."""
import asyncio
import json
import sys
from unittest.mock import AsyncMock, Mock

import pytest

from app.highfreq.stream import daemon
from app.highfreq.stream.execution import ExecutionJournal
from tests.test_stream_execution import CLOSE, FILL, NOW, SIGNAL
from tests.test_stream_store_metrics import _signal, _tick


@pytest.mark.parametrize("variant,old,gated,pred,spread,expected", [
    ("books", False, 0.0, 0.0, 3.0, 0.2),
    ("gated", False, 0.0, 20.0, 3.0, 0.0),
    ("gated", False, 0.1, 9.0, 3.0, 0.0),
    ("gated", False, 0.1, 9.0, 2.0, 0.1),
    ("gated", False, -0.1, -9.0, 2.0, -0.1),
    ("gated", True, 0.2, 9.0, 3.0, 0.1),
    ("gated", True, 0.05, 0.0, 3.0, 0.05),
    ("gated", True, -0.2, -9.0, 3.0, 0.0),
    ("gated", True, -0.2, -10.0, 3.0, -0.2),
    ("gated", True, 0.0, 0.0, 3.0, 0.0),
    ("gated", False, 0.1, 20.0, None, 0.0),
])
def test_native_gate_before_risk_and_journal(tmp_path, monkeypatch, variant, old, gated, pred, spread, expected):
    gated_path = tmp_path / "sim_execution_gated.jsonl"
    books_path = tmp_path / "sim_execution.jsonl"
    if old:
        journal = ExecutionJournal(tmp_path, filename=gated_path.name)
        try:
            journal.targets([SIGNAL], NOW)
            journal.record(FILL, NOW + 56)
        finally:
            journal.close()

    close = CLOSE + 60
    monkeypatch.setattr(daemon.time, "time", lambda: close + 0.125)
    bridge = AsyncMock()
    bridge.__aenter__.return_value = bridge
    bridge.recv.side_effect = [{"type": "ready"}, {"type": "sim_ready"}]
    monkeypatch.setattr(daemon, "StreamBridge", lambda binary: bridge)
    monkeypatch.setattr(daemon, "fetch_oi_radar", AsyncMock(return_value=[]))
    monkeypatch.setattr(daemon, "seed_bridge", AsyncMock())
    kwargs = {} if variant == "books" else {"sim_variant": variant}
    d = daemon.StreamingDaemon("unused", root=tmp_path, sim_execution=True, **kwargs)
    monkeypatch.setattr(d.cache, "preload", lambda: None)
    row = dict(_signal("1m", symbol="ETHUSDT", close_sec=close, weight=0.2, pred_bps=pred), gated_weight=gated)
    monkeypatch.setattr(d.cache, "evaluate_hft_bar_close", Mock(return_value=[row]))
    risk = Mock(wraps=d._risk_filter_signals)
    monkeypatch.setattr(d, "_risk_filter_signals", risk)

    async def serve(_bridge):
        if spread is not None:
            await d._on_message(dict(_tick(close, symbol="ETHUSDT"), type="usdm_quote", spread_bps=spread))
        await d._on_bar(dict(horizon="1m", close_sec=close))
        stored = json.loads(d.db.execute("SELECT payload FROM signals").fetchone()[0])
        assert (stored["weight"], stored["gated_weight"]) == (0.2, gated)

    monkeypatch.setattr(d, "_serve", serve)
    asyncio.run(d.run())
    assert books_path.exists() == (variant == "books")
    assert gated_path.exists() == (variant == "gated")
    assert risk.call_args.args[0][0]["weight"] == expected
    sent = [call.args[0] for call in bridge.send.await_args_list if call.args[0]["op"] == "sim_target"]
    if expected == (0.1 if old else 0.0):
        assert sent == []
    else:
        assert sent == [dict(op="sim_target", symbol="ETHUSDT", horizon="1m", close_sec=close,
                             decision_ms=close * 1000 + 125, old_units=1.0 if old else 0.0, weight=expected)]


@pytest.mark.parametrize("old,target,age_ms,limit_ms,expected", [
    (0.0, 0.1, 600_000, None, 0.0),
    (0.1, 0.2, 2501, None, 0.1),
    (0.1, -0.2, 2501, None, 0.0),
    (0.1, 0.05, 2501, None, 0.05),
    (0.1, 0.0, 2501, None, 0.0),
    (0.1, 0.05, None, None, 0.05),
    (0.1, 0.0, None, None, 0.0),
    (0.0, 0.1, 2500, None, 0.1),
    (0.0, 0.1, 501, 500, 0.0),
    (0.0, 0.1, 3000, 3000, 0.1),
])
def test_gated_exposure_requires_fresh_spread(tmp_path, old, target, age_ms, limit_ms, expected):
    d = daemon.StreamingDaemon("unused", root=tmp_path, sim_execution=True, sim_variant="gated")
    d.state = {}
    d.journal = ExecutionJournal(tmp_path, filename="sim_execution_gated.jsonl")
    try:
        if old:
            d.journal.targets([SIGNAL], NOW)
            d.journal.record(FILL, NOW + 56)
        if limit_ms is not None:
            d.risk = daemon.PreTradeRiskGuard(daemon.RiskLimits(max_quote_age_ms=limit_ms), is_dry_run_only=True)
        decision_ms = NOW + 600_000
        if age_ms is not None:
            recv_ms = decision_ms - age_ms
            tick = _tick(recv_ms // 1000, symbol=SIGNAL["symbol"])
            d._risk_quotes[SIGNAL["symbol"]] = daemon._raw_quote(tick, recv_ms)
        signal = dict(SIGNAL, close_sec=CLOSE + 600, gated_weight=target, pred_bps=-20 if target < 0 else 20)
        assert d._gated_signal(signal, decision_ms)["weight"] == expected
        if age_ms == 2500:
            d._monotonic_risk_ms(decision_ms + 1)
            assert d._gated_signal(signal, decision_ms)["weight"] == old
    finally:
        d.journal.close()


def test_native_variant_validation_and_env(monkeypatch):
    with pytest.raises(ValueError, match="sim_variant"):
        daemon.StreamingDaemon("unused", sim_variant="invalid")
    monkeypatch.setenv("NEUCAST_SIM_VARIANT", "gated")
    monkeypatch.setattr(sys, "argv", ["daemon", "--dsn", "unused"])
    run = AsyncMock()
    monkeypatch.setattr(daemon.StreamingDaemon, "run", lambda self: run(self.sim_variant))
    daemon.main()
    run.assert_awaited_once_with("gated")
