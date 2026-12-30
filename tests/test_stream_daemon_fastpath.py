"""Tests for StreamingDaemon compact_bars handshake and pre-WAL sim_target fast path."""

import asyncio
import sys
import time
from unittest.mock import AsyncMock

import pytest

from app.highfreq.stream import daemon
from app.highfreq.stream.store import load_state, open_db


def _make_signal(close: int, **kw):
    return dict(
        {
            "symbol": "ETHUSDT",
            "horizon": "1m",
            "close_sec": close,
            "weight": 0.1,
            "gated_weight": 0.0,
            "prob_up": 0.75,
            "pred_bps": 20.0,
            "tox": False,
            "atr_pct": None,
        },
        **kw,
    )


def test_sim_target_dispatched_before_sqlite_wal_write(tmp_path, monkeypatch):
    d = daemon.StreamingDaemon("unused", root=tmp_path, sim_execution=True, prom_out=tmp_path / "test.prom")
    d.db = open_db(tmp_path / "stream.sqlite3")
    d.state = load_state(d.db)
    d.journal = daemon.ExecutionJournal(tmp_path)

    close = int(time.time()) // 60 * 60
    clock_ms = close * 1000 + 125
    monkeypatch.setattr(daemon.time, "time", lambda: clock_ms / 1000)

    order: list[str] = []
    sent: list[dict] = []

    async def spy_send(payload):
        order.append("bridge_send")
        sent.append(payload)
        # Prove SQLite signals table has NOT been written when sim_target is sent.
        assert d.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 0

    real_record = daemon.record_decisions

    def spy_record(*args, **kwargs):
        order.append("record_decisions")
        return real_record(*args, **kwargs)

    d.bridge = AsyncMock()
    d.bridge.send.side_effect = spy_send
    monkeypatch.setattr(daemon, "record_decisions", spy_record)

    sig = _make_signal(close)
    d.cache.evaluate_hft_bar_close = lambda *a, **k: [sig]

    try:
        asyncio.run(d._on_bar({"horizon": "1m", "close_sec": close}))
        assert order == ["bridge_send", "record_decisions"]
        assert len(sent) == 1
        assert sent[0]["op"] == "sim_target"
        assert sent[0]["symbol"] == "ETHUSDT"
        assert sent[0]["decision_ms"] == clock_ms
        assert d.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 1
    finally:
        d.journal.close()
        d.db.close()


def test_duplicate_bar_and_invalid_signals_deduplicated_and_validated_pre_wal(tmp_path, monkeypatch):
    d = daemon.StreamingDaemon("unused", root=tmp_path, sim_execution=True)
    d.db = open_db(tmp_path / "stream.sqlite3")
    d.state = load_state(d.db)
    d.bridge = AsyncMock()
    d.journal = daemon.ExecutionJournal(tmp_path)

    close = int(time.time()) // 60 * 60
    monkeypatch.setattr(daemon.time, "time", lambda: close + 0.125)

    valid = _make_signal(close, weight=0.1)
    dup_in_batch = _make_signal(close, weight=0.2)
    invalid_sym = _make_signal(close, symbol="INVALID")
    bad_weight = _make_signal(close, symbol="BTCUSDT", weight=0.5)
    stale = _make_signal(close - 100, symbol="BNBUSDT")

    d.cache.evaluate_hft_bar_close = lambda *a, **k: [valid, dup_in_batch, invalid_sym, bad_weight, stale]
    bar = {"horizon": "1m", "close_sec": close}

    async def run():
        await d._on_bar(bar)
        await d._on_bar(bar)
        assert d.bridge.send.await_count == 1
        cmd = d.bridge.send.await_args.args[0]
        assert cmd["op"] == "sim_target"
        assert cmd["symbol"] == "ETHUSDT"
        assert cmd["weight"] == 0.1
        assert d.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 1

    try:
        asyncio.run(run())
    finally:
        d.journal.close()
        d.db.close()


def test_compact_bars_handshake_precedes_start_feeds_and_is_opt_in(tmp_path):
    # Opt-in compact_bars=True negotiates compact_bars before start_feeds.
    d_compact = daemon.StreamingDaemon("unused", root=tmp_path, native_ws=True, sim_execution=True, compact_bars=True)
    bridge = AsyncMock()
    bridge.recv.side_effect = [
        {"type": "ready"},
        {"type": "compact_ready"},
        {"type": "sim_ready"},
        {"type": "native_ready"},
    ]
    asyncio.run(d_compact._start_native(bridge))
    ops = [call.args[0]["op"] for call in bridge.send.await_args_list]
    assert ops == ["compact_bars", "start_execution", "start_feeds"]
    assert ops.index("compact_bars") < ops.index("start_feeds")

    # Missing compact_ready raises cleanly.
    bridge_bad = AsyncMock()
    bridge_bad.recv.side_effect = [{"type": "ready"}, {"type": "usdm_quote"}]
    with pytest.raises(RuntimeError, match="compact_ready"):
        asyncio.run(d_compact._start_native(bridge_bad))

    # Default compact_bars=False keeps legacy handshake unchanged.
    d_default = daemon.StreamingDaemon("unused", root=tmp_path, native_ws=True, sim_execution=True)
    assert d_default.compact_bars is False
    bridge_legacy = AsyncMock()
    bridge_legacy.recv.side_effect = [{"type": "ready"}, {"type": "sim_ready"}, {"type": "native_ready"}]
    asyncio.run(d_default._start_native(bridge_legacy))
    assert [call.args[0]["op"] for call in bridge_legacy.send.await_args_list] == ["start_execution", "start_feeds"]


def test_main_reads_neucast_compact_bars_env(tmp_path, monkeypatch):
    captured = {}

    class FakeDaemon:
        def __init__(self, dsn, **kwargs):
            captured["dsn"] = dsn
            captured["kwargs"] = kwargs

        async def run(self):
            return None

    monkeypatch.setattr(daemon, "StreamingDaemon", FakeDaemon)
    monkeypatch.setattr(sys, "argv", ["daemon", "--dsn", "postgres://test", "--root", str(tmp_path)])
    monkeypatch.setenv("NEUCAST_COMPACT_BARS", "1")
    daemon.main()
    assert captured["kwargs"]["compact_bars"] is True

    monkeypatch.delenv("NEUCAST_COMPACT_BARS", raising=False)
    daemon.main()
    assert captured["kwargs"]["compact_bars"] is False


def test_bridge_send_timeout_halts_stop_without_persisting_signal(tmp_path, monkeypatch):
    d = daemon.StreamingDaemon("unused", root=tmp_path, sim_execution=True)
    d.db = open_db(tmp_path / "stream.sqlite3")
    d.state = load_state(d.db)
    d.journal = daemon.ExecutionJournal(tmp_path)
    d.bridge = AsyncMock()
    d.bridge.send.side_effect = asyncio.TimeoutError("bridge send timed out")

    close = int(time.time()) // 60 * 60
    monkeypatch.setattr(daemon.time, "time", lambda: close + 0.125)
    d.cache.evaluate_hft_bar_close = lambda *a, **k: [_make_signal(close)]

    try:
        asyncio.run(d._on_bar({"horizon": "1m", "close_sec": close}))
        assert d.stop.is_set() is True
        assert d.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 0
        assert (tmp_path / "sim_execution.jsonl").read_text() == ""
    finally:
        d.journal.close()
        d.db.close()
