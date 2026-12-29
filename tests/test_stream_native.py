"""Native feed handshake, execution ordering and failure isolation without sockets."""
import asyncio
import time
from unittest.mock import AsyncMock

import pytest

from app.highfreq.stream import daemon
from app.highfreq.stream.store import load_state, open_db


def test_native_feed_handshake_replaces_python_and_fails_on_eof(tmp_path, monkeypatch):
    bridge = AsyncMock()
    bridge.__aenter__.return_value = bridge
    bridge.recv.side_effect = [{"type": "ready"}, {"type": "sim_ready"}, {"type": "native_ready"}, None]
    monkeypatch.setattr(daemon, "StreamBridge", lambda binary: bridge)
    monkeypatch.setattr(daemon, "fetch_oi_radar", AsyncMock(return_value=[]))
    monkeypatch.setattr(daemon, "seed_bridge", AsyncMock())
    monkeypatch.setattr(daemon, "fetch_rest_mark_prices", lambda syms: [])
    monkeypatch.setattr(daemon, "run_feeds", AsyncMock())
    d = daemon.StreamingDaemon("unused", root=tmp_path, native_ws=True, sim_execution=True)
    monkeypatch.setattr(d.cache, "preload", lambda: None)
    with pytest.raises(RuntimeError, match="stream-core"):
        asyncio.run(asyncio.wait_for(d.run(), timeout=2))
    assert [c.args[0]["op"] for c in bridge.send.await_args_list][:2] == ["start_execution", "start_feeds"]
    daemon.run_feeds.assert_not_called()
    assert d.db is None


def test_native_rejects_stale_binary(tmp_path):
    d = daemon.StreamingDaemon("unused", root=tmp_path, native_ws=True)
    bridge = AsyncMock()
    bridge.recv.side_effect = [{"type": "ready"}, {"type": "usdm_quote"}]
    with pytest.raises(RuntimeError, match="native_ready"):
        asyncio.run(d._start_native(bridge))


def test_submit_once_after_accept_and_keep_primary_books_isolated(tmp_path, monkeypatch):
    d = daemon.StreamingDaemon("unused", root=tmp_path, sim_execution=True, prom_out=tmp_path / "test.prom")
    d.db = open_db(tmp_path / "stream.sqlite3")
    d.state = load_state(d.db)
    d.bridge = AsyncMock()
    d.journal = daemon.ExecutionJournal(tmp_path)
    close = int(time.time()) // 60 * 60
    clock = close * 1000 + 100
    monkeypatch.setattr(daemon.time, "time_ns", lambda: clock * 1_000_000)
    signal = dict(symbol="ETHUSDT", horizon="1m", close_sec=close, weight=0.1,
                  gated_weight=0.0, prob_up=0.75, pred_bps=20.0, tox=False, atr_pct=None)
    d.cache.evaluate_hft_bar_close = lambda *a, **k: [signal, dict(signal, symbol="INVALID")]
    bar = dict(horizon="1m", close_sec=close)

    async def accept():
        nonlocal clock
        await d._on_bar(bar)
        await d._on_bar(bar)
        assert d.bridge.send.await_count == 1
        cmd = d.bridge.send.await_args.args[0]
        assert cmd.pop("op") == "sim_target" and cmd["weight"] == 0.1
        assert d.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 1
        clock += 1500
        await d._on_message(dict(cmd, type="sim_execution", status="expired"))
        assert d.state["hft"]["books"]["1m"]["n_fills"] == 0
        assert "neucast_stream_sim_expired_total 1" in d.prom_out.read_text()

    try:
        asyncio.run(accept())
    finally:
        d.journal.close()
        d.db.close()
