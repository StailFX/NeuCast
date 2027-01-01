"""Tests for StreamingDaemon compact_bars handshake and pre-WAL sim_target fast path."""

import asyncio
import sqlite3
import sys
import time
from unittest.mock import AsyncMock, Mock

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


def _make_filled_exec(target: dict, *, fill_price: float = 50_000.0) -> dict:
    decision_ms = target["decision_ms"]
    new_units = 0.02
    return {
        "type": "sim_execution",
        "status": "filled",
        "symbol": target["symbol"],
        "horizon": target["horizon"],
        "close_sec": target["close_sec"],
        "decision_ms": decision_ms,
        "weight": target["weight"],
        "old_units": target["old_units"],
        "event_ms": decision_ms + 5,
        "recv_ms": decision_ms + 10,
        "update_id": 1001,
        "new_units": new_units,
        "delta_units": new_units - target["old_units"],
        "turnover_usd": abs(new_units - target["old_units"]) * fill_price,
        "fill_price": fill_price,
    }


@pytest.fixture
def sim_batch(tmp_path, monkeypatch):
    d = daemon.StreamingDaemon("unused", root=tmp_path, native_ws=True, sim_execution=True)
    d.db = open_db(tmp_path / "stream.sqlite3")
    d.state = load_state(d.db)
    d.journal = daemon.ExecutionJournal(tmp_path)
    d.bridge = AsyncMock()
    close = 1_800_000_000
    monkeypatch.setattr(daemon.time, "time", lambda: close + 0.125)
    rows = [_make_signal(close, symbol=symbol) for symbol in ("BTCUSDT", "ETHUSDT")]
    d.cache.evaluate_hft_bar_close = lambda *a, **k: rows
    try:
        yield d, {"type": "bar_closed", "horizon": "1m", "close_sec": close}, rows
    finally:
        d.journal.close()
        d.db.close()


def test_serve_shutdown_preserves_bar_cancellation_at_send_completion(sim_batch, tmp_path):
    d, bar, _ = sim_batch
    messages = asyncio.Queue()
    messages.put_nowait(bar)
    d.bridge.recv.side_effect = messages.get
    bars = []

    async def idle(bridge):
        await asyncio.Event().wait()

    async def send(target):
        if target["symbol"] == "BTCUSDT":
            bars.extend(d._bar_tasks)
            messages.put_nowait(_make_filled_exec(target))
            d.stop.set()
            await asyncio.sleep(0)  # Complete as _serve cancels the waiting bar.

    d._watermarks = d._mark_fallback = idle
    d.bridge.send.side_effect = send
    asyncio.run(asyncio.wait_for(d._serve(d.bridge), timeout=2))
    assert [call.args[0]["symbol"] for call in d.bridge.send.await_args_list] == ["BTCUSDT"]
    assert len(bars) == 1 and bars[0].cancelled()
    assert d.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 0
    assert (tmp_path / "sim_execution.jsonl").read_bytes() == b""


@pytest.mark.parametrize("stop_after", [1, 2])
def test_stop_during_send_aborts_batch_before_next_send_or_commit(sim_batch, stop_after):
    d, bar, _ = sim_batch

    async def send(target):
        if d.bridge.send.await_count == stop_after:
            d.stop.set()

    d.bridge.send.side_effect = send
    asyncio.run(d._on_bar(bar))
    assert d.bridge.send.await_count == stop_after
    assert d.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 0


@pytest.mark.parametrize("invalid", [None, "0.1", False])
def test_invalid_gated_weight_rejects_batch_before_reserving_targets(sim_batch, invalid):
    d, bar, rows = sim_batch
    rows[1]["gated_weight"] = invalid
    d.journal.targets = Mock(wraps=d.journal.targets)

    asyncio.run(d._on_bar(bar))
    d.bridge.send.assert_not_awaited()
    d.journal.targets.assert_not_called()
    assert d.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 0
    assert not d.stop.is_set()


def test_multi_target_partial_send_failure_discards_concurrent_sim_execution(tmp_path, monkeypatch):
    d = daemon.StreamingDaemon("unused", root=tmp_path, sim_execution=True)
    d.db = open_db(tmp_path / "stream.sqlite3")
    d.state = load_state(d.db)
    d.journal = daemon.ExecutionJournal(tmp_path)

    close = int(time.time()) // 60 * 60
    clock_ms = close * 1000 + 125
    monkeypatch.setattr(daemon.time, "time", lambda: clock_ms / 1000)

    btc = _make_signal(close, symbol="BTCUSDT", weight=0.1)
    eth = _make_signal(close, symbol="ETHUSDT", weight=0.1)
    d.cache.evaluate_hft_bar_close = lambda *a, **k: [btc, eth]

    exec_tasks: list[asyncio.Task[None]] = []

    async def partial_send(payload):
        nonlocal clock_ms
        if payload["symbol"] == "BTCUSDT":
            clock_ms += 20
            fill_msg = _make_filled_exec(payload)
            exec_tasks.append(asyncio.create_task(d._on_message(fill_msg)))
            await asyncio.sleep(0)  # Let _on_message attempt to process fill concurrently.
            return
        raise asyncio.TimeoutError("ETH send timed out")

    d.bridge = AsyncMock()
    d.bridge.send.side_effect = partial_send

    async def run():
        await d._on_bar({"horizon": "1m", "close_sec": close})
        assert len(exec_tasks) == 1
        await asyncio.gather(*exec_tasks)

    try:
        asyncio.run(run())
        assert d.stop.is_set() is True
        assert d.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 0
        assert (tmp_path / "sim_execution.jsonl").read_bytes() == b""
    finally:
        d.journal.close()
        d.db.close()


def test_concurrent_on_bar_queued_on_lock_aborts_after_first_fails(tmp_path, monkeypatch):
    d = daemon.StreamingDaemon("unused", root=tmp_path, sim_execution=True)
    d.db = open_db(tmp_path / "stream.sqlite3")
    d.state = load_state(d.db)
    d.journal = daemon.ExecutionJournal(tmp_path)

    close = int(time.time()) // 60 * 60
    monkeypatch.setattr(daemon.time, "time", lambda: close + 0.125)

    def evaluate(event, *args, **kwargs):
        return [_make_signal(close, symbol=event["tag_symbol"])]

    d.cache.evaluate_hft_bar_close = evaluate

    gate = asyncio.Event()

    async def slow_fail_send(payload):
        gate.set()
        await asyncio.sleep(0.01)
        raise asyncio.TimeoutError("first bar send timed out")

    d.bridge = AsyncMock()
    d.bridge.send.side_effect = slow_fail_send

    async def run():
        t1 = asyncio.create_task(d._on_bar({"horizon": "1m", "close_sec": close, "tag_symbol": "BTCUSDT"}))
        await gate.wait()
        t2 = asyncio.create_task(d._on_bar({"horizon": "1m", "close_sec": close, "tag_symbol": "ETHUSDT"}))
        await asyncio.gather(t1, t2)

    try:
        asyncio.run(run())
        assert d.stop.is_set() is True
        assert d.bridge.send.await_count == 1
        assert d.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 0
    finally:
        d.journal.close()
        d.db.close()


def test_prevalidation_rejects_non_finite_extra_field_on_duplicate_before_dispatch(tmp_path, monkeypatch):
    d = daemon.StreamingDaemon("unused", root=tmp_path, sim_execution=True)
    d.db = open_db(tmp_path / "stream.sqlite3")
    d.state = load_state(d.db)
    d.journal = daemon.ExecutionJournal(tmp_path)
    d.bridge = AsyncMock()

    close = int(time.time()) // 60 * 60
    monkeypatch.setattr(daemon.time, "time", lambda: close + 0.125)

    valid = _make_signal(close, symbol="ETHUSDT", weight=0.1)
    bad_dup = _make_signal(close, symbol="ETHUSDT", weight=0.1, extra=float("nan"))
    d.cache.evaluate_hft_bar_close = lambda *a, **k: [valid, bad_dup]

    try:
        asyncio.run(d._on_bar({"horizon": "1m", "close_sec": close}))
        assert d.bridge.send.await_count == 0
        assert d.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 0
    finally:
        d.journal.close()
        d.db.close()


def test_record_decisions_sqlite_error_after_dispatch_halts_and_discards_sim_execution(tmp_path, monkeypatch):
    d = daemon.StreamingDaemon("unused", root=tmp_path, sim_execution=True)
    d.db = open_db(tmp_path / "stream.sqlite3")
    d.state = load_state(d.db)
    d.journal = daemon.ExecutionJournal(tmp_path)

    close = int(time.time()) // 60 * 60
    clock_ms = close * 1000 + 125
    monkeypatch.setattr(daemon.time, "time", lambda: clock_ms / 1000)

    d.cache.evaluate_hft_bar_close = lambda *a, **k: [_make_signal(close, symbol="BTCUSDT", weight=0.1)]
    exec_tasks: list[asyncio.Task[None]] = []

    async def send_and_enqueue_fill(payload):
        nonlocal clock_ms
        clock_ms += 20
        exec_tasks.append(asyncio.create_task(d._on_message(_make_filled_exec(payload))))
        await asyncio.sleep(0)

    def failing_record(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    d.bridge = AsyncMock()
    d.bridge.send.side_effect = send_and_enqueue_fill
    monkeypatch.setattr(daemon, "record_decisions", failing_record)

    async def run():
        await d._on_bar({"horizon": "1m", "close_sec": close})
        assert len(exec_tasks) == 1
        await asyncio.gather(*exec_tasks)

    try:
        asyncio.run(run())
        assert d.stop.is_set() is True
        assert d.db.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 0
        assert (tmp_path / "sim_execution.jsonl").read_bytes() == b""
    finally:
        d.journal.close()
        d.db.close()
