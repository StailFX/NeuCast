"""Offline regressions for the streaming decision and funding paths."""
import asyncio
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.highfreq.stream import daemon
from app.highfreq.stream.store import load_state, open_db, record_quotes
from tests.test_stream_store_metrics import _oi, _signal, _tick
from tools.stream_day_report import build_day_report


@pytest.fixture
def stream(tmp_path, monkeypatch):
    d = daemon.StreamingDaemon("unused", root=tmp_path, native_ws=True, sim_execution=True)
    d.db = open_db(tmp_path / "stream.sqlite3")
    d.state = load_state(d.db)
    d.bridge = Mock(send=AsyncMock())
    d.journal = daemon.ExecutionJournal(tmp_path)
    d.oi_radar = _oi()
    monkeypatch.setattr(daemon.time, "time", lambda: 3600.125)
    monkeypatch.setattr(daemon, "fetch_15m_perp_overlay", AsyncMock(return_value={}))
    monkeypatch.setattr(daemon, "fetch_1h_perp_signals", AsyncMock(return_value=[]))
    monkeypatch.setattr(d.cache, "evaluate_hft_bar_close", Mock(return_value=[_signal()]))
    yield d
    d.journal.close()
    d.db.close()


def test_live_radar_reaches_native_preview_and_opens_sniper_positions(stream):
    fresh = stream._prepare_fresh_signals([_signal()], 3600125, 1)
    assert fresh[0]["squeeze"] == "NORMAL"
    asyncio.run(stream._on_bar(dict(horizon="15m", close_sec=3600)))
    signal = json.loads(stream.db.execute("SELECT payload FROM signals").fetchone()[0])
    assert signal["squeeze"] == "NORMAL"
    events = record_quotes(stream.db, stream.state, [_tick(3601)], now_sec=3601)
    assert sum(e["event"] == "OPEN" for e in events) == 2


def test_15m_radar_swap_while_waiting_for_lock_preserves_halving_and_squeeze(stream, monkeypatch):
    symbols = daemon.MAJORS
    bar = dict(horizon="15m", bar_minutes=15, close_sec=3600, bucket_sec=2700,
               bars={s: [] for s in symbols}, feature_schema=1, feature_ns=10, model_ns=10,
               features={s: [0.0] * 40 for s in symbols}, toxicity=dict.fromkeys(symbols, False),
               predictions={s: dict(prob_up=0.65, pred_bps=20.0) for s in symbols})
    daemon.fetch_15m_perp_overlay.return_value = dict(
        overlay=dict.fromkeys(symbols, (0.65, 20.0)), atr_pct=dict.fromkeys(symbols, 0.004))
    bundle = SimpleNamespace(spec={"hysteresis_enter": 0.54, "hysteresis_exit": 0.51})
    monkeypatch.setattr(stream.cache, "get_hft_bundle", Mock(return_value=bundle))
    risk = Mock(wraps=stream._risk_filter_signals)
    monkeypatch.setattr(stream, "_risk_filter_signals", risk)
    initial = _oi(status="LONG_SQUEEZE_RISK")
    stream.oi_radar = initial

    async def exercise():
        evaluated = asyncio.Event()

        def evaluate(*args, **kwargs):
            rows = daemon.BundleCache.evaluate_hft_bar_close(stream.cache, *args, **kwargs)
            evaluated.set()
            return rows

        stream.cache.evaluate_hft_bar_close.side_effect = evaluate
        async with stream._state_lock:
            task = asyncio.create_task(stream._on_bar(bar))
            await asyncio.wait_for(evaluated.wait(), 1)
            stream.oi_radar = _oi(status="NORMAL")
        await task
        await asyncio.gather(*stream._bar_tasks)

    asyncio.run(exercise())
    preview = next(s for s in risk.call_args.args[0] if s["symbol"] == "BTCUSDT")
    stored = json.loads(stream.db.execute("SELECT payload FROM signals WHERE symbol='BTCUSDT' AND hz='15m'").fetchone()[0])
    for signal in (preview, stored):
        assert (signal["weight"], signal["squeeze"]) == (0.15, "LONG_SQUEEZE_RISK")
    assert stream.cache.evaluate_hft_bar_close.call_args.args[2] is not initial


def _idle_feeds(d):
    async def idle(_bridge):
        await d.stop.wait()

    d._reader = d._watermarks = d._mark_fallback = idle


def test_serve_refreshes_radar_retains_on_errors_and_cancels(monkeypatch, caplog):
    async def exercise():
        d = daemon.StreamingDaemon("unused", native_ws=True, oi_refresh_sec=0.001)
        _idle_feeds(d)
        d.oi_radar = _oi()
        observed = []
        blocked, cancelled = asyncio.Event(), asyncio.Event()

        async def fetch(dsn):
            observed.append(d.oi_radar)
            if len(observed) == 1:
                raise ConnectionError("offline")
            if len(observed) == 2:
                return []  # seed.fetch_oi_radar also returns [] on query errors.
            if len(observed) == 3:
                return _oi(3600, "OI_SURGE")
            blocked.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        monkeypatch.setattr(daemon, "fetch_oi_radar", fetch)
        serve = asyncio.create_task(d._serve(Mock()))
        try:
            await asyncio.wait_for(blocked.wait(), 1)
        finally:
            d.stop.set()
            await asyncio.wait_for(serve, 1)
        assert observed == [_oi(), _oi(), _oi(), _oi(3600, "OI_SURGE")]
        assert cancelled.is_set()
        assert "offline" in caplog.text

    asyncio.run(exercise())


def test_hourly_fetch_cannot_delay_15m_and_inherits_tox(stream, monkeypatch):
    async def exercise():
        started, release = asyncio.Event(), asyncio.Event()

        async def hourly(*args):
            started.set()
            await release.wait()
            return [_signal("1h")]

        monkeypatch.setattr(daemon, "fetch_1h_perp_signals", hourly)
        stream.cache.evaluate_hft_bar_close.return_value = [_signal(tox=True)]
        bar = asyncio.create_task(stream._on_bar(dict(horizon="15m", close_sec=3600)))
        try:
            await asyncio.wait_for(started.wait(), 1)
            assert bar.done()
            assert not stream._state_lock.locked()
            assert stream.bridge.send.await_args.args[0]["horizon"] == "15m"
            assert load_state(stream.db)["tox_15m"] == {"BTCUSDT:3600": True}
            assert len(stream._bar_tasks) == 1
        finally:
            release.set()
            await bar
            await asyncio.gather(*stream._bar_tasks)
        assert not stream._bar_tasks
        hourly_row = json.loads(stream.db.execute("SELECT payload FROM signals WHERE hz='1h'").fetchone()[0])
        assert hourly_row["tox"] is True
        assert hourly_row["squeeze"] == "NORMAL"
        assert set(stream.state["decision_lag_ms"]) == {"15m", "1h"}
        assert stream.bridge.send.await_count == 1

    asyncio.run(exercise())


def test_shutdown_cancels_tracked_hourly_fetch(stream, monkeypatch):
    async def exercise():
        _idle_feeds(stream)
        started = asyncio.Event()

        async def hourly(*args):
            started.set()
            await asyncio.Future()

        monkeypatch.setattr(daemon, "fetch_1h_perp_signals", hourly)
        serve = asyncio.create_task(stream._serve(stream.bridge))
        stream._schedule_bar(dict(horizon="15m", close_sec=3600))
        await asyncio.wait_for(started.wait(), 1)
        tasks = list(stream._bar_tasks)
        stream.stop.set()
        await asyncio.wait_for(serve, 1)
        assert len(tasks) == 1 and tasks[0].cancelled()
        assert not stream._bar_tasks
        assert stream.state["n_signals"] == 1

    asyncio.run(exercise())


def test_funding_history_upgrade_throttle_restart_and_boundary_report(tmp_path):
    path = tmp_path / "stream.sqlite3"
    db = open_db(path)
    state = load_state(db)
    record_quotes(db, state, [], now_sec=28000, flush_snapshot=True)
    db.execute("DROP TABLE IF EXISTS funding_marks")
    db.close()
    fill = dict(type="sim_execution", status="filled", symbol="BTCUSDT", horizon="1m",
                close_sec=28000, recv_ms=28000100, fill_price=100, delta_units=2, new_units=2)
    (tmp_path / "sim_execution.jsonl").write_text(json.dumps(fill) + "\n")
    assert build_day_report(tmp_path, start_sec=28799, end_sec=28801)["native_pnl"]["funding_usd"] == 0

    db = open_db(path)
    state = load_state(db)

    def quote(ts, due=28800000, rate=0.001, symbol="BTCUSDT"):
        return dict(_tick(ts, price=100, symbol=symbol), mark_price=125, funding_rate=rate,
                    next_funding_ms=due, n_updates=42)

    record_quotes(db, state, [quote(28490), quote(28491, symbol="ETHUSDT"), quote(28789), quote(28790, rate=0.002)],
                  now_sec=28790)
    db.close()
    db = open_db(path)
    try:
        state = load_state(db)
        record_quotes(db, state, [quote(28799, rate=0.002), quote(28800, 57600000), quote(28801, 57600000)],
                      now_sec=28801, flush_snapshot=True)
        rows = list(db.execute("SELECT symbol, ts_sec, payload FROM funding_marks ORDER BY ts_sec"))
        assert [(sym, ts) for sym, ts, _ in rows] == [
            ("BTCUSDT", 28490), ("ETHUSDT", 28491), ("BTCUSDT", 28790), ("BTCUSDT", 28800)]
        assert json.loads(rows[-1][2]) == {k: v for k, v in quote(28800, 57600000).items() if k != "n_updates"}
    finally:
        db.close()
    report = build_day_report(tmp_path, start_sec=28799, end_sec=28801)
    assert report["native_pnl"]["funding_usd"] == -0.5


def test_failed_funding_snapshot_rolls_back_both_writes(stream):
    stream.db.execute("CREATE TRIGGER reject_snapshot BEFORE INSERT ON snapshot "
                      "BEGIN SELECT RAISE(ABORT, 'snapshot failure'); END")
    with pytest.raises(sqlite3.IntegrityError, match="snapshot failure"):
        record_quotes(stream.db, stream.state, [_tick(3601)], now_sec=3601, flush_snapshot=True)
    assert stream.db.execute("SELECT COUNT(*) FROM funding_marks").fetchone() == (0,)
    stream.db.execute("DROP TRIGGER reject_snapshot")
    record_quotes(stream.db, stream.state, [_tick(3601)], now_sec=3601, flush_snapshot=True)
    assert stream.db.execute("SELECT ts_sec FROM funding_marks").fetchone() == (3601,)
