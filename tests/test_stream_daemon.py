import asyncio
import time
from pathlib import Path

import pytest

from app.highfreq.stream.daemon import StreamingDaemon
from app.highfreq.stream.seed import fetch_spot_seed, seed_bridge
from app.highfreq.stream.store import load_state, open_db
from app.highfreq.stream.ws_feeds import stream_url


def test_feed_urls_are_public_and_include_all_required_streams() -> None:
    spot, usdm = stream_url("spot"), stream_url("usdm")
    assert spot.startswith("wss://stream.binance.com:9443/stream?")
    assert usdm.startswith("wss://fstream.binance.com/stream?")
    for symbol in ("btcusdt", "ethusdt", "bnbusdt"):
        assert f"{symbol}@depth20@100ms" in spot and f"{symbol}@trade" in spot
        assert f"{symbol}@markPrice@1s" in usdm
    with pytest.raises(ValueError):
        stream_url("coinm")


class _FakeConn:
    def __init__(self) -> None:
        self.closed = False
        self.calls = []

    async def fetch(self, query, *args):
        self.calls.append((query, args))
        return [{"ts_sec": 100, "symbol": "BTCUSDT", "ofi": 1.0, "microprice": 10.0,
                 "depth_imb": 0.1, "spread_bps": 0.2, "trade_imb": -0.5, "n_updates": 3}]

    async def close(self):
        self.closed = True


def test_seed_is_read_only_and_switches_bridge_live(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = _FakeConn()
    seen = []

    async def connect(*args, **kwargs):
        assert kwargs["server_settings"]["default_transaction_read_only"] == "on"
        return conn

    monkeypatch.setattr("app.highfreq.stream.seed.asyncpg.connect", connect)

    class Bridge:
        async def send(self, payload):
            seen.append(payload)

    async def run():
        rows = await fetch_spot_seed("postgres://test", lookback_hours=1)
        assert rows[0]["op"] == "seed_spot_1s"
        assert await seed_bridge(Bridge(), "postgres://test", lookback_hours=1) == 1

    asyncio.run(run())
    assert seen[-1] == {"op": "go_live"}
    assert conn.closed is True


def test_daemon_processes_quote_and_bar_without_postgres_on_hot_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    daemon = StreamingDaemon("postgres://unused", root=tmp_path)
    daemon.db = open_db(tmp_path / "stream.sqlite3")
    daemon.state = load_state(daemon.db)
    close = int(time.time())
    daemon.cache.evaluate_hft_bar_close = lambda event, state, *args, **kwargs: [{
        "symbol": "BTCUSDT", "horizon": "1m", "close_sec": close,
        "prob_up": 0.6, "pred_bps": 20.0, "weight": 0.3,
        "gated_weight": 0.3, "tox": False, "atr_pct": None,
    }]

    async def run():
        await daemon._on_bar({"type": "bar_closed", "horizon": "1m", "bar_minutes": 1,
                              "bucket_sec": close - 60, "close_sec": close, "bars": {}})
        await daemon._on_message({"type": "usdm_quote", "symbol": "BTCUSDT", "ts_sec": close + 1,
                                  "microprice": 50000.0, "spread_bps": 0.2, "mark_price": 50000.0,
                                  "funding_rate": 0.0, "next_funding_ms": 7200000, "n_updates": 1})

    asyncio.run(run())
    assert daemon.state["n_signals"] == 1
    assert daemon.state["hft"]["books"]["1m"]["n_fills"] == 1
    assert daemon.state["candle_to_fill_lag_sec"]["books_1m"] == 1
    daemon.db.close()


def test_evaluation_timer_excludes_slow_overlay_and_separates_legacy(tmp_path, monkeypatch):
    from app.highfreq.stream.metrics import format_stream_metrics

    daemon = StreamingDaemon("unused", root=tmp_path)
    daemon.db = open_db(tmp_path / "sim.sqlite3")
    daemon.state = load_state(daemon.db)
    close, ns = 900, 0

    async def overlay(*args):
        nonlocal ns
        ns += 600_000_000
        return {}

    def evaluate(event, *args, **kwargs):
        nonlocal ns
        ns += 2_500_000
        return [dict(horizon="15m", symbol="BTCUSDT", close_sec=event["close_sec"],
                     prob_up=0.51, pred_bps=1, weight=0, tox=False, atr_pct=0.004)]

    monkeypatch.setattr("app.highfreq.stream.daemon.time.time", lambda: close + 0.7)
    monkeypatch.setattr("app.highfreq.stream.daemon.time.perf_counter_ns", lambda: ns)
    monkeypatch.setattr("app.highfreq.stream.daemon.fetch_15m_perp_overlay", overlay)
    monkeypatch.setattr(daemon.cache, "evaluate_hft_bar_close", evaluate)
    try:
        bar = dict(type="bar_closed", horizon="15m", close_sec=close)
        asyncio.run(daemon._on_bar(bar))
        close += 900
        asyncio.run(daemon._on_bar(dict(bar, close_sec=close, features={"BTCUSDT": [0]*40},
                                        feature_schema=1, feature_ns=32100)))
        metrics = format_stream_metrics(load_state(daemon.db))
        for path in ("legacy", "rust"):
            assert f'neucast_stream_evaluation_seconds{{horizon="15m",path="{path}"}} 0.0025\n' in metrics
        assert 'neucast_stream_feature_seconds{horizon="15m"} 3.21e-05\n' in metrics
    finally:
        daemon.db.close()


@pytest.mark.parametrize("seconds", [900, 3600])
def test_perp_pandas_runs_off_stream_loop(tmp_path, monkeypatch, seconds):
    import threading
    from urllib.parse import parse_qs, urlsplit

    import pandas as pd

    from app.highfreq.stream.bundle_cache import MAJORS, BundleCache
    from app.highfreq.stream.perp_overlay import fetch_1h_perp_signals, fetch_15m_perp_overlay
    from tests.test_stream_bundle_cache import _build_mock_klines_and_funding, _write_perp_bundle

    close = 1_700_096_400
    klines, funding = _build_mock_klines_and_funding(
        MAJORS, close_sec=close, bar_seconds=seconds, n_closed=90, n_funding=8)
    cache = BundleCache(tmp_path, tmp_path)
    slots = [f"{s}_PERP_15m" for s in MAJORS] if seconds == 900 else ["PERP_15P_1h"]
    for slot in slots:
        _write_perp_bundle(tmp_path, slot, bar_seconds=seconds, symbols=list(MAJORS))
    cache.preload()

    def getter(url):
        parts = urlsplit(url)
        sym = parse_qs(parts.query)["symbol"][0]
        return (klines if parts.path.endswith("/klines") else funding)[sym]

    loop_thread = threading.get_ident()
    calls = set()
    original = pd.DataFrame.__init__

    def observe(*args, **kwargs):
        calls.add(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "__init__", observe)
    if seconds == 900:
        spot = {s: [dict(bucket_sec=int(k[0])//1000, microprice_close=float(k[4]))
                    for k in klines[s][:-1]] for s in MAJORS}
        assert asyncio.run(fetch_15m_perp_overlay(cache, spot, close, http_get_json=getter))
    else:
        assert asyncio.run(fetch_1h_perp_signals(cache, close, symbols=MAJORS, http_get_json=getter))
    assert calls and loop_thread not in calls
