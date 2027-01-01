"""Rust JSONL -> real portable bundles -> SIM ledger, including a causal prefix check."""

import asyncio
import json

import pandas as pd
import pytest

from app.highfreq.stream.bundle_cache import MAJORS
from app.highfreq.stream.daemon import StreamingDaemon
from app.highfreq.stream.metrics import format_stream_metrics
from app.highfreq.stream.store import load_state, open_db
from tests.test_stream_bundle_cache import _write_hft_bundle
from tests.test_stream_core_contract import _run_ops

CLOSE = 1_700_006_460  # final bar opens at 00:00 UTC


def _seed():
    for minute in range(61):
        for sym in MAJORS:
            for sec in (*range(47), 58):
                yield dict(op="seed_spot_1s", symbol=sym, ts_sec=CLOSE - (61-minute)*60 + sec,
                           microprice=1, ofi=0, spread_bps=0, trade_imb=0, depth_imb=0, n_updates=1)
    yield {"op": "go_live"}
    yield {"op": "watermark", "now_ms": CLOSE * 1000 + 250}


def test_stream_prefix_and_no_pandas_through_ledger(tmp_path, monkeypatch):
    ops = list(_seed())
    ready, event = _run_ops(ops)
    assert ready["bars_1m"] == 60 and event["close_sec"] == CLOSE
    for sym in MAJORS:
        assert event["features"][sym] == [0]*13 + [1] + [0]*15 + [1] + [0]*10
        _write_hft_bundle(tmp_path, sym, 1)
    future = [dict(op="ws", venue="spot", recv_ms=(CLOSE + i) * 1000,
                   msg=dict(s=s, bids=[[198, 10]], asks=[[200, 1]]))
              for i in range(60) for s in MAJORS]
    _, first, second = _run_ops(ops + future + [dict(op="watermark", now_ms=(CLOSE + 60)*1000 + 250)])
    assert first["features"] == event["features"] != second["features"]
    daemon = StreamingDaemon("unused", root=tmp_path, hft_weights_root=tmp_path)
    daemon.cache.preload()
    daemon.db = open_db(tmp_path / "sim.sqlite3")
    try:
        daemon.state = load_state(daemon.db)
        legacy = {key: value for key, value in event.items() if key != "toxicity" and not key.startswith("feature")}
        expected = daemon.cache.evaluate_hft_bar_close(legacy, daemon.state["hft"])
        assert len(expected) == 3

        def forbidden(*args, **kwargs):
            pytest.fail("pandas invoked on Rust feature path")

        monkeypatch.setattr(pd.DataFrame, "__init__", forbidden)
        monkeypatch.setattr(pd.Series, "__init__", forbidden)
        monkeypatch.setattr("app.highfreq.stream.daemon.time.time", lambda: CLOSE + 0.125)
        asyncio.run(daemon._on_bar(event))
        saved = [json.loads(row[0]) for row in daemon.db.execute("SELECT payload FROM signals")]
        assert len(saved) == 3
        for signal in expected:
            stored = next(r for r in saved if r["symbol"] == signal["symbol"])
            assert {k: stored[k] for k in signal} == pytest.approx(signal)
        metrics = format_stream_metrics(load_state(daemon.db))
        assert 'neucast_stream_feature_seconds{horizon="1m"}' in metrics
        assert 'neucast_stream_evaluation_seconds{horizon="1m",path="rust"}' in metrics
    finally:
        daemon.db.close()


def test_tick_scale_bollinger_mean_after_evictions():
    import numpy as np
    from tests.test_stream_core_contract import _check_vectors

    prices = 100_000 + np.random.default_rng(451).normal(0, 0.01, (3, 61))
    ops = list(_seed())
    for op in ops[:-2]:
        minute = (op["ts_sec"] - CLOSE) // 60
        op["microprice"] = prices[MAJORS.index(op["symbol"]), minute]
    _, event = _run_ops(ops)
    _check_vectors(event)
