"""Offline JSONL contracts for the public fast feeds and SIM sweeps."""

import asyncio
import time

import pytest

from app.highfreq.stream.bridge import StreamBridge
from tests.test_stream_core_contract import _binary, _run_ops

SEED = dict(op="seed_book", venue="usdm", symbol="ETHUSDT", last_update_id=10,
            bids=[["999", "1"], ["998", "1"]], asks=[["1001", "1"], ["1002", "1"]])
LIVE = {"op": "go_live"}


def frame(ts, suffix, **fields):
    data = {"E": ts, "s": "ETHUSDT", **fields}
    return dict(op="ws", venue="usdm", recv_ms=ts,
                msg={"stream": f"ethusdt@{suffix}", "data": data})


def ticker(ts, u):
    return frame(ts, "bookTicker", e="bookTicker", u=u, b="999", B="2", a="1001", A="0.25")


def diff(ts, first, last, prev, suffix="depth@0ms"):
    return frame(ts, suffix, e="depthUpdate", U=first, u=last, pu=prev, b=[], a=[[1001, 0.5]])


def target(ts, weight=0.1):
    return dict(op="sim_target", symbol="ETHUSDT", horizon="1m",
                close_sec=ts // 60000 * 60, decision_ms=ts, weight=weight, old_units=0.0)


@pytest.mark.parametrize("weight,status", [(0.1, "filled"), (0.2, "insufficient_depth")])
def test_ticker_sweeps_seeded_depth_only_after_decision(weight, status):
    _binary()
    now = time.time_ns() // 1_000_000
    events = _run_ops([LIVE, SEED, {"op": "start_execution"}, target(now - 50, weight),
                       ticker(now - 50, 11), ticker(now - 20, 12)])
    assert events[1] == dict(type="book_seeded", venue="usdm", symbol="ETHUSDT", synced=True)
    fills = [e for e in events if e["type"] == "sim_execution"]
    assert len(fills) == 1
    assert (fills[0]["status"], fills[0]["update_id"]) == (status, 12)
    if status == "filled":
        assert fills[0]["fill_price"] == 1001.75


@pytest.mark.parametrize("suffix", ["depth", "depth@100ms", "depth@0ms"])
def test_buffer_bridge_gap_and_recovery(suffix):
    _binary()
    now = time.time_ns() // 1_000_000
    events = _run_ops([
        LIVE, diff(now - 100, 9, 12, 8), SEED, {"op": "start_execution"}, target(now - 80),
        diff(now - 60, 13, 14, 11, suffix), ticker(now - 50, 15),
        diff(now - 40, 15, 16, 14), dict(op="watermark", now_ms=now + 2000),
        dict(SEED, last_update_id=17), diff(now - 10, 17, 18, 16, suffix),
    ])
    assert [e["type"] for e in events] == [
        "ready", "book_seeded", "sim_ready", "book_desync", "book_seeded", "sim_execution",
    ]
    assert events[3] == dict(type="book_desync", venue="usdm", symbol="ETHUSDT")
    assert events[-1]["update_id"] == 18
    assert events[-1]["fill_price"] == 1001.5


def test_unsynced_and_malformed_books_never_become_partial_quotes():
    invalid = dict(SEED, asks=[[999, 1]])
    raw = frame(1000, "depth@100ms", U=10, u=11, b=[[999, 1]], a=[[1001, 1]])
    events = _run_ops([LIVE, raw, ticker(1010, 12), invalid, ticker(1020, 13),
                       dict(op="watermark", now_ms=3000)])
    assert events[1:] == [dict(type="book_seeded", venue="usdm", symbol="ETHUSDT", synced=False)]


def test_auto_watermark_closes_idle_minute_only_when_enabled():
    async def replay():
        async with StreamBridge(_binary()) as bridge:
            symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
            for sec in range(61 * 60 - 1):
                for symbol in symbols:
                    await bridge.send(dict(op="seed_spot_1s", symbol=symbol, ts_sec=sec,
                                           ofi=0, microprice=1000, depth_imb=0, spread_bps=1,
                                           trade_imb=0, n_updates=1))
            await bridge.send(LIVE)
            assert (await asyncio.wait_for(bridge.recv(), 3))["type"] == "ready"
            for symbol in symbols:
                await bridge.send(dict(SEED, venue="spot", symbol=symbol))
                assert (await asyncio.wait_for(bridge.recv(), 1))["synced"]
                msg = ticker(3659000, 11)
                msg["venue"] = "spot"
                msg["msg"]["stream"] = symbol.lower() + "@bookTicker"
                msg["msg"]["data"]["s"] = symbol
                del msg["msg"]["data"]["E"]
                await bridge.send(msg)
            for interval in [9, 1001]:
                await bridge.send(dict(op="auto_watermark", interval_ms=interval))
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(bridge.recv(), 0.1)
            await bridge.send(dict(op="auto_watermark", interval_ms=20))
            assert await asyncio.wait_for(bridge.recv(), 1) == dict(
                type="auto_watermark_ready", interval_ms=20)
            bar = await asyncio.wait_for(bridge.recv(), 1)
            assert (bar["type"], bar["horizon"], bar["close_sec"]) == ("bar_closed", "1m", 3660)
            assert bar["bars"]["BTCUSDT"][-1]["n_sec"] == 60

    asyncio.run(replay())


def test_buffered_bridge_failure_is_reported_and_quotes_are_suppressed_until_reseed():
    events = _run_ops([LIVE, diff(1000, 11, 12, 10), SEED, ticker(1010, 13),
                       dict(op="watermark", now_ms=3000)])
    assert events[1] == dict(type="book_seeded", venue="usdm", symbol="ETHUSDT", synced=False)
    assert events[2:] == [dict(type="book_desync", venue="usdm", symbol="ETHUSDT")]


def test_standalone_is_quote_only_and_opt_in():
    _binary()
    now = time.time_ns() // 1_000_000
    events = _run_ops([LIVE, {"op": "start_execution"}, target(now - 90),
                       dict(op="book_ticker_standalone", enabled=True),
                       ticker(now - 30, 11), ticker(now - 30, 11),
                       dict(op="watermark", now_ms=now + 2000)])
    assert [e["type"] for e in events] == ["ready", "sim_ready", "usdm_quote"]
    assert events[-1]["n_updates"] == 1


def test_gap_suppresses_queued_quote_on_watermark():
    events = _run_ops([LIVE, SEED, ticker(1000, 11), diff(1010, 15, 16, 14),
                       dict(op="watermark", now_ms=3000)])
    assert [e["type"] for e in events] == ["ready", "book_seeded", "book_desync"]


def partial(ts, update, symbol="ETHUSDT"):
    msg = frame(ts, "depth20@100ms", e="depthUpdate", s=symbol, u=update,
                b=[[999, 5]], a=[[1001, 5]])
    msg["msg"]["stream"] = f"{symbol.lower()}@depth20@100ms"
    return msg


def test_gap_blocks_partial_sim_until_valid_reseed_and_isolates_symbols():
    _binary()
    now = time.time_ns() // 1_000_000
    intent = target(now - 100)
    events = _run_ops([
        LIVE, SEED, {"op": "start_execution"}, intent, dict(intent, symbol="BTCUSDT"),
        diff(now - 80, 15, 16, 14), partial(now - 70, 17),
        dict(SEED, last_update_id=17, asks=[]), partial(now - 60, 18),
        partial(now - 50, 17, "BTCUSDT"),
        dict(SEED, last_update_id=19), partial(now - 40, 20),
    ])
    assert [e["synced"] for e in events if e["type"] == "book_seeded"] == [True, False, True]
    fills = [(e["symbol"], e["update_id"], e["status"])
             for e in events if e["type"] == "sim_execution"]
    assert fills == [("BTCUSDT", 17, "filled"), ("ETHUSDT", 20, "filled")]


def test_gap_blocks_partial_quote_ingestion_across_seconds_until_reseed():
    events = _run_ops([
        LIVE, SEED, diff(1000, 15, 16, 14), partial(1100, 17), partial(2100, 18),
        partial(2200, 17, "BTCUSDT"), partial(3100, 19), partial(3200, 18, "BTCUSDT"),
        dict(SEED, last_update_id=20), partial(4100, 21), dict(op="watermark", now_ms=6000),
    ])
    assert events[2] == dict(type="book_desync", venue="usdm", symbol="ETHUSDT")
    quotes = [(e["symbol"], e["ts_sec"]) for e in events if e["type"] == "usdm_quote"]
    assert sorted(quotes) == [("BTCUSDT", 2), ("BTCUSDT", 3), ("ETHUSDT", 4)]


@pytest.mark.parametrize("seed_first", [False, True])
def test_usdm_endpoint_bridge_links_next_batch_across_engine_id_jump(seed_first):
    endpoint = diff(1000, 8, 10, 7)
    handshake = [SEED, endpoint] if seed_first else [endpoint, SEED]
    events = _run_ops([LIVE, *handshake, diff(1010, 40, 42, 10),
                       dict(op="watermark", now_ms=3000)])
    assert [e["type"] for e in events] == ["ready", "book_seeded", "usdm_quote"]
    assert events[1]["synced"] is True


def test_usdm_reseed_replays_buffer_after_slow_rest_and_older_snapshot():
    frames = [diff(1000 + i * 10, 11 + i, 11 + i, 10 + i) for i in range(240)]
    events = _run_ops([LIVE, *frames, SEED, dict(SEED, last_update_id=11),
                       diff(3410, 300, 310, 250), dict(op="watermark", now_ms=5000)])
    assert [e["synced"] for e in events if e["type"] == "book_seeded"] == [False, True]
    assert events[-1]["type"] == "usdm_quote"


def test_usdm_reseed_coalesces_desync_during_throttle_and_limits_snapshot():
    from app.highfreq.stream.book_seeder import BookReseedController

    async def replay():
        calls = []
        sent = []

        def snapshot(url):
            calls.append(url)
            return dict(lastUpdateId=10, bids=SEED["bids"], asks=SEED["asks"])

        async def send(cmd):
            sent.append(cmd)

        ctrl = BookReseedController(send, asyncio.Event(), min_interval_sec=0.03, http_get_json=snapshot)
        key = ("usdm", "ETHUSDT")
        ctrl._last_attempt[key] = time.monotonic()
        ctrl.request_seed(*key)  # book_seeded synced=False
        await asyncio.sleep(0)
        ctrl.request_seed(*key)  # book_desync for the same failed seed
        await asyncio.wait_for(ctrl._in_flight[key], timeout=1)
        assert sent == [SEED]
        assert len(calls) == 1 and "limit=500" in calls[0]

    asyncio.run(replay())
