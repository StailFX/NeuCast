"""Replay the same commands used by the Rust feed loop, without a network connection."""

import asyncio
import time

from app.highfreq.stream.bridge import StreamBridge
from tests.test_stream_core_contract import _binary


def _depth(ts, update):
    return {"stream": "ethusdt@depth20@100ms", "data": {
        "e": "depthUpdate", "s": "ETHUSDT", "E": ts, "u": update,
        "b": [["999", "5"]], "a": [["1001", "5"]],
    }}


def test_offline_depth_execution_and_timeout():
    async def replay():
        async with StreamBridge(_binary()) as bridge:
            await bridge.send({"op": "go_live"})
            assert (await asyncio.wait_for(bridge.recv(), 3))["type"] == "ready"
            await bridge.send({"op": "start_execution"})
            assert await asyncio.wait_for(bridge.recv(), 2) == {"type": "sim_ready"}
            now = time.time_ns() // 1_000_000
            decision = now - 80
            target = dict(op="sim_target", symbol="ETHUSDT", horizon="1m",
                          close_sec=decision // 60000 * 60, decision_ms=decision,
                          weight=0.1, old_units=0.0)
            await bridge.send(target)
            for venue, ts, seq in [("usdm", decision, 1), ("spot", now - 30, 2), ("usdm", now - 20, 3)]:
                await bridge.send(dict(op="ws", venue=venue, recv_ms=now, msg=_depth(ts, seq)))
            fill = await asyncio.wait_for(bridge.recv(), 2)
            assert fill["type"] == "sim_execution" and fill["status"] == "filled"
            assert (fill["update_id"], fill["new_units"], fill["fill_price"]) == (3, 1.0, 1001.0)
            await bridge.send(target)
            await bridge.send(dict(target, symbol="BTCUSDT"))
            expired = await asyncio.wait_for(bridge.recv(), 3)
            if expired["type"] == "usdm_quote":  # a second boundary in the fixture
                expired = await asyncio.wait_for(bridge.recv(), 3)
            assert expired["status"] == "expired" and expired["symbol"] == "BTCUSDT"

    asyncio.run(replay())
