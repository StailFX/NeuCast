"""Resilient Binance Spot and USDM public WebSocket feeds."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
import websockets

LOG = logging.getLogger(__name__)
MAJORS = ("btcusdt", "ethusdt", "bnbusdt")
SPOT_URL = "wss://stream.binance.com:9443/stream"
USDM_URL = "wss://fstream.binance.com/stream"
FrameSink = Callable[[str, int, str], Awaitable[None]]


def stream_url(venue: str) -> str:
    if venue == "spot":
        streams = [f"{s}@depth20@100ms" for s in MAJORS] + [f"{s}@trade" for s in MAJORS]
        return f"{SPOT_URL}?streams={'/'.join(streams)}"
    if venue == "usdm":
        streams = [f"{s}@depth20@100ms" for s in MAJORS]
        streams += [f"{s}@trade" for s in MAJORS] + [f"{s}@markPrice@1s" for s in MAJORS]
        return f"{USDM_URL}?streams={'/'.join(streams)}"
    raise ValueError(f"unknown venue {venue!r}")


async def consume_feed(venue: str, sink: FrameSink, stop: asyncio.Event, *, reconnect_cap: float = 30.0) -> None:
    """Consume one combined stream and reconnect without losing the daemon."""
    delay = 1.0
    while not stop.is_set():
        try:
            async with websockets.connect(stream_url(venue), ping_interval=20, ping_timeout=20, close_timeout=5, max_size=2**20) as ws:
                delay = 1.0
                async for raw in ws:
                    if stop.is_set():
                        break
                    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
                    try:
                        obj = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        await sink(venue, int(time.time() * 1000), json.dumps(obj, separators=(",", ":")))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            LOG.warning("%s stream disconnected: %s", venue, exc)
            if not stop.is_set():
                await asyncio.sleep(delay)
                delay = min(reconnect_cap, delay * 2.0)


async def run_feeds(sink: FrameSink, stop: asyncio.Event) -> None:
    await asyncio.gather(*(consume_feed(v, sink, stop) for v in ("spot", "usdm")))
