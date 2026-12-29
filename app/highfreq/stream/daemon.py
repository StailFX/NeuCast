"""Always-on SIM-only streaming forward daemon."""
from __future__ import annotations

import argparse
import asyncio
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

from app.highfreq import multi_horizon_arena as arena
from app.highfreq.futures_runner import fetch_rest_mark_prices
from app.highfreq.stream.bridge import StreamBridge
from app.highfreq.stream.bundle_cache import BundleCache
from app.highfreq.stream.metrics import format_stream_metrics, write_prom_atomic
from app.highfreq.stream.perp_overlay import fetch_1h_perp_signals, fetch_15m_perp_overlay
from app.highfreq.stream.seed import fetch_oi_radar, seed_bridge
from app.highfreq.stream.store import DEFAULT_ROOT, load_state, open_db, record_decisions, record_quotes
from app.highfreq.stream.ws_feeds import run_feeds

LOG = logging.getLogger(__name__)


class StreamingDaemon:
    def __init__(self, dsn: str, *, root: Path = DEFAULT_ROOT, prom_out: Path | None = None, binary: Path | str | None = None,
                 hft_weights_root: Path = arena.DEFAULT_HFT_WEIGHTS, perp_weights_root: Path = arena.DEFAULT_PERP_WEIGHTS) -> None:
        self.dsn, self.root, self.prom_out, self.binary = dsn, Path(root), prom_out, binary
        self.cache = BundleCache(hft_weights_root, perp_weights_root)
        self.stop = asyncio.Event()
        self._state_lock = asyncio.Lock()
        self._bar_tasks: set[asyncio.Task[None]] = set()
        self.db: sqlite3.Connection | None = None
        self.state: dict[str, Any] | None = None
        self.oi_radar: list[dict[str, Any]] = []

    def _metrics(self) -> None:
        if self.prom_out is not None and self.state is not None:
            write_prom_atomic(self.prom_out, format_stream_metrics(self.state))

    async def _on_bar(self, event: dict[str, Any]) -> None:
        try:
            assert self.db is not None and self.state is not None
            started = time.perf_counter_ns()
            overlay = None
            if event.get("horizon") == "15m":
                overlay = await fetch_15m_perp_overlay(self.cache, event.get("bars", {}), int(event["close_sec"]))
            evaluate_start = time.perf_counter_ns()
            rows = self.cache.evaluate_hft_bar_close(event, self.state["hft"], self.oi_radar, perp_15m_data=overlay)
            elapsed = time.perf_counter_ns() - evaluate_start
            if rows:
                hz = rows[0]["horizon"]
                path = "rust" if "features" in event else "legacy"
                self.state.setdefault("evaluation_ns", {}).setdefault(hz, {})[path] = elapsed
                if path == "rust":
                    self.state.setdefault("feature_ns", {})[hz] = event["feature_ns"]
            if event.get("horizon") == "15m" and int(event["close_sec"]) % 3600 == 0:
                rows.extend(await fetch_1h_perp_signals(
                    self.cache, int(event["close_sec"]),
                    symbols=("BTCUSDT", "ETHUSDT", "BNBUSDT"),
                ))
            if not rows:
                return
            async with self._state_lock:
                record_decisions(self.db, self.state, rows, [], decision_wall_ms=int(time.time() * 1000),
                                 infer_ms=(time.perf_counter_ns() - started) / 1_000_000.0)
                self._metrics()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            LOG.exception("stream bar handling failed: %s", exc)

    def _schedule_bar(self, event: dict[str, Any]) -> None:
        task = asyncio.create_task(self._on_bar(event))
        self._bar_tasks.add(task)
        task.add_done_callback(self._bar_tasks.discard)

    async def _on_message(self, message: dict[str, Any]) -> None:
        if message.get("type") == "bar_closed":
            self._schedule_bar(message)
            return
        if message.get("type") != "usdm_quote" or self.db is None or self.state is None:
            return
        async with self._state_lock:
            record_quotes(self.db, self.state, [message], now_sec=int(message["ts_sec"]), flush_snapshot=True)
            self._metrics()

    async def _reader(self, bridge: StreamBridge) -> None:
        while not self.stop.is_set():
            msg = await bridge.recv()
            if msg is None:
                return
            await self._on_message(msg)

    async def _watermarks(self, bridge: StreamBridge) -> None:
        while not self.stop.is_set():
            await asyncio.sleep(0.25)
            await bridge.send({"op": "watermark", "now_ms": int(time.time() * 1000)})

    async def _mark_fallback(self, bridge: StreamBridge) -> None:
        symbols = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
        while not self.stop.is_set():
            try:
                updates = await asyncio.to_thread(fetch_rest_mark_prices, symbols)
                recv_ms = int(time.time() * 1000)
                for update in updates:
                    await bridge.send({
                        "op": "mark", "symbol": update.symbol, "recv_ms": recv_ms,
                        "mark_price": update.mark_price, "funding_rate": update.funding_rate,
                        "next_funding_ms": update.next_funding_ms,
                    })
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                LOG.warning("premiumIndex fallback failed: %s", exc)
            await asyncio.sleep(5.0)

    async def run(self, stop_event: asyncio.Event | None = None) -> None:
        if stop_event is not None:
            self.stop = stop_event
        self.root.mkdir(parents=True, exist_ok=True)
        self.cache.preload()
        self.db = open_db(self.root / "stream.sqlite3")
        self.state = load_state(self.db)
        try:
            async with StreamBridge(self.binary) as bridge:
                reader = asyncio.create_task(self._reader(bridge))
                self.oi_radar = await fetch_oi_radar(self.dsn)
                await seed_bridge(bridge, self.dsn)
                watermark = asyncio.create_task(self._watermarks(bridge))
                marks = asyncio.create_task(self._mark_fallback(bridge))
                feeds = asyncio.create_task(run_feeds(bridge.send_raw_ws, self.stop))
                await self.stop.wait()
                for task in (feeds, reader, watermark, marks):
                    task.cancel()
                await asyncio.gather(feeds, reader, watermark, marks, return_exceptions=True)
                if self._bar_tasks:
                    await asyncio.gather(*tuple(self._bar_tasks), return_exceptions=True)
        finally:
            self._metrics()
            self.db.close()
            self.db = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsn", default=None)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--prom-out", type=Path, default=Path("/var/lib/node_exporter/textfile_collector/neucast_forward_stream.prom"))
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    import os
    dsn = args.dsn or os.environ["DATABASE_URL"]
    try:
        asyncio.run(StreamingDaemon(dsn, root=args.root, prom_out=args.prom_out, binary=args.binary).run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
