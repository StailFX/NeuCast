"""Always-on SIM-only streaming forward daemon."""
from __future__ import annotations

import argparse
import asyncio
import logging
import math
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from app.highfreq import forward_runner, multi_horizon_arena as arena
from app.highfreq.futures_runner import fetch_rest_mark_prices
from app.highfreq.stream.bridge import StreamBridge
from app.highfreq.stream.bundle_cache import BundleCache
from app.highfreq.stream.execution import ExecutionJournal
from app.highfreq.stream.metrics import format_stream_metrics, write_prom_atomic
from app.highfreq.stream.perp_overlay import fetch_1h_perp_signals, fetch_15m_perp_overlay
from app.highfreq.stream.seed import fetch_oi_radar, seed_bridge
from app.highfreq.stream.store import (
    DEFAULT_ROOT,
    _check as _check_state,
    load_state,
    open_db,
    record_decisions,
    record_quotes,
)
from app.highfreq.stream.ws_feeds import run_feeds

LOG = logging.getLogger(__name__)


class StreamingDaemon:
    def __init__(self, dsn: str, *, root: Path = DEFAULT_ROOT, prom_out: Path | None = None, binary: Path | str | None = None,
                 native_ws: bool = False, sim_execution: bool = False, compact_bars: bool = False,
                 hft_weights_root: Path = arena.DEFAULT_HFT_WEIGHTS, perp_weights_root: Path = arena.DEFAULT_PERP_WEIGHTS) -> None:
        self.dsn, self.root, self.prom_out, self.binary = dsn, Path(root), prom_out, binary
        self.native_ws, self.sim_execution, self.compact_bars = native_ws, sim_execution, compact_bars
        self.bridge: StreamBridge | None = None
        self.journal: ExecutionJournal | None = None
        self.cache = BundleCache(hft_weights_root, perp_weights_root)
        self.stop = asyncio.Event()
        self._state_lock = asyncio.Lock()
        self._bar_tasks: set[asyncio.Task[None]] = set()
        self.db: sqlite3.Connection | None = None
        self.state: dict[str, Any] | None = None
        self.oi_radar: list[dict[str, Any]] = []

    def _metrics(self) -> None:
        if self.prom_out is not None and self.state is not None:
            extra = self.journal.metrics() if self.journal is not None else ""
            write_prom_atomic(self.prom_out, format_stream_metrics(self.state) + extra)

    def _prepare_fresh_signals(
        self,
        rows: list[dict[str, Any]],
        decision_wall_ms: int,
        infer_ms: float,
    ) -> list[dict[str, Any]]:
        assert self.db is not None and self.state is not None
        _check_state(self.state)
        if (
            isinstance(decision_wall_ms, bool)
            or isinstance(infer_ms, bool)
            or not (math.isfinite(decision_wall_ms) and math.isfinite(infer_ms))
        ):
            raise ValueError("Decision timing must be finite numbers")
        tox_cache = dict(self.state.get("tox_15m", {}))
        for r in rows:
            if r.get("horizon") == "15m" and {"symbol", "close_sec", "tox"} <= r.keys():
                key = f"{r['symbol']}:{int(r['close_sec'])}"
                tox_cache.pop(key, None)
                tox_cache[key] = bool(r["tox"])
        while len(tox_cache) > 64:
            tox_cache.pop(next(iter(tox_cache)))
        patched = [
            dict(r, tox=bool(tox_cache.get(f"{r['symbol']}:{int(r['close_sec'])}", False)))
            if r.get("horizon") == "1h" and {"symbol", "close_sec"} <= r.keys()
            else dict(r)
            for r in rows
        ]
        decision_sec = max(
            int(decision_wall_ms // 1000),
            max((int(r["close_sec"]) for r in rows), default=0),
        )
        candidates = forward_runner.decisions(patched, [], decision_sec)
        for s in candidates:
            if s["horizon"] == "1h":
                s["tox"] = bool(tox_cache.get(f"{s['symbol']}:{int(s['close_sec'])}", False))
        decision_ms = decision_wall_ms if type(decision_wall_ms) is int else round(float(decision_wall_ms), 3)
        infer_val = max(0.0, round(float(infer_ms), 3))
        fresh: list[dict[str, Any]] = []
        seen: set[tuple[str, str, int]] = set()
        for signal in candidates:
            # Mirror store.record_decisions: every accepted candidate (including duplicates)
            # must serialize cleanly before any sim_target is dispatched.
            forward_runner.encode(dict(signal, decision_ms=decision_ms, infer_ms=infer_val))
            key = (signal["symbol"], signal["horizon"], int(signal["close_sec"]))
            if key in seen:
                continue
            if self.db.execute(
                "SELECT 1 FROM signals WHERE symbol=? AND hz=? AND close_sec=?",
                key,
            ).fetchone():
                continue
            # Only fresh rows reach forward_hft._queue, where JSON null is not numeric.
            gated_weight = signal.get("gated_weight", signal["weight"])
            if (
                isinstance(gated_weight, bool)
                or not isinstance(gated_weight, (int, float))
                or not math.isfinite(gated_weight)
            ):
                raise ValueError("gated_weight must be a finite number")
            seen.add(key)
            fresh.append(signal)
        return fresh

    async def _send_target(self, target: dict[str, Any]) -> None:
        # Stop may have been requested between scheduling this task and running it.
        if not self.stop.is_set():
            assert self.bridge is not None
            await self.bridge.send(target)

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
                if self.stop.is_set():
                    return
                decision_ms = int(time.time() * 1000)
                infer_ms = (time.perf_counter_ns() - started) / 1_000_000.0
                dispatched_any = False
                if self.journal is not None and self.bridge is not None:
                    fresh = self._prepare_fresh_signals(rows, decision_ms, infer_ms)
                    for target in self.journal.targets(fresh, decision_ms):
                        if self.stop.is_set():
                            return
                        dispatched_any = True
                        # Python 3.10 wait_for can swallow cancellation if the send just finished.
                        send = asyncio.create_task(self._send_target(target))
                        try:
                            done, _ = await asyncio.wait({send}, timeout=1)
                            if not done:
                                raise asyncio.TimeoutError("sim_target send timed out")
                            send.result()
                        except BaseException:
                            self.stop.set()  # No replay of uncertain in-flight targets.
                            send.cancel()
                            await asyncio.gather(send, return_exceptions=True)
                            raise
                if self.stop.is_set():
                    return
                try:
                    record_decisions(self.db, self.state, rows, [], decision_wall_ms=decision_ms, infer_ms=infer_ms)
                except BaseException:
                    if dispatched_any:
                        self.stop.set()
                    raise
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
        if message.get("type") == "sim_execution" and self.journal is not None:
            observed_ms = int(time.time() * 1000)
            async with self._state_lock:
                if self.stop.is_set():
                    return
                self.journal.record(message, observed_ms)
                self._metrics()
            return
        if message.get("type") == "bar_closed":
            if not self.stop.is_set():
                self._schedule_bar(message)
            return
        if message.get("type") != "usdm_quote" or self.db is None or self.state is None:
            return
        async with self._state_lock:
            if self.stop.is_set():
                return
            record_quotes(self.db, self.state, [message], now_sec=int(message["ts_sec"]), flush_snapshot=True)
            self._metrics()

    async def _reader(self, bridge: StreamBridge) -> None:
        while not self.stop.is_set():
            msg = await bridge.recv()
            if msg is None:
                raise RuntimeError("stream-core closed stdout")
            await self._on_message(msg)

    async def _start_native(self, bridge: StreamBridge) -> None:
        # seed_bridge ends with go_live. There are no producers until ready.
        commands = [(None, "ready")]
        if self.compact_bars:
            commands.append(("compact_bars", "compact_ready"))
        if self.sim_execution:
            commands.append(("start_execution", "sim_ready"))
        if self.native_ws:
            commands.append(("start_feeds", "native_ready"))
        for op, expected in commands:
            if op:
                await bridge.send({"op": op})
            result = await asyncio.wait_for(bridge.recv(), timeout=10)
            if not result or result.get("type") != expected:
                raise RuntimeError(f"stream-core missing {expected}")

    async def _serve(self, bridge: StreamBridge) -> None:
        tasks = [asyncio.create_task(fn(bridge)) for fn in (self._reader, self._watermarks, self._mark_fallback)]
        if not self.native_ws:
            tasks.append(asyncio.create_task(run_feeds(bridge.send_raw_ws, self.stop)))
        tasks.append(asyncio.create_task(self.stop.wait()))
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            if not self.stop.is_set():
                raise RuntimeError("stream-core task stopped unexpectedly")
        finally:
            self.stop.set()
            for task in tasks + list(self._bar_tasks):
                task.cancel()
            await asyncio.gather(*tasks, *self._bar_tasks, return_exceptions=True)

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
        try:
            self.state = load_state(self.db)
            if self.sim_execution:
                self.journal = ExecutionJournal(self.root)
            async with StreamBridge(self.binary) as bridge:
                self.bridge = bridge
                self.oi_radar = await fetch_oi_radar(self.dsn)
                await seed_bridge(bridge, self.dsn)
                await self._start_native(bridge)
                await self._serve(bridge)
        finally:
            self.bridge = None
            try:
                self._metrics()
            finally:
                if self.journal is not None:
                    self.journal.close()
                    self.journal = None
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
    dsn = args.dsn or os.environ["DATABASE_URL"]
    try:
        asyncio.run(StreamingDaemon(
            dsn, root=args.root, prom_out=args.prom_out, binary=args.binary,
            native_ws=os.getenv("NEUCAST_NATIVE_WS") == "1",
            sim_execution=os.getenv("NEUCAST_SIM_EXECUTION") == "1",
            compact_bars=os.getenv("NEUCAST_COMPACT_BARS") == "1",
        ).run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
