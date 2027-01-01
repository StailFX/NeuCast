"""Standalone SIM-ONLY thin async Postgres batch sink for Rust stream-core ``second_bar`` events.

Consumes unified 1-second ``second_bar`` JSON lines emitted by ``rust/stream_core``
(with ``{"op": "emit_1s_rows", "enabled": true}``) and upserts them into PostgreSQL
using the exact schemas of:

* ``highfreq_ofi_1s`` (Spot — matches :mod:`app.highfreq.aggregator`)
* ``highfreq_futures_ofi_1s`` (USDM Futures — matches :mod:`app.highfreq.futures_aggregator`)

Both venues are fed from a single Rust WebSocket process without modifying any
existing Python aggregator or daemon runners.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import math
import os
import signal
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import asyncpg

from app.highfreq.stream.book_seeder import BookReseedController
from app.highfreq.stream.bridge import DEFAULT_STREAM_BINARY, StreamBridge
from app.highfreq.stream.bundle_cache import MAJORS

logger = logging.getLogger(__name__)

VALID_VENUES: frozenset[str] = frozenset({"spot", "usdm"})
VALID_SYMBOLS: frozenset[str] = frozenset(MAJORS)
MAX_SPREAD_BPS: float = 10_000.0
_PG_INT4_MAX: int = 2_147_483_647
_PG_INT8_MAX: int = (1 << 63) - 1
_MAX_TS_SEC: int = 253_402_300_799  # 9999-12-31T23:59:59Z (safe Postgres TIMESTAMPTZ & exact f64)

SPOT_UPSERT_SQL = """
INSERT INTO highfreq_ofi_1s (
    ts, symbol, ofi, microprice, depth_imb,
    spread_bps, trade_imb, vpin, n_updates, local_recv_ms
) VALUES (
    to_timestamp($1), $2, $3, $4, $5,
    $6, $7, $8, $9, $10
)
ON CONFLICT (ts, symbol) DO UPDATE SET
    ofi = EXCLUDED.ofi,
    microprice = EXCLUDED.microprice,
    depth_imb = EXCLUDED.depth_imb,
    spread_bps = EXCLUDED.spread_bps,
    trade_imb = EXCLUDED.trade_imb,
    vpin = EXCLUDED.vpin,
    n_updates = EXCLUDED.n_updates,
    local_recv_ms = EXCLUDED.local_recv_ms
"""

USDM_UPSERT_SQL = """
INSERT INTO highfreq_futures_ofi_1s (
    ts, symbol, ofi, microprice, depth_imb,
    spread_bps, trade_imb, vpin, n_updates, local_recv_ms,
    mark_price, funding_rate, next_funding_ms
) VALUES (
    to_timestamp($1), $2, $3, $4, $5,
    $6, $7, $8, $9, $10,
    $11, $12, $13
)
ON CONFLICT (ts, symbol) DO UPDATE SET
    ofi = EXCLUDED.ofi,
    microprice = EXCLUDED.microprice,
    depth_imb = EXCLUDED.depth_imb,
    spread_bps = EXCLUDED.spread_bps,
    trade_imb = EXCLUDED.trade_imb,
    vpin = EXCLUDED.vpin,
    n_updates = EXCLUDED.n_updates,
    local_recv_ms = EXCLUDED.local_recv_ms,
    mark_price = EXCLUDED.mark_price,
    funding_rate = EXCLUDED.funding_rate,
    next_funding_ms = EXCLUDED.next_funding_ms
"""


def _strict_int(
    value: Any,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if min_val is not None and value < min_val:
        return None
    if max_val is not None and value > max_val:
        return None
    return value


def _strict_float(
    value: Any,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
    strict_max: float | None = None,
) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        f = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    if strictly_positive and f <= 0.0:
        return None
    if min_val is not None and f < min_val:
        return None
    if max_val is not None and f > max_val:
        return None
    if strict_max is not None and f >= strict_max:
        return None
    return f


@dataclass(frozen=True)
class SecondBarRow:
    """Validated 1-second Spot or USDM row ready for PostgreSQL upsert."""

    venue: str
    symbol: str
    ts_sec: int
    ofi: float
    microprice: float
    depth_imb: float
    spread_bps: float
    trade_imb: float
    vpin: float
    n_updates: int
    local_recv_ms: int = 0
    mark_price: float | None = None
    funding_rate: float | None = None
    next_funding_ms: int | None = None

    def to_spot_record(self) -> tuple[Any, ...]:
        return (
            float(self.ts_sec),
            self.symbol,
            self.ofi,
            self.microprice,
            self.depth_imb,
            self.spread_bps,
            self.trade_imb,
            self.vpin,
            self.n_updates,
            self.local_recv_ms,
        )

    def to_usdm_record(self) -> tuple[Any, ...]:
        return (
            float(self.ts_sec),
            self.symbol,
            self.ofi,
            self.microprice,
            self.depth_imb,
            self.spread_bps,
            self.trade_imb,
            self.vpin,
            self.n_updates,
            self.local_recv_ms,
            self.mark_price,
            self.funding_rate,
            self.next_funding_ms,
        )


def parse_second_bar(event: Any) -> SecondBarRow | None:
    """Strictly validate a ``second_bar`` event dict; return ``None`` if invalid."""
    if not isinstance(event, dict) or event.get("type") != "second_bar":
        return None

    venue = event.get("venue")
    symbol = event.get("symbol")
    if venue not in VALID_VENUES or symbol not in VALID_SYMBOLS:
        return None

    ts_sec = _strict_int(event.get("ts_sec"), min_val=0, max_val=_MAX_TS_SEC)
    ofi = _strict_float(event.get("ofi"))
    microprice = _strict_float(event.get("microprice"), strictly_positive=True)
    depth_imb = _strict_float(event.get("depth_imb"))
    spread_bps = _strict_float(
        event.get("spread_bps"), min_val=0.0, strict_max=MAX_SPREAD_BPS,
    )
    trade_imb = _strict_float(event.get("trade_imb"))
    vpin = _strict_float(event.get("vpin"), min_val=0.0, max_val=1.0)
    n_updates = _strict_int(event.get("n_updates"), min_val=1, max_val=_PG_INT4_MAX)

    if (
        ts_sec is None
        or ofi is None
        or microprice is None
        or depth_imb is None
        or spread_bps is None
        or trade_imb is None
        or vpin is None
        or n_updates is None
    ):
        return None

    mark_price: float | None = None
    funding_rate: float | None = None
    next_funding_ms: int | None = None
    if venue == "usdm":
        raw_mp = event.get("mark_price")
        if raw_mp is not None:
            mark_price = _strict_float(raw_mp, strictly_positive=True)
            if mark_price is None:
                return None
        raw_fr = event.get("funding_rate")
        if raw_fr is not None:
            funding_rate = _strict_float(raw_fr)
            if funding_rate is None:
                return None
        raw_nf = event.get("next_funding_ms")
        if raw_nf is not None:
            next_funding_ms = _strict_int(raw_nf, min_val=0, max_val=_PG_INT8_MAX)
            if next_funding_ms is None:
                return None

    return SecondBarRow(
        venue=venue,
        symbol=symbol,
        ts_sec=ts_sec,
        ofi=ofi,
        microprice=microprice,
        depth_imb=depth_imb,
        spread_bps=spread_bps,
        trade_imb=trade_imb,
        vpin=vpin,
        n_updates=n_updates,
        local_recv_ms=0,
        mark_price=mark_price,
        funding_rate=funding_rate,
        next_funding_ms=next_funding_ms,
    )


def parse_second_bar_line(line: str | bytes) -> SecondBarRow | None:
    """Parse one JSON line into a validated :class:`SecondBarRow`, or ``None``."""
    text = line.decode("utf-8", errors="replace") if isinstance(line, (bytes, bytearray)) else line
    text = text.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return None
    return parse_second_bar(obj)


class RustIngestSink:
    """Batched async PostgreSQL upsert sink for Rust ``second_bar`` events.

    Buffers Spot and USDM rows separately so each venue writes cleanly to its
    dedicated table (``highfreq_ofi_1s`` and ``highfreq_futures_ofi_1s``).
    Accepts an injected mock/fake ``pool`` for unit tests without a live DB.
    """

    def __init__(
        self,
        database_url: str | None = None,
        *,
        pool: Any | None = None,
        flush_batch: int = 5,
        flush_interval_sec: float = 5.0,
        max_pending_rows: int = 3600,
    ) -> None:
        if _strict_int(flush_batch, min_val=1) is None:
            raise ValueError(f"flush_batch must be a positive integer, got {flush_batch!r}")
        if _strict_float(flush_interval_sec, strictly_positive=True) is None:
            raise ValueError(
                f"flush_interval_sec must be positive and finite, got {flush_interval_sec!r}"
            )
        if _strict_int(max_pending_rows, min_val=flush_batch) is None:
            raise ValueError(
                f"max_pending_rows ({max_pending_rows!r}) must be an int >= flush_batch ({flush_batch})"
            )

        self.database_url = database_url
        self._pool: Any | None = pool
        self._owns_pool = False
        self.flush_batch = flush_batch
        self.flush_interval_sec = float(flush_interval_sec)
        self.max_pending_rows = max_pending_rows

        self._spot_buf: deque[SecondBarRow] = deque()
        self._usdm_buf: deque[SecondBarRow] = deque()
        self._lock = asyncio.Lock()

        # Observability counters
        self.spot_rows_accepted = 0
        self.usdm_rows_accepted = 0
        self.spot_rows_written = 0
        self.usdm_rows_written = 0
        self.events_ignored = 0
        self.events_dropped_invalid = 0
        self.rows_dropped_overflow = 0
        self.flush_failures = 0

    @property
    def pending_spot(self) -> int:
        return len(self._spot_buf)

    @property
    def pending_usdm(self) -> int:
        return len(self._usdm_buf)

    async def start(self) -> None:
        if self._pool is not None:
            return
        if not self.database_url:
            raise RuntimeError("database_url is required when no asyncpg pool is provided")
        self._pool = await asyncpg.create_pool(
            self.database_url, min_size=1, max_size=2, command_timeout=10,
        )
        self._owns_pool = True
        logger.info("RustIngestSink connected to Postgres (pool 1-2)")

    async def close(self) -> None:
        try:
            await self.flush()
        finally:
            if self._owns_pool and self._pool is not None:
                await self._pool.close()
                self._pool = None
                self._owns_pool = False

    def _buffer_for(self, venue: str) -> deque[SecondBarRow]:
        return self._spot_buf if venue == "spot" else self._usdm_buf

    def _trim_buffer(self, buf: deque[SecondBarRow]) -> None:
        overflow = len(buf) - self.max_pending_rows
        if overflow > 0:
            for _ in range(overflow):
                buf.popleft()
            self.rows_dropped_overflow += overflow
            logger.warning(
                "RustIngestSink backlog exceeded max_pending_rows=%d; dropped %d oldest rows",
                self.max_pending_rows,
                overflow,
            )

    async def handle_event(self, event: Any) -> bool:
        """Ingest one decoded JSON event dict from ``stream-core``."""
        if not isinstance(event, dict) or event.get("type") != "second_bar":
            self.events_ignored += 1
            return False

        row = parse_second_bar(event)
        if row is None:
            self.events_dropped_invalid += 1
            return False

        buf = self._buffer_for(row.venue)
        buf.append(row)
        self._trim_buffer(buf)
        if row.venue == "spot":
            self.spot_rows_accepted += 1
        else:
            self.usdm_rows_accepted += 1

        if len(buf) >= self.flush_batch:
            await self.flush_venue(row.venue)
        return True

    async def handle_line(self, line: str | bytes) -> bool:
        """Parse and ingest one raw JSON line from ``stream-core`` stdout."""
        text = (
            line.decode("utf-8", errors="replace")
            if isinstance(line, (bytes, bytearray))
            else line
        )
        text = text.strip()
        if not text:
            return False
        try:
            obj = json.loads(text)
        except (json.JSONDecodeError, ValueError, RecursionError):
            self.events_dropped_invalid += 1
            return False
        return await self.handle_event(obj)

    async def flush_venue(self, venue: str) -> int:
        if venue not in VALID_VENUES:
            raise ValueError(f"unknown venue: {venue!r}")
        async with self._lock:
            return await self._flush_venue_locked(venue)

    async def flush(self) -> int:
        async with self._lock:
            n_spot = await self._flush_venue_locked("spot")
            n_usdm = await self._flush_venue_locked("usdm")
            return n_spot + n_usdm

    async def _flush_venue_locked(self, venue: str) -> int:
        buf = self._buffer_for(venue)
        if not buf or self._pool is None:
            return 0
        rows = list(buf)
        buf.clear()

        try:
            if venue == "spot":
                sql = SPOT_UPSERT_SQL
                records = [r.to_spot_record() for r in rows]
            else:
                sql = USDM_UPSERT_SQL
                records = [r.to_usdm_record() for r in rows]
            async with self._pool.acquire() as conn:
                await conn.executemany(sql, records)
        except asyncio.CancelledError:
            buf.extendleft(reversed(rows))
            self._trim_buffer(buf)
            raise
        except Exception:  # noqa: BLE001
            self.flush_failures += 1
            buf.extendleft(reversed(rows))
            self._trim_buffer(buf)
            logger.exception(
                "RustIngestSink %s flush failed (%d rows retained; pending=%d)",
                venue,
                len(rows),
                len(buf),
            )
            return 0

        if venue == "spot":
            self.spot_rows_written += len(rows)
        else:
            self.usdm_rows_written += len(rows)
        return len(rows)

    async def periodic_flush_loop(self, stop_event: asyncio.Event) -> None:
        """Flush buffered rows on ``flush_interval_sec`` cadence until stopped."""
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.flush_interval_sec)
            except asyncio.TimeoutError:
                await self.flush()


async def run_rust_ingest_sink(
    sink: RustIngestSink,
    *,
    binary: Path | str | None = None,
    spot_fast: bool = False,
    auto_watermark_ms: int = 250,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Spawn ``stream-core``, enable ``emit_1s_rows``, and drain 1s bars into ``sink``."""
    if _strict_int(auto_watermark_ms, min_val=10, max_val=1000) is None:
        raise ValueError(
            f"auto_watermark_ms must be an int in [10, 1000], got {auto_watermark_ms!r}"
        )

    stop = stop_event or asyncio.Event()
    await sink.start()

    try:
        async with StreamBridge(binary or DEFAULT_STREAM_BINARY) as bridge:
            # Ordered startup handshake before live feeds begin.
            handshake: list[tuple[dict[str, Any], str]] = [
                ({"op": "go_live"}, "ready"),
                ({"op": "emit_1s_rows", "enabled": True}, "emit_1s_ready"),
                (
                    {
                        "op": "start_fast_feeds",
                        "spot_fast": spot_fast,
                        "book_ticker_standalone": False,
                    },
                    "fast_feeds_ready",
                ),
            ]
            for payload, expected in handshake:
                await bridge.send(payload)
                ack = await asyncio.wait_for(bridge.recv(), timeout=10.0)
                if not ack or ack.get("type") != expected:
                    raise RuntimeError(f"stream-core missing {expected}: {ack}")
                if expected == "emit_1s_ready" and ack.get("enabled") is not True:
                    raise RuntimeError(f"stream-core emit_1s_rows not enabled: {ack}")

            seeder = BookReseedController(bridge.send, stop)
            seeder.request_all(
                MAJORS,
                venues=("spot", "usdm") if spot_fast else ("usdm",),
            )

            await bridge.send({"op": "auto_watermark", "interval_ms": auto_watermark_ms})

            async def _reader() -> None:
                while not stop.is_set():
                    msg = await bridge.recv()
                    if msg is None:
                        if not stop.is_set():
                            raise RuntimeError("stream-core closed stdout unexpectedly")
                        return
                    ev_type = msg.get("type")
                    if ev_type == "second_bar":
                        await sink.handle_event(msg)
                    elif ev_type == "book_desync":
                        v, s = msg.get("venue"), msg.get("symbol")
                        if v in VALID_VENUES and s in VALID_SYMBOLS:
                            seeder.request_seed(v, s)
                    elif ev_type == "book_seeded" and msg.get("synced") is False:
                        v, s = msg.get("venue"), msg.get("symbol")
                        if v in VALID_VENUES and s in VALID_SYMBOLS:
                            seeder.request_seed(v, s)

            reader_task = asyncio.create_task(_reader())
            flush_task = asyncio.create_task(sink.periodic_flush_loop(stop))
            stop_task = asyncio.create_task(stop.wait())
            tasks = {reader_task, flush_task, stop_task}
            try:
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                stop.set()
                await seeder.cancel_all()
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        await sink.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsn", default=None, help="PostgreSQL DSN (defaults to DATABASE_URL)")
    parser.add_argument(
        "--binary",
        type=Path,
        default=None,
        help="Path to stream-core binary (defaults to NEUCAST_STREAM_CORE_BIN or target/debug)",
    )
    parser.add_argument("--flush-batch", type=int, default=5)
    parser.add_argument("--flush-interval-sec", type=float, default=5.0)
    parser.add_argument("--auto-watermark-ms", type=int, default=250)
    parser.add_argument("--spot-fast", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    dsn = args.dsn or os.environ["DATABASE_URL"]
    sink = RustIngestSink(
        dsn,
        flush_batch=args.flush_batch,
        flush_interval_sec=args.flush_interval_sec,
    )

    async def _entry() -> None:
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, stop.set)
        await run_rust_ingest_sink(
            sink,
            binary=args.binary,
            spot_fast=args.spot_fast,
            auto_watermark_ms=args.auto_watermark_ms,
            stop_event=stop,
        )

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_entry())


if __name__ == "__main__":
    main()
