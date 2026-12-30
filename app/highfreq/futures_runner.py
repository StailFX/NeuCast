"""Standalone entry point for the USDM Futures ingest pipeline.

Wires :class:`~app.highfreq.futures_l2_consumer.FuturesL2Consumer` to
:class:`~app.highfreq.futures_aggregator.FuturesAggregator`. Parallel to
:mod:`app.highfreq.runner` for the spot venue (ADR-019).

Run locally for development::

    DATABASE_URL=postgres://... python -m app.highfreq.futures_runner

In production it runs as a dedicated systemd service
``neucast-futures-highfreq.service`` (release S+1).

Environment
-----------

* ``DATABASE_URL`` — Postgres DSN (required).
* ``HIGHFREQ_FUTURES_SYMBOLS`` — comma-separated, default ``BTCUSDT``.
  Use the spot symbol form (no ``.P`` suffix); venue is implicit by
  the table the aggregator writes to (``highfreq_futures_ofi_1s``).
* ``HIGHFREQ_FUTURES_DEPTH_LEVELS`` — partial-book depth, default ``20``.
* ``HIGHFREQ_FUTURES_UPDATE_SPEED_MS`` — stream cadence, default ``100``.
* ``HIGHFREQ_FUTURES_FLUSH_BATCH`` — Postgres flush batch size, default ``5``.
* ``HIGHFREQ_FUTURES_MARK_POLL_SECONDS`` — REST ``/fapi/v1/premiumIndex``
  fallback polling interval for symbols missing live WS ``@markPrice@1s``
  frames, default ``5.0``.
* ``HIGHFREQ_FUTURES_MARK_TTL_MS`` — maximum age (ms) of cached mark/funding
  before emitted 1s rows clear stale fields to ``NULL``, default ``65000``.
* ``HIGHFREQ_FUTURES_INGEST_METRICS_PORT`` — Prometheus port,
  default ``9100`` (spot uses 9090, stay clear).
* ``LOG_LEVEL`` — default ``INFO``.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import signal
import sys
import time
import urllib.request
from typing import Any, Callable, Iterable

from app.highfreq import metrics as M
from app.highfreq.futures_aggregator import FuturesAggregator
from app.highfreq.futures_l2_consumer import FuturesL2Consumer, MarkPriceUpdate

BINANCE_FAPI_BASE = "https://fapi.binance.com"


def _default_http_get_json(url: str, timeout: float = 8.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "NeuCast-FuturesIngest/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_rest_mark_prices(
    symbols: Iterable[str],
    *,
    http_get_json: Callable[[str], Any] | None = None,
    base_url: str = BINANCE_FAPI_BASE,
) -> list[MarkPriceUpdate]:
    """Fetch mark price, index price & funding rate from ``/fapi/v1/premiumIndex``.

    Serves as a zero-gap fallback (and immediate cold-start seed) when Binance's
    edge filters ``@markPrice@1s`` WebSocket frames on regional routes (ADR-019).
    """
    wanted = {s.strip().upper() for s in symbols if s and s.strip()}
    if not wanted:
        return []
    get = http_get_json or _default_http_get_json
    payload = get(f"{base_url.rstrip('/')}/fapi/v1/premiumIndex")
    if isinstance(payload, dict):
        items = [payload]
    elif isinstance(payload, list):
        items = payload
    else:
        return []

    local_recv_ms = int(time.time() * 1000)
    updates: list[MarkPriceUpdate] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("symbol", "")).strip().upper()
        if sym not in wanted:
            continue
        try:
            mark_price = float(item["markPrice"])
            index_price = float(item.get("indexPrice") or 0.0)
            funding_rate = float(item.get("lastFundingRate") or 0.0)
            next_funding_ms = int(item.get("nextFundingTime") or 0)
            event_time_ms = int(item.get("time") or local_recv_ms)
        except (KeyError, TypeError, ValueError):
            continue
        if not (
            math.isfinite(mark_price)
            and mark_price > 0.0
            and math.isfinite(index_price)
            and index_price >= 0.0
            and math.isfinite(funding_rate)
        ):
            continue
        updates.append(
            MarkPriceUpdate(
                event_time_ms=event_time_ms,
                local_recv_ms=local_recv_ms,
                symbol=sym,
                mark_price=mark_price,
                index_price=index_price,
                funding_rate=funding_rate,
                next_funding_ms=next_funding_ms,
            )
        )
    return updates


class FuturesMetricsSynchronizer:
    """Monotonically mirrors FuturesL2Consumer + FuturesAggregator state into Prometheus."""

    def __init__(self, symbols: Iterable[str]) -> None:
        self.symbols = [s.upper() for s in symbols]
        self._frames = 0
        self._reconnects = 0
        self._flush_failures = 0
        self._snaps: dict[str, int] = {s: 0 for s in self.symbols}
        self._trades: dict[str, int] = {s: 0 for s in self.symbols}
        self._rows: dict[str, int] = {s: 0 for s in self.symbols}
        self._ws_marks: dict[str, int] = {s: 0 for s in self.symbols}

        # Pre-touch per-symbol label sets so :9092/metrics exposes them immediately.
        for sym in self.symbols:
            M.futures_snapshots_dispatched_total.labels(symbol=sym)
            M.futures_trades_dispatched_total.labels(symbol=sym)
            M.futures_ofi_rows_written_total.labels(symbol=sym)
            M.futures_mark_updates_total.labels(symbol=sym, source="ws")
            M.futures_mark_updates_total.labels(symbol=sym, source="rest")

    def sync(self, consumer: FuturesL2Consumer, aggregator: FuturesAggregator) -> None:
        d_frames = consumer.frames_received - self._frames
        if d_frames > 0:
            M.futures_ws_frames_total.inc(d_frames)
            self._frames = consumer.frames_received

        d_reconn = consumer.reconnect_count - self._reconnects
        if d_reconn > 0:
            M.futures_ws_reconnects_total.inc(d_reconn)
            self._reconnects = consumer.reconnect_count

        d_fail = aggregator.flush_failures - self._flush_failures
        if d_fail > 0:
            M.futures_flush_failures_total.inc(d_fail)
            self._flush_failures = aggregator.flush_failures

        for sym in self.symbols:
            cur_snap = consumer.snapshots_per_symbol.get(sym, 0)
            if cur_snap > self._snaps.get(sym, 0):
                M.futures_snapshots_dispatched_total.labels(symbol=sym).inc(cur_snap - self._snaps[sym])
                self._snaps[sym] = cur_snap

            cur_tr = consumer.trades_per_symbol.get(sym, 0)
            if cur_tr > self._trades.get(sym, 0):
                M.futures_trades_dispatched_total.labels(symbol=sym).inc(cur_tr - self._trades[sym])
                self._trades[sym] = cur_tr

            cur_rows = aggregator.rows_per_symbol.get(sym, 0)
            if cur_rows > self._rows.get(sym, 0):
                M.futures_ofi_rows_written_total.labels(symbol=sym).inc(cur_rows - self._rows[sym])
                self._rows[sym] = cur_rows

            cur_ws_mk = consumer.mark_price_per_symbol.get(sym, 0)
            if cur_ws_mk > self._ws_marks.get(sym, 0):
                M.futures_mark_updates_total.labels(symbol=sym, source="ws").inc(cur_ws_mk - self._ws_marks[sym])
                self._ws_marks[sym] = cur_ws_mk

            mp = aggregator._latest_mark.get(sym)
            if mp is not None:
                M.futures_mark_price.labels(symbol=sym).set(mp.mark_price)
                M.futures_index_price.labels(symbol=sym).set(mp.index_price)
                M.futures_funding_rate.labels(symbol=sym).set(mp.funding_rate)
                if mp.next_funding_ms > 0:
                    M.futures_next_funding_timestamp_seconds.labels(symbol=sym).set(mp.next_funding_ms / 1000.0)


def _validate_poll_interval_sec(poll_interval_sec: float) -> float:
    if (
        isinstance(poll_interval_sec, bool)
        or not isinstance(poll_interval_sec, (int, float))
        or not math.isfinite(poll_interval_sec)
        or poll_interval_sec <= 0.0
    ):
        raise ValueError(
            "poll_interval_sec must be a finite positive number, "
            f"got {poll_interval_sec!r}"
        )
    return float(poll_interval_sec)


def _parse_mark_poll_seconds(raw: str | None = None) -> float:
    val_str = (
        os.getenv("HIGHFREQ_FUTURES_MARK_POLL_SECONDS", "5.0")
        if raw is None
        else raw
    )
    try:
        parsed = float(val_str)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "HIGHFREQ_FUTURES_MARK_POLL_SECONDS must be a finite positive number, "
            f"got {val_str!r}"
        ) from exc
    return _validate_poll_interval_sec(parsed)


async def _shutdown_background_tasks(
    named_tasks: Iterable[tuple[str, asyncio.Task[Any]]],
    *,
    logger: logging.Logger | None = None,
) -> None:
    """Cancel background tasks and surface any unexpected non-cancellation error."""
    items = list(named_tasks)
    for _, task in items:
        if not task.done():
            task.cancel()

    results = await asyncio.gather(
        *(task for _, task in items),
        return_exceptions=True,
    )
    first_error: BaseException | None = None
    for (name, _), result in zip(items, results):
        if isinstance(result, asyncio.CancelledError):
            continue
        if isinstance(result, BaseException):
            if logger is not None:
                logger.error(
                    "background task %s failed unexpectedly: %s",
                    name,
                    result,
                    exc_info=(type(result), result, result.__traceback__),
                )
            if first_error is None:
                first_error = result

    if first_error is not None:
        raise first_error


async def apply_rest_mark_fallback(
    aggregator: FuturesAggregator,
    symbols: list[str],
    *,
    http_get_json: Callable[[str], Any] | None = None,
    logger: logging.Logger | None = None,
    consumer: FuturesL2Consumer | None = None,
) -> int:
    """Poll REST ``/fapi/v1/premiumIndex`` in a worker thread and seed ``aggregator``.

    When ``consumer`` is provided, snapshots per-symbol live WS mark counters
    before issuing the HTTP call and skips applying any REST update for a
    symbol whose WS counter advanced while the REST request was in flight.
    """
    before_counts: dict[str, int] | None = None
    if consumer is not None:
        before_counts = {
            sym.strip().upper(): consumer.mark_price_per_symbol.get(
                sym.strip().upper(), 0
            )
            for sym in symbols
            if sym and sym.strip()
        }

    try:
        updates = await asyncio.to_thread(
            fetch_rest_mark_prices, symbols, http_get_json=http_get_json,
        )
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.warning("REST premiumIndex mark fallback failed: %s", exc)
        return 0

    applied = 0
    for mp in updates:
        if (
            consumer is not None
            and before_counts is not None
            and consumer.mark_price_per_symbol.get(mp.symbol, 0)
            > before_counts.get(mp.symbol, 0)
        ):
            continue
        before_seen = aggregator.mark_frames_seen
        await aggregator.on_mark_price(mp)
        if aggregator.mark_frames_seen > before_seen:
            M.futures_mark_updates_total.labels(symbol=mp.symbol, source="rest").inc()
            applied += 1
    return applied


async def run_mark_fallback_loop(
    consumer: FuturesL2Consumer,
    aggregator: FuturesAggregator,
    symbols: Iterable[str],
    stop_event: asyncio.Event,
    *,
    poll_interval_sec: float = 5.0,
    http_get_json: Callable[[str], Any] | None = None,
    logger: logging.Logger | None = None,
) -> int:
    """Poll REST ``/fapi/v1/premiumIndex`` every ``poll_interval_sec`` for symbols
    whose live WS ``@markPrice@1s`` counter did not advance since the previous poll.

    Returns the total number of REST mark updates applied before ``stop_event`` is set.
    """
    poll_interval_sec = _validate_poll_interval_sec(poll_interval_sec)

    tracked_symbols = [s.strip().upper() for s in symbols if s and s.strip()]
    if not tracked_symbols:
        return 0

    last_ws_marks: dict[str, int] = {
        sym: consumer.mark_price_per_symbol.get(sym, 0)
        for sym in tracked_symbols
    }
    total_applied = 0

    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=poll_interval_sec)
            break
        except asyncio.TimeoutError:
            pass

        if stop_event.is_set():
            break

        missing_ws = [
            sym
            for sym in tracked_symbols
            if consumer.mark_price_per_symbol.get(sym, 0) <= last_ws_marks.get(sym, 0)
        ]
        for sym in tracked_symbols:
            last_ws_marks[sym] = consumer.mark_price_per_symbol.get(sym, 0)

        if missing_ws:
            total_applied += await apply_rest_mark_fallback(
                aggregator,
                missing_ws,
                http_get_json=http_get_json,
                logger=logger,
                consumer=consumer,
            )

    return total_applied


def _configure_logging() -> None:
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )


def _normalise_dsn(dsn: str) -> str:
    """Same normalisation as the spot runner (postgres:// → postgresql://)."""
    if dsn.startswith("postgres://"):
        dsn = "postgresql://" + dsn[len("postgres://"):]
    return dsn


async def _main() -> None:
    _configure_logging()
    logger = logging.getLogger("highfreq.futures_runner")

    dsn_raw = os.environ.get("DATABASE_URL")
    if not dsn_raw:
        logger.error("DATABASE_URL is required")
        sys.exit(2)
    dsn = _normalise_dsn(dsn_raw)

    symbols = [
        s.strip().upper()
        for s in os.getenv("HIGHFREQ_FUTURES_SYMBOLS", "BTCUSDT").split(",")
        if s.strip()
    ]
    depth_levels = int(os.getenv("HIGHFREQ_FUTURES_DEPTH_LEVELS", "20"))
    update_speed_ms = int(os.getenv("HIGHFREQ_FUTURES_UPDATE_SPEED_MS", "100"))
    flush_batch = int(os.getenv("HIGHFREQ_FUTURES_FLUSH_BATCH", "5"))
    mark_poll_seconds = _parse_mark_poll_seconds()
    mark_ttl_ms = int(os.getenv("HIGHFREQ_FUTURES_MARK_TTL_MS", "65000"))

    logger.info(
        "starting futures ingest: symbols=%s depth=%d speed=%dms flush=%d "
        "mark_poll=%.2fs mark_ttl=%dms",
        symbols, depth_levels, update_speed_ms, flush_batch,
        mark_poll_seconds, mark_ttl_ms,
    )

    aggregator = FuturesAggregator(
        database_url=dsn,
        symbols=symbols,
        depth_levels=min(depth_levels, 10),  # depth_imb computed over top-10
        flush_batch_size=flush_batch,
        mark_ttl_ms=mark_ttl_ms,
    )
    await aggregator.start()

    consumer = FuturesL2Consumer(
        symbols=symbols,
        on_snapshot=aggregator.on_snapshot,
        on_trade=aggregator.on_trade,
        on_mark_price=aggregator.on_mark_price,
        on_reconnect=aggregator.on_reconnect,
        depth_levels=depth_levels,
        update_speed_ms=update_speed_ms,
    )

    # Prometheus /metrics HTTP server. Bound to 127.0.0.1 — Prometheus
    # scrapes localhost. Default 9100 (spot uses 9090). Different port
    # so both ingests can coexist on the same host.
    metrics_port = int(
        os.getenv("HIGHFREQ_FUTURES_INGEST_METRICS_PORT", "9100"),
    )
    try:
        from prometheus_client import start_http_server
        start_http_server(metrics_port, addr="127.0.0.1")
        logger.info(
            "prometheus metrics server on 127.0.0.1:%d", metrics_port,
        )
    except Exception:
        logger.exception(
            "failed to start prometheus /metrics on :%d — continuing without",
            metrics_port,
        )

    syncer = FuturesMetricsSynchronizer(symbols)
    seeded = await apply_rest_mark_fallback(aggregator, symbols, logger=logger)
    syncer.sync(consumer, aggregator)
    logger.info(
        "seeded initial REST premiumIndex mark/funding for %d/%d symbols",
        seeded, len(symbols),
    )

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    def _on_signal(sig: int) -> None:
        logger.info("received signal %d, shutting down", sig)
        consumer.stop()
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _on_signal, sig)
        except NotImplementedError:
            pass

    consumer_task = asyncio.create_task(consumer.run_forever())
    mark_fallback_task = asyncio.create_task(
        run_mark_fallback_loop(
            consumer,
            aggregator,
            symbols,
            stop_event,
            poll_interval_sec=mark_poll_seconds,
            logger=logger,
        )
    )

    async def _health_log() -> None:
        """Sync Prometheus every 15s and log health every 30s."""
        tick = 0
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=15.0)
            except asyncio.TimeoutError:
                pass
            tick += 1

            syncer.sync(consumer, aggregator)

            if tick % 2 == 0 or stop_event.is_set():
                logger.info(
                    "futures health: frames=%d snaps=%d trades=%d "
                    "marks_ws=%d marks_applied=%d stale_marks_expired=%d "
                    "rows_emitted=%d rows_written=%d "
                    "flush_failures=%d overflow_dropped=%d late_dropped=%d "
                    "trade_only_dropped=%d reconnects=%d",
                    consumer.frames_received,
                    consumer.snapshots_dispatched,
                    consumer.trades_dispatched,
                    consumer.mark_price_dispatched,
                    aggregator.mark_frames_seen,
                    aggregator.stale_marks_expired,
                    aggregator.rows_emitted,
                    aggregator.rows_written,
                    aggregator.flush_failures,
                    aggregator.rows_dropped_overflow,
                    aggregator.late_events_dropped,
                    aggregator.trade_only_buckets_dropped,
                    consumer.reconnect_count,
                )

    health_task = asyncio.create_task(_health_log())

    try:
        await consumer_task
    finally:
        stop_event.set()
        bg_error: Exception | None = None
        try:
            await _shutdown_background_tasks(
                [
                    ("mark_fallback_task", mark_fallback_task),
                    ("health_task", health_task),
                ],
                logger=logger,
            )
        except Exception as exc:  # noqa: BLE001
            bg_error = exc
        finally:
            await aggregator.flush(include_inflight=True)
            await aggregator.close()
            logger.info(
                "stopped: frames=%d marks=%d rows_written=%d",
                consumer.frames_received,
                consumer.mark_price_dispatched,
                aggregator.rows_written,
            )
        if bg_error is not None:
            raise bg_error


def main() -> None:
    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
