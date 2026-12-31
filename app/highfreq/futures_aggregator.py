"""USDM Futures 1-second aggregator + Postgres writer.

Parallel to :mod:`app.highfreq.aggregator` for the spot venue (ADR-019).

Receives :class:`L2Snapshot` / :class:`Trade` / :class:`MarkPriceUpdate`
events from :class:`FuturesL2Consumer`, aggregates per (symbol, second)
and writes one row per second to ``highfreq_futures_ofi_1s``.

Differences from the spot aggregator
------------------------------------

The OFI / microprice / depth / spread / trade-imbalance aggregation
is identical (futures uses the exact same depth+trade frame format,
so the math reuses :mod:`app.highfreq.ofi_features` unchanged). The
new behaviour is:

* **Mark price + funding rate** — the @markPrice@1s stream pushes one
  frame per second per symbol. We track the *latest* values per symbol
  (stateful, not bucketed) and stamp every emitted second-row with
  whichever mark/funding we most recently observed. This is correct
  because funding rate is a slow-moving variable (changes by basis
  points per minute, not per second) — sampling latest at the
  emission boundary is plenty.

* **Wider table schema** — the SQL INSERT carries three extra columns:
  ``mark_price``, ``funding_rate``, ``next_funding_ms``. NULL on
  rows where we haven't received any mark frame yet (e.g. first second
  after restart).

Why a parallel module (not a venue flag on the spot one)
--------------------------------------------------------

See ADR-019. The spot aggregator has been running in production for
weeks. A "venue-aware" refactor that flips a table name based on a
constructor flag would be high-risk on the spot side with no upside.
The duplication here is intentional and bounded — feature_pipeline
and ofi_features are venue-agnostic, only the data-source plumbing
diverges.
"""
from __future__ import annotations

import asyncio
import logging
import math
import statistics
from array import array
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable

import asyncpg

from app.highfreq.aggregator import RollingVPIN, signed_notional, vpin_for_symbol
from app.highfreq.futures_l2_consumer import MarkPriceUpdate
from app.highfreq.l2_consumer import L2Snapshot, Trade
from app.highfreq.ofi_features import FrameFeatures, features_from_snapshot

logger = logging.getLogger(__name__)


@dataclass
class _SecondBucket:
    """In-flight aggregation state for one (symbol, second) pair.

    Identical to the spot aggregator's ``_SecondBucket`` — we keep a
    private clone here so the two modules can evolve independently
    if futures-specific aggregation behaviour is ever needed (e.g.
    open-interest tracking, basis features against the spot price).
    """

    symbol: str
    second_ms: int
    ofi_values: list[float] = field(default_factory=list)
    microprice_values: list[float] = field(default_factory=list)
    depth_imb_values: list[float] = field(default_factory=list)
    spread_bps_values: list[float] = field(default_factory=list)
    trade_imb: float = 0.0
    n_updates: int = 0
    pending_volume: array = field(default_factory=lambda: array("d"))

    def add_frame(self, feat: FrameFeatures) -> None:
        self.ofi_values.append(feat.ofi)
        self.microprice_values.append(feat.microprice)
        self.depth_imb_values.append(feat.depth_imb)
        self.spread_bps_values.append(feat.spread_bps)
        self.n_updates += 1

    def add_trade(self, t: Trade) -> None:
        sign = -1.0 if t.is_buyer_maker else 1.0
        self.trade_imb += sign * t.qty


@dataclass(frozen=True)
class AggregatedRow:
    """One 1-second aggregated futures row, ready for Postgres.

    ``mark_price`` / ``funding_rate`` / ``next_funding_ms`` may be
    ``None`` when no mark-price frame has been observed yet for this
    symbol — Postgres stores these as NULL.
    """

    second_ms: int
    symbol: str
    ofi: float
    microprice: float
    depth_imb: float
    spread_bps: float
    trade_imb: float
    vpin: float
    n_updates: int
    local_recv_ms_jitter: int
    mark_price: float | None
    funding_rate: float | None
    next_funding_ms: int | None


class FuturesAggregator:
    """Owns per-symbol state, emits 1-s rows, writes to ``highfreq_futures_ofi_1s``.

    Lifecycle::

        agg = FuturesAggregator(database_url="postgresql://...",
                                symbols=["BTCUSDT", "ETHUSDT", "BNBUSDT"])
        await agg.start()
        try:
            consumer = FuturesL2Consumer(
                symbols, on_snapshot=agg.on_snapshot,
                on_trade=agg.on_trade, on_mark_price=agg.on_mark_price,
            )
            await consumer.run_forever()
        finally:
            await agg.flush()
            await agg.close()
    """

    def __init__(
        self,
        database_url: str,
        symbols: Iterable[str],
        *,
        depth_levels: int = 10,
        flush_batch_size: int = 5,
        max_pending_rows: int = 3600,
        max_snapshot_gap_ms: int | None = 5_000,
        mark_ttl_ms: int = 65_000,
    ) -> None:
        if isinstance(depth_levels, bool) or not isinstance(depth_levels, int) or depth_levels < 1:
            raise ValueError(f"depth_levels must be a positive integer, got {depth_levels!r}")
        if (
            isinstance(flush_batch_size, bool)
            or not isinstance(flush_batch_size, int)
            or flush_batch_size < 1
        ):
            raise ValueError(
                f"flush_batch_size must be a positive integer, got {flush_batch_size!r}"
            )
        if (
            isinstance(max_pending_rows, bool)
            or not isinstance(max_pending_rows, int)
            or max_pending_rows < 1
        ):
            raise ValueError(
                f"max_pending_rows must be a positive integer, got {max_pending_rows!r}"
            )
        if max_pending_rows < flush_batch_size:
            raise ValueError(
                f"max_pending_rows ({max_pending_rows}) must be >= "
                f"flush_batch_size ({flush_batch_size})"
            )
        if max_snapshot_gap_ms is not None and (
            isinstance(max_snapshot_gap_ms, bool)
            or not isinstance(max_snapshot_gap_ms, int)
            or max_snapshot_gap_ms < 1
        ):
            raise ValueError(
                "max_snapshot_gap_ms must be a positive integer or None, "
                f"got {max_snapshot_gap_ms!r}"
            )
        if (
            isinstance(mark_ttl_ms, bool)
            or not isinstance(mark_ttl_ms, int)
            or mark_ttl_ms <= 0
        ):
            raise ValueError(
                f"mark_ttl_ms must be a positive integer, got {mark_ttl_ms!r}"
            )

        self.database_url = database_url
        self.symbols = [s.upper() for s in symbols]
        self.depth_levels = depth_levels
        self.flush_batch_size = flush_batch_size
        self.max_pending_rows = max_pending_rows
        self.max_snapshot_gap_ms = max_snapshot_gap_ms
        self._mark_ttl_ms = mark_ttl_ms
        self.mark_ttl_ms = mark_ttl_ms
        # State.
        self._pool: asyncpg.Pool | None = None
        self._prev_snap: dict[str, L2Snapshot | None] = {
            s: None for s in self.symbols
        }
        self._buckets: dict[tuple[str, int], _SecondBucket] = {}
        self._vpin = {s: RollingVPIN() for s in self.symbols}
        self._jitter: dict[tuple[str, int], tuple[int, int]] = {}
        self._last_emitted_second_ms: dict[str, int] = {}
        # Latest mark-price snapshot per symbol — stateful (not bucketed),
        # guarded by ``_mark_ttl_ms`` and post-settlement rollover checks.
        self._latest_mark: dict[str, MarkPriceUpdate] = {}
        self._latest_mark_ts_ms: dict[str, int] = {}
        self._pending_writes: deque[AggregatedRow] = deque()
        self._lock = asyncio.Lock()
        # Counters surfaced to Prometheus / health endpoints.
        self.rows_emitted = 0
        self.rows_written = 0
        self.rows_per_symbol: dict[str, int] = {s: 0 for s in self.symbols}
        self.mark_frames_seen = 0
        self.stale_marks_expired = 0
        self.flush_failures = 0
        self.rows_dropped_overflow = 0
        self.late_events_dropped = 0
        self.trade_only_buckets_dropped = 0
        self.discontinuity_resets = 0

    # ──────────────────────────────────────────────────────────────────
    # Lifecycle
    # ──────────────────────────────────────────────────────────────────

    async def start(self) -> None:
        self._pool = await asyncpg.create_pool(
            self.database_url, min_size=1, max_size=2, command_timeout=10,
        )
        logger.info("FuturesAggregator connected to Postgres (pool 1-2)")

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    def reset_state(self, symbol: str | None = None) -> None:
        """Clear previous-snapshot feature state on feed discontinuity."""
        if symbol is None:
            for s in list(self._prev_snap.keys()):
                self._prev_snap[s] = None
        else:
            self._prev_snap[symbol.upper()] = None
        self.discontinuity_resets += 1

    def on_reconnect(self) -> None:
        """Reconnect discontinuity hook wired into :class:`FuturesL2Consumer`."""
        self.reset_state()

    async def flush(self, *, include_inflight: bool = False) -> None:
        if include_inflight:
            for key in sorted(list(self._buckets.keys())):
                bucket = self._buckets.pop(key)
                jitter = self._jitter.pop(key, (0, 0))
                self._queue_bucket_if_valid(bucket, jitter)
        async with self._lock:
            await self._flush_locked()

    # ──────────────────────────────────────────────────────────────────
    # Callbacks (wired into FuturesL2Consumer)
    # ──────────────────────────────────────────────────────────────────

    async def on_snapshot(self, snap: L2Snapshot) -> None:
        second_ms = (snap.event_time_ms // 1000) * 1000
        watermark = self._last_emitted_second_ms.get(snap.symbol)
        if watermark is not None and second_ms <= watermark:
            self.late_events_dropped += 1
            return

        prev = self._prev_snap.get(snap.symbol)
        if prev is not None:
            gap_ms = snap.event_time_ms - prev.event_time_ms
            if gap_ms < 0 or (
                self.max_snapshot_gap_ms is not None
                and gap_ms > self.max_snapshot_gap_ms
            ):
                prev = None
                self.discontinuity_resets += 1

        feat = features_from_snapshot(
            snap, prev, depth_levels=self.depth_levels,
        )
        self._prev_snap[snap.symbol] = snap
        await self._add_to_bucket(
            snap.symbol, snap.event_time_ms, snap.local_recv_ms, feat,
        )

    async def on_trade(self, t: Trade) -> None:
        second_ms = (t.event_time_ms // 1000) * 1000
        watermark = self._last_emitted_second_ms.get(t.symbol)
        if watermark is not None and second_ms <= watermark:
            self.late_events_dropped += 1
            return
        if not isinstance(t.is_buyer_maker, bool):
            return
        signed = signed_notional(t.qty, t.price, not t.is_buyer_maker)
        if not signed:
            return
        key = (t.symbol, second_ms)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _SecondBucket(symbol=t.symbol, second_ms=second_ms)
            self._buckets[key] = bucket
        bucket.add_trade(t)
        vpin_for_symbol(self._vpin, t.symbol).record(
            signed, second_ms, bucket.pending_volume, ready=bucket.n_updates > 0,
        )

    async def on_mark_price(self, mp: MarkPriceUpdate) -> None:
        """Update the latest-mark cache and freshness timestamp for ``mp.symbol``.

        Ignores stale out-of-order updates whose effective timestamp regresses
        below the symbol's already-cached mark timestamp (e.g. a delayed REST
        ``/fapi/v1/premiumIndex`` response returning after a newer live WS
        ``@markPrice@1s`` frame). Same-millisecond or advancing timestamps
        (``mark_ts_ms >= prev_ts_ms``) apply normally.
        """
        mark_ts_ms = mp.event_time_ms if mp.event_time_ms > 0 else mp.local_recv_ms
        prev_ts_ms = self._latest_mark_ts_ms.get(mp.symbol)
        if prev_ts_ms is not None and mark_ts_ms < prev_ts_ms:
            return
        self._latest_mark[mp.symbol] = mp
        self._latest_mark_ts_ms[mp.symbol] = mark_ts_ms
        self.mark_frames_seen += 1

    # ──────────────────────────────────────────────────────────────────
    # Internals
    # ──────────────────────────────────────────────────────────────────

    def _trim_pending_backlog(self) -> None:
        overflow = len(self._pending_writes) - self.max_pending_rows
        if overflow > 0:
            for _ in range(overflow):
                self._pending_writes.popleft()
            self.rows_dropped_overflow += overflow
            logger.warning(
                "FuturesAggregator pending backlog exceeded max_pending_rows=%d; "
                "dropped %d oldest rows (total_dropped=%d)",
                self.max_pending_rows,
                overflow,
                self.rows_dropped_overflow,
            )

    def _queue_bucket_if_valid(
        self, bucket: _SecondBucket, jitter: tuple[int, int],
    ) -> None:
        prev_wm = self._last_emitted_second_ms.get(bucket.symbol)
        if prev_wm is None or bucket.second_ms > prev_wm:
            self._last_emitted_second_ms[bucket.symbol] = bucket.second_ms

        vpin = vpin_for_symbol(self._vpin, bucket.symbol)
        if bucket.pending_volume:
            vpin.drain(bucket.pending_volume, bucket.second_ms)
        if bucket.n_updates <= 0 or not bucket.microprice_values:
            self.trade_only_buckets_dropped += 1
            return

        row = self._finalize(bucket, jitter, vpin=vpin.value())
        if not math.isfinite(row.microprice) or row.microprice <= 0.0:
            self.trade_only_buckets_dropped += 1
            return

        self._pending_writes.append(row)
        self._trim_pending_backlog()
        self.rows_emitted += 1

    async def _add_to_bucket(
        self,
        symbol: str,
        event_time_ms: int,
        local_recv_ms: int,
        feat: FrameFeatures,
    ) -> None:
        second_ms = (event_time_ms // 1000) * 1000
        key = (symbol, second_ms)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _SecondBucket(symbol=symbol, second_ms=second_ms)
            self._buckets[key] = bucket
        bucket.add_frame(feat)
        cur = self._jitter.get(key)
        if cur is None:
            self._jitter[key] = (local_recv_ms, local_recv_ms)
        else:
            self._jitter[key] = (
                min(cur[0], local_recv_ms),
                max(cur[1], local_recv_ms),
            )
        await self._emit_completed(symbol, second_ms)

    async def _emit_completed(
        self, symbol: str, current_second_ms: int,
    ) -> None:
        closed_wm = current_second_ms - 1000
        prev_wm = self._last_emitted_second_ms.get(symbol)
        if prev_wm is None or closed_wm > prev_wm:
            self._last_emitted_second_ms[symbol] = closed_wm

        completed_keys = sorted(
            k for k in self._buckets
            if k[0] == symbol and k[1] < current_second_ms
        )
        for key in completed_keys:
            bucket = self._buckets.pop(key)
            jitter = self._jitter.pop(key, (0, 0))
            self._queue_bucket_if_valid(bucket, jitter)

        if len(self._pending_writes) >= self.flush_batch_size:
            async with self._lock:
                await self._flush_locked()

    def _finalize(
        self, bucket: _SecondBucket, jitter: tuple[int, int],
        *, vpin: float = 0.0,
    ) -> AggregatedRow:
        """Same OFI/microprice math as spot, plus mark/funding stamping."""
        ofi = sum(bucket.ofi_values) if bucket.ofi_values else 0.0
        microprice = (
            statistics.fmean(bucket.microprice_values)
            if bucket.microprice_values else 0.0
        )
        depth_imb = (
            statistics.fmean(bucket.depth_imb_values)
            if bucket.depth_imb_values else 0.0
        )
        spread_bps = (
            statistics.fmean(bucket.spread_bps_values)
            if bucket.spread_bps_values else 0.0
        )
        # Stamp the latest mark-price observation with explicit freshness TTL
        # and 8-hour funding settlement boundary guard. ``None`` → Postgres NULL.
        mp = self._latest_mark.get(bucket.symbol)
        mark_price: float | None = None
        funding_rate: float | None = None
        next_funding_ms: int | None = None

        if mp is not None:
            latest_mark_ts_ms = self._latest_mark_ts_ms.get(bucket.symbol)
            if latest_mark_ts_ms is None:
                latest_mark_ts_ms = (
                    mp.event_time_ms if mp.event_time_ms > 0 else mp.local_recv_ms
                )
            if (
                bucket.second_ms > latest_mark_ts_ms
                and (bucket.second_ms - latest_mark_ts_ms) > self._mark_ttl_ms
            ):
                self.stale_marks_expired += 1
            else:
                mark_price = mp.mark_price
                if (
                    mp.next_funding_ms is not None
                    and 0 < mp.next_funding_ms <= bucket.second_ms
                ):
                    funding_rate = None
                    next_funding_ms = None
                else:
                    funding_rate = mp.funding_rate
                    next_funding_ms = mp.next_funding_ms

        return AggregatedRow(
            second_ms=bucket.second_ms,
            symbol=bucket.symbol,
            ofi=_safe(ofi),
            microprice=_safe(microprice),
            depth_imb=_safe(depth_imb),
            spread_bps=_safe(spread_bps),
            trade_imb=_safe(bucket.trade_imb),
            vpin=min(1.0, max(0.0, _safe(vpin))),
            n_updates=bucket.n_updates,
            local_recv_ms_jitter=max(0, jitter[1] - jitter[0]),
            mark_price=_safe_or_none(mark_price),
            funding_rate=_safe_or_none(funding_rate),
            next_funding_ms=next_funding_ms,
        )

    async def _flush_locked(self) -> None:
        if not self._pending_writes or self._pool is None:
            return
        rows: list[AggregatedRow] = list(self._pending_writes)
        self._pending_writes.clear()

        records = [
            (
                row.second_ms / 1000.0,
                row.symbol,
                row.ofi,
                row.microprice,
                row.depth_imb,
                row.spread_bps,
                row.trade_imb,
                row.vpin,
                row.n_updates,
                row.local_recv_ms_jitter,
                row.mark_price,
                row.funding_rate,
                row.next_funding_ms,
            )
            for row in rows
        ]
        try:
            async with self._pool.acquire() as conn:
                await conn.executemany(
                    """
                    INSERT INTO highfreq_futures_ofi_1s (
                        ts, symbol, ofi, microprice, depth_imb,
                        spread_bps, trade_imb, vpin, n_updates,
                        local_recv_ms,
                        mark_price, funding_rate, next_funding_ms
                    ) VALUES (
                        to_timestamp($1), $2, $3, $4, $5,
                        $6, $7, $8, $9, $10,
                        $11, $12, $13
                    )
                    ON CONFLICT (ts, symbol) DO NOTHING
                    """,
                    records,
                )
        except asyncio.CancelledError:
            self._pending_writes.extendleft(reversed(rows))
            self._trim_pending_backlog()
            raise
        except Exception:  # noqa: BLE001
            self.flush_failures += 1
            self._pending_writes.extendleft(reversed(rows))
            self._trim_pending_backlog()
            logger.exception(
                "FuturesAggregator flush failed (%d rows retained for retry; pending=%d dropped_overflow=%d)",
                len(rows),
                len(self._pending_writes),
                self.rows_dropped_overflow,
            )
            return

        self.rows_written += len(rows)
        for row in rows:
            self.rows_per_symbol[row.symbol] = (
                self.rows_per_symbol.get(row.symbol, 0) + 1
            )


def _safe(x: float) -> float:
    """Replace NaN/inf with 0.0 — Postgres rejects them in DOUBLE PRECISION."""
    if x is None or math.isnan(x) or math.isinf(x):
        return 0.0
    return x


def _safe_or_none(x: float | None) -> float | None:
    """Like _safe but preserves None (so Postgres stores NULL).

    Used for mark/funding columns which can legitimately be unobserved
    yet — that's different from a numeric value that overflowed."""
    if x is None:
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return x
