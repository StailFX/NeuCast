"""1-second and 1-minute feature aggregation, Postgres writer.

Receives :class:`~app.highfreq.l2_consumer.L2Snapshot` and
:class:`~app.highfreq.l2_consumer.Trade` events from the consumer,
maintains a rolling window of per-frame features, emits one
:class:`AggregatedRow` per second containing OFI mean / sum / std /
microprice / depth-imbalance / spread / trade imbalance.

Persistence is async via ``asyncpg`` — see ADR-001 for why we don't use
TimescaleDB. The aggregator owns its own database connection pool and
writes are batched (default 5 rows ≈ 5 s flush cadence) to limit
transaction overhead while keeping data freshness within an acceptable
operator-visibility window.

Schema reference: ``docs/highfreq/architecture.md`` §6.
"""
from __future__ import annotations

import asyncio
import logging
import math
import statistics
from array import array
from collections import deque
from dataclasses import dataclass, field
from itertools import repeat
from typing import Iterable

import asyncpg

from app.highfreq.l2_consumer import L2Snapshot, Trade
from app.highfreq.ofi_features import FrameFeatures, features_from_snapshot

logger = logging.getLogger(__name__)


def _positive(x: float) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and 0 < x < math.inf


def signed_notional(qty: float, price: float, is_buy: bool) -> float:
    """Return signed taker quote volume, or zero for an invalid trade."""
    if not (isinstance(is_buy, bool) and _positive(qty) and _positive(price)):
        return 0.0
    volume = qty * price
    if not math.isfinite(volume):
        return 0.0
    return volume if is_buy else -volume


class RollingVPIN:
    """Mean absolute taker imbalance of the last completed quote-volume buckets.

    With no completed buckets, return zero. Until min_buckets are available,
    count missing buckets as neutral. Partial buckets never affect the score.
    Pass bucket_volume for fixed sizing (price=1 for base-volume inputs).
    Otherwise target 15 seconds of flow, using only previous event seconds.
    """

    _MIN_TARGET = 10_000.0
    _MAX_TARGET = 5_000_000.0
    _MAX_SECOND_VOLUME = _MAX_TARGET / 15

    def __init__(
        self, bucket_volume: float | None = None, window_buckets: int = 50,
        min_buckets: int = 5,
    ) -> None:
        if bucket_volume is not None and not _positive(bucket_volume):
            raise ValueError("bucket_volume must be positive and finite")
        for size in (window_buckets, min_buckets):
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError("window_buckets and min_buckets must be positive integers")
        self._window = window_buckets
        self._minimum = min(min_buckets, window_buckets)
        self._completed: deque[float] = deque(maxlen=window_buckets)
        self._total = 0.0
        self._adaptive = bucket_volume is None
        self._target = bucket_volume or 250_000.0
        self._second_ms: int | None = None
        self._second_volume = 0.0
        self._capacity = self._target
        self._filled = self._net = 0.0

    def value(self) -> float:
        mean = self._total / max(self._minimum, len(self._completed))
        return min(1.0, max(0.0, mean))

    def _complete(self, imbalance: float) -> None:
        if len(self._completed) == self._window:
            self._total -= self._completed[0]
        self._completed.append(imbalance)
        self._total += imbalance

    def _adapt(self, second_ms: int, volume: float) -> bool:
        """Accept only valid, non-regressing event seconds for adaptive flow."""
        if isinstance(second_ms, bool) or not isinstance(second_ms, int):
            return False
        second_ms = (second_ms // 1000) * 1000
        if self._second_ms is not None and second_ms < self._second_ms:
            return False
        if self._second_ms is not None and second_ms > self._second_ms:
            elapsed = (second_ms - self._second_ms) // 1000
            if elapsed > 1000:
                # Even the ceiling decays below the floor after this gap.
                self._target = self._MIN_TARGET
            else:
                # 15 * EMA(USD/s, alpha=1/60), followed by empty seconds.
                decay = 59 / 60
                target = self._target * decay + self._second_volume / 4
                target = max(self._MIN_TARGET, min(self._MAX_TARGET, target))
                self._target = max(self._MIN_TARGET, target * decay ** (elapsed - 1))
            self._second_volume = 0.0
        self._second_ms = second_ms
        # Bound only the sizing signal. The imbalance uses the full trade.
        cap = self._MAX_SECOND_VOLUME
        self._second_volume = min(cap, self._second_volume + min(volume, cap))
        return True

    def add_trade(
        self, qty: float, is_buy: bool, price: float = 1.0, *, second_ms: int = 0,
    ) -> None:
        signed = signed_notional(qty, price, is_buy)
        if signed:
            self._add_volume(signed, second_ms)

    def _add_volume(self, signed: float, second_ms: int) -> None:
        volume = abs(signed)
        if self._adaptive and not self._adapt(second_ms, volume):
            return
        # Finish the open bucket at its original size, even if the EMA moved.
        room = self._capacity - self._filled if self._filled else 0.0
        if volume < room:
            filled = self._filled + volume
            if not math.isclose(filled, self._capacity, rel_tol=1e-12):
                self._filled = filled
                self._net += signed
                return
            volume = room  # Decimal trade sizes can leave a rounding gap.
        if room:
            net = self._net + math.copysign(room, signed)
            self._complete(min(1.0, abs(net) / self._capacity))

        # Split before subtracting room: 1e18 - 5 can round back to 1e18.
        # Every interior bucket is one-sided. At most one window can survive.
        self._capacity = self._target
        full, tail = divmod(volume, self._capacity)
        if room:
            used, offset = divmod(room, self._capacity)
            full -= used
            tail -= offset
            if tail < 0:
                tail += self._capacity
                full -= 1
        if math.isclose(tail, self._capacity, rel_tol=1e-12):
            full += 1
            tail = 0.0
        if full >= self._window:
            self._completed.extend(repeat(1.0, self._window))
            self._total = float(self._window)
        else:
            for _ in range(int(full)):
                self._complete(1.0)
        self._filled = tail
        self._net = math.copysign(tail, signed)

    def record(
        self, signed: float, second_ms: int, pending: array, *, ready: bool,
    ) -> None:
        """Only advance immediately once older seconds have closed."""
        if not ready:
            pending.append(signed)
            return
        if pending:
            self.drain(pending, second_ms)
        self._add_volume(signed, second_ms)

    def drain(self, pending: array, second_ms: int) -> None:
        """Apply trades that preceded the first snapshot of this second."""
        for signed in pending:
            self._add_volume(signed, second_ms)
        del pending[:]


def vpin_for_symbol(states: dict[str, RollingVPIN], symbol: str) -> RollingVPIN:
    # Avoid constructing a throwaway calculator on every registered trade.
    return states.get(symbol) or states.setdefault(symbol, RollingVPIN())


@dataclass
class _SecondBucket:
    """In-flight aggregation state for one (symbol, second) pair."""

    symbol: str
    second_ms: int                                 # floor(event_time_ms / 1000) * 1000
    ofi_values: list[float] = field(default_factory=list)
    microprice_values: list[float] = field(default_factory=list)
    depth_imb_values: list[float] = field(default_factory=list)
    spread_bps_values: list[float] = field(default_factory=list)
    trade_imb: float = 0.0                         # signed sum of trade volume
    n_updates: int = 0
    pending_volume: array = field(default_factory=lambda: array("d"))

    def add_frame(self, feat: FrameFeatures) -> None:
        self.ofi_values.append(feat.ofi)
        self.microprice_values.append(feat.microprice)
        self.depth_imb_values.append(feat.depth_imb)
        self.spread_bps_values.append(feat.spread_bps)
        self.n_updates += 1

    def add_trade(self, t: Trade) -> None:
        # is_buyer_maker = True → aggressive sell hit a passive bid → sign = -qty
        # is_buyer_maker = False → aggressive buy lifted a passive ask → sign = +qty
        sign = -1.0 if t.is_buyer_maker else 1.0
        self.trade_imb += sign * t.qty


@dataclass(frozen=True)
class AggregatedRow:
    """One 1-second aggregated row, ready for Postgres."""

    second_ms: int
    symbol: str
    ofi: float
    microprice: float
    depth_imb: float
    spread_bps: float
    trade_imb: float
    vpin: float
    n_updates: int
    local_recv_ms_jitter: int       # max - min of local_recv_ms in window


class Aggregator:
    """Owns per-symbol state, emits 1-s rows, writes to Postgres.

    Lifecycle::

        agg = Aggregator(database_url="postgresql://...", symbols=["BTCUSDT"])
        await agg.start()
        try:
            consumer = L2Consumer(...,
                on_snapshot=agg.on_snapshot, on_trade=agg.on_trade)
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

        self.database_url = database_url
        self.symbols = [s.upper() for s in symbols]
        self.depth_levels = depth_levels
        self.flush_batch_size = flush_batch_size
        self.max_pending_rows = max_pending_rows
        self.max_snapshot_gap_ms = max_snapshot_gap_ms
        # State.
        self._pool: asyncpg.Pool | None = None
        self._prev_snap: dict[str, L2Snapshot | None] = {s: None for s in self.symbols}
        self._buckets: dict[tuple[str, int], _SecondBucket] = {}
        self._vpin = {s: RollingVPIN() for s in self.symbols}
        self._jitter: dict[tuple[str, int], tuple[int, int]] = {}  # (min_ms, max_ms)
        self._last_emitted_second_ms: dict[str, int] = {}
        self._pending_writes: deque[AggregatedRow] = deque()
        self._lock = asyncio.Lock()
        # Counters.
        self.rows_emitted = 0
        self.rows_written = 0
        self.rows_per_symbol: dict[str, int] = {s: 0 for s in self.symbols}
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
        logger.info("Aggregator connected to Postgres (pool 1-2)")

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
        """Reconnect discontinuity hook wired into :class:`L2Consumer`."""
        self.reset_state()

    async def flush(self, *, include_inflight: bool = False) -> None:
        """Force-write pending rows (optionally draining valid in-flight buckets)."""
        if include_inflight:
            for key in sorted(list(self._buckets.keys())):
                bucket = self._buckets.pop(key)
                jitter = self._jitter.pop(key, (0, 0))
                self._queue_bucket_if_valid(bucket, jitter)
        async with self._lock:
            await self._flush_locked()

    # ──────────────────────────────────────────────────────────────────
    # Callbacks (wired into L2Consumer)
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

        feat = features_from_snapshot(snap, prev, depth_levels=self.depth_levels)
        self._prev_snap[snap.symbol] = snap
        await self._add_to_bucket(snap.symbol, snap.event_time_ms, snap.local_recv_ms, feat)

    async def on_trade(self, t: Trade) -> None:
        # Trades go into the same 1-s bucket as snapshots based on event time.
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
                "Aggregator pending backlog exceeded max_pending_rows=%d; "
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
        self, symbol: str, event_time_ms: int, local_recv_ms: int, feat: FrameFeatures
    ) -> None:
        second_ms = (event_time_ms // 1000) * 1000
        key = (symbol, second_ms)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _SecondBucket(symbol=symbol, second_ms=second_ms)
            self._buckets[key] = bucket
        bucket.add_frame(feat)
        # Track local-recv jitter for diagnostics.
        cur = self._jitter.get(key)
        if cur is None:
            self._jitter[key] = (local_recv_ms, local_recv_ms)
        else:
            self._jitter[key] = (min(cur[0], local_recv_ms), max(cur[1], local_recv_ms))

        # Emit any complete buckets (any older than this one).
        await self._emit_completed(symbol, second_ms)

    async def _emit_completed(self, symbol: str, current_second_ms: int) -> None:
        # Advance the per-symbol closed-second watermark to current_second_ms - 1000
        # even across multi-second gaps or before any prior bucket existed so late
        # trades/snapshots cannot spawn zombie buckets or overwrite _prev_snap.
        closed_wm = current_second_ms - 1000
        prev_wm = self._last_emitted_second_ms.get(symbol)
        if prev_wm is None or closed_wm > prev_wm:
            self._last_emitted_second_ms[symbol] = closed_wm

        # Find buckets strictly older than current second — they're complete.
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

    @staticmethod
    def _finalize(
        bucket: _SecondBucket, jitter: tuple[int, int], *, vpin: float = 0.0,
    ) -> AggregatedRow:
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
        )

    async def _flush_locked(self) -> None:
        if not self._pending_writes or self._pool is None:
            return
        rows: list[AggregatedRow] = list(self._pending_writes)
        self._pending_writes.clear()

        records = [
            (
                # to_timestamp expects seconds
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
            )
            for row in rows
        ]
        try:
            async with self._pool.acquire() as conn:
                await conn.executemany(
                    """
                    INSERT INTO highfreq_ofi_1s (
                        ts, symbol, ofi, microprice, depth_imb,
                        spread_bps, trade_imb, vpin, n_updates, local_recv_ms
                    ) VALUES (
                        to_timestamp($1), $2, $3, $4, $5,
                        $6, $7, $8, $9, $10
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
                "Aggregator flush failed (%d rows retained for retry; pending=%d dropped_overflow=%d)",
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
