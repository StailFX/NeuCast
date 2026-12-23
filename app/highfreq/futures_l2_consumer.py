"""Binance USDM Perpetual Futures Level-2 + mark-price WebSocket consumer.

Parallel to :mod:`app.highfreq.l2_consumer` for the spot venue (ADR-019).
Subscribes to three streams per symbol:

* ``<symbol>@depth20@100ms`` — partial book snapshot (top-20 levels, 100 ms cadence).
  Same shape as spot but uses ``b``/``a`` (single-letter) for bids/asks rather
  than spot's ``bids``/``asks`` — :func:`_parse_snapshot` accepts both forms.
  Produces :class:`L2Snapshot` (reused from the spot consumer).
* ``<symbol>@trade`` — every executed trade. Same shape — reuses :class:`Trade`.
* ``<symbol>@markPrice@1s`` — mark price + funding rate update every 1 s.
  Futures-specific; produces :class:`MarkPriceUpdate` frames.

  **Known issue (release S, 2026-04-29)**: empirically zero frames are
  delivered on this Tokyo VPS↔Binance Futures route, even for isolated
  ``/ws/btcusdt@markPrice@1s`` subscriptions. Depth + trade frames
  flow normally on the same connection; markPrice silently doesn't.
  Hypothesis: regional / IP-based stream filtering at Binance's edge.

  We leave the subscription wired (zero load when no frames arrive)
  and surface ``mark_frames_seen`` so a future operational check can
  detect when the stream comes back. Funding rate for the trainer /
  paper trader is sourced from the REST endpoint
  (``/fapi/v1/premiumIndex``) on a 5-minute poll instead — funding
  changes ~bps/minute, so 5-min granularity is operationally fine.

Why a separate consumer (not a venue flag on the spot one)
-----------------------------------------------------------

The spot consumer has been running in production for weeks feeding the
existing paper traders. A "venue-aware" refactor that flips a URL based
on a constructor flag is a high-risk change with no upside for the spot
side. The futures consumer is a true clone — identical resilience /
backoff / reconnect logic, different URL + one extra stream type.

If futures research dead-ends (insufficient liquidity, funding-rate
volatility eats edge, etc.) we just delete this file and the futures
table — the spot side never knew it existed. See ADR-019.

Mark price + funding rate
--------------------------

USDM contracts pay funding every 8h. The @markPrice@1s stream fires
once per second with::

    {
        "e": "markPriceUpdate",
        "E": 1577653440000,      # event time
        "s": "BTCUSDT",          # symbol
        "p": "11794.15",         # mark price
        "i": "11784.62",         # index price
        "P": "11784.25",         # estimated settle price (only useful 1h before settlement)
        "r": "0.00038167",       # funding rate (fraction-of-1, e.g. 0.0001 = 1bp/8h)
        "T": 1577656800000       # next funding settlement time (ms)
    }

We persist ``r`` as ``funding_rate``, ``T`` as ``next_funding_ms``,
and ``p`` as ``mark_price``. The downstream aggregator interpolates
the funding rate across 1-second bars when @markPrice@1s lags slightly
(updates aren't atomic with depth).
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import random
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Iterable

import websockets

# Reuse spot's L2Snapshot + Trade — the message shape is identical
# between spot and futures @depth + @trade streams. The MarkPriceUpdate
# dataclass below is futures-specific.
from app.highfreq.l2_consumer import L2Snapshot, ReconnectCB, Trade, _opt_int

logger = logging.getLogger(__name__)

# USDM Futures uses ``fstream.binance.com``, distinct from the spot
# host. Combined-stream endpoint takes the same ``?streams=`` query
# format as spot.
BINANCE_FUTURES_WSS_BASE = "wss://fstream.binance.com/stream"


@dataclass(frozen=True)
class MarkPriceUpdate:
    """One frame of the @markPrice@1s stream — mark + funding rate.

    Funding rate is stored as a fraction-of-1 (Binance native form):
    ``0.0001`` = 1 bp per 8 h. To convert to bps, multiply by 1e4.
    """

    event_time_ms: int
    local_recv_ms: int
    symbol: str
    mark_price: float
    index_price: float
    funding_rate: float
    next_funding_ms: int


SnapshotCB = Callable[[L2Snapshot], Awaitable[None]]
TradeCB = Callable[[Trade], Awaitable[None]]
MarkPriceCB = Callable[[MarkPriceUpdate], Awaitable[None]]


class FuturesL2Consumer:
    """Asyncio multiplexed consumer for Binance USDM Futures.

    Same lifecycle / reconnect contract as the spot :class:`L2Consumer`:

    * ``run_forever()`` blocks until ``stop()`` (or task cancellation).
    * Reconnects with exponential backoff (1 s → 60 s, jittered) on any
      ``ConnectionClosed`` or transient error.
    * Frame counters surfaced for health endpoints.

    Parameters
    ----------
    symbols
        Iterable of upper-case Binance symbols, e.g. ``["BTCUSDT"]``.
        We use the spot symbol form (no ``.P`` suffix) since that's the
        column convention in :sql:`highfreq_futures_ofi_1s`.
    on_snapshot, on_trade, on_mark_price
        Async callbacks. All optional. Mark-price callback is the new
        one; the other two mirror :class:`L2Consumer`.
    depth_levels
        5 / 10 / 20 (Binance allowed values). Default 20.
    update_speed_ms
        100 / 1000 (Binance). Default 100.
    """

    def __init__(
        self,
        symbols: Iterable[str],
        *,
        on_snapshot: SnapshotCB | None = None,
        on_trade: TradeCB | None = None,
        on_mark_price: MarkPriceCB | None = None,
        on_reconnect: ReconnectCB | None = None,
        depth_levels: int = 20,
        update_speed_ms: int = 100,
    ) -> None:
        self.symbols = [s.upper() for s in symbols]
        if not self.symbols:
            raise ValueError("at least one symbol is required")
        if depth_levels not in (5, 10, 20):
            raise ValueError("depth_levels must be 5, 10, or 20")
        if update_speed_ms not in (100, 1000):
            raise ValueError("update_speed_ms must be 100 or 1000")
        self.on_snapshot = on_snapshot
        self.on_trade = on_trade
        self.on_mark_price = on_mark_price
        self.on_reconnect = on_reconnect
        self.depth_levels = depth_levels
        self.update_speed_ms = update_speed_ms
        self._stop = asyncio.Event()
        # Counters surfaced by health endpoints / Prometheus.
        self.frames_received = 0
        self.snapshots_dispatched = 0
        self.trades_dispatched = 0
        self.mark_price_dispatched = 0
        self.snapshots_per_symbol: dict[str, int] = {s: 0 for s in self.symbols}
        self.trades_per_symbol: dict[str, int] = {s: 0 for s in self.symbols}
        self.mark_price_per_symbol: dict[str, int] = {s: 0 for s in self.symbols}
        self.last_event_time_ms: dict[str, int] = {}
        self.reconnect_count = 0

    # ──────────────────────────────────────────────────────────────────
    # Public API (mirrors L2Consumer for substitutability in callers)
    # ──────────────────────────────────────────────────────────────────

    async def _notify_reconnect(self) -> None:
        if self.on_reconnect is None:
            return
        try:
            res = self.on_reconnect()
            if inspect.isawaitable(res):
                await res
        except Exception:  # noqa: BLE001
            logger.exception("FuturesL2Consumer on_reconnect hook failed")

    async def run_forever(self) -> None:
        backoff_s = 1.0
        while not self._stop.is_set():
            try:
                await self._connect_and_consume()
                backoff_s = 1.0
                if not self._stop.is_set():
                    await self._notify_reconnect()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 — top-level retry loop
                if self._stop.is_set():
                    break
                self.reconnect_count += 1
                await self._notify_reconnect()
                jitter = random.uniform(0.5, 1.5)
                wait_s = min(60.0, backoff_s * jitter)
                logger.warning(
                    "FuturesL2Consumer disconnected (%s: %s); "
                    "reconnecting in %.1fs (attempt %d)",
                    type(e).__name__, e, wait_s, self.reconnect_count,
                )
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=wait_s)
                except asyncio.TimeoutError:
                    pass
                backoff_s = min(60.0, backoff_s * 2.0)

    def stop(self) -> None:
        self._stop.set()

    # ──────────────────────────────────────────────────────────────────
    # Internals
    # ──────────────────────────────────────────────────────────────────

    def _build_url(self) -> str:
        streams: list[str] = []
        for sym in self.symbols:
            lo = sym.lower()
            streams.append(f"{lo}@depth{self.depth_levels}@{self.update_speed_ms}ms")
            streams.append(f"{lo}@trade")
            streams.append(f"{lo}@markPrice@1s")
        return f"{BINANCE_FUTURES_WSS_BASE}?streams={'/'.join(streams)}"

    async def _connect_and_consume(self) -> None:
        url = self._build_url()
        logger.info("FuturesL2Consumer connecting: %s", url)
        async with websockets.connect(
            url,
            ping_interval=20,
            ping_timeout=20,
            close_timeout=5,
            max_size=2 ** 20,
        ) as ws:
            logger.info(
                "FuturesL2Consumer connected, %d streams (3 per symbol × %d symbols)",
                len(self.symbols) * 3, len(self.symbols),
            )
            async for raw in ws:
                if self._stop.is_set():
                    break
                self.frames_received += 1
                try:
                    await self._dispatch(raw)
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "FuturesL2Consumer dispatch failed for frame: %r",
                        raw[:200],
                    )

    async def _dispatch(self, raw: str | bytes) -> None:
        msg = json.loads(raw)
        stream = msg.get("stream", "")
        data = msg.get("data") or msg
        local_recv_ms = int(time.time() * 1000)

        # Mark-price first (cheapest discriminator: distinct event field).
        if "@markPrice" in stream or data.get("e") == "markPriceUpdate":
            mp = self._parse_mark_price(data, local_recv_ms)
            if mp is not None:
                self.mark_price_dispatched += 1
                self.mark_price_per_symbol[mp.symbol] = (
                    self.mark_price_per_symbol.get(mp.symbol, 0) + 1
                )
                self.last_event_time_ms[mp.symbol] = mp.event_time_ms
                if self.on_mark_price is not None:
                    await self.on_mark_price(mp)
            return

        # USDM Futures @depth20@100ms uses ``b``/``a`` (single-letter)
        # for bids/asks — DIFFERENT from spot which uses ``bids``/``asks``.
        # Detect either form.
        if "@depth" in stream or (
            ("asks" in data and "bids" in data)
            or ("a" in data and "b" in data)
        ):
            snap = self._parse_snapshot(data, stream, local_recv_ms)
            if snap is not None:
                self.snapshots_dispatched += 1
                self.snapshots_per_symbol[snap.symbol] = (
                    self.snapshots_per_symbol.get(snap.symbol, 0) + 1
                )
                self.last_event_time_ms[snap.symbol] = snap.event_time_ms
                if self.on_snapshot is not None:
                    await self.on_snapshot(snap)
            return

        if "@trade" in stream or data.get("e") == "trade":
            trade = self._parse_trade(data, local_recv_ms)
            if trade is not None:
                self.trades_dispatched += 1
                self.trades_per_symbol[trade.symbol] = (
                    self.trades_per_symbol.get(trade.symbol, 0) + 1
                )
                self.last_event_time_ms[trade.symbol] = trade.event_time_ms
                if self.on_trade is not None:
                    await self.on_trade(trade)
            return

        # Unknown stream type: ignore (Binance adds envelope fields
        # over time; ignoring is safer than crashing).

    # ──────────────────────────────────────────────────────────────────
    # Parsers
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_snapshot(
        data: dict, stream: str, local_recv_ms: int,
    ) -> L2Snapshot | None:
        """Parse a futures @depth20 frame.

        USDM Futures uses ``b`` / ``a`` (single-letter) for bids/asks
        rather than spot's ``bids`` / ``asks``. We accept either form
        so this parser also tolerates a shape regression where Binance
        normalises one venue toward the other (defensive).
        """
        raw_e = data.get("E")
        if raw_e is not None:
            exchange_event_time_ms = _opt_int(raw_e)
            if exchange_event_time_ms is None:
                return None
            event_time_ms = exchange_event_time_ms
        else:
            exchange_event_time_ms = None
            event_time_ms = int(local_recv_ms)
        raw_uid = data.get("lastUpdateId")
        if raw_uid is None:
            raw_uid = data.get("u")
        last_update_id = _opt_int(raw_uid)
        if "@" in stream:
            symbol = stream.split("@", 1)[0].upper()
        else:
            raw_s = data.get("s")
            symbol = raw_s.upper() if isinstance(raw_s, str) else ""
        if not symbol:
            return None
        # Try long form first (spot convention) then short form (futures).
        bids_raw = data.get("bids") if "bids" in data else data.get("b", [])
        asks_raw = data.get("asks") if "asks" in data else data.get("a", [])
        try:
            bids_list: list[tuple[float, float]] = []
            for p, q in bids_raw:
                if isinstance(p, bool) or isinstance(q, bool):
                    return None
                bids_list.append((float(p), float(q)))
            asks_list: list[tuple[float, float]] = []
            for p, q in asks_raw:
                if isinstance(p, bool) or isinstance(q, bool):
                    return None
                asks_list.append((float(p), float(q)))
            bids = tuple(bids_list)
            asks = tuple(asks_list)
        except (TypeError, ValueError):
            return None
        if not bids or not asks:
            return None
        if any(
            not (math.isfinite(p) and p > 0.0 and math.isfinite(q) and q >= 0.0)
            for p, q in (*bids, *asks)
        ):
            return None
        return L2Snapshot(
            event_time_ms=event_time_ms,
            local_recv_ms=local_recv_ms,
            symbol=symbol,
            bids=bids,
            asks=asks,
            exchange_event_time_ms=exchange_event_time_ms,
            last_update_id=last_update_id,
        )

    @staticmethod
    def _parse_trade(data: dict, local_recv_ms: int) -> Trade | None:
        raw_p = data.get("p")
        raw_q = data.get("q")
        raw_s = data.get("s")
        event_time_ms = _opt_int(data.get("E"))
        if (
            event_time_ms is None
            or raw_p is None
            or raw_q is None
            or not isinstance(raw_s, str)
            or not raw_s.strip()
            or isinstance(raw_p, bool)
            or isinstance(raw_q, bool)
        ):
            return None
        try:
            price = float(raw_p)
            qty = float(raw_q)
            symbol = raw_s.upper()
        except (ValueError, TypeError):
            return None
        if not (math.isfinite(price) and price > 0.0 and math.isfinite(qty) and qty >= 0.0):
            return None
        raw_tid = data.get("t")
        if raw_tid is None:
            raw_tid = data.get("a")
        trade_id = _opt_int(raw_tid)
        trade_time_ms = _opt_int(data.get("T"))
        return Trade(
            event_time_ms=event_time_ms,
            local_recv_ms=local_recv_ms,
            symbol=symbol,
            price=price,
            qty=qty,
            is_buyer_maker=bool(data.get("m", False)),
            trade_id=trade_id,
            trade_time_ms=trade_time_ms,
        )

    @staticmethod
    def _parse_mark_price(
        data: dict, local_recv_ms: int,
    ) -> MarkPriceUpdate | None:
        """Parse the futures-specific @markPrice@1s frame.

        Robust to:
        * Missing optional fields (i / P / T / r): treated as 0.0 / 0.
        * String numerics (Binance always sends strings) — coerce to float.
        * Wrong event type or invalid/corrupt numeric values: returns None.
        """
        if data.get("e") != "markPriceUpdate":
            return None
        event_time_ms = _opt_int(data.get("E"))
        raw_s = data.get("s")
        raw_p = data.get("p")
        if (
            event_time_ms is None
            or not isinstance(raw_s, str)
            or not raw_s.strip()
            or raw_p is None
            or isinstance(raw_p, bool)
        ):
            return None

        raw_i = data.get("i", 0.0)
        raw_r = data.get("r", 0.0)
        if isinstance(raw_i, bool) or isinstance(raw_r, bool):
            return None

        raw_t = data.get("T")
        if raw_t is None:
            next_funding_ms = 0
        else:
            parsed_t = _opt_int(raw_t)
            if parsed_t is None:
                return None
            next_funding_ms = parsed_t

        try:
            mark_price = float(raw_p)
            index_price = 0.0 if raw_i is None else float(raw_i)
            funding_rate = 0.0 if raw_r is None else float(raw_r)
        except (ValueError, TypeError):
            return None

        if not (
            math.isfinite(mark_price)
            and mark_price > 0.0
            and math.isfinite(index_price)
            and index_price >= 0.0
            and math.isfinite(funding_rate)
        ):
            return None

        return MarkPriceUpdate(
            event_time_ms=event_time_ms,
            local_recv_ms=local_recv_ms,
            symbol=raw_s.upper(),
            mark_price=mark_price,
            index_price=index_price,
            funding_rate=funding_rate,
            next_funding_ms=next_funding_ms,
        )
