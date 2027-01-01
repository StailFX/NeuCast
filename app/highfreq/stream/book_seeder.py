"""Public Binance Spot/USDM REST depth snapshot seeder for Rust fast L2 books (SIM-ONLY)."""
from __future__ import annotations

import asyncio
import logging
import math
import time
import urllib.parse
from typing import Any, Callable

from app.highfreq import multi_horizon_arena as arena
from app.highfreq.stream.bundle_cache import MAJORS

LOG = logging.getLogger(__name__)
_DEPTH_URLS: dict[str, str] = {
    "spot": "https://api.binance.com/api/v3/depth",
    "usdm": f"{arena.FAPI_BASE}/fapi/v1/depth",
}
_VENUES: tuple[str, ...] = ("spot", "usdm")
_USDM_ALLOWED_LIMITS = frozenset((5, 10, 20, 50, 100, 500, 1000))
_MAX_I64 = (1 << 63) - 1


def _valid_levels(raw: Any, *, ascending: bool) -> list[list[str]] | None:
    if not isinstance(raw, list) or not raw:
        return None
    out: list[list[str]] = []
    prev_p: float | None = None
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            return None
        if isinstance(row[0], bool) or isinstance(row[1], bool):
            return None
        try:
            p, q = float(row[0]), float(row[1])
        except (TypeError, ValueError, OverflowError):
            return None
        if not (math.isfinite(p) and math.isfinite(q) and p > 0.0 and q > 0.0):
            return None
        if prev_p is not None and (p <= prev_p if ascending else p >= prev_p):
            return None
        prev_p = p
        out.append([str(row[0]), str(row[1])])
    return out


def fetch_depth_snapshot(
    venue: str,
    symbol: str,
    *,
    limit: int = 1000,
    http_get_json: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Fetch a public Binance depth snapshot and build a Rust `seed_book` command."""
    if venue not in _DEPTH_URLS:
        raise ValueError(f"Unsupported venue: {venue!r}")
    sym = symbol.strip().upper()
    if sym not in MAJORS:
        raise ValueError(f"Unsupported symbol: {symbol!r}")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
        raise ValueError(f"Invalid depth limit: {limit!r}")
    if venue == "usdm" and limit not in _USDM_ALLOWED_LIMITS:
        raise ValueError(f"Unsupported USDM depth limit: {limit!r}")
    getter = http_get_json or (lambda url: arena._default_http_get_json(url, timeout=4.0))
    query = urllib.parse.urlencode({"symbol": sym, "limit": limit})
    payload = getter(f"{_DEPTH_URLS[venue]}?{query}")
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid depth snapshot payload for {venue}/{sym}")
    last_id = payload.get("lastUpdateId")
    if isinstance(last_id, bool) or not isinstance(last_id, int) or not 0 <= last_id <= _MAX_I64:
        raise ValueError(f"Invalid lastUpdateId for {venue}/{sym}: {last_id!r}")
    bids = _valid_levels(payload.get("bids"), ascending=False)
    asks = _valid_levels(payload.get("asks"), ascending=True)
    if bids is None or asks is None or float(bids[0][0]) >= float(asks[0][0]):
        raise ValueError(f"Invalid or crossed depth levels for {venue}/{sym}")
    return {
        "op": "seed_book",
        "venue": venue,
        "symbol": sym,
        "last_update_id": last_id,
        "bids": bids,
        "asks": asks,
    }


class BookReseedController:
    """Coalesced, rate-limited per-(venue, symbol) depth snapshot seeder/reseeder with retry."""

    def __init__(
        self,
        send_cmd: Callable[[dict[str, Any]], Any],
        stop: asyncio.Event,
        *,
        min_interval_sec: float = 2.0,
        max_backoff_sec: float = 30.0,
        limit: int | None = None,
        http_get_json: Callable[[str], Any] | None = None,
    ) -> None:
        self._send_cmd = send_cmd
        self._stop = stop
        self._min_interval_sec = max(0.0, float(min_interval_sec))
        self._max_backoff_sec = max(self._min_interval_sec, float(max_backoff_sec))
        self._limit = limit
        self._http_get_json = http_get_json
        self._in_flight: dict[tuple[str, str], asyncio.Task[None]] = {}
        self._last_attempt: dict[tuple[str, str], float] = {}
        self._pending_again: set[tuple[str, str]] = set()

    def request_seed(self, venue: str, symbol: str) -> None:
        if self._stop.is_set() or venue not in _DEPTH_URLS:
            return
        sym = symbol.strip().upper()
        if sym not in MAJORS:
            return
        key = (venue, sym)
        if key in self._in_flight:
            self._pending_again.add(key)
            return
        task = asyncio.create_task(self._run_seed(key))
        self._in_flight[key] = task

    def request_all(
        self,
        symbols: tuple[str, ...] = MAJORS,
        venues: tuple[str, ...] = _VENUES,
    ) -> None:
        for venue in venues:
            for sym in symbols:
                self.request_seed(venue, sym)

    async def _run_seed(self, key: tuple[str, str]) -> None:
        venue, sym = key
        initial_backoff = min(self._max_backoff_sec, max(self._min_interval_sec, 0.25))
        backoff = initial_backoff
        try:
            while not self._stop.is_set():
                elapsed = time.monotonic() - self._last_attempt.get(key, -1e9)
                wait_sec = self._min_interval_sec - elapsed
                if wait_sec > 0.0:
                    try:
                        await asyncio.wait_for(self._stop.wait(), timeout=wait_sec)
                        return
                    except asyncio.TimeoutError:
                        pass
                if self._stop.is_set():
                    return
                # Both book_seeded(false) and book_desync may arrive during
                # the throttle. The upcoming request covers both notifications.
                self._pending_again.discard(key)
                self._last_attempt[key] = time.monotonic()
                try:
                    cmd = await asyncio.to_thread(
                        fetch_depth_snapshot,
                        venue,
                        sym,
                        limit=self._limit if self._limit is not None else (500 if venue == "usdm" else 1000),
                        http_get_json=self._http_get_json,
                    )
                    if not self._stop.is_set():
                        await self._send_cmd(cmd)
                    backoff = initial_backoff
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("Book snapshot seed failed for %s/%s (retrying in %.2fs): %s", venue, sym, backoff, exc)
                    try:
                        await asyncio.wait_for(self._stop.wait(), timeout=backoff)
                        return
                    except asyncio.TimeoutError:
                        backoff = min(self._max_backoff_sec, max(backoff * 2.0, self._min_interval_sec))
                        continue
                if key not in self._pending_again:
                    return
        finally:
            self._in_flight.pop(key, None)

    async def cancel_all(self) -> None:
        tasks = list(self._in_flight.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._in_flight.clear()
        self._pending_again.clear()
