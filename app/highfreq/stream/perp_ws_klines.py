"""Public Binance USDM 15m/1h closed-kline WebSocket ingestion (SIM-ONLY)."""
from __future__ import annotations

import asyncio
import json
import logging
import math
from typing import Any, Callable

import websockets

from app.highfreq import multi_horizon_arena as arena
from app.highfreq.stream.perp_overlay import PerpHistoryCache

LOG = logging.getLogger(__name__)
USDM_STREAM_URL = "wss://fstream.binance.com/stream"
_BAR_SECONDS: dict[str, int] = {"15m": 900, "1h": 3600}


def _strict_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def usdm_kline_stream_url(
    symbols: tuple[str, ...] = arena.DEFAULT_UNIVERSE_15,
    intervals: tuple[str, ...] = ("15m", "1h"),
) -> str:
    """Build combined Binance USDM public WebSocket stream URL for 15m/1h klines."""
    clean_syms = list(dict.fromkeys(s.strip().lower() for s in symbols if isinstance(s, str) and s.strip()))
    clean_ivs = list(dict.fromkeys(iv.strip() for iv in intervals if isinstance(iv, str) and iv.strip()))
    if not clean_syms or not clean_ivs:
        raise ValueError("symbols and intervals must be non-empty")
    if any(any(ch in s for ch in ("/", "?", "&", " ")) for s in clean_syms):
        raise ValueError("Invalid symbol name in symbols")
    if any(iv not in _BAR_SECONDS for iv in clean_ivs):
        raise ValueError(f"Unsupported interval in {clean_ivs!r}; allowed: {tuple(_BAR_SECONDS)}")
    streams = [f"{sym}@kline_{iv}" for iv in clean_ivs for sym in clean_syms]
    return f"{USDM_STREAM_URL}?streams={'/'.join(streams)}"


def parse_usdm_kline_frame(msg: dict[str, Any]) -> tuple[str, str, list[float], int] | None:
    """Parse a strictly closed USDM 15m/1h WS kline frame into _KLINE_COLS order."""
    if not isinstance(msg, dict):
        return None
    if "data" in msg:
        if not isinstance(msg["data"], dict):
            return None
        data = msg["data"]
    else:
        data = msg
    if data.get("e") != "kline":
        return None
    k = data.get("k")
    if not isinstance(k, dict) or k.get("x") is not True:
        return None
    interval = k.get("i")
    if not isinstance(interval, str) or interval not in _BAR_SECONDS:
        return None
    raw_top, raw_k = data.get("s"), k.get("s")
    if (raw_top is not None and not isinstance(raw_top, str)) or (raw_k is not None and not isinstance(raw_k, str)):
        return None
    sym_top = (raw_top or "").strip().upper()
    sym_k = (raw_k or "").strip().upper()
    if sym_top and sym_k and sym_top != sym_k:
        return None
    symbol = sym_k or sym_top
    if not symbol:
        return None

    open_ms = _strict_int(k.get("t"))
    close_time_ms = _strict_int(k.get("T"))
    n_trades = _strict_int(k.get("n"))
    if open_ms is None or close_time_ms is None or n_trades is None or open_ms < 0 or n_trades < 0:
        return None
    bar_sec = _BAR_SECONDS[interval]
    if open_ms % (bar_sec * 1000) != 0:
        return None
    open_sec = open_ms // 1000
    if not (open_sec * 1000 < close_time_ms <= (open_sec + bar_sec) * 1000):
        return None

    vals = tuple(_finite_float(k.get(field)) for field in ("o", "h", "l", "c", "v", "q", "V"))
    if any(v is None for v in vals):
        return None
    o, h, lo, c, vol, qvol, tbuy = (v for v in vals if v is not None)
    if o <= 0.0 or h <= 0.0 or lo <= 0.0 or c <= 0.0 or h < max(o, c) or lo > min(o, c):
        return None
    if vol < 0.0 or qvol < 0.0 or tbuy < 0.0:
        return None
    row: list[float] = [open_sec, o, h, lo, c, vol, qvol, n_trades, tbuy]
    return symbol, interval, row, close_time_ms


def ingest_ws_kline_message(cache: PerpHistoryCache, msg: dict[str, Any]) -> bool:
    """Ingest a strictly closed USDM kline frame into PerpHistoryCache."""
    parsed = parse_usdm_kline_frame(msg)
    if parsed is None:
        return False
    sym, interval, row, close_time_ms = parsed
    cache.ingest_closed_kline(interval, sym, row, close_time_ms)
    return True


def record_settled_funding(cache: PerpHistoryCache, symbol: str, funding_time_ms: int, funding_rate: float) -> bool:
    """Record a settled USDM funding rate into PerpHistoryCache."""
    if not isinstance(symbol, str) or not (sym := symbol.strip().upper()):
        return False
    ts_ms = _strict_int(funding_time_ms)
    rate = _finite_float(funding_rate)
    if ts_ms is None or ts_ms <= 0 or rate is None:
        return False
    cache.ingest_funding(sym, ts_ms, rate)
    return True


async def consume_usdm_kline_feed(
    cache: PerpHistoryCache,
    stop: asyncio.Event,
    *,
    symbols: tuple[str, ...] = arena.DEFAULT_UNIVERSE_15,
    intervals: tuple[str, ...] = ("15m", "1h"),
    reconnect_cap: float = 30.0,
    connect_fn: Callable[..., Any] | None = None,
) -> None:
    """Stream public Binance USDM closed 15m/1h klines directly into PerpHistoryCache."""
    url = usdm_kline_stream_url(symbols, intervals)
    connector = connect_fn or websockets.connect
    delay = 1.0
    while not stop.is_set():
        try:
            async with connector(url, ping_interval=20, ping_timeout=20, close_timeout=5, max_size=2**20) as ws:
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
                        ingest_ws_kline_message(cache, obj)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            LOG.warning("USDM kline WS disconnected: %s", exc)
            if not stop.is_set():
                await asyncio.sleep(delay)
                delay = min(reconnect_cap, delay * 2.0)
