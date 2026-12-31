"""Read-only async Binance USDM 15m/1h Perpetual klines + funding overlay (SIM-ONLY)."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import ssl
import threading
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from app.highfreq import multi_horizon_arena as arena
from app.highfreq.portable_perp_bundle import (
    _PERP_FEATURE_INDEX,
    PERP_INTRADAY_FEATURES,
    PortablePerpMLBundle,
    _build_perp_bar_arrays_from_rows,
    _build_perp_intraday_features_latest_arrays,
    _PerpBarArrays,
)
from app.highfreq.stream.bundle_cache import MAJORS, BundleCache

try:
    import urllib3
except Exception:  # pragma: no cover
    urllib3 = None  # type: ignore[assignment]

LOG = logging.getLogger(__name__)
_KLINE_COLS = ["open_sec", "open", "high", "low", "close", "vol", "qvol", "n_trades", "taker_buy"]
_CFG: dict[str, tuple[int, int, int]] = {"15m": (900, 120, 16), "1h": (3600, 168, 24)}  # (bar_sec, full_k, full_f)
_INC_K_LIM, _INC_F_LIM = 4, 4
_FUNDING_STEP_MS = 28_800_000
_ARENA_DEFAULT_HTTP_GET_JSON = arena._default_http_get_json
_HTTP_POOL_LOCK = threading.Lock()
_HTTP_POOL: Any = None
_HTTP_HEADERS = {"User-Agent": "NeuCast-MultiHorizonArena/5.1"}


def _get_http_pool() -> Any:
    global _HTTP_POOL
    if _HTTP_POOL is not None:
        return _HTTP_POOL
    if urllib3 is None:
        return None
    with _HTTP_POOL_LOCK:
        if _HTTP_POOL is None:
            _HTTP_POOL = urllib3.PoolManager(
                num_pools=4, maxsize=16, block=False, ssl_context=ssl.create_default_context()
            )
        return _HTTP_POOL


def _pooled_http_get_json(url: str, timeout: float = 4.0) -> Any:
    pool = _get_http_pool()
    if pool is None:
        return _ARENA_DEFAULT_HTTP_GET_JSON(url, timeout=timeout)
    for attempt in range(2):
        try:
            resp = pool.request("GET", url, headers=_HTTP_HEADERS, timeout=timeout, retries=False)
            break
        except urllib3.exceptions.ProtocolError:
            if attempt == 1:
                raise
    if not (200 <= resp.status < 300):
        raise RuntimeError(f"HTTP {resp.status} for {url}")
    return json.loads(resp.data.decode("utf-8"))


def _default_getter(url: str) -> Any:
    if arena._default_http_get_json is not _ARENA_DEFAULT_HTTP_GET_JSON:
        return arena._default_http_get_json(url, timeout=4.0)
    return _pooled_http_get_json(url, timeout=4.0)


def _complete_ws_funding(rows: list[tuple[int, float]], cutoff_ms: int, count: int) -> bool:
    """Check the actual tail so older or off-grid rates cannot substitute for a settlement."""
    latest = cutoff_ms // _FUNDING_STEP_MS * _FUNDING_STEP_MS
    return count > 0 and len(rows) == count and all(
        ts == latest - i * _FUNDING_STEP_MS for i, (ts, _) in enumerate(reversed(rows))
    )


def _trim_oldest(mapping: dict[int, Any], cap: int) -> bool:
    if len(mapping) <= cap:
        return False
    for key in sorted(mapping)[:-cap]:
        del mapping[key]
    return True


@dataclass
class _Entry:
    klines: dict[int, list[float]]
    funding: dict[int, float]
    ws_closed_opens: dict[int, int] = field(default_factory=dict)
    funding_seeded: bool = False
    funding_exhausted: bool = False
    funding_evicted: bool = False
    min_exhausted_cutoff_ms: int | None = None
    rest_max_f: int | None = None
    ws_only_funding: set[int] = field(default_factory=set)


class PerpHistoryCache:
    """Thread/async-safe bounded rolling cache of strictly closed USDM klines & funding."""

    def __init__(self, *, max_klines_15m: int = 512, max_klines_1h: int = 512, max_funding: int = 96) -> None:
        self._max_k = {"15m": int(max_klines_15m), "1h": int(max_klines_1h)}
        self._max_f, self._lock, self._entries = int(max_funding), threading.Lock(), {}

        self._ws_waiters: dict[asyncio.Event, tuple[asyncio.AbstractEventLoop, str, int, int, set[str]]] = {}

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def _merge_entry(self, interval: str, sym: str, rows: list[list[float]], f_rows: list[tuple[int, float]]) -> tuple[_Entry, int | None]:
        entry = self._entries.setdefault((interval, sym), _Entry({}, {}))
        prev_rest_max_f = entry.rest_max_f
        entry.klines.update((int(r[0]), r) for r in rows)
        if _trim_oldest(entry.klines, self._max_k.get(interval, 512)):
            entry.ws_closed_opens = {k: v for k, v in entry.ws_closed_opens.items() if k in entry.klines}
        entry.funding.update((int(t), float(rate)) for t, rate in f_rows)
        if _trim_oldest(entry.funding, self._max_f):
            entry.funding_evicted = True
            entry.ws_only_funding.intersection_update(entry.funding)
        return entry, prev_rest_max_f

    def can_incremental(self, interval: str, sym: str, last_open_sec: int) -> bool:
        bar_sec, full_k, _ = _CFG[interval]
        with self._lock:
            entry = self._entries.get((interval, sym))
            if entry is None or not entry.funding_seeded:
                return False
            tail = [t for t in sorted(entry.klines) if t <= last_open_sec][-(full_k - 1):]
        return len(tail) >= full_k - 1 and tail[-1] >= last_open_sec - 2 * bar_sec and all(tail[i] - tail[i - 1] == bar_sec for i in range(1, len(tail)))

    def record_full_seed(
        self, interval: str, sym: str, rows: list[list[float]], f_rows: list[tuple[int, float]], *,
        raw_f_len: int, unclosed_f: int, funding_ok: bool, cutoff_ms: int,
    ) -> None:
        _, _, full_f = _CFG[interval]
        with self._lock:
            entry, _ = self._merge_entry(interval, sym, rows, f_rows)
            if funding_ok:
                if f_rows:
                    f_ts = {int(t) for t, _ in f_rows}
                    min_f, max_f = min(f_ts), max(f_ts)
                    for t in [k for k in entry.funding if min_f <= k <= cutoff_ms and k not in f_ts]:
                        del entry.funding[t]
                    entry.ws_only_funding.difference_update(f_ts)
                    entry.ws_only_funding.intersection_update(entry.funding)
                    entry.rest_max_f = max_f if entry.rest_max_f is None else max(entry.rest_max_f, max_f)
                entry.funding_seeded = True
                entry.funding_exhausted = raw_f_len < full_f and unclosed_f == 0
                if entry.funding_exhausted:
                    entry.min_exhausted_cutoff_ms = cutoff_ms if entry.min_exhausted_cutoff_ms is None else min(entry.min_exhausted_cutoff_ms, cutoff_ms)

    def try_incremental(
        self, interval: str, sym: str, rows: list[list[float]], f_rows: list[tuple[int, float]], *,
        k_ok: bool, raw_k_len: int, unclosed_k: int, funding_ok: bool, raw_f_len: int, unclosed_f: int,
        last_open_sec: int, cutoff_ms: int,
    ) -> tuple[tuple[list[list[float]], list[tuple[int, float]]] | None, bool]:
        bar_sec, full_k, full_f = _CFG[interval]
        with self._lock:
            entry, prev_rest_max_f = self._merge_entry(interval, sym, rows, f_rows)
            if funding_ok and f_rows:
                f_ts = {int(t) for t, _ in f_rows}
                min_f = min(f_ts)
                for t in [k for k in entry.funding if min_f <= k <= cutoff_ms and k not in f_ts]:
                    del entry.funding[t]
                entry.ws_only_funding.difference_update(f_ts)
                entry.ws_only_funding.intersection_update(entry.funding)
            has_final = any(int(r[0]) == last_open_sec for r in rows)
            if not (k_ok and funding_ok and entry.funding_seeded and has_final):
                return None, has_final
            target_closed = len(rows) if raw_k_len > _INC_K_LIM else (max(1, full_k - unclosed_k) if (raw_k_len == _INC_K_LIM and unclosed_k < _INC_K_LIM) else 0)
            expected_opens = [last_open_sec - i * bar_sec for i in range(target_closed - 1, -1, -1)]
            if not expected_opens or not all(t in entry.klines for t in expected_opens):
                return None, has_final
            if raw_f_len <= _INC_F_LIM and unclosed_f >= _INC_F_LIM:
                return None, has_final
            if f_rows and raw_f_len == _INC_F_LIM and (prev_rest_max_f is None or min(t for t, _ in f_rows) > prev_rest_max_f):
                return None, has_final
            target_f = len(f_rows) if raw_f_len > _INC_F_LIM else max(0, full_f - unclosed_f)
            f_elig = [(t, entry.funding[t]) for t in sorted(entry.funding) if t <= cutoff_ms]
            if target_f == 0:
                f_out: list[tuple[int, float]] = []
            elif len(f_elig) >= target_f:
                f_out = f_elig[-target_f:]
            elif entry.funding_exhausted and not entry.funding_evicted and (entry.min_exhausted_cutoff_ms is None or cutoff_ms >= entry.min_exhausted_cutoff_ms):
                f_out = f_elig
            else:
                return None, has_final
            # A four-row refresh may leave an older WS gap or unverified WS rate.
            # Request a full REST slice in that case, leaving REST-only windows independent of the WS cadence.
            if any(t in entry.ws_only_funding for t, _ in f_out):
                return None, has_final
            ws_close_ms = entry.ws_closed_opens.get(last_open_sec)
            if ws_close_ms is not None and ws_close_ms <= cutoff_ms and not _complete_ws_funding(f_out, cutoff_ms, full_f):
                return None, has_final
            if f_rows:
                max_f = max(int(t) for t, _ in f_rows)
                entry.rest_max_f = max_f if entry.rest_max_f is None else max(entry.rest_max_f, max_f)
            return ([entry.klines[t] for t in expected_opens], f_out), True

    async def wait_for_ws_close(
        self, interval: str, symbols: tuple[str, ...], last_open_sec: int, cutoff_ms: int,
        timeout_sec: float = 0.35,
    ) -> None:
        """Give late final frames a chance. The normal window check still gates all reads."""
        if timeout_sec <= 0:
            return
        step, full_k, full_f = _CFG[interval]
        loop, event = asyncio.get_running_loop(), asyncio.Event()
        with self._lock:
            pending = set()
            for sym in symbols:
                entry = self._entries.get((interval, sym))
                # A final frame alone cannot warm a cold history.
                if (entry is None or len(entry.klines) < full_k - 2 or len(entry.funding) < full_f
                        or last_open_sec - step not in entry.klines):
                    continue
                if entry.ws_closed_opens.get(last_open_sec, cutoff_ms + 1) > cutoff_ms:
                    pending.add(sym)
            if not pending:
                return
            # Register atomically with the check so ingestion cannot race a lost wakeup.
            self._ws_waiters[event] = (loop, interval, last_open_sec, cutoff_ms, pending)
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            pass
        finally:
            with self._lock:
                del self._ws_waiters[event]

    def ingest_closed_kline(self, interval: str, sym: str, row: list[float], close_time_ms: int) -> None:
        if interval not in _CFG:
            raise ValueError(f"Unsupported interval: {interval!r}")
        if not isinstance(row, list) or len(row) != len(_KLINE_COLS) or isinstance(close_time_ms, bool):
            raise ValueError("Invalid closed kline row or close_time_ms")
        open_sec, sym_u = int(row[0]), sym.strip().upper()
        with self._lock:
            entry = self._entries.setdefault((interval, sym_u), _Entry({}, {}))
            entry.klines[open_sec] = list(row)
            entry.ws_closed_opens[open_sec] = int(close_time_ms)
            if _trim_oldest(entry.klines, self._max_k.get(interval, 512)):
                entry.ws_closed_opens = {k: v for k, v in entry.ws_closed_opens.items() if k in entry.klines}

            for event, (loop, iv, opened, cutoff, pending) in self._ws_waiters.items():
                if iv == interval and opened == open_sec and close_time_ms <= cutoff and sym_u in pending:
                    pending.remove(sym_u)
                    if not pending:
                        loop.call_soon_threadsafe(event.set)

    def ingest_funding(self, sym: str, funding_time_ms: int, funding_rate: float) -> None:
        if isinstance(funding_time_ms, bool) or isinstance(funding_rate, bool):
            raise ValueError("Invalid funding arguments")
        sym_u, ts_ms, rate = sym.strip().upper(), int(funding_time_ms), float(funding_rate)
        if not sym_u or ts_ms <= 0 or not math.isfinite(rate):
            raise ValueError("Invalid funding arguments")
        with self._lock:
            for iv in _CFG:
                entry = self._entries.setdefault((iv, sym_u), _Entry({}, {}))
                if entry.funding.get(ts_ms) != rate:
                    entry.ws_only_funding.add(ts_ms)
                entry.funding[ts_ms] = rate
                if _trim_oldest(entry.funding, self._max_f):
                    entry.funding_evicted = True
                    entry.ws_only_funding.intersection_update(entry.funding)

    def try_get_ready_window(
        self, interval: str, sym: str, last_open_sec: int, cutoff_ms: int, *,
        min_bars: int, target_closed: int, target_f: int,
    ) -> tuple[list[list[float]], list[tuple[int, float]]] | None:
        params = (last_open_sec, cutoff_ms, min_bars, target_closed, target_f)
        if any(isinstance(v, bool) or not isinstance(v, int) for v in params):
            return None
        if interval not in _CFG or cutoff_ms < 0 or not 1 <= min_bars <= target_closed or target_f < 1:
            return None
        bar_sec, sym_u = _CFG[interval][0], sym.strip().upper()
        with self._lock:
            entry = self._entries.get((interval, sym_u))
            if entry is None or len(entry.klines) < target_closed or len(entry.funding) < target_f:
                return None
            ws_close_ms = entry.ws_closed_opens.get(last_open_sec)
            if ws_close_ms is None or ws_close_ms > cutoff_ms:
                return None
            expected_opens = [last_open_sec - i * bar_sec for i in range(target_closed - 1, -1, -1)]
            if not all(t in entry.klines and entry.ws_closed_opens.get(t, 0) <= cutoff_ms for t in expected_opens):
                return None
            f_out = [(t, entry.funding[t]) for t in sorted(entry.funding) if t <= cutoff_ms][-target_f:]
            if not _complete_ws_funding(f_out, cutoff_ms, target_f):
                return None
            return ([list(entry.klines[t]) for t in expected_opens], f_out)


_DEFAULT_HISTORY_CACHE = PerpHistoryCache()


def _resolve_cache(history_cache: PerpHistoryCache | None, http_get_json: Callable[[str], Any] | None) -> PerpHistoryCache | None:
    return history_cache if history_cache is not None else (_DEFAULT_HISTORY_CACHE if http_get_json is None else None)


async def _fetch_symbol(
    sym: str, interval: str, k_lim: int, f_lim: int, cutoff_ms: int, getter: Callable[[str], Any], sem: asyncio.Semaphore,
) -> tuple[str, list[list[float]], list[tuple[int, float]], bool, int, int, bool, int, int]:
    async def _get(path_and_query: str) -> Any:
        async with sem:
            return await asyncio.to_thread(getter, f"{arena.FAPI_BASE}/fapi/v1/{path_and_query}")

    qk, qf = urllib.parse.urlencode({"symbol": sym, "interval": interval, "limit": k_lim}), urllib.parse.urlencode({"symbol": sym, "limit": f_lim})
    k_res, f_res = await asyncio.gather(_get(f"klines?{qk}"), _get(f"fundingRate?{qf}"), return_exceptions=True)
    for res in (k_res, f_res):
        if isinstance(res, BaseException) and not isinstance(res, Exception):
            raise res
    try:
        if isinstance(k_res, Exception) or not isinstance(k_res, list):
            raise RuntimeError(k_res)
        valid_k = [x for x in k_res if isinstance(x, list) and len(x) >= 10]
        unclosed_k = sum(1 for x in valid_k if int(x[6]) > cutoff_ms)
        rows = sorted(([int(x[0]) // 1000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]), float(x[7]), int(x[8]), float(x[9])]
                       for x in valid_k if int(x[6]) <= cutoff_ms), key=lambda r: r[0])
    except Exception as exc:
        LOG.warning("USDM %s klines unavailable for %s: %s", interval, sym, exc)
        return sym, [], [], False, 0, 0, False, 0, 0
    f_rows, funding_ok, unclosed_f = [], False, 0
    if isinstance(f_res, list):
        with contextlib.suppress(Exception):
            valid_f = [r for r in f_res if isinstance(r, dict)]
            unclosed_f = sum(1 for r in valid_f if int(r.get("fundingTime", 0)) > cutoff_ms)
            f_rows, funding_ok = [(int(r["fundingTime"]), float(r["fundingRate"])) for r in valid_f if int(r.get("fundingTime", 0)) <= cutoff_ms], True
    return sym, rows, f_rows, True, len(k_res), unclosed_k, funding_ok, len(f_res) if funding_ok else 0, unclosed_f


async def _fetch_all_with_retry(
    symbols: tuple[str, ...], interval: str, last_open_sec: int, cutoff_ms: int,
    http_get_json: Callable[[str], Any] | None, retries: int, delay_sec: float, hc: PerpHistoryCache | None,
) -> dict[str, tuple[list[list[float]], list[tuple[int, float]]]]:
    _, full_k, full_f = _CFG[interval]
    getter = http_get_json or _default_getter
    sem, out, pending, total = asyncio.Semaphore(8), {}, list(symbols), max(0, int(retries)) + 1
    if hc is not None:
        still_pending: list[str] = []
        for sym in pending:
            ready = hc.try_get_ready_window(interval, sym, last_open_sec, cutoff_ms, min_bars=80, target_closed=full_k - 1, target_f=full_f)
            if ready is not None:
                out[sym] = ready
            else:
                still_pending.append(sym)
        pending = still_pending
    if not pending:
        return out
    for attempt in range(total):
        is_last = attempt + 1 >= total
        use_inc = {s: hc is not None and hc.can_incremental(interval, s, last_open_sec) for s in pending}
        batch = await asyncio.gather(*(_fetch_symbol(s, interval, _INC_K_LIM if use_inc[s] else full_k, _INC_F_LIM if use_inc[s] else full_f, cutoff_ms, getter, sem) for s in pending))
        fallback: list[str] = []
        for sym, rows, f_rows, k_ok, rk, uk, fok, rf, uf in batch:
            if hc is None or not use_inc[sym]:
                if hc is not None:
                    hc.record_full_seed(interval, sym, rows, f_rows, raw_f_len=rf, unclosed_f=uf, funding_ok=fok, cutoff_ms=cutoff_ms)
                out[sym] = (rows, f_rows)
            else:
                snap, has_final = hc.try_incremental(interval, sym, rows, f_rows, k_ok=k_ok, raw_k_len=rk, unclosed_k=uk, funding_ok=fok, raw_f_len=rf, unclosed_f=uf, last_open_sec=last_open_sec, cutoff_ms=cutoff_ms)
                if snap is not None:
                    out[sym] = snap
                elif has_final or not k_ok or not fok or is_last:
                    fallback.append(sym)
                else:
                    out[sym] = ([], [])
        if fallback and hc is not None:
            for sym, rows, f_rows, _kok, _rk, _uk, fok, rf, uf in await asyncio.gather(*(_fetch_symbol(s, interval, full_k, full_f, cutoff_ms, getter, sem) for s in fallback)):
                hc.record_full_seed(interval, sym, rows, f_rows, raw_f_len=rf, unclosed_f=uf, funding_ok=fok, cutoff_ms=cutoff_ms)
                out[sym] = (rows, f_rows)
        if not (pending := [s for s in pending if not out[s][0] or int(out[s][0][-1][0]) != last_open_sec]) or is_last:
            break
        await asyncio.sleep(delay_sec)
    return out


async def fetch_15m_perp_overlay(
    cache: BundleCache, bars_15m: dict[str, list[dict[str, Any]]], close_sec: int, *,
    http_get_json: Callable[[str], Any] | None = None, retries: int = 2, retry_delay_sec: float = 0.35,
    history_cache: PerpHistoryCache | None = None,
) -> dict[str, Any] | None:
    bundles = {sym: cache.get_perp_bundle(f"{sym}_PERP_15m") for sym in MAJORS}
    if any(b is None for b in bundles.values()) or not isinstance(bars_15m, dict) or any(s not in bars_15m for s in MAJORS):
        return None
    last_open_sec, cutoff_ms = int(close_sec) - 900, int(close_sec) * 1000
    raw = await _fetch_all_with_retry(MAJORS, "15m", last_open_sec, cutoff_ms, http_get_json, retries, retry_delay_sec, _resolve_cache(history_cache, http_get_json))
    return await asyncio.to_thread(_evaluate_15m, bundles, bars_15m, raw, last_open_sec)


def _valid_forward_arrays(arr: _PerpBarArrays, seconds: int, last: int) -> bool:
    osec = arr.open_sec
    if osec.size < 25 or int(osec[-1]) != last:
        return False
    if osec.size > 1 and not bool(np.all(np.diff(osec) == seconds)):
        return False
    op, hi, lo, cl = arr.open, arr.high, arr.low, arr.close
    return bool(
        np.isfinite(op).all()
        and np.isfinite(hi).all()
        and np.isfinite(lo).all()
        and np.isfinite(cl).all()
        and (op > 0.0).all()
        and (hi > 0.0).all()
        and (lo > 0.0).all()
        and (cl > 0.0).all()
        and (hi >= np.maximum(op, cl)).all()
        and (lo <= np.minimum(op, cl)).all()
    )


def _slice_tail_arrays(arr: _PerpBarArrays, n_tail: int) -> _PerpBarArrays:
    if arr.open_sec.size == n_tail:
        return arr
    return _PerpBarArrays(
        open_sec=arr.open_sec[-n_tail:],
        open=arr.open[-n_tail:],
        high=arr.high[-n_tail:],
        low=arr.low[-n_tail:],
        close=arr.close[-n_tail:],
        vol=arr.vol[-n_tail:],
        qvol=arr.qvol[-n_tail:],
        n_trades=arr.n_trades[-n_tail:],
        taker_buy=arr.taker_buy[-n_tail:],
        funding_obs=arr.funding_obs[-n_tail:] if arr.funding_obs is not None else None,
        spot_close=arr.spot_close[-n_tail:] if arr.spot_close is not None else None,
        unique_sorted=arr.unique_sorted,
    )


def _trailing_atr_pct_last(arr: _PerpBarArrays) -> float:
    cl = arr.close
    n = cl.size
    if n == 0:
        return 0.006
    start = max(0, n - 14)
    h_w = arr.high[start:n]
    l_w = arr.low[start:n]
    c_w = cl[start:n]
    prev_c = np.empty_like(c_w)
    prev_c[0] = cl[start - 1] if start > 0 else c_w[0]
    if c_w.size > 1:
        prev_c[1:] = c_w[:-1]
    tr = np.maximum(h_w - l_w, np.maximum(np.abs(h_w - prev_c), np.abs(l_w - prev_c)))
    valid = np.isfinite(tr) & np.isfinite(c_w) & (c_w > 0.0)
    val = 0.006 if int(np.sum(valid)) < 3 else float(np.mean(tr[valid] / np.maximum(c_w[valid], 1e-9)))
    return float(min(0.08, max(0.0015, val)))


def _align_bundle_features(bundle: PortablePerpMLBundle, mat: np.ndarray) -> np.ndarray:
    cols = bundle.spec["feature_columns"]
    if cols == PERP_INTRADAY_FEATURES:
        return mat
    idx = [_PERP_FEATURE_INDEX[c] for c in cols]
    return np.ascontiguousarray(mat[:, idx], dtype=np.float64)


def _evaluate_15m(bundles, bars_15m, raw, last_open_sec):
    arrays_by_sym = {
        sym: _build_perp_bar_arrays_from_rows(
            raw[sym][0],
            bar_seconds=900,
            funding_rows=raw[sym][1],
            spot_rows=[(int(b["bucket_sec"]), float(b["microprice_close"])) for b in bars_15m[sym]],
        )
        for sym in MAJORS
    }
    if any(not _valid_forward_arrays(arrays_by_sym[sym], 900, last_open_sec) for sym in MAJORS):
        return None
    feat_map = _build_perp_intraday_features_latest_arrays(arrays_by_sym, MAJORS, bar_seconds=900)
    overlay, atr_pct = {}, {}
    for sym in MAJORS:
        assert (p_bundle := bundles[sym]) is not None
        x_row = _align_bundle_features(p_bundle, feat_map[sym].reshape(1, -1))
        p_up, exp_pct = p_bundle.predict_proba_and_expected_pct(x_row)
        overlay[sym] = (float(p_up[-1]), float(exp_pct[-1] * 100.0))
        atr_pct[sym] = _trailing_atr_pct_last(arrays_by_sym[sym])
    return {"overlay": overlay, "atr_pct": atr_pct}


async def fetch_1h_perp_signals(
    cache: BundleCache, close_sec: int, *, symbols: tuple[str, ...] = arena.DEFAULT_UNIVERSE_15,
    http_get_json: Callable[[str], Any] | None = None, retries: int = 2, retry_delay_sec: float = 0.4,
    history_cache: PerpHistoryCache | None = None,
) -> list[dict[str, Any]]:
    if (bundle := cache.get_perp_bundle("PERP_15P_1h")) is None or not symbols:
        return []
    last_open_sec, cutoff_ms = int(close_sec) - 3600, int(close_sec) * 1000
    raw = await _fetch_all_with_retry(tuple(symbols), "1h", last_open_sec, cutoff_ms, http_get_json, retries, retry_delay_sec, _resolve_cache(history_cache, http_get_json))
    return await asyncio.to_thread(_evaluate_1h, bundle, symbols, raw, close_sec, last_open_sec)


def _evaluate_1h(bundle, symbols, raw, close_sec, last_open_sec):
    if any(len(raw[sym][0]) < 80 for sym in symbols):
        return []
    arrays_by_sym = {
        sym: _build_perp_bar_arrays_from_rows(raw[sym][0], bar_seconds=3600, funding_rows=raw[sym][1])
        for sym in symbols
    }
    if any(not _valid_forward_arrays(arr, 3600, last_open_sec) for arr in arrays_by_sym.values()):
        return []
    min_len = min(arr.open_sec.size for arr in arrays_by_sym.values())
    if min_len < 80:
        return []
    aligned = {s: _slice_tail_arrays(arrays_by_sym[s], min_len) for s in sorted(arrays_by_sym)}
    target_syms = [s for s in aligned if s in MAJORS]
    if not target_syms:
        return []
    feat_map = _build_perp_intraday_features_latest_arrays(aligned, target_syms, bar_seconds=3600)
    x_batch = np.ascontiguousarray(np.vstack([feat_map[s] for s in target_syms]), dtype=np.float64)
    p_arr, e_arr = bundle.predict_proba_and_expected_pct(_align_bundle_features(bundle, x_batch))
    return [
        dict(
            horizon="1h",
            symbol=sym,
            close_sec=int(close_sec),
            prob_up=float(p_arr[i]),
            pred_bps=float(e_arr[i]) * 100.0,
            weight=0.0,
            atr_pct=_trailing_atr_pct_last(aligned[sym]),
        )
        for i, sym in enumerate(target_syms)
    ]
