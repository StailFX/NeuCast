"""Read-only async Binance USDM 15m/1h Perpetual klines + funding overlay (SIM-ONLY)."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import urllib.parse
from typing import Any, Callable

import pandas as pd

from app.highfreq import multi_horizon_arena as arena
from app.highfreq.high_leverage_futures import _compute_trailing_atr_pct
from app.highfreq.portable_perp_bundle import attach_funding_and_spot_to_perp_bars, build_perp_intraday_features
from app.highfreq.stream.bundle_cache import MAJORS, BundleCache

LOG = logging.getLogger(__name__)
_KLINE_COLS = ["open_sec", "open", "high", "low", "close", "vol", "qvol", "n_trades", "taker_buy"]


async def _fetch_symbol(
    sym: str, interval: str, k_lim: int, f_lim: int, cutoff_ms: int, getter: Callable[[str], Any], sem: asyncio.Semaphore,
) -> tuple[str, list[list[float]], list[tuple[int, float]]]:
    async def _get(path_and_query: str) -> Any:
        async with sem:
            return await asyncio.to_thread(getter, f"{arena.FAPI_BASE}/fapi/v1/{path_and_query}")

    qk = urllib.parse.urlencode({"symbol": sym, "interval": interval, "limit": k_lim})
    qf = urllib.parse.urlencode({"symbol": sym, "limit": f_lim})
    k_res, f_res = await asyncio.gather(_get(f"klines?{qk}"), _get(f"fundingRate?{qf}"), return_exceptions=True)
    for res in (k_res, f_res):
        if isinstance(res, BaseException) and not isinstance(res, Exception):
            raise res
    try:
        if isinstance(k_res, Exception) or not isinstance(k_res, list):
            raise RuntimeError(k_res)
        rows = [[int(x[0]) // 1000, float(x[1]), float(x[2]), float(x[3]), float(x[4]),
                 float(x[5]), float(x[7]), int(x[8]), float(x[9])]
                for x in k_res if isinstance(x, list) and len(x) >= 10 and int(x[6]) <= cutoff_ms]
        rows.sort(key=lambda row: row[0])
    except Exception as exc:
        LOG.warning("USDM %s klines unavailable for %s: %s", interval, sym, exc)
        return sym, [], []
    f_rows: list[tuple[int, float]] = []
    if isinstance(f_res, list):
        with contextlib.suppress(Exception):
            f_rows = [(int(r["fundingTime"]), float(r["fundingRate"])) for r in f_res
                      if isinstance(r, dict) and int(r.get("fundingTime", 0)) <= cutoff_ms]
    return sym, rows, f_rows


async def _fetch_all_with_retry(
    symbols: tuple[str, ...], interval: str, k_lim: int, f_lim: int, last_open_sec: int, cutoff_ms: int,
    http_get_json: Callable[[str], Any] | None, retries: int, delay_sec: float,
) -> dict[str, tuple[list[list[float]], list[tuple[int, float]]]]:
    getter = http_get_json or (lambda url: arena._default_http_get_json(url, timeout=4.0))
    sem, out, pending, total = asyncio.Semaphore(8), {}, list(symbols), max(0, int(retries)) + 1
    for attempt in range(total):
        for sym, rows, f_rows in await asyncio.gather(*(_fetch_symbol(s, interval, k_lim, f_lim, cutoff_ms, getter, sem) for s in pending)):
            out[sym] = (rows, f_rows)
        if not (pending := [s for s in pending if not out[s][0] or out[s][0][-1][0] != last_open_sec]) or attempt + 1 >= total:
            break
        await asyncio.sleep(delay_sec)
    return out


async def fetch_15m_perp_overlay(
    cache: BundleCache, bars_15m: dict[str, list[dict[str, Any]]], close_sec: int, *,
    http_get_json: Callable[[str], Any] | None = None, retries: int = 2, retry_delay_sec: float = 0.35,
) -> dict[str, Any] | None:
    bundles = {sym: cache.get_perp_bundle(f"{sym}_PERP_15m") for sym in MAJORS}
    if any(b is None for b in bundles.values()) or not isinstance(bars_15m, dict) or any(s not in bars_15m for s in MAJORS):
        return None
    last_open_sec, cutoff_ms = int(close_sec) - 900, int(close_sec) * 1000
    raw = await _fetch_all_with_retry(MAJORS, "15m", 120, 16, last_open_sec, cutoff_ms, http_get_json, retries, retry_delay_sec)
    return await asyncio.to_thread(_evaluate_15m, bundles, bars_15m, raw, last_open_sec)


def _evaluate_15m(bundles, bars_15m, raw, last_open_sec):
    perp_frames = {
        sym: attach_funding_and_spot_to_perp_bars(
            pd.DataFrame(raw[sym][0], columns=_KLINE_COLS), bar_seconds=900, funding_rows=raw[sym][1],
            spot_rows=[[int(b["bucket_sec"]), float(b["microprice_close"])] for b in bars_15m[sym]],
        ) for sym in MAJORS
    }
    if any(not arena._valid_forward_frame(perp_frames[sym], 900, last_open_sec) for sym in MAJORS):
        return None
    overlay, atr_pct = {}, {}
    for sym in MAJORS:
        assert (p_bundle := bundles[sym]) is not None
        p_up, exp_pct = p_bundle.predict_proba_and_expected_pct(build_perp_intraday_features(perp_frames, sym, bar_seconds=900).iloc[[-1]])
        overlay[sym], atr_pct[sym] = (float(p_up[-1]), float(exp_pct[-1] * 100.0)), float(_compute_trailing_atr_pct(perp_frames[sym][perp_frames[sym].open_sec <= last_open_sec])[-1])
    return {"overlay": overlay, "atr_pct": atr_pct}


async def fetch_1h_perp_signals(
    cache: BundleCache, close_sec: int, *, symbols: tuple[str, ...] = arena.DEFAULT_UNIVERSE_15,
    http_get_json: Callable[[str], Any] | None = None, retries: int = 2, retry_delay_sec: float = 0.4,
) -> list[dict[str, Any]]:
    if (bundle := cache.get_perp_bundle("PERP_15P_1h")) is None or not symbols:
        return []
    last_open_sec, cutoff_ms = int(close_sec) - 3600, int(close_sec) * 1000
    raw = await _fetch_all_with_retry(tuple(symbols), "1h", 168, 24, last_open_sec, cutoff_ms, http_get_json, retries, retry_delay_sec)
    return await asyncio.to_thread(_evaluate_1h, bundle, symbols, raw, close_sec, last_open_sec)


def _evaluate_1h(bundle, symbols, raw, close_sec, last_open_sec):
    if any(len(raw[sym][0]) < 80 for sym in symbols):
        return []
    perp_frames = {sym: attach_funding_and_spot_to_perp_bars(pd.DataFrame(raw[sym][0], columns=_KLINE_COLS), bar_seconds=3600, funding_rows=raw[sym][1]) for sym in symbols}
    secs = sorted(set.intersection(*(set(d["open_sec"].astype("int64").tolist()) for d in perp_frames.values())))
    if len(secs) < 80 or secs[-1] != last_open_sec or any(not arena._valid_forward_frame(d, 3600, last_open_sec) for d in perp_frames.values()):
        return []
    aligned = {s: perp_frames[s][perp_frames[s]["open_sec"].isin(secs)].reset_index(drop=True) for s in sorted(perp_frames)}
    signals: list[dict[str, Any]] = []
    for sym in (s for s in aligned if s in MAJORS):
        p_arr, e_arr = bundle.predict_proba_and_expected_pct(build_perp_intraday_features(aligned, sym, bar_seconds=3600).iloc[[-1]])
        signals.append(dict(horizon="1h", symbol=sym, close_sec=int(close_sec), prob_up=float(p_arr[-1]), pred_bps=float(e_arr[-1]) * 100.0, weight=0.0, atr_pct=float(_compute_trailing_atr_pct(aligned[sym])[-1])))
    return signals
