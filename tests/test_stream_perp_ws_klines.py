"""Tests for zero-REST Binance USDM 15m/1h WS closed-kline ingestion and cache fast path."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from app.highfreq import multi_horizon_arena as arena
from app.highfreq.portable_perp_bundle import attach_funding_and_spot_to_perp_bars
from app.highfreq.stream.bundle_cache import MAJORS
from app.highfreq.stream.perp_overlay import (
    PerpHistoryCache,
    _fetch_all_with_retry,
    fetch_1h_perp_signals,
    fetch_15m_perp_overlay,
)
from app.highfreq.stream.perp_ws_klines import (
    consume_usdm_kline_feed,
    ingest_ws_kline_message,
    parse_usdm_kline_frame,
    record_settled_funding,
    usdm_kline_stream_url,
)
from tests.test_stream_perp_overlay import (
    _assert_1h_parity,
    _assert_15m_parity,
    _build_full_series,
    _make_exchange_http,
    _setup_1h_bundles,
    _setup_15m_bundles,
    _spot_bars_from_klines,
)


def _kline_row_to_ws_msg(
    sym: str,
    interval: str,
    raw_row: list[Any],
    *,
    closed: Any = True,
    wrapped: bool = True,
) -> dict[str, Any]:
    """Convert a Binance REST kline row into a USDM WebSocket kline frame."""
    data = {
        "e": "kline",
        "E": int(raw_row[6]) + 1,
        "s": sym,
        "k": {
            "t": int(raw_row[0]),
            "T": int(raw_row[6]),
            "s": sym,
            "i": interval,
            "o": str(raw_row[1]),
            "c": str(raw_row[4]),
            "h": str(raw_row[2]),
            "l": str(raw_row[3]),
            "v": str(raw_row[5]),
            "n": int(raw_row[8]),
            "x": closed,
            "q": str(raw_row[7]),
            "V": str(raw_row[9]),
        },
    }
    if not wrapped:
        return data
    return {"stream": f"{sym.lower()}@kline_{interval}", "data": data}


def test_usdm_kline_stream_url_default_and_validation() -> None:
    url = usdm_kline_stream_url()
    assert url.startswith("wss://fstream.binance.com/stream?streams=")
    streams = url.split("?streams=", 1)[1].split("/")
    assert streams[0] == "btcusdt@kline_15m"
    assert len(streams) == len(arena.DEFAULT_UNIVERSE_15) * 2
    for sym in arena.DEFAULT_UNIVERSE_15:
        assert f"{sym.lower()}@kline_15m" in streams
        assert f"{sym.lower()}@kline_1h" in streams

    custom = usdm_kline_stream_url(symbols=("BTCUSDT", "ETHUSDT", "btcusdt"), intervals=("15m",))
    assert custom == "wss://fstream.binance.com/stream?streams=btcusdt@kline_15m/ethusdt@kline_15m"

    with pytest.raises(ValueError):
        usdm_kline_stream_url(symbols=(), intervals=("15m",))
    with pytest.raises(ValueError):
        usdm_kline_stream_url(symbols=("BTCUSDT",), intervals=())
    with pytest.raises(ValueError):
        usdm_kline_stream_url(symbols=("BTCUSDT",), intervals=("5m",))


def test_parse_usdm_kline_frame_causality_and_validation() -> None:
    open_sec = 1_700_006_400
    raw_15m = [
        open_sec * 1000,
        "45000.5",
        "45120.0",
        "44950.25",
        "45080.75",
        "321.5",
        (open_sec + 900) * 1000 - 1,
        "14493561.25",
        1842,
        "170.25",
        "0",
        "0",
    ]

    # Wrapped and unwrapped closed 15m frame
    for wrapped in (True, False):
        parsed = parse_usdm_kline_frame(_kline_row_to_ws_msg("BTCUSDT", "15m", raw_15m, closed=True, wrapped=wrapped))
        assert parsed is not None
        sym, interval, row, close_ms = parsed
        assert sym == "BTCUSDT"
        assert interval == "15m"
        assert close_ms == (open_sec + 900) * 1000 - 1
        assert row == [open_sec, 45000.5, 45120.0, 44950.25, 45080.75, 321.5, 14493561.25, 1842, 170.25]

    # CRITICAL CAUSALITY GATE: in-flight k.x is not strictly True -> rejected
    for bad_x in (False, None, 1, "true", 0):
        assert parse_usdm_kline_frame(_kline_row_to_ws_msg("BTCUSDT", "15m", raw_15m, closed=bad_x)) is None

    # Unsupported interval, non-kline event, non-dict
    assert parse_usdm_kline_frame(_kline_row_to_ws_msg("BTCUSDT", "5m", raw_15m, closed=True)) is None
    assert parse_usdm_kline_frame({"e": "markPriceUpdate", "s": "BTCUSDT"}) is None
    assert parse_usdm_kline_frame("not-a-dict") is None  # type: ignore[arg-type]

    # Misaligned open_sec, out-of-range close_time_ms, non-finite price, inverted high/low, symbol mismatch
    bad_open = list(raw_15m)
    bad_open[0] = (open_sec + 60) * 1000
    assert parse_usdm_kline_frame(_kline_row_to_ws_msg("BTCUSDT", "15m", bad_open)) is None

    bad_close = list(raw_15m)
    bad_close[6] = (open_sec + 900) * 1000 + 1
    assert parse_usdm_kline_frame(_kline_row_to_ws_msg("BTCUSDT", "15m", bad_close)) is None

    bad_nan = list(raw_15m)
    bad_nan[4] = "nan"
    assert parse_usdm_kline_frame(_kline_row_to_ws_msg("BTCUSDT", "15m", bad_nan)) is None

    bad_hl = list(raw_15m)
    bad_hl[2], bad_hl[3] = "44000.0", "46000.0"
    assert parse_usdm_kline_frame(_kline_row_to_ws_msg("BTCUSDT", "15m", bad_hl)) is None

    mismatch = _kline_row_to_ws_msg("BTCUSDT", "15m", raw_15m, wrapped=False)
    mismatch["k"]["s"] = "ETHUSDT"
    assert parse_usdm_kline_frame(mismatch) is None

    # In-flight frame must NEVER enter PerpHistoryCache
    hc = PerpHistoryCache()
    latest_8h_ms = (((open_sec + 900) * 1000) // 28_800_000) * 28_800_000
    assert record_settled_funding(hc, "BTCUSDT", latest_8h_ms, 0.0001) is True
    assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg("BTCUSDT", "15m", raw_15m, closed=False)) is False
    assert hc.try_get_ready_window("15m", "BTCUSDT", open_sec, (open_sec + 900) * 1000, min_bars=1, target_closed=1, target_f=1) is None
    assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg("BTCUSDT", "15m", raw_15m, closed=True)) is True
    assert hc.try_get_ready_window("15m", "BTCUSDT", open_sec, (open_sec + 900) * 1000, min_bars=1, target_closed=1, target_f=1) is not None


def test_record_settled_funding_validation() -> None:
    hc = PerpHistoryCache()
    t_8h = (1_700_006_400 // 28_800) * 28_800 * 1000
    assert record_settled_funding(hc, "btcusdt", t_8h, 0.0001) is True
    assert record_settled_funding(hc, "", t_8h, 0.0001) is False
    assert record_settled_funding(hc, "BTCUSDT", 0, 0.0001) is False
    assert record_settled_funding(hc, "BTCUSDT", True, 0.0001) is False  # type: ignore[arg-type]
    assert record_settled_funding(hc, "BTCUSDT", t_8h, float("nan")) is False
    assert record_settled_funding(hc, "BTCUSDT", t_8h, float("inf")) is False
    assert record_settled_funding(hc, "BTCUSDT", t_8h, True) is False  # type: ignore[arg-type]


def test_15m_zero_rest_fast_path_exact_parity_and_funding_rollover(tmp_path: Path) -> None:
    cache = _setup_15m_bundles(tmp_path)
    start_open = 1_700_006_400
    klines, funding = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=900, n_bars=220, seed=201)
    http, calls, state = _make_exchange_http(klines, funding, bar_seconds=900, include_inflight=True)
    hc = PerpHistoryCache()

    # Pick t1 = 2 bars before an 8h funding boundary so:
    # - t2 = t1 + 900 stays inside the same 8h epoch -> 0 HTTP requests!
    # - t3 = t1 + 2*900 crosses the 8h boundary without WS funding -> falls back to incremental limit=4!
    # - t4 = t1 + 3*900 is inside the new 8h epoch -> 0 HTTP requests again!
    base_8h = ((start_open + 135 * 900) // 28_800) * 28_800 + 28_800
    t1 = base_8h - 2 * 900
    t2 = base_8h - 900
    t3 = base_8h
    t4 = base_8h + 900

    # Cold seed at t1
    state["now_close_sec"] = t1
    res1 = asyncio.run(fetch_15m_perp_overlay(cache, _spot_bars_from_klines(klines, t1), t1, http_get_json=http, history_cache=hc))
    assert res1 is not None

    # Deliver closed 15m WS bar for t2 (open_sec = t2 - 900 = t1)
    for sym in MAJORS:
        row_t2 = next(r for r in klines[sym] if int(r[0]) == (t2 - 900) * 1000)
        assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, "15m", row_t2, closed=True)) is True

    def forbidden_http(url: str) -> Any:
        raise AssertionError(f"Zero-REST fast path must not invoke HTTP: {url}")

    spot2 = _spot_bars_from_klines(klines, t2)
    ws_res2 = asyncio.run(fetch_15m_perp_overlay(cache, spot2, t2, http_get_json=forbidden_http, history_cache=hc))

    cold_http, _, cold_state = _make_exchange_http(klines, funding, bar_seconds=900, include_inflight=True)
    cold_state["now_close_sec"] = t2
    cold_res2 = asyncio.run(fetch_15m_perp_overlay(cache, spot2, t2, http_get_json=cold_http, history_cache=PerpHistoryCache()))
    _assert_15m_parity(ws_res2, cold_res2)

    # At t3 (crosses 8h funding boundary at base_8h), ingest WS kline ONLY (no funding yet) -> must fallback to REST!
    for sym in MAJORS:
        row_t3 = next(r for r in klines[sym] if int(r[0]) == (t3 - 900) * 1000)
        assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, "15m", row_t3, closed=True)) is True

    state["now_close_sec"] = t3
    spot3 = _spot_bars_from_klines(klines, t3)
    res3 = asyncio.run(fetch_15m_perp_overlay(cache, spot3, t3, http_get_json=http, history_cache=hc))
    k_lims_t3 = [c["limit"] for c in calls if c["close_sec"] == t3 and c["path"].endswith("/klines")]
    assert k_lims_t3 == [4, 4, 4]
    cold_state["now_close_sec"] = t3
    cold_res3 = asyncio.run(fetch_15m_perp_overlay(cache, spot3, t3, http_get_json=cold_http, history_cache=PerpHistoryCache()))
    _assert_15m_parity(res3, cold_res3)

    # At t4 (same new 8h epoch), WS kline arrives -> back to 0 HTTP requests!
    for sym in MAJORS:
        row_t4 = next(r for r in klines[sym] if int(r[0]) == (t4 - 900) * 1000)
        assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, "15m", row_t4, closed=True)) is True
    spot4 = _spot_bars_from_klines(klines, t4)
    ws_res4 = asyncio.run(fetch_15m_perp_overlay(cache, spot4, t4, http_get_json=forbidden_http, history_cache=hc))
    cold_state["now_close_sec"] = t4
    cold_res4 = asyncio.run(fetch_15m_perp_overlay(cache, spot4, t4, http_get_json=cold_http, history_cache=PerpHistoryCache()))
    _assert_15m_parity(ws_res4, cold_res4)


def test_15m_zero_rest_across_8h_boundary_when_funding_ingested(tmp_path: Path) -> None:
    cache = _setup_15m_bundles(tmp_path)
    start_open = 1_700_006_400
    klines, funding = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=900, n_bars=220, seed=202)
    http, _, state = _make_exchange_http(klines, funding, bar_seconds=900, include_inflight=True)
    hc = PerpHistoryCache()

    base_8h = ((start_open + 135 * 900) // 28_800) * 28_800 + 28_800
    t1 = base_8h - 900
    t2 = base_8h  # crosses 8h funding boundary

    state["now_close_sec"] = t1
    assert asyncio.run(fetch_15m_perp_overlay(cache, _spot_bars_from_klines(klines, t1), t1, http_get_json=http, history_cache=hc)) is not None

    for sym in MAJORS:
        row_t2 = next(r for r in klines[sym] if int(r[0]) == (t2 - 900) * 1000)
        f_t2 = next(f for f in funding[sym] if int(f["fundingTime"]) == base_8h * 1000)
        assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, "15m", row_t2, closed=True)) is True
        assert record_settled_funding(hc, sym, int(f_t2["fundingTime"]), float(f_t2["fundingRate"])) is True

    def forbidden_http(url: str) -> Any:
        raise AssertionError(f"Expected 0 HTTP calls with settled funding ingested: {url}")

    spot2 = _spot_bars_from_klines(klines, t2)
    ws_res = asyncio.run(fetch_15m_perp_overlay(cache, spot2, t2, http_get_json=forbidden_http, history_cache=hc))

    cold_http, _, cold_state = _make_exchange_http(klines, funding, bar_seconds=900, include_inflight=True)
    cold_state["now_close_sec"] = t2
    cold_res = asyncio.run(fetch_15m_perp_overlay(cache, spot2, t2, http_get_json=cold_http, history_cache=PerpHistoryCache()))
    _assert_15m_parity(ws_res, cold_res)


def test_1h_zero_rest_fast_path_partial_fallback_and_gap_recovery(tmp_path: Path) -> None:
    cache = _setup_1h_bundles(tmp_path)
    start_open = 1_700_006_400
    klines, funding = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=3600, n_bars=220, seed=203)
    http, calls, state = _make_exchange_http(klines, funding, bar_seconds=3600, include_inflight=True)
    hc = PerpHistoryCache()

    # Pick t1 right after an 8h boundary so t2, t3, t4 all share the same 8h epoch
    base_8h = ((start_open + 176 * 3600) // 28_800) * 28_800
    t1 = base_8h + 3600
    t2 = t1 + 3600
    t3 = t2 + 3600
    t5 = t3 + 2 * 3600  # skips t4 -> forces gap recovery!

    state["now_close_sec"] = t1
    assert len(asyncio.run(fetch_1h_perp_signals(cache, t1, symbols=MAJORS, http_get_json=http, history_cache=hc))) == 3

    # Full 0-REST fast path at t2
    for sym in MAJORS:
        row_t2 = next(r for r in klines[sym] if int(r[0]) == (t2 - 3600) * 1000)
        assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, "1h", row_t2, closed=True)) is True

    def forbidden_http(url: str) -> Any:
        raise AssertionError(f"1h zero-REST fast path must not invoke HTTP: {url}")

    ws_res2 = asyncio.run(fetch_1h_perp_signals(cache, t2, symbols=MAJORS, http_get_json=forbidden_http, history_cache=hc))
    cold_http, _, cold_state = _make_exchange_http(klines, funding, bar_seconds=3600, include_inflight=True)
    cold_state["now_close_sec"] = t2
    cold_res2 = asyncio.run(fetch_1h_perp_signals(cache, t2, symbols=MAJORS, http_get_json=cold_http, history_cache=PerpHistoryCache()))
    _assert_1h_parity(ws_res2, cold_res2)

    # Partial WS delivery at t3: BTC & ETH arrive via WS, BNB misses WS -> only BNB hits REST!
    for sym in ("BTCUSDT", "ETHUSDT"):
        row_t3 = next(r for r in klines[sym] if int(r[0]) == (t3 - 3600) * 1000)
        assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, "1h", row_t3, closed=True)) is True
    state["now_close_sec"] = t3
    res3 = asyncio.run(fetch_1h_perp_signals(cache, t3, symbols=MAJORS, http_get_json=http, history_cache=hc))
    t3_k_syms = [c["symbol"] for c in calls if c["close_sec"] == t3 and c["path"].endswith("/klines")]
    assert t3_k_syms == ["BNBUSDT"]
    cold_state["now_close_sec"] = t3
    cold_res3 = asyncio.run(fetch_1h_perp_signals(cache, t3, symbols=MAJORS, http_get_json=cold_http, history_cache=PerpHistoryCache()))
    _assert_1h_parity(res3, cold_res3)

    # Gap at t4 (missed by WS) followed by WS delivery at t5 -> must NOT serve gapped window, recovers via REST!
    for sym in MAJORS:
        row_t5 = next(r for r in klines[sym] if int(r[0]) == (t5 - 3600) * 1000)
        assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, "1h", row_t5, closed=True)) is True
    state["now_close_sec"] = t5
    res5 = asyncio.run(fetch_1h_perp_signals(cache, t5, symbols=MAJORS, http_get_json=http, history_cache=hc))
    t5_k_lims = [c["limit"] for c in calls if c["close_sec"] == t5 and c["path"].endswith("/klines")]
    assert t5_k_lims == [168, 168, 168]
    cold_state["now_close_sec"] = t5
    cold_res5 = asyncio.run(fetch_1h_perp_signals(cache, t5, symbols=MAJORS, http_get_json=cold_http, history_cache=PerpHistoryCache()))
    _assert_1h_parity(res5, cold_res5)


def test_ws_zero_rest_strict_causality_no_future_leakage(tmp_path: Path) -> None:
    cache = _setup_15m_bundles(tmp_path)
    start_open = 1_700_006_400
    klines, funding = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=900, n_bars=220, seed=204)
    base_8h = ((start_open + 135 * 900) // 28_800) * 28_800 + 28_800
    t_early = base_8h - 900
    t_late = base_8h + 900

    # Seed t_early via WS after cold seeding t_early - 900
    http, _, state = _make_exchange_http(klines, funding, bar_seconds=900, include_inflight=True)
    hc = PerpHistoryCache()
    state["now_close_sec"] = t_early - 900
    assert asyncio.run(fetch_15m_perp_overlay(cache, _spot_bars_from_klines(klines, t_early - 900), t_early - 900, http_get_json=http, history_cache=hc)) is not None

    for sym in MAJORS:
        row_early = next(r for r in klines[sym] if int(r[0]) == (t_early - 900) * 1000)
        assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, "15m", row_early, closed=True)) is True

    # Now inject shocked future WS bars AND shocked future 8h funding after t_early!
    for sym in MAJORS:
        for t_fut in (base_8h, t_late):
            row_fut = list(next(r for r in klines[sym] if int(r[0]) == (t_fut - 900) * 1000))
            row_fut[1] = row_fut[2] = row_fut[3] = row_fut[4] = "999999.0"
            assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, "15m", row_fut, closed=True)) is True
        assert record_settled_funding(hc, sym, base_8h * 1000, 0.05) is True

    # Evaluating t_early on the cache containing shocked future WS data must still match clean cold t_early bit-for-bit!
    def forbidden_http(url: str) -> Any:
        raise AssertionError(f"Unexpected HTTP call: {url}")

    spot_early = _spot_bars_from_klines(klines, t_early)
    got_early = asyncio.run(fetch_15m_perp_overlay(cache, spot_early, t_early, http_get_json=forbidden_http, history_cache=hc))

    cold_http, _, cold_state = _make_exchange_http(klines, funding, bar_seconds=900, include_inflight=True)
    cold_state["now_close_sec"] = t_early
    ref_early = asyncio.run(fetch_15m_perp_overlay(cache, spot_early, t_early, http_get_json=cold_http, history_cache=PerpHistoryCache()))
    _assert_15m_parity(got_early, ref_early)

    # Also verify try_get_ready_window rejects cutoff_ms earlier than bar close_time_ms
    assert hc.try_get_ready_window("15m", "BTCUSDT", t_early - 900, (t_early - 1) * 1000, min_bars=80, target_closed=119, target_f=16) is None


def test_consume_usdm_kline_feed_ingests_only_closed_frames() -> None:
    open_sec = 1_700_006_400
    raw_15m = [
        open_sec * 1000, "45000.0", "45100.0", "44900.0", "45050.0",
        "100.0", (open_sec + 900) * 1000 - 1, "4502500.0", 500, "55.0", "0", "0",
    ]
    inflight_msg = json.dumps(_kline_row_to_ws_msg("BTCUSDT", "15m", raw_15m, closed=False))
    closed_msg = json.dumps(_kline_row_to_ws_msg("BTCUSDT", "15m", raw_15m, closed=True))
    stop = asyncio.Event()
    hc = PerpHistoryCache()

    class _FakeWS:
        def __init__(self, frames: list[str]) -> None:
            self._frames = frames

        async def __aenter__(self) -> "_FakeWS":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        def __aiter__(self) -> "_FakeWS":
            self._it = iter(self._frames)
            return self

        async def __anext__(self) -> str:
            try:
                return next(self._it)
            except StopIteration:
                stop.set()
                raise StopAsyncIteration from None

    async def _run() -> None:
        await consume_usdm_kline_feed(
            hc,
            stop,
            symbols=("BTCUSDT",),
            intervals=("15m",),
            connect_fn=lambda url, **kw: _FakeWS(["not-json", inflight_msg, closed_msg]),
        )

    asyncio.run(_run())
    cutoff_ms = (open_sec + 900) * 1000
    # Without settled funding in cache, try_get_ready_window must return None
    assert hc.try_get_ready_window("15m", "BTCUSDT", open_sec, cutoff_ms, min_bars=1, target_closed=1, target_f=1) is None
    assert hc.try_get_ready_window("15m", "BTCUSDT", open_sec, cutoff_ms, min_bars=1, target_closed=1, target_f=0) is None
    # Once settled funding for latest 8h boundary is present, ready window is returned
    latest_8h_ms = (cutoff_ms // 28_800_000) * 28_800_000
    assert record_settled_funding(hc, "BTCUSDT", latest_8h_ms, 0.0001) is True
    assert hc.try_get_ready_window("15m", "BTCUSDT", open_sec, cutoff_ms, min_bars=1, target_closed=1, target_f=1) is not None


def test_ready_window_requires_integer_targets_and_full_settled_funding() -> None:
    hc = PerpHistoryCache()
    open_sec = 1_700_006_400
    cutoff_ms = (open_sec + 900) * 1000
    latest_8h_ms = (cutoff_ms // 28_800_000) * 28_800_000
    klines, _ = _build_full_series(("BTCUSDT",), start_open_sec=open_sec, bar_seconds=900, n_bars=1, seed=205)
    assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg("BTCUSDT", "15m", klines["BTCUSDT"][0]))

    args = ("15m", "BTCUSDT", open_sec, cutoff_ms)
    for target_f in (0, -1):
        assert hc.try_get_ready_window(*args, min_bars=1, target_closed=1, target_f=target_f) is None

    # A short REST seed marks funding exhausted. A future epoch cannot fill the gap.
    latest = (latest_8h_ms, 0.0001)
    hc.record_full_seed(
        "15m", "BTCUSDT", [], [latest], raw_f_len=1, unclosed_f=0, funding_ok=True, cutoff_ms=cutoff_ms,
    )
    assert record_settled_funding(hc, "BTCUSDT", latest_8h_ms + 28_800_000, 0.0002)
    assert hc.try_get_ready_window(*args, min_bars=1, target_closed=1, target_f=16) is None
    assert hc.try_get_ready_window(*args, min_bars=1, target_closed=1, target_f=2) is None
    ready = hc.try_get_ready_window(*args, min_bars=1, target_closed=1, target_f=1)
    assert ready is not None and ready[1] == [latest]

    # Validate each count independently against an otherwise ready cache.
    for field in ("min_bars", "target_closed", "target_f"):
        for bad_count in (0, -1, -5, False, True, 1.0):
            counts: dict[str, Any] = {"min_bars": 1, "target_closed": 1, "target_f": 1}
            counts[field] = bad_count
            assert hc.try_get_ready_window(*args, **counts) is None, counts
    assert hc.try_get_ready_window(*args, min_bars=2, target_closed=1, target_f=1) is None


@pytest.mark.parametrize("stale", [False, True], ids=["missing", "stale"])
def test_ws_closed_bars_fall_back_to_rest_without_latest_funding(tmp_path: Path, stale: bool) -> None:
    cache = _setup_15m_bundles(tmp_path)
    start_open = 1_700_006_400
    klines, funding = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=900, n_bars=150, seed=205)
    t_close = start_open + 130 * 900
    cutoff_ms = t_close * 1000
    latest_8h_ms = (cutoff_ms // 28_800_000) * 28_800_000
    hc = PerpHistoryCache()
    for sym in MAJORS:
        closed = [row for row in klines[sym] if int(row[6]) <= cutoff_ms][-119:]
        assert len(closed) == 119
        for row in closed:
            assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, "15m", row))
        if stale:
            older = [f for f in funding[sym] if int(f["fundingTime"]) < latest_8h_ms][-16:]
            assert len(older) == 16
            for f in older:
                assert record_settled_funding(hc, sym, int(f["fundingTime"]), float(f["fundingRate"]))
        assert hc.try_get_ready_window(
            "15m", sym, t_close - 900, cutoff_ms, min_bars=80, target_closed=119, target_f=16,
        ) is None

    http, calls, state = _make_exchange_http(klines, funding, bar_seconds=900, include_inflight=True)
    state["now_close_sec"] = t_close
    spot = _spot_bars_from_klines(klines, t_close)
    result = asyncio.run(fetch_15m_perp_overlay(cache, spot, t_close, http_get_json=http, history_cache=hc))
    assert result is not None
    requests = [(c["symbol"], c["limit"]) for c in calls if c["path"].endswith("/fundingRate")]
    assert sorted(requests) == sorted((sym, 16) for sym in MAJORS)


@pytest.mark.parametrize("interval,bar_sec,n_closed,n_funding", [("15m", 900, 119, 16), ("1h", 3600, 167, 24)])
@pytest.mark.parametrize("missing_steps", [1, 6], ids=["recent", "beyond-incremental"])
def test_ws_funding_gap_masked_by_older_rate_recovers_cold_slice(
    interval: str, bar_sec: int, n_closed: int, n_funding: int, missing_steps: int,
) -> None:
    sym = "BTCUSDT"
    start = 1_700_006_400
    klines, funding = _build_full_series((sym,), start_open_sec=start, bar_seconds=bar_sec, n_bars=201)
    close_sec = start + 200 * bar_sec
    last_open = close_sec - bar_sec
    cutoff_ms = close_sec * 1000
    latest = cutoff_ms // 28_800_000 * 28_800_000
    missing = latest - missing_steps * 28_800_000
    http, calls, state = _make_exchange_http(klines, funding, bar_seconds=bar_sec, include_inflight=True)
    state["now_close_sec"] = close_sec

    def fetch(cache: PerpHistoryCache | None):
        return asyncio.run(_fetch_all_with_retry((sym,), interval, last_open, cutoff_ms, http, 0, 0, cache))[sym]

    bars, cold = fetch(None)
    assert len(bars) == n_closed and len(cold) == n_funding
    gapped = [
        (int(f["fundingTime"]), float(f["fundingRate"])) for f in funding[sym]
        if int(f["fundingTime"]) <= cutoff_ms and int(f["fundingTime"]) != missing
    ][-n_funding:]
    assert len(gapped) == n_funding and gapped[-1][0] == latest and gapped[0][0] < cold[0][0]

    def observations(rates: list[tuple[int, float]]) -> pd.Series:
        frame = pd.DataFrame({"open_sec": [row[0] for row in bars]})
        return attach_funding_and_spot_to_perp_bars(frame, bar_seconds=bar_sec, funding_rows=rates)["funding_obs"]

    expected = observations(cold)
    if missing_steps == 1:
        assert (observations(gapped) != expected).sum() == 28_800 // bar_sec

    hc = PerpHistoryCache()
    hc.record_full_seed(
        interval, sym, bars, gapped, raw_f_len=n_funding, unclosed_f=0, funding_ok=True, cutoff_ms=cutoff_ms,
    )
    assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, interval, klines[sym][199]))
    ready = hc.try_get_ready_window(
        interval, sym, last_open, cutoff_ms, min_bars=80, target_closed=n_closed, target_f=n_funding,
    )
    calls.clear()
    recovered_bars, recovered = fetch(hc)
    pd.testing.assert_series_equal(observations(recovered), expected, check_exact=True)
    assert recovered_bars == bars and recovered == cold
    assert ready is None
    limits = [c["limit"] for c in calls if c["path"].endswith("/fundingRate")]
    assert limits == ([4] if missing_steps == 1 else [4, n_funding])

    calls.clear()
    assert fetch(hc) == (bars, cold)
    assert calls == []


def test_off_grid_funding_disables_only_ws_shortcut() -> None:
    sym = "BTCUSDT"
    start = 1_700_006_400
    close_sec = start + 130 * 900
    cutoff_ms = close_sec * 1000
    latest = cutoff_ms // 28_800_000 * 28_800_000
    klines, funding = _build_full_series((sym,), start_open_sec=start, bar_seconds=900, n_bars=131)
    # An additional rate displaces the oldest row even though every 8h epoch is present.
    funding[sym].append({"symbol": sym, "fundingTime": latest - 14_400_000, "fundingRate": "0.001"})
    funding[sym].sort(key=lambda f: f["fundingTime"])
    http, calls, state = _make_exchange_http(klines, funding, bar_seconds=900, include_inflight=True)
    state["now_close_sec"] = close_sec
    hc = PerpHistoryCache()

    def fetch():
        return asyncio.run(_fetch_all_with_retry((sym,), "15m", close_sec - 900, cutoff_ms, http, 0, 0, hc))[sym]

    cold = fetch()
    older = [f for f in funding[sym] if f["fundingTime"] <= cutoff_ms][-17]
    assert record_settled_funding(hc, sym, older["fundingTime"], float(older["fundingRate"]))
    calls.clear()
    assert fetch() == cold
    assert [c["limit"] for c in calls if c["path"].endswith("/fundingRate")] == [4]

    assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, "15m", klines[sym][129]))
    calls.clear()
    assert fetch() == cold
    assert [c["limit"] for c in calls if c["path"].endswith("/fundingRate")] == [4, 16]


@pytest.mark.parametrize("interval,bar_sec,n_funding", [("15m", 900, 16), ("1h", 3600, 24)])
def test_ws_funding_gap_beyond_incremental_recovers_without_final_ws_kline(
    interval: str, bar_sec: int, n_funding: int,
) -> None:
    sym = "BTCUSDT"
    start = 1_700_006_400
    seed_bars = 180
    advance_bars = 60 * 3600 // bar_sec
    klines, funding = _build_full_series(
        (sym,), start_open_sec=start, bar_seconds=bar_sec, n_bars=seed_bars + advance_bars + 2, seed=207,
    )
    t0 = start + seed_bars * bar_sec
    t1 = t0 + advance_bars * bar_sec
    last_open = t1 - bar_sec
    cutoff_ms = t1 * 1000
    latest = cutoff_ms // 28_800_000 * 28_800_000
    missing = latest - 6 * 28_800_000

    http, calls, state = _make_exchange_http(klines, funding, bar_seconds=bar_sec, include_inflight=True)
    hc = PerpHistoryCache()
    state["now_close_sec"] = t0
    asyncio.run(_fetch_all_with_retry((sym,), interval, t0 - bar_sec, t0 * 1000, http, 0, 0, hc))

    # WS delivers intermediate bars up to last_open - bar_sec (misses final bar) and skips one older funding epoch.
    for row in klines[sym]:
        if t0 * 1000 <= int(row[0]) < last_open * 1000:
            assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, interval, row))
    for f in funding[sym]:
        ft = int(f["fundingTime"])
        if t0 * 1000 < ft <= cutoff_ms and ft != missing:
            assert record_settled_funding(hc, sym, ft, float(f["fundingRate"]))

    state["now_close_sec"] = t1
    calls.clear()
    got_bars, got_f = asyncio.run(_fetch_all_with_retry((sym,), interval, last_open, cutoff_ms, http, 0, 0, hc))[sym]
    f_limits = [c["limit"] for c in calls if c["path"].endswith("/fundingRate")]
    assert f_limits == [4, n_funding]

    cold_http, _, cold_state = _make_exchange_http(klines, funding, bar_seconds=bar_sec, include_inflight=True)
    cold_state["now_close_sec"] = t1
    cold_bars, cold_f = asyncio.run(_fetch_all_with_retry((sym,), interval, last_open, cutoff_ms, cold_http, 0, 0, None))[sym]
    assert got_bars == cold_bars and got_f == cold_f


def test_spurious_off_grid_ws_funding_rejected_and_healed_by_rest() -> None:
    sym = "BTCUSDT"
    start = 1_700_006_400
    close_sec = start + 130 * 900
    last_open = close_sec - 900
    cutoff_ms = close_sec * 1000
    latest = cutoff_ms // 28_800_000 * 28_800_000
    klines, funding = _build_full_series((sym,), start_open_sec=start, bar_seconds=900, n_bars=131, seed=208)
    http, calls, state = _make_exchange_http(klines, funding, bar_seconds=900, include_inflight=True)
    state["now_close_sec"] = close_sec
    hc = PerpHistoryCache()

    cold_bars, cold_f = asyncio.run(_fetch_all_with_retry((sym,), "15m", last_open, cutoff_ms, http, 0, 0, hc))[sym]
    assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, "15m", klines[sym][129]))
    assert record_settled_funding(hc, sym, latest - 14_400_000, 0.0099)
    assert hc.try_get_ready_window("15m", sym, last_open, cutoff_ms, min_bars=80, target_closed=119, target_f=16) is None

    calls.clear()
    got_bars, got_f = asyncio.run(_fetch_all_with_retry((sym,), "15m", last_open, cutoff_ms, http, 0, 0, hc))[sym]
    assert got_bars == cold_bars and got_f == cold_f
    assert [c["limit"] for c in calls if c["path"].endswith("/fundingRate")] == [4]

    # Spurious off-grid rate was pruned, so the complete-cache zero-HTTP fast path works again.
    calls.clear()
    assert asyncio.run(_fetch_all_with_retry((sym,), "15m", last_open, cutoff_ms, http, 0, 0, hc))[sym] == (cold_bars, cold_f)
    assert calls == []


def test_end_to_end_15m_and_1h_parity_after_masked_funding_gap(tmp_path: Path) -> None:
    start = 1_700_006_400

    # --- 15m end-to-end parity ---
    cache_15 = _setup_15m_bundles(tmp_path)
    klines_15, funding_15 = _build_full_series(MAJORS, start_open_sec=start, bar_seconds=900, n_bars=201, seed=209)
    close_15 = start + 200 * 900
    cutoff_15 = close_15 * 1000
    missing_15 = (cutoff_15 // 28_800_000 * 28_800_000) - 28_800_000
    http_15, _, state_15 = _make_exchange_http(klines_15, funding_15, bar_seconds=900, include_inflight=True)
    state_15["now_close_sec"] = close_15
    hc_15 = PerpHistoryCache()
    for sym in MAJORS:
        bars_s = [
            [int(r[0]) // 1000, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[7]), int(r[8]), float(r[9])]
            for r in klines_15[sym] if int(r[6]) <= cutoff_15
        ][-119:]
        gapped_f = [
            (int(f["fundingTime"]), float(f["fundingRate"])) for f in funding_15[sym]
            if int(f["fundingTime"]) <= cutoff_15 and int(f["fundingTime"]) != missing_15
        ][-16:]
        hc_15.record_full_seed("15m", sym, bars_s, gapped_f, raw_f_len=16, unclosed_f=0, funding_ok=True, cutoff_ms=cutoff_15)
        assert ingest_ws_kline_message(hc_15, _kline_row_to_ws_msg(sym, "15m", klines_15[sym][199]))
    spot_15 = _spot_bars_from_klines(klines_15, close_15)
    got_15 = asyncio.run(fetch_15m_perp_overlay(cache_15, spot_15, close_15, http_get_json=http_15, history_cache=hc_15))
    cold_15 = asyncio.run(fetch_15m_perp_overlay(cache_15, spot_15, close_15, http_get_json=http_15, history_cache=PerpHistoryCache()))
    _assert_15m_parity(got_15, cold_15)

    # --- 1h end-to-end parity ---
    cache_1h = _setup_1h_bundles(tmp_path)
    klines_1h, funding_1h = _build_full_series(MAJORS, start_open_sec=start, bar_seconds=3600, n_bars=201, seed=210)
    close_1h = start + 200 * 3600
    cutoff_1h = close_1h * 1000
    missing_1h = (cutoff_1h // 28_800_000 * 28_800_000) - 28_800_000
    http_1h, _, state_1h = _make_exchange_http(klines_1h, funding_1h, bar_seconds=3600, include_inflight=True)
    state_1h["now_close_sec"] = close_1h
    hc_1h = PerpHistoryCache()
    for sym in MAJORS:
        bars_s = [
            [int(r[0]) // 1000, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[7]), int(r[8]), float(r[9])]
            for r in klines_1h[sym] if int(r[6]) <= cutoff_1h
        ][-167:]
        gapped_f = [
            (int(f["fundingTime"]), float(f["fundingRate"])) for f in funding_1h[sym]
            if int(f["fundingTime"]) <= cutoff_1h and int(f["fundingTime"]) != missing_1h
        ][-24:]
        hc_1h.record_full_seed("1h", sym, bars_s, gapped_f, raw_f_len=24, unclosed_f=0, funding_ok=True, cutoff_ms=cutoff_1h)
        assert ingest_ws_kline_message(hc_1h, _kline_row_to_ws_msg(sym, "1h", klines_1h[sym][199]))
    got_1h = asyncio.run(fetch_1h_perp_signals(cache_1h, close_1h, symbols=MAJORS, http_get_json=http_1h, history_cache=hc_1h))
    cold_1h = asyncio.run(fetch_1h_perp_signals(cache_1h, close_1h, symbols=MAJORS, http_get_json=http_1h, history_cache=PerpHistoryCache()))
    _assert_1h_parity(got_1h, cold_1h)
