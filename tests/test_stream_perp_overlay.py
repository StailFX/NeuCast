"""Tests for warm in-memory rolling 15m/1h USDM kline & funding cache."""
from __future__ import annotations

import asyncio
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.highfreq.stream.bundle_cache import MAJORS, BundleCache
from app.highfreq.stream.perp_overlay import (
    PerpHistoryCache,
    fetch_1h_perp_signals,
    fetch_15m_perp_overlay,
)
from tests.test_stream_bundle_cache import _write_perp_bundle


def _build_full_series(
    symbols: tuple[str, ...],
    *,
    start_open_sec: int,
    bar_seconds: int,
    n_bars: int,
    seed: int = 77,
) -> tuple[dict[str, list[list[Any]]], dict[str, list[dict[str, Any]]]]:
    """Build a deterministic Binance-format kline + 8h funding history."""
    rng = np.random.default_rng(seed)
    klines: dict[str, list[list[Any]]] = {}
    funding: dict[str, list[dict[str, Any]]] = {}
    end_close_sec = start_open_sec + n_bars * bar_seconds
    for idx, sym in enumerate(symbols):
        px = 45_000.0 / (idx + 1.0)
        rows: list[list[Any]] = []
        for k in range(n_bars):
            osec = start_open_sec + k * bar_seconds
            ret = float(rng.normal(0.0002, 0.004))
            op = px
            cl = max(1.0, op * (1.0 + ret))
            hi = max(op, cl) * (1.0 + float(rng.uniform(0.0005, 0.003)))
            lo = min(op, cl) * (1.0 - float(rng.uniform(0.0005, 0.003)))
            vol = float(rng.uniform(150.0, 2200.0))
            qvol = vol * 0.5 * (op + cl)
            ntrades = int(rng.integers(250, 4500))
            tbuy = vol * float(rng.uniform(0.35, 0.65))
            px = cl
            rows.append([
                osec * 1000,
                f"{op:.6f}",
                f"{hi:.6f}",
                f"{lo:.6f}",
                f"{cl:.6f}",
                f"{vol:.4f}",
                (osec + bar_seconds) * 1000 - 1,
                f"{qvol:.4f}",
                ntrades,
                f"{tbuy:.4f}",
                "0",
                "0",
            ])
        klines[sym] = rows

        first_f_sec = ((start_open_sec // 28_800) - 24) * 28_800
        f_rows: list[dict[str, Any]] = []
        f_sec = first_f_sec
        while f_sec <= end_close_sec + 28_800:
            f_rows.append({
                "symbol": sym,
                "fundingTime": f_sec * 1000,
                "fundingRate": f"{float(rng.normal(0.0001, 0.00025)):.8f}",
            })
            f_sec += 28_800
        funding[sym] = f_rows
    return klines, funding


def _make_exchange_http(
    klines: dict[str, list[list[Any]]],
    funding: dict[str, list[dict[str, Any]]],
    *,
    bar_seconds: int,
    include_inflight: bool = True,
    lag_first_attempt_at: int | None = None,
    drop_prev_on_inc_at: int | None = None,
) -> tuple[Any, list[dict[str, Any]], dict[str, int]]:
    """Return a realistic Binance USDM REST mock that obeys `limit=` and records queries."""
    state: dict[str, int] = {"now_close_sec": 0}
    calls: list[dict[str, Any]] = []
    attempts_at_close: dict[tuple[str, int], int] = {}

    def http_get_json(url: str) -> Any:
        parsed = urllib.parse.urlsplit(url)
        qs = urllib.parse.parse_qs(parsed.query)
        sym = qs["symbol"][0]
        limit = int(qs["limit"][0])
        now_close_sec = state["now_close_sec"]
        now_ms = now_close_sec * 1000
        calls.append({"path": parsed.path, "symbol": sym, "limit": limit, "close_sec": now_close_sec})
        if parsed.path.endswith("/fapi/v1/klines"):
            key = (sym, now_close_sec)
            attempts_at_close[key] = attempts_at_close.get(key, 0) + 1
            closed = [r for r in klines[sym] if int(r[6]) <= now_ms]
            if lag_first_attempt_at == now_close_sec and attempts_at_close[key] == 1:
                # Bar `now_close_sec - bar_seconds` has not closed yet on attempt 1
                closed = closed[:-1]
            inflight = [r for r in klines[sym] if int(r[0]) == now_ms] if include_inflight else []
            out = (closed + inflight)[-limit:]
            if drop_prev_on_inc_at == now_close_sec and limit == 4 and len(closed) >= 2:
                # Simulate a server gap during incremental fetch (missing bar just before latest)
                missing_open_ms = (now_close_sec - 2 * bar_seconds) * 1000
                out = [r for r in out if int(r[0]) != missing_open_ms]
            return out
        if parsed.path.endswith("/fapi/v1/fundingRate"):
            settled = [r for r in funding[sym] if int(r["fundingTime"]) <= now_ms]
            return settled[-limit:]
        raise AssertionError(f"Unexpected URL: {url}")

    return http_get_json, calls, state


def _spot_bars_from_klines(klines: dict[str, list[list[Any]]], close_sec: int, n_bars: int = 96) -> dict[str, list[dict[str, Any]]]:
    cutoff_ms = close_sec * 1000
    out: dict[str, list[dict[str, Any]]] = {}
    for sym in MAJORS:
        closed = [r for r in klines[sym] if int(r[6]) <= cutoff_ms][-n_bars:]
        out[sym] = [{"bucket_sec": int(r[0]) // 1000, "microprice_close": float(r[4]) * 0.9998} for r in closed]
    return out


def _setup_15m_bundles(tmp_path: Path) -> BundleCache:
    perp_root = tmp_path / "perp_15m"
    for idx, sym in enumerate(MAJORS):
        _write_perp_bundle(perp_root, f"{sym}_PERP_15m", bar_seconds=900, symbols=[sym], seed=20 + idx, bias=0.1 * (idx - 1))
    cache = BundleCache(tmp_path / "hft", perp_root)
    assert cache.preload() == {"hft": 0, "perp": 3}
    return cache


def _setup_1h_bundles(tmp_path: Path) -> BundleCache:
    perp_root = tmp_path / "perp_1h"
    _write_perp_bundle(perp_root, "PERP_15P_1h", bar_seconds=3600, symbols=list(MAJORS), seed=91, bias=0.18)
    cache = BundleCache(tmp_path / "hft", perp_root)
    assert cache.preload() == {"hft": 0, "perp": 1}
    return cache


def _assert_15m_parity(warm: dict[str, Any] | None, cold: dict[str, Any] | None) -> None:
    assert warm is not None and cold is not None
    for sym in MAJORS:
        assert warm["overlay"][sym][0] == pytest.approx(cold["overlay"][sym][0], abs=1e-12)
        assert warm["overlay"][sym][1] == pytest.approx(cold["overlay"][sym][1], abs=1e-12)
        assert warm["atr_pct"][sym] == pytest.approx(cold["atr_pct"][sym], abs=1e-12)


def _assert_1h_parity(warm: list[dict[str, Any]], cold: list[dict[str, Any]]) -> None:
    assert len(warm) == len(cold) == len(MAJORS)
    for w, c in zip(warm, cold):
        assert w["symbol"] == c["symbol"]
        assert w["close_sec"] == c["close_sec"]
        assert w["prob_up"] == pytest.approx(c["prob_up"], abs=1e-12)
        assert w["pred_bps"] == pytest.approx(c["pred_bps"], abs=1e-12)
        assert w["atr_pct"] == pytest.approx(c["atr_pct"], abs=1e-12)


def test_15m_cold_seed_then_incremental_refresh_exact_parity(tmp_path: Path) -> None:
    cache = _setup_15m_bundles(tmp_path)
    start_open = 1_700_000_000 - (1_700_000_000 % 900)
    klines, funding = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=900, n_bars=160, seed=11)
    http, calls, state = _make_exchange_http(klines, funding, bar_seconds=900, include_inflight=True)
    warm_cache = PerpHistoryCache()

    t1 = start_open + 130 * 900
    state["now_close_sec"] = t1
    spot1 = _spot_bars_from_klines(klines, t1)
    res1 = asyncio.run(fetch_15m_perp_overlay(cache, spot1, t1, http_get_json=http, history_cache=warm_cache))
    assert res1 is not None

    k_lims_t1 = [c["limit"] for c in calls if c["close_sec"] == t1 and c["path"].endswith("/klines")]
    f_lims_t1 = [c["limit"] for c in calls if c["close_sec"] == t1 and c["path"].endswith("/fundingRate")]
    assert k_lims_t1 == [120, 120, 120]
    assert f_lims_t1 == [16, 16, 16]

    # Advance 3 consecutive 15m closes: each must use incremental limit=4 and match cold fetch bit-for-bit
    for step in (1, 2, 3):
        t_cur = t1 + step * 900
        state["now_close_sec"] = t_cur
        spot = _spot_bars_from_klines(klines, t_cur)
        warm_res = asyncio.run(fetch_15m_perp_overlay(cache, spot, t_cur, http_get_json=http, history_cache=warm_cache))

        k_lims = [c["limit"] for c in calls if c["close_sec"] == t_cur and c["path"].endswith("/klines")]
        f_lims = [c["limit"] for c in calls if c["close_sec"] == t_cur and c["path"].endswith("/fundingRate")]
        assert k_lims == [4, 4, 4]
        assert f_lims == [4, 4, 4]

        cold_http, _, cold_state = _make_exchange_http(klines, funding, bar_seconds=900, include_inflight=True)
        cold_state["now_close_sec"] = t_cur
        cold_res = asyncio.run(fetch_15m_perp_overlay(cache, spot, t_cur, http_get_json=cold_http, history_cache=PerpHistoryCache()))
        _assert_15m_parity(warm_res, cold_res)


def test_1h_cold_seed_then_incremental_refresh_exact_parity(tmp_path: Path) -> None:
    cache = _setup_1h_bundles(tmp_path)
    start_open = 1_700_006_400
    klines, funding = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=3600, n_bars=210, seed=22)
    http, calls, state = _make_exchange_http(klines, funding, bar_seconds=3600, include_inflight=True)
    warm_cache = PerpHistoryCache()

    t1 = start_open + 175 * 3600
    state["now_close_sec"] = t1
    res1 = asyncio.run(fetch_1h_perp_signals(cache, t1, symbols=MAJORS, http_get_json=http, history_cache=warm_cache))
    assert len(res1) == 3

    k_lims_t1 = [c["limit"] for c in calls if c["close_sec"] == t1 and c["path"].endswith("/klines")]
    f_lims_t1 = [c["limit"] for c in calls if c["close_sec"] == t1 and c["path"].endswith("/fundingRate")]
    assert k_lims_t1 == [168, 168, 168]
    assert f_lims_t1 == [24, 24, 24]

    for step in (1, 2):
        t_cur = t1 + step * 3600
        state["now_close_sec"] = t_cur
        warm_res = asyncio.run(fetch_1h_perp_signals(cache, t_cur, symbols=MAJORS, http_get_json=http, history_cache=warm_cache))

        k_lims = [c["limit"] for c in calls if c["close_sec"] == t_cur and c["path"].endswith("/klines")]
        f_lims = [c["limit"] for c in calls if c["close_sec"] == t_cur and c["path"].endswith("/fundingRate")]
        assert k_lims == [4, 4, 4]
        assert f_lims == [4, 4, 4]

        cold_http, _, cold_state = _make_exchange_http(klines, funding, bar_seconds=3600, include_inflight=True)
        cold_state["now_close_sec"] = t_cur
        cold_res = asyncio.run(fetch_1h_perp_signals(cache, t_cur, symbols=MAJORS, http_get_json=cold_http, history_cache=PerpHistoryCache()))
        _assert_1h_parity(warm_res, cold_res)


def test_15m_and_1h_multi_bar_gap_recovery_falls_back_to_full_seed(tmp_path: Path) -> None:
    cache_15m = _setup_15m_bundles(tmp_path)
    cache_1h = _setup_1h_bundles(tmp_path)

    # --- 15m: skip 6 bars so incremental would leave a gap -> full 120 seed in same call ---
    start_15m = 1_700_006_400
    klines_15, funding_15 = _build_full_series(MAJORS, start_open_sec=start_15m, bar_seconds=900, n_bars=180, seed=33)
    http_15, calls_15, state_15 = _make_exchange_http(klines_15, funding_15, bar_seconds=900)
    hc_15 = PerpHistoryCache()

    t0_15 = start_15m + 130 * 900
    state_15["now_close_sec"] = t0_15
    assert asyncio.run(fetch_15m_perp_overlay(cache_15m, _spot_bars_from_klines(klines_15, t0_15), t0_15, http_get_json=http_15, history_cache=hc_15)) is not None

    # Skip 6 bars
    t_gap_15 = t0_15 + 6 * 900
    state_15["now_close_sec"] = t_gap_15
    spot_gap_15 = _spot_bars_from_klines(klines_15, t_gap_15)
    warm_gap_15 = asyncio.run(fetch_15m_perp_overlay(cache_15m, spot_gap_15, t_gap_15, http_get_json=http_15, history_cache=hc_15))
    k_lims_gap = [c["limit"] for c in calls_15 if c["close_sec"] == t_gap_15 and c["path"].endswith("/klines")]
    assert k_lims_gap.count(120) == 3

    cold_http_15, _, cold_state_15 = _make_exchange_http(klines_15, funding_15, bar_seconds=900)
    cold_state_15["now_close_sec"] = t_gap_15
    cold_gap_15 = asyncio.run(fetch_15m_perp_overlay(cache_15m, spot_gap_15, t_gap_15, http_get_json=cold_http_15, history_cache=PerpHistoryCache()))
    _assert_15m_parity(warm_gap_15, cold_gap_15)

    # Next bar after recovery uses incremental limit=4 again
    t_after_15 = t_gap_15 + 900
    state_15["now_close_sec"] = t_after_15
    assert asyncio.run(fetch_15m_perp_overlay(cache_15m, _spot_bars_from_klines(klines_15, t_after_15), t_after_15, http_get_json=http_15, history_cache=hc_15)) is not None
    assert [c["limit"] for c in calls_15 if c["close_sec"] == t_after_15 and c["path"].endswith("/klines")] == [4, 4, 4]

    # --- 15m post-merge gap: 2-bar step passes pre-check, server drops middle bar on limit=4 -> immediate fallback to 120 ---
    t_mid_gap = t_after_15 + 2 * 900
    http_post, calls_post, state_post = _make_exchange_http(
        klines_15, funding_15, bar_seconds=900, drop_prev_on_inc_at=t_mid_gap
    )
    state_post["now_close_sec"] = t_mid_gap
    spot_mid = _spot_bars_from_klines(klines_15, t_mid_gap)
    healed = asyncio.run(fetch_15m_perp_overlay(cache_15m, spot_mid, t_mid_gap, http_get_json=http_post, history_cache=hc_15))
    post_k_lims = [c["limit"] for c in calls_post if c["close_sec"] == t_mid_gap and c["path"].endswith("/klines")]
    assert post_k_lims.count(4) == 3 and post_k_lims.count(120) == 3
    cold_state_15["now_close_sec"] = t_mid_gap
    cold_mid = asyncio.run(fetch_15m_perp_overlay(cache_15m, spot_mid, t_mid_gap, http_get_json=cold_http_15, history_cache=PerpHistoryCache()))
    _assert_15m_parity(healed, cold_mid)

    # --- 1h: skip 6 bars -> full 168 seed in same call ---
    start_1h = 1_700_006_400
    klines_1h, funding_1h = _build_full_series(MAJORS, start_open_sec=start_1h, bar_seconds=3600, n_bars=220, seed=44)
    http_1h, calls_1h, state_1h = _make_exchange_http(klines_1h, funding_1h, bar_seconds=3600)
    hc_1h = PerpHistoryCache()

    t0_1h = start_1h + 175 * 3600
    state_1h["now_close_sec"] = t0_1h
    assert len(asyncio.run(fetch_1h_perp_signals(cache_1h, t0_1h, symbols=MAJORS, http_get_json=http_1h, history_cache=hc_1h))) == 3

    t_gap_1h = t0_1h + 6 * 3600
    state_1h["now_close_sec"] = t_gap_1h
    warm_gap_1h = asyncio.run(fetch_1h_perp_signals(cache_1h, t_gap_1h, symbols=MAJORS, http_get_json=http_1h, history_cache=hc_1h))
    assert [c["limit"] for c in calls_1h if c["close_sec"] == t_gap_1h and c["path"].endswith("/klines")].count(168) == 3

    cold_http_1h, _, cold_state_1h = _make_exchange_http(klines_1h, funding_1h, bar_seconds=3600)
    cold_state_1h["now_close_sec"] = t_gap_1h
    cold_gap_1h = asyncio.run(fetch_1h_perp_signals(cache_1h, t_gap_1h, symbols=MAJORS, http_get_json=cold_http_1h, history_cache=PerpHistoryCache()))
    _assert_1h_parity(warm_gap_1h, cold_gap_1h)


def test_strict_causal_cutoff_and_out_of_order_replay_zero_leakage(tmp_path: Path) -> None:
    cache = _setup_15m_bundles(tmp_path)
    start_open = 1_700_006_400
    klines, funding = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=900, n_bars=180, seed=55)

    # Pick t_early just before an 8h funding boundary and t_late after an 8h funding boundary with huge future shock
    t_early = ((start_open + 130 * 900) // 28_800) * 28_800 + 28_800 - 900
    t_late = t_early + 2 * 900  # crosses the 8h funding settlement at t_early + 900!

    # Inject extreme future prices and extreme future funding after t_early
    klines_shocked = {sym: [list(r) for r in rows] for sym, rows in klines.items()}
    funding_shocked = {sym: [dict(r) for r in rows] for sym, rows in funding.items()}
    for sym in MAJORS:
        for r in klines_shocked[sym]:
            if int(r[6]) > t_early * 1000:
                r[1], r[2], r[3], r[4] = "999999.0", "1000000.0", "999998.0", "999999.0"
        for f in funding_shocked[sym]:
            if int(f["fundingTime"]) > t_early * 1000:
                f["fundingRate"] = "0.05000000"

    # Baseline cold evaluation at t_early on clean data
    clean_http, _, clean_state = _make_exchange_http(klines, funding, bar_seconds=900)
    clean_state["now_close_sec"] = t_early
    spot_early = _spot_bars_from_klines(klines, t_early)
    ref_early = asyncio.run(fetch_15m_perp_overlay(cache, spot_early, t_early, http_get_json=clean_http, history_cache=PerpHistoryCache()))
    assert ref_early is not None

    # 1. Server sends future unclosed klines + future funding rows alongside t_early -> must be ignored
    def leaky_http(url: str) -> Any:
        parsed = urllib.parse.urlsplit(url)
        qs = urllib.parse.parse_qs(parsed.query)
        sym = qs["symbol"][0]
        if parsed.path.endswith("/klines"):
            closed_early = [r for r in klines_shocked[sym] if int(r[6]) <= t_early * 1000][-119:]
            future_bars = [r for r in klines_shocked[sym] if int(r[6]) > t_early * 1000 and int(r[0]) <= t_late * 1000]
            return closed_early + future_bars
        settled_early = [r for r in funding_shocked[sym] if int(r["fundingTime"]) <= t_early * 1000][-16:]
        future_funding = [r for r in funding_shocked[sym] if t_early * 1000 < int(r["fundingTime"]) <= (t_late + 28_800) * 1000]
        return settled_early + future_funding

    hc_causal = PerpHistoryCache()
    got_early_leaky = asyncio.run(fetch_15m_perp_overlay(cache, spot_early, t_early, http_get_json=leaky_http, history_cache=hc_causal))
    _assert_15m_parity(got_early_leaky, ref_early)

    # 2. Advance cache to t_late (which legitimately caches shocked future bars + shocked funding!)
    http_late, _, state_late = _make_exchange_http(klines_shocked, funding_shocked, bar_seconds=900)
    state_late["now_close_sec"] = t_late
    spot_late = _spot_bars_from_klines(klines_shocked, t_late)
    res_late = asyncio.run(fetch_15m_perp_overlay(cache, spot_late, t_late, http_get_json=http_late, history_cache=hc_causal))
    assert res_late is not None

    # 3. Replay earlier t_early against the SAME cache that now holds t_late bars & funding -> zero leakage!
    replay_early = asyncio.run(fetch_15m_perp_overlay(cache, spot_early, t_early, http_get_json=leaky_http, history_cache=hc_causal))
    _assert_15m_parity(replay_early, ref_early)


def test_warm_incremental_retry_when_just_closed_bar_lags(tmp_path: Path) -> None:
    cache = _setup_15m_bundles(tmp_path)
    start_open = 1_700_006_400
    klines, funding = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=900, n_bars=150, seed=66)
    t1 = start_open + 130 * 900
    t2 = t1 + 900

    http, calls, state = _make_exchange_http(klines, funding, bar_seconds=900, lag_first_attempt_at=t2)
    hc = PerpHistoryCache()

    state["now_close_sec"] = t1
    assert asyncio.run(fetch_15m_perp_overlay(cache, _spot_bars_from_klines(klines, t1), t1, http_get_json=http, history_cache=hc)) is not None

    # At t2, attempt 1 lags (just-closed bar missing), attempt 2 returns it; both attempts stay incremental (limit=4)
    state["now_close_sec"] = t2
    spot2 = _spot_bars_from_klines(klines, t2)
    warm_res = asyncio.run(
        fetch_15m_perp_overlay(cache, spot2, t2, http_get_json=http, retries=2, retry_delay_sec=0.005, history_cache=hc)
    )
    t2_k_lims = [c["limit"] for c in calls if c["close_sec"] == t2 and c["path"].endswith("/klines")]
    assert t2_k_lims == [4, 4, 4, 4, 4, 4]

    cold_http, _, cold_state = _make_exchange_http(klines, funding, bar_seconds=900)
    cold_state["now_close_sec"] = t2
    cold_res = asyncio.run(fetch_15m_perp_overlay(cache, spot2, t2, http_get_json=cold_http, history_cache=PerpHistoryCache()))
    _assert_15m_parity(warm_res, cold_res)


def test_default_cache_production_path_and_mock_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.highfreq import multi_horizon_arena as arena
    from app.highfreq.stream.perp_overlay import _DEFAULT_HISTORY_CACHE

    cache = _setup_15m_bundles(tmp_path)
    start_open = 1_700_006_400
    klines, funding = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=900, n_bars=150, seed=88)
    t1 = start_open + 130 * 900
    t2 = t1 + 900

    # Custom http_get_json with history_cache=None must stay isolated (no default cache mutation)
    mock_http, mock_calls, mock_state = _make_exchange_http(klines, funding, bar_seconds=900)
    mock_state["now_close_sec"] = t1
    assert asyncio.run(fetch_15m_perp_overlay(cache, _spot_bars_from_klines(klines, t1), t1, http_get_json=mock_http)) is not None
    mock_state["now_close_sec"] = t2
    assert asyncio.run(fetch_15m_perp_overlay(cache, _spot_bars_from_klines(klines, t2), t2, http_get_json=mock_http)) is not None
    assert [c["limit"] for c in mock_calls if c["close_sec"] == t2 and c["path"].endswith("/klines")] == [120, 120, 120]

    # Production path (http_get_json=None) uses module-level default cache automatically
    prod_http, prod_calls, prod_state = _make_exchange_http(klines, funding, bar_seconds=900)
    monkeypatch.setattr(arena, "_default_http_get_json", lambda url, timeout=4.0: prod_http(url))
    _DEFAULT_HISTORY_CACHE.clear()
    try:
        prod_state["now_close_sec"] = t1
        assert asyncio.run(fetch_15m_perp_overlay(cache, _spot_bars_from_klines(klines, t1), t1)) is not None
        prod_state["now_close_sec"] = t2
        assert asyncio.run(fetch_15m_perp_overlay(cache, _spot_bars_from_klines(klines, t2), t2)) is not None
        assert [c["limit"] for c in prod_calls if c["close_sec"] == t1 and c["path"].endswith("/klines")] == [120, 120, 120]
        assert [c["limit"] for c in prod_calls if c["close_sec"] == t2 and c["path"].endswith("/klines")] == [4, 4, 4]
    finally:
        _DEFAULT_HISTORY_CACHE.clear()


def test_replay_1bar_and_240bar_exact_parity_without_dropping_1h_signals(tmp_path: Path) -> None:
    cache_15 = _setup_15m_bundles(tmp_path)
    cache_1h = _setup_1h_bundles(tmp_path)

    # --- 15m: 1-bar backward replay and 240-bar backward replay ---
    start_15 = 1_700_006_400
    klines_15, funding_15 = _build_full_series(MAJORS, start_open_sec=start_15, bar_seconds=900, n_bars=420, seed=101)
    http_15, calls_15, state_15 = _make_exchange_http(klines_15, funding_15, bar_seconds=900, include_inflight=True)
    hc_15 = PerpHistoryCache()

    t_seed_15 = start_15 + 400 * 900
    state_15["now_close_sec"] = t_seed_15
    assert asyncio.run(fetch_15m_perp_overlay(cache_15, _spot_bars_from_klines(klines_15, t_seed_15), t_seed_15, http_get_json=http_15, history_cache=hc_15)) is not None

    for offset in (1, 240):
        t_rep = t_seed_15 - offset * 900
        state_15["now_close_sec"] = t_rep
        spot_rep = _spot_bars_from_klines(klines_15, t_rep)
        got_rep = asyncio.run(fetch_15m_perp_overlay(cache_15, spot_rep, t_rep, http_get_json=http_15, history_cache=hc_15))
        cold_http, _, cold_state = _make_exchange_http(klines_15, funding_15, bar_seconds=900, include_inflight=True)
        cold_state["now_close_sec"] = t_rep
        cold_rep = asyncio.run(fetch_15m_perp_overlay(cache_15, spot_rep, t_rep, http_get_json=cold_http, history_cache=PerpHistoryCache()))
        _assert_15m_parity(got_rep, cold_rep)

    # Newer cached bars must remain intact so next forward bar still uses incremental limit=4
    t_next_15 = t_seed_15 + 900
    state_15["now_close_sec"] = t_next_15
    spot_next = _spot_bars_from_klines(klines_15, t_next_15)
    warm_next = asyncio.run(fetch_15m_perp_overlay(cache_15, spot_next, t_next_15, http_get_json=http_15, history_cache=hc_15))
    assert [c["limit"] for c in calls_15 if c["close_sec"] == t_next_15 and c["path"].endswith("/klines")] == [4, 4, 4]
    cold_http, _, cold_state = _make_exchange_http(klines_15, funding_15, bar_seconds=900, include_inflight=True)
    cold_state["now_close_sec"] = t_next_15
    _assert_15m_parity(warm_next, asyncio.run(fetch_15m_perp_overlay(cache_15, spot_next, t_next_15, http_get_json=cold_http, history_cache=PerpHistoryCache())))

    # --- 1h: 1-bar backward replay and 240-bar backward replay must never drop signals ---
    start_1h = 1_700_006_400
    klines_1h, funding_1h = _build_full_series(MAJORS, start_open_sec=start_1h, bar_seconds=3600, n_bars=460, seed=102)
    http_1h, calls_1h, state_1h = _make_exchange_http(klines_1h, funding_1h, bar_seconds=3600, include_inflight=True)
    hc_1h = PerpHistoryCache()

    t_seed_1h = start_1h + 440 * 3600
    state_1h["now_close_sec"] = t_seed_1h
    assert len(asyncio.run(fetch_1h_perp_signals(cache_1h, t_seed_1h, symbols=MAJORS, http_get_json=http_1h, history_cache=hc_1h))) == 3

    for offset in (1, 240):
        t_rep = t_seed_1h - offset * 3600
        state_1h["now_close_sec"] = t_rep
        got_rep = asyncio.run(fetch_1h_perp_signals(cache_1h, t_rep, symbols=MAJORS, http_get_json=http_1h, history_cache=hc_1h))
        cold_http, _, cold_state = _make_exchange_http(klines_1h, funding_1h, bar_seconds=3600, include_inflight=True)
        cold_state["now_close_sec"] = t_rep
        cold_rep = asyncio.run(fetch_1h_perp_signals(cache_1h, t_rep, symbols=MAJORS, http_get_json=cold_http, history_cache=PerpHistoryCache()))
        _assert_1h_parity(got_rep, cold_rep)

    # Next forward 1h bar still uses incremental limit=4
    t_next_1h = t_seed_1h + 3600
    state_1h["now_close_sec"] = t_next_1h
    warm_next_1h = asyncio.run(fetch_1h_perp_signals(cache_1h, t_next_1h, symbols=MAJORS, http_get_json=http_1h, history_cache=hc_1h))
    assert [c["limit"] for c in calls_1h if c["close_sec"] == t_next_1h and c["path"].endswith("/klines")] == [4, 4, 4]
    cold_http, _, cold_state = _make_exchange_http(klines_1h, funding_1h, bar_seconds=3600, include_inflight=True)
    cold_state["now_close_sec"] = t_next_1h
    _assert_1h_parity(warm_next_1h, asyncio.run(fetch_1h_perp_signals(cache_1h, t_next_1h, symbols=MAJORS, http_get_json=cold_http, history_cache=PerpHistoryCache())))


def test_changing_inflight_bar_availability_exact_parity_15m_and_1h(tmp_path: Path) -> None:
    cache_15 = _setup_15m_bundles(tmp_path)
    cache_1h = _setup_1h_bundles(tmp_path)
    start_open = 1_700_006_400

    # --- 15m: toggle include_inflight True -> False -> True across consecutive closes + same-bar toggle ---
    klines_15, funding_15 = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=900, n_bars=180, seed=111)
    hc_15 = PerpHistoryCache()
    t0 = start_open + 130 * 900
    for step, inflight in ((0, True), (1, False), (2, True), (2, False), (3, False)):
        t_cur = t0 + step * 900
        http, _, state = _make_exchange_http(klines_15, funding_15, bar_seconds=900, include_inflight=inflight)
        state["now_close_sec"] = t_cur
        spot = _spot_bars_from_klines(klines_15, t_cur)
        warm = asyncio.run(fetch_15m_perp_overlay(cache_15, spot, t_cur, http_get_json=http, history_cache=hc_15))
        cold_http, _, cold_state = _make_exchange_http(klines_15, funding_15, bar_seconds=900, include_inflight=inflight)
        cold_state["now_close_sec"] = t_cur
        cold = asyncio.run(fetch_15m_perp_overlay(cache_15, spot, t_cur, http_get_json=cold_http, history_cache=PerpHistoryCache()))
        _assert_15m_parity(warm, cold)

    # --- 1h: toggle include_inflight False -> True -> False across consecutive closes ---
    klines_1h, funding_1h = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=3600, n_bars=210, seed=112)
    hc_1h = PerpHistoryCache()
    t0_1h = start_open + 175 * 3600
    for step, inflight in ((0, False), (1, True), (2, False), (3, True)):
        t_cur = t0_1h + step * 3600
        http, _, state = _make_exchange_http(klines_1h, funding_1h, bar_seconds=3600, include_inflight=inflight)
        state["now_close_sec"] = t_cur
        warm = asyncio.run(fetch_1h_perp_signals(cache_1h, t_cur, symbols=MAJORS, http_get_json=http, history_cache=hc_1h))
        cold_http, _, cold_state = _make_exchange_http(klines_1h, funding_1h, bar_seconds=3600, include_inflight=inflight)
        cold_state["now_close_sec"] = t_cur
        cold = asyncio.run(fetch_1h_perp_signals(cache_1h, t_cur, symbols=MAJORS, http_get_json=cold_http, history_cache=PerpHistoryCache()))
        _assert_1h_parity(warm, cold)


def test_missing_final_bar_and_funding_error_on_incremental_triggers_same_call_cold_fallback(tmp_path: Path) -> None:
    cache_15 = _setup_15m_bundles(tmp_path)
    cache_1h = _setup_1h_bundles(tmp_path)
    start_open = 1_700_006_400

    # --- 15m: incremental limit=4 drops final closed bar, full limit=120 returns it ---
    klines_15, funding_15 = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=900, n_bars=160, seed=121)
    t1 = start_open + 130 * 900
    t2 = t1 + 900
    t3 = t2 + 900
    hc_15 = PerpHistoryCache()
    base_http, _, base_state = _make_exchange_http(klines_15, funding_15, bar_seconds=900)
    base_state["now_close_sec"] = t1
    assert asyncio.run(fetch_15m_perp_overlay(cache_15, _spot_bars_from_klines(klines_15, t1), t1, http_get_json=base_http, history_cache=hc_15)) is not None

    calls_t2: list[int] = []

    def drop_final_on_inc_15(url: str) -> Any:
        parsed = urllib.parse.urlsplit(url)
        qs = urllib.parse.parse_qs(parsed.query)
        limit = int(qs["limit"][0])
        base_state["now_close_sec"] = t2
        res = base_http(url)
        if parsed.path.endswith("/klines"):
            calls_t2.append(limit)
            if limit == 4:
                return [r for r in res if int(r[0]) != (t2 - 900) * 1000]
        return res

    spot2 = _spot_bars_from_klines(klines_15, t2)
    healed_15 = asyncio.run(fetch_15m_perp_overlay(cache_15, spot2, t2, http_get_json=drop_final_on_inc_15, retries=0, history_cache=hc_15))
    assert calls_t2.count(4) == 3 and calls_t2.count(120) == 3
    cold_http, _, cold_state = _make_exchange_http(klines_15, funding_15, bar_seconds=900)
    cold_state["now_close_sec"] = t2
    _assert_15m_parity(healed_15, asyncio.run(fetch_15m_perp_overlay(cache_15, spot2, t2, http_get_json=cold_http, history_cache=PerpHistoryCache())))

    # --- 15m: incremental fundingRate errors on limit=4 -> same-call full cold fallback ---
    calls_t3: list[tuple[str, int]] = []

    def funding_error_on_inc(url: str) -> Any:
        parsed = urllib.parse.urlsplit(url)
        qs = urllib.parse.parse_qs(parsed.query)
        limit = int(qs["limit"][0])
        calls_t3.append((parsed.path, limit))
        if parsed.path.endswith("/fundingRate") and limit == 4:
            raise RuntimeError("transient funding error")
        base_state["now_close_sec"] = t3
        return base_http(url)

    spot3 = _spot_bars_from_klines(klines_15, t3)
    healed_f = asyncio.run(fetch_15m_perp_overlay(cache_15, spot3, t3, http_get_json=funding_error_on_inc, retries=0, history_cache=hc_15))
    assert [lim for path, lim in calls_t3 if path.endswith("/klines")].count(120) == 3
    cold_state["now_close_sec"] = t3
    _assert_15m_parity(healed_f, asyncio.run(fetch_15m_perp_overlay(cache_15, spot3, t3, http_get_json=cold_http, history_cache=PerpHistoryCache())))

    # --- 1h: incremental limit=4 drops final closed bar with retries=1 -> same-call full limit=168 fallback ---
    klines_1h, funding_1h = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=3600, n_bars=210, seed=122)
    t1_1h = start_open + 175 * 3600
    t2_1h = t1_1h + 3600
    hc_1h = PerpHistoryCache()
    base_1h, _, state_1h = _make_exchange_http(klines_1h, funding_1h, bar_seconds=3600)
    state_1h["now_close_sec"] = t1_1h
    assert len(asyncio.run(fetch_1h_perp_signals(cache_1h, t1_1h, symbols=MAJORS, http_get_json=base_1h, history_cache=hc_1h))) == 3

    calls_1h: list[int] = []

    def drop_final_on_inc_1h(url: str) -> Any:
        parsed = urllib.parse.urlsplit(url)
        qs = urllib.parse.parse_qs(parsed.query)
        limit = int(qs["limit"][0])
        state_1h["now_close_sec"] = t2_1h
        res = base_1h(url)
        if parsed.path.endswith("/klines"):
            calls_1h.append(limit)
            if limit == 4:
                return [r for r in res if int(r[0]) != (t2_1h - 3600) * 1000]
        return res

    healed_1h = asyncio.run(fetch_1h_perp_signals(cache_1h, t2_1h, symbols=MAJORS, http_get_json=drop_final_on_inc_1h, retries=1, retry_delay_sec=0.005, history_cache=hc_1h))
    assert calls_1h.count(4) >= 3 and calls_1h.count(168) == 3
    cold_1h, _, cold_state_1h = _make_exchange_http(klines_1h, funding_1h, bar_seconds=3600)
    cold_state_1h["now_close_sec"] = t2_1h
    _assert_1h_parity(healed_1h, asyncio.run(fetch_1h_perp_signals(cache_1h, t2_1h, symbols=MAJORS, http_get_json=cold_1h, history_cache=PerpHistoryCache())))


def test_precached_final_bar_omitted_by_rest_escalates_and_matches_cold_15m_and_1h(tmp_path: Path) -> None:
    cache_15 = _setup_15m_bundles(tmp_path)
    cache_1h = _setup_1h_bundles(tmp_path)
    start_open = 1_700_006_400

    # --- 15m: seed T -> T+1 -> T+2 (normal forward uses limit=4), then replay T with REST omitting T's final bar ---
    klines_15, funding_15 = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=900, n_bars=180, seed=131)
    http_15, calls_15, state_15 = _make_exchange_http(klines_15, funding_15, bar_seconds=900, include_inflight=False)
    hc_15 = PerpHistoryCache()
    t0_15 = start_open + 130 * 900
    for step in (0, 1, 2):
        t_cur = t0_15 + step * 900
        state_15["now_close_sec"] = t_cur
        assert asyncio.run(fetch_15m_perp_overlay(cache_15, _spot_bars_from_klines(klines_15, t_cur), t_cur, http_get_json=http_15, history_cache=hc_15)) is not None
    assert [c["limit"] for c in calls_15 if c["close_sec"] == t0_15 + 900 and c["path"].endswith("/klines")] == [4, 4, 4]
    assert [c["limit"] for c in calls_15 if c["close_sec"] == t0_15 + 2 * 900 and c["path"].endswith("/klines")] == [4, 4, 4]

    omit_calls_15: list[tuple[str, int]] = []

    def rest_preceding_t0_15(url: str) -> Any:
        parsed = urllib.parse.urlsplit(url)
        qs = urllib.parse.parse_qs(parsed.query)
        sym, limit = qs["symbol"][0], int(qs["limit"][0])
        omit_calls_15.append((parsed.path, limit))
        if parsed.path.endswith("/klines"):
            # Only bars strictly preceding t0_15 - 900 (omits last_open_sec!)
            return [r for r in klines_15[sym] if int(r[0]) < (t0_15 - 900) * 1000][-limit:]
        return [r for r in funding_15[sym] if int(r["fundingTime"]) <= t0_15 * 1000][-limit:]

    spot_t0 = _spot_bars_from_klines(klines_15, t0_15)
    warm_15 = asyncio.run(fetch_15m_perp_overlay(cache_15, spot_t0, t0_15, http_get_json=rest_preceding_t0_15, retries=1, retry_delay_sec=0.005, history_cache=hc_15))
    assert [lim for path, lim in omit_calls_15 if path.endswith("/klines")].count(120) == 3
    assert [lim for path, lim in omit_calls_15 if path.endswith("/fundingRate")].count(16) == 3
    cold_15 = asyncio.run(fetch_15m_perp_overlay(cache_15, spot_t0, t0_15, http_get_json=rest_preceding_t0_15, retries=0, history_cache=PerpHistoryCache()))
    assert warm_15 is None and cold_15 is None

    # --- 1h: seed T -> T+1 -> T+2 (normal forward uses limit=4), then replay T with REST omitting T's final bar ---
    klines_1h, funding_1h = _build_full_series(MAJORS, start_open_sec=start_open, bar_seconds=3600, n_bars=220, seed=132)
    http_1h, calls_1h, state_1h = _make_exchange_http(klines_1h, funding_1h, bar_seconds=3600, include_inflight=False)
    hc_1h = PerpHistoryCache()
    t0_1h = start_open + 175 * 3600
    for step in (0, 1, 2):
        t_cur = t0_1h + step * 3600
        state_1h["now_close_sec"] = t_cur
        assert len(asyncio.run(fetch_1h_perp_signals(cache_1h, t_cur, symbols=MAJORS, http_get_json=http_1h, history_cache=hc_1h))) == 3
    assert [c["limit"] for c in calls_1h if c["close_sec"] == t0_1h + 3600 and c["path"].endswith("/klines")] == [4, 4, 4]
    assert [c["limit"] for c in calls_1h if c["close_sec"] == t0_1h + 2 * 3600 and c["path"].endswith("/klines")] == [4, 4, 4]

    omit_calls_1h: list[tuple[str, int]] = []

    def rest_preceding_t0_1h(url: str) -> Any:
        parsed = urllib.parse.urlsplit(url)
        qs = urllib.parse.parse_qs(parsed.query)
        sym, limit = qs["symbol"][0], int(qs["limit"][0])
        omit_calls_1h.append((parsed.path, limit))
        if parsed.path.endswith("/klines"):
            return [r for r in klines_1h[sym] if int(r[0]) < (t0_1h - 3600) * 1000][-limit:]
        return [r for r in funding_1h[sym] if int(r["fundingTime"]) <= t0_1h * 1000][-limit:]

    warm_1h = asyncio.run(fetch_1h_perp_signals(cache_1h, t0_1h, symbols=MAJORS, http_get_json=rest_preceding_t0_1h, retries=1, retry_delay_sec=0.005, history_cache=hc_1h))
    assert [lim for path, lim in omit_calls_1h if path.endswith("/klines")].count(168) == 3
    assert [lim for path, lim in omit_calls_1h if path.endswith("/fundingRate")].count(24) == 3
    cold_1h = asyncio.run(fetch_1h_perp_signals(cache_1h, t0_1h, symbols=MAJORS, http_get_json=rest_preceding_t0_1h, retries=0, history_cache=PerpHistoryCache()))
    assert warm_1h == [] and cold_1h == []
