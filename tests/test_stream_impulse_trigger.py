"""Tests for strictly causal O(1) sub-bar microstructure ImpulseDetector."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from app.highfreq.stream.impulse_trigger import ImpulseDetector, ImpulseEvent


def _sec_row(
    ts_sec: int,
    *,
    symbol: str = "BTCUSDT",
    microprice: float = 50_000.0,
    ofi: float = 0.0,
    depth_imb: float = 0.0,
    spread_bps: float = 1.2,
    trade_imb: float = 0.0,
    n_updates: int = 12,
) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "ts_sec": ts_sec,
        "microprice": microprice,
        "ofi": ofi,
        "depth_imb": depth_imb,
        "spread_bps": spread_bps,
        "trade_imb": trade_imb,
        "n_updates": n_updates,
    }


def _baseline_rows(
    n_seconds: int,
    *,
    start_ts: int = 1_700_000_000,
    symbol: str = "BTCUSDT",
    seed: int = 17,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    px = 50_000.0
    rows: list[dict[str, Any]] = []
    for i in range(n_seconds):
        px = max(100.0, px + float(rng.normal(0.0, 2.0)))
        rows.append(
            _sec_row(
                start_ts + i,
                symbol=symbol,
                microprice=px,
                ofi=float(rng.normal(0.0, 1.0)),
                depth_imb=float(rng.uniform(-0.3, 0.3)),
                spread_bps=float(rng.uniform(0.5, 2.5)),
                trade_imb=float(rng.normal(0.0, 1.0)),
                n_updates=int(rng.integers(5, 40)),
            )
        )
    return rows


def test_warmup_and_strictly_causal_prior_zscore() -> None:
    det = ImpulseDetector()
    # 47 seconds -> below min_coverage_sec (48), never triggers
    # 48..77 seconds -> 30 valid 60s sums enter prior_history (indices 47..76), never triggers
    rows = _baseline_rows(77, start_ts=1_700_000_000, seed=101)
    for row in rows:
        assert det.on_second(row) is None

    # Compute the exact 30 strictly prior 60s sums (covering windows ending at indices 47..76)
    prior_ofi = [sum(r["ofi"] for r in rows[max(0, end - 59) : end + 1]) for end in range(47, 77)]
    prior_trd = [sum(r["trade_imb"] for r in rows[max(0, end - 59) : end + 1]) for end in range(47, 77)]
    assert len(prior_ofi) == 30

    # 78th second (index 77, ts = start + 77): inject strong positive agreeing impulse
    spike = _sec_row(
        1_700_000_000 + 77,
        microprice=50_250.0,
        ofi=80.0,
        depth_imb=0.75,
        spread_bps=2.0,
        trade_imb=60.0,
        n_updates=95,
    )
    ev = det.on_second(spike)
    assert isinstance(ev, ImpulseEvent)
    assert ev.symbol == "BTCUSDT"
    assert ev.ts_sec == spike["ts_sec"]
    assert ev.direction == 1
    assert ev.microprice == pytest.approx(50_250.0)
    assert ev.spread_bps == pytest.approx(2.0)

    # Verify exact causal z-scores computed ONLY from the 30 strictly prior sums (excluding spike!)
    window_rows = rows[78 - 60 :] + [spike]
    assert len(window_rows) == 60
    cur_ofi = sum(r["ofi"] for r in window_rows)
    cur_trd = sum(r["trade_imb"] for r in window_rows)
    exp_ofi_z = (cur_ofi - float(np.mean(prior_ofi))) / float(np.std(prior_ofi, ddof=1))
    exp_trd_z = (cur_trd - float(np.mean(prior_trd))) / float(np.std(prior_trd, ddof=1))
    assert ev.ofi_z == pytest.approx(exp_ofi_z, rel=1e-10, abs=1e-10)
    assert ev.trade_z == pytest.approx(exp_trd_z, rel=1e-10, abs=1e-10)
    assert ev.ofi_z >= 3.0 and ev.trade_z > 0.0
    assert ev.composite_z > 0.0

    # Verify synthetic ClosedBar window_bars_equiv matches brute-force aggregation bit-for-bit
    wb = ev.window_bars_equiv
    assert wb["bucket_sec"] == spike["ts_sec"] - 59
    assert wb["n_sec"] == 60
    assert wb["microprice_open"] == pytest.approx(window_rows[0]["microprice"])
    assert wb["microprice_high"] == pytest.approx(max(r["microprice"] for r in window_rows))
    assert wb["microprice_low"] == pytest.approx(min(r["microprice"] for r in window_rows))
    assert wb["microprice_close"] == pytest.approx(window_rows[-1]["microprice"])
    assert wb["ofi_sum"] == pytest.approx(cur_ofi)
    assert wb["ofi_mean"] == pytest.approx(cur_ofi / 60.0)
    assert wb["depth_imb_last"] == pytest.approx(window_rows[-1]["depth_imb"])
    assert wb["depth_imb_mean"] == pytest.approx(sum(r["depth_imb"] for r in window_rows) / 60.0)
    assert wb["trade_imb_sum"] == pytest.approx(cur_trd)
    assert wb["trade_imb_abs_sum"] == pytest.approx(sum(abs(r["trade_imb"]) for r in window_rows))
    assert wb["spread_bps_mean"] == pytest.approx(sum(r["spread_bps"] for r in window_rows) / 60.0)
    assert wb["n_updates_sum"] == sum(r["n_updates"] for r in window_rows)


def test_negative_impulse_and_spoof_opposite_tape_suppression() -> None:
    # Case 1: Spoofed positive OFI against negative trade tape -> MUST NOT trigger
    det_spoof = ImpulseDetector()
    for row in _baseline_rows(90, start_ts=1_700_000_000, seed=202):
        det_spoof.on_second(row)
    spoof_row = _sec_row(1_700_000_090, ofi=120.0, trade_imb=-120.0)
    assert det_spoof.on_second(spoof_row) is None

    # Opposite spoof: negative OFI against positive trade tape -> MUST NOT trigger
    det_spoof2 = ImpulseDetector()
    for row in _baseline_rows(90, start_ts=1_700_000_000, seed=202):
        det_spoof2.on_second(row)
    assert det_spoof2.on_second(_sec_row(1_700_000_090, ofi=-120.0, trade_imb=120.0)) is None

    # Case 2: Agreeing negative impulse (negative OFI + negative trade_imb) -> triggers direction = -1
    det_neg = ImpulseDetector()
    for row in _baseline_rows(90, start_ts=1_700_000_000, seed=202):
        det_neg.on_second(row)
    ev = det_neg.on_second(_sec_row(1_700_000_090, ofi=-120.0, trade_imb=-90.0))
    assert ev is not None
    assert ev.direction == -1
    assert ev.ofi_z <= -3.0 and ev.trade_z < 0.0 and ev.composite_z < 0.0


def test_cooldown_and_spread_guards() -> None:
    det = ImpulseDetector(cooldown_sec=15, max_spread_bps=15.0)
    for row in _baseline_rows(90, start_ts=1_700_000_000, seed=303):
        det.on_second(row)

    # Wide spread (> 15.0 bps) suppresses impulse
    assert det.on_second(_sec_row(1_700_000_090, ofi=120.0, trade_imb=120.0, spread_bps=15.1)) is None

    # Normal spread triggers at ts = 91
    ev1 = det.on_second(_sec_row(1_700_000_091, ofi=120.0, trade_imb=120.0, spread_bps=15.0))
    assert ev1 is not None and ev1.direction == 1

    # Seconds 92..105 (delta 1..14 < cooldown 15) MUST be suppressed even on extreme spikes
    for offset in range(1, 15):
        assert det.on_second(_sec_row(1_700_000_091 + offset, ofi=250.0, trade_imb=250.0, spread_bps=1.0)) is None

    # Second 106 (delta == 15 >= cooldown) triggers again!
    ev2 = det.on_second(_sec_row(1_700_000_091 + 15, ofi=2500.0, trade_imb=2500.0, spread_bps=1.0))
    assert ev2 is not None and ev2.ts_sec == 1_700_000_106


def test_data_quality_rejection_out_of_order_and_zero_variance() -> None:
    det = ImpulseDetector()
    for row in _baseline_rows(90, start_ts=1_700_000_000, seed=404):
        det.on_second(row)

    # Out-of-order / duplicate ts_sec rejected
    assert det.on_second(_sec_row(1_700_000_089, ofi=500.0, trade_imb=500.0)) is None
    assert det.on_second(_sec_row(1_700_000_080, ofi=500.0, trade_imb=500.0)) is None

    # Unknown symbol, invalid fields, non-finite values, bools rejected without advancing last_ts_sec
    bad_rows: list[Any] = [
        "not-a-dict",
        _sec_row(1_700_000_090, symbol="SOLUSDT", ofi=500.0, trade_imb=500.0),
        _sec_row(1_700_000_090, microprice=0.0, ofi=500.0, trade_imb=500.0),
        _sec_row(1_700_000_090, microprice=-1.0, ofi=500.0, trade_imb=500.0),
        _sec_row(1_700_000_090, n_updates=0, ofi=500.0, trade_imb=500.0),
        _sec_row(1_700_000_090, n_updates=-5, ofi=500.0, trade_imb=500.0),
        _sec_row(1_700_000_090, spread_bps=-0.1, ofi=500.0, trade_imb=500.0),
        _sec_row(1_700_000_090, ofi=float("nan"), trade_imb=500.0),
        _sec_row(1_700_000_090, ofi=500.0, trade_imb=float("inf")),
        _sec_row(1_700_000_090, depth_imb=float("-inf"), ofi=500.0, trade_imb=500.0),
        {**_sec_row(1_700_000_090, ofi=500.0, trade_imb=500.0), "ts_sec": True},
        {**_sec_row(1_700_000_090, ofi=500.0, trade_imb=500.0), "n_updates": True},
        {"symbol": "BTCUSDT", "ts_sec": 1_700_000_090},
    ]
    for bad in bad_rows:
        assert det.on_second(bad) is None

    # Valid row at 1_700_000_090 still works because rejected rows did NOT mutate last_ts_sec!
    ev = det.on_second(_sec_row(1_700_000_090, ofi=500.0, trade_imb=500.0))
    assert ev is not None and ev.ts_sec == 1_700_000_090

    # Constant zero prior (std == 0 < 1e-9) -> cleanly returns None without ZeroDivisionError
    det_flat = ImpulseDetector()
    for i in range(90):
        assert det_flat.on_second(_sec_row(1_700_000_000 + i, ofi=0.0, trade_imb=0.0)) is None
    assert det_flat.on_second(_sec_row(1_700_000_090, ofi=500.0, trade_imb=500.0)) is None

    # Constant non-zero prior after warmup sums are evicted (all 30 prior sums == 60.0, std == 0)
    det_flat_evict = ImpulseDetector(max_history=30)
    for i in range(95):
        det_flat_evict.on_second(_sec_row(1_700_000_000 + i, ofi=1.0, trade_imb=1.0))
    assert det_flat_evict.on_second(_sec_row(1_700_000_095, ofi=500.0, trade_imb=500.0)) is None


def test_window_eviction_gap_coverage_and_multi_symbol_isolation() -> None:
    det = ImpulseDetector(window_sec=60, min_coverage_sec=48, cooldown_sec=15)
    btc_base = _baseline_rows(90, start_ts=1_700_000_000, symbol="BTCUSDT", seed=505)
    eth_base = _baseline_rows(90, start_ts=1_700_000_000, symbol="ETHUSDT", seed=606)
    for b, e in zip(btc_base, eth_base):
        det.on_second(b)
        det.on_second(e)

    # Gap of 20 seconds on BTCUSDT -> only 41 seconds remain in [ts - 59, ts] (< 48) -> suppressed!
    ts_after_gap = 1_700_000_089 + 20
    assert det.on_second(_sec_row(ts_after_gap, symbol="BTCUSDT", ofi=500.0, trade_imb=500.0)) is None

    # ETHUSDT had NO gap -> triggers independently on ts = 90!
    ev_eth = det.on_second(_sec_row(1_700_000_090, symbol="ETHUSDT", ofi=500.0, trade_imb=500.0))
    assert ev_eth is not None and ev_eth.symbol == "ETHUSDT"

    # Refill BTCUSDT across the 19s gap until [109..156] reaches 48/60 coverage -> now eligible again
    for ts in range(ts_after_gap + 1, ts_after_gap + 47):
        assert det.on_second(_sec_row(ts, symbol="BTCUSDT", ofi=0.0, trade_imb=0.0)) is None
    ev_btc = det.on_second(_sec_row(ts_after_gap + 47, symbol="BTCUSDT", ofi=1500.0, trade_imb=1500.0))
    assert ev_btc is not None
    assert ev_btc.window_bars_equiv["n_sec"] == 48


def test_long_run_o1_rolling_moments_match_numpy_after_evictions() -> None:
    det = ImpulseDetector(max_history=120, cooldown_sec=0)
    rows = _baseline_rows(300, start_ts=1_700_000_000, seed=707)
    for row in rows:
        det.on_second(row)

    # Inject spike at index 300; compare z-scores against exact numpy stats over last 120 prior 60s sums
    prior_ofi = [sum(r["ofi"] for r in rows[end - 59 : end + 1]) for end in range(300 - 120, 300)]
    prior_trd = [sum(r["trade_imb"] for r in rows[end - 59 : end + 1]) for end in range(300 - 120, 300)]
    spike = _sec_row(1_700_000_300, ofi=200.0, trade_imb=180.0, microprice=51_000.0)
    ev = det.on_second(spike)
    assert ev is not None
    win = rows[300 - 59 :] + [spike]
    exp_ofi_z = (sum(r["ofi"] for r in win) - float(np.mean(prior_ofi))) / float(np.std(prior_ofi, ddof=1))
    exp_trd_z = (sum(r["trade_imb"] for r in win) - float(np.mean(prior_trd))) / float(np.std(prior_trd, ddof=1))
    assert math.isclose(ev.ofi_z, exp_ofi_z, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(ev.trade_z, exp_trd_z, rel_tol=1e-9, abs_tol=1e-9)


@pytest.mark.parametrize("min_history", [0, 2, 29, True, False, 30.0])
def test_min_history_requires_at_least_30_prior_windows(min_history: Any) -> None:
    with pytest.raises(ValueError, match="^min_history must be an integer >= 30$"):
        ImpulseDetector(min_history=min_history)


@pytest.mark.parametrize("kwargs", [
    {"window_sec": 0},
    {"window_sec": True, "min_coverage_sec": 1},
    {"window_sec": 60.0},
    {"min_coverage_sec": 0},
    {"min_coverage_sec": 61},
    {"min_coverage_sec": True},
    {"min_coverage_sec": 48.0},
    {"cooldown_sec": -1},
    {"cooldown_sec": False},
    {"cooldown_sec": 1.5},
    {"z_threshold": 0.0},
    {"z_threshold": float("nan")},
    {"z_threshold": True},
    {"max_spread_bps": 0.0},
    {"max_spread_bps": -1.0},
    {"max_spread_bps": float("inf")},
    {"max_spread_bps": True},
    {"max_history": 29},
    {"max_history": True},
    {"max_history": 30.5},
])
def test_invalid_detector_configuration(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ImpulseDetector(**kwargs)


@pytest.mark.parametrize("min_history", [2, 30, 35])
def test_impulse_waits_for_strictly_prior_eligible_windows(min_history: int) -> None:
    det = ImpulseDetector()
    # The runtime floor must hold even if a caller lowers the public setting.
    det.min_history = min_history
    start = 1_700_000_000
    required = max(30, min_history)
    first_eligible = det.min_coverage_sec - 1
    for i in range(first_eligible + required):
        # The last warmup spike has only required - 1 prior eligible sums.
        value = 500.0 if i == first_eligible + required - 1 else float(i % 5 - 2)
        assert det.on_second(_sec_row(start + i, ofi=value, trade_imb=value)) is None
    ev = det.on_second(_sec_row(start + first_eligible + required, ofi=10_000.0, trade_imb=10_000.0))
    assert ev is not None and ev.direction == 1
