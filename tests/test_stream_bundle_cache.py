from __future__ import annotations

import asyncio
import hashlib
import json
import os
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier

from app.highfreq import multi_horizon_arena as arena
from app.highfreq.feature_pipeline_hybrid import (
    HYBRID_BASE_COLUMNS,
    _peer_columns,
    build_hybrid_microstructure_features,
)
from app.highfreq.portable_ml_bundle import PortableHFTBundle, aggregate_seconds_to_closed_bars
from app.highfreq.portable_perp_bundle import PERP_INTRADAY_FEATURES, PortablePerpMLBundle
from app.highfreq.stream.bundle_cache import BundleCache
from app.highfreq.stream.perp_overlay import fetch_15m_perp_overlay, fetch_1h_perp_signals

MAJORS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "BNBUSDT")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hft_feature_cols(symbol: str) -> list[str]:
    cols = list(HYBRID_BASE_COLUMNS)
    for peer in sorted(s for s in MAJORS if s != symbol):
        cols.extend(_peer_columns(peer))
    return cols


def _write_hft_bundle(
    root: Path,
    symbol: str,
    bar_minutes: int,
    *,
    version: str = "v1",
    seed: int = 42,
    bias: float = 0.0,
) -> Path:
    rng = np.random.default_rng(seed)
    fcols = _hft_feature_cols(symbol)
    n_feat = len(fcols)
    x_tr = rng.normal(size=(48, n_feat))
    y_tr = (x_tr[:, 0] + 0.5 * x_tr[:, 1] > 0.0).astype(int)

    cb = CatBoostClassifier(iterations=3, depth=3, learning_rate=0.25, random_seed=seed, verbose=0)
    cb.fit(x_tr, y_tr, verbose=False)

    slot = f"{symbol}_{bar_minutes}m"
    bdir = root / slot / version
    bdir.mkdir(parents=True, exist_ok=True)
    cbm_fp = bdir / "model.cbm"
    cb.save_model(str(cbm_fp))

    spec = {
        "schema": "neucast.portable_hft_bundle.v1",
        "symbol": symbol,
        "bar_minutes": bar_minutes,
        "bundle_version": version,
        "feature_columns": fcols,
        "scaler_mean": [float(v) for v in rng.normal(0.0, 0.2, size=n_feat)],
        "scaler_std": [float(v) for v in rng.uniform(0.5, 2.0, size=n_feat)],
        "logreg_coef": [float(v) for v in rng.normal(0.0, 0.25, size=n_feat)],
        "logreg_intercept": float(bias),
        "blend_w_cb": 0.45,
        "isotonic_x": [0.0, 0.35, 0.65, 1.0],
        "isotonic_y": [0.15, 0.42, 0.58, 0.85],
        "mean_abs_move_bps": 14.5 + bar_minutes,
        "conformal_q05_bps": -22.0,
        "conformal_q95_bps": 22.0,
        "hysteresis_enter": 0.54,
        "hysteresis_exit": 0.50,
        "ref_quantiles_101": {col: list(np.linspace(-2.0, 2.0, 101)) for col in fcols},
    }
    spec_fp = bdir / "bundle.json"
    spec_fp.write_text(json.dumps(spec), encoding="utf-8")

    manifest = {
        "schema": "neucast.portable_hft_manifest.v1",
        "symbol": symbol,
        "bar_minutes": bar_minutes,
        "bundle_version": version,
        "files": {
            "model_cbm_sha256": _sha256(cbm_fp.read_bytes()),
            "bundle_json_sha256": _sha256(spec_fp.read_bytes()),
        },
        "metrics": {},
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ptr = {"slot": slot, "active_version": version, "bundle_relpath": f"{slot}/{version}"}
    (root / slot / ".active.json").write_text(json.dumps(ptr), encoding="utf-8")
    return bdir


def _write_perp_bundle(
    root: Path,
    slot: str,
    *,
    bar_seconds: int,
    symbols: list[str],
    version: str = "v1",
    seed: int = 101,
    bias: float = 0.05,
) -> Path:
    rng = np.random.default_rng(seed)
    fcols = list(PERP_INTRADAY_FEATURES)
    n_feat = len(fcols)
    x_tr = rng.normal(size=(48, n_feat))
    y_tr = (x_tr[:, 0] - 0.4 * x_tr[:, 2] > 0.0).astype(int)

    cb = CatBoostClassifier(iterations=3, depth=3, learning_rate=0.25, random_seed=seed, verbose=0)
    cb.fit(x_tr, y_tr, verbose=False)

    bdir = root / slot / version
    bdir.mkdir(parents=True, exist_ok=True)
    cbm_fp = bdir / "model.cbm"
    cb.save_model(str(cbm_fp))

    spec = {
        "schema": "neucast.portable_perp_intraday_bundle.v1",
        "slot": slot,
        "horizon_label": "15m" if bar_seconds == 900 else "1h",
        "bar_seconds": bar_seconds,
        "symbols": symbols,
        "bundle_version": version,
        "feature_columns": fcols,
        "scaler_mean": [float(v) for v in rng.normal(0.0, 0.15, size=n_feat)],
        "scaler_std": [float(v) for v in rng.uniform(0.6, 1.8, size=n_feat)],
        "logreg_coef": [float(v) for v in rng.normal(0.0, 0.22, size=n_feat)],
        "logreg_intercept": float(bias),
        "blend_w_cb": 0.50,
        "isotonic_x": [0.0, 0.30, 0.70, 1.0],
        "isotonic_y": [0.12, 0.44, 0.57, 0.88],
        "mean_abs_move_pct": 0.32 if bar_seconds == 900 else 0.68,
        "hysteresis_enter": 0.535,
        "hysteresis_exit": 0.51,
    }
    spec_fp = bdir / "bundle.json"
    spec_fp.write_text(json.dumps(spec), encoding="utf-8")

    manifest = {
        "schema": "neucast.portable_perp_intraday_manifest.v1",
        "slot": slot,
        "horizon_label": spec["horizon_label"],
        "bundle_version": version,
        "files": {
            "model_cbm_sha256": _sha256(cbm_fp.read_bytes()),
            "bundle_json_sha256": _sha256(spec_fp.read_bytes()),
        },
        "metrics": {},
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ptr = {"slot": slot, "active_version": version, "bundle_relpath": f"{slot}/{version}"}
    (root / slot / ".active.json").write_text(json.dumps(ptr), encoding="utf-8")
    return bdir


def _build_synthetic_25h_1s(t0: int, n_sec: int, *, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = np.arange(t0, t0 + n_sec, dtype=np.int64)
    frames: list[pd.DataFrame] = []
    base_prices = {"BTCUSDT": 50_000.0, "ETHUSDT": 3_000.0, "BNBUSDT": 420.0}
    for idx, sym in enumerate(MAJORS):
        steps = rng.normal(0.000002 * (idx + 1), 0.00012, size=n_sec)
        # Inject an occasional burst near the tail on ETHUSDT to exercise toxicity scoring
        if sym == "ETHUSDT":
            steps[-55:-5] *= 4.0
        px = base_prices[sym] * np.exp(np.cumsum(steps))
        ofi = rng.normal(0.15 * (1 - idx), 2.0, size=n_sec)
        if sym == "ETHUSDT":
            ofi[-55:-5] *= 6.0
        spread = np.clip(0.35 + rng.exponential(0.15, size=n_sec), 0.1, 15.0)
        depth_imb = np.clip(rng.normal(0.05, 0.35, size=n_sec), -0.99, 0.99)
        trade_imb = rng.normal(0.0, 1.4, size=n_sec)
        n_upd = rng.integers(3, 18, size=n_sec)
        frames.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "ts_sec": ts,
                    "microprice": px,
                    "ofi": ofi,
                    "depth_imb": depth_imb,
                    "spread_bps": spread,
                    "trade_imb": trade_imb,
                    "n_updates": n_upd,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _build_mock_klines_and_funding(
    symbols: tuple[str, ...],
    *,
    close_sec: int,
    bar_seconds: int,
    n_closed: int,
    n_funding: int,
    seed: int = 99,
) -> tuple[dict[str, list[list[Any]]], dict[str, list[dict[str, Any]]]]:
    rng = np.random.default_rng(seed)
    last_open_sec = close_sec - bar_seconds
    start_open_sec = last_open_sec - (n_closed - 1) * bar_seconds
    klines_by_sym: dict[str, list[list[Any]]] = {}
    funding_by_sym: dict[str, list[dict[str, Any]]] = {}

    for idx, sym in enumerate(symbols):
        px = 50_000.0 / (idx + 1.0)
        rows: list[list[Any]] = []
        # Include n_closed closed bars plus 1 in-flight unclosed bar at open_sec == close_sec
        for k in range(n_closed + 1):
            osec = start_open_sec + k * bar_seconds
            ret = float(rng.normal(0.0003, 0.0045))
            op = px
            cl = max(1.0, op * (1.0 + ret))
            hi = max(op, cl) * (1.0 + float(rng.uniform(0.0004, 0.0035)))
            lo = min(op, cl) * (1.0 - float(rng.uniform(0.0004, 0.0035)))
            vol = float(rng.uniform(120.0, 2400.0))
            qvol = vol * 0.5 * (op + cl)
            ntrades = int(rng.integers(200, 5000))
            tbuy = vol * float(rng.uniform(0.32, 0.68))
            px = cl
            open_ms = osec * 1000
            close_ms = (osec + bar_seconds) * 1000 - 1
            rows.append(
                [
                    open_ms,
                    f"{op:.6f}",
                    f"{hi:.6f}",
                    f"{lo:.6f}",
                    f"{cl:.6f}",
                    f"{vol:.4f}",
                    close_ms,
                    f"{qvol:.4f}",
                    ntrades,
                    f"{tbuy:.4f}",
                    "0",
                    "0",
                ]
            )
        klines_by_sym[sym] = rows

        f_rows: list[dict[str, Any]] = []
        latest_f_sec = (close_sec // 28_800) * 28_800
        for fk in range(n_funding):
            f_sec = latest_f_sec - (n_funding - 1 - fk) * 28_800
            f_rows.append(
                {
                    "symbol": sym,
                    "fundingTime": f_sec * 1000,
                    "fundingRate": f"{float(rng.normal(0.0001, 0.00025)):.8f}",
                }
            )
        # Add one future funding row past cutoff_ms to verify causal filtering
        f_rows.append(
            {
                "symbol": sym,
                "fundingTime": (close_sec + 28_800) * 1000,
                "fundingRate": "0.00990000",
            }
        )
        funding_by_sym[sym] = f_rows
    return klines_by_sym, funding_by_sym


def _with_rust_vectors(event: dict[str, Any]) -> dict[str, Any]:
    frames = {}
    for symbol, bars in event["bars"].items():
        frame = pd.DataFrame(bars)
        frames[symbol] = frame.assign(minute=pd.to_datetime(frame["bucket_sec"], unit="s", utc=True))
    features = {
        symbol: build_hybrid_microstructure_features(
            frame, peer_bars={s: f for s, f in frames.items() if s != symbol}
        ).iloc[-1].tolist()
        for symbol, frame in frames.items()
    }
    return dict(event, features=features, feature_schema=1, feature_ns=10)


def test_exact_mathematical_parity_hft_1m_5m_15m(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hft_root = tmp_path / "hft_weights"
    perp_root = tmp_path / "perp_weights"

    biases = {
        ("BTCUSDT", 1): 0.45,
        ("ETHUSDT", 1): -0.40,
        ("BNBUSDT", 1): 0.05,
        ("BTCUSDT", 5): -0.35,
        ("ETHUSDT", 5): 0.50,
        ("BNBUSDT", 5): -0.10,
        ("BTCUSDT", 15): 0.55,
        ("ETHUSDT", 15): -0.50,
        ("BNBUSDT", 15): 0.15,
    }
    for s_idx, sym in enumerate(MAJORS):
        for bm in (1, 5, 15):
            _write_hft_bundle(
                hft_root,
                sym,
                bm,
                seed=20 + s_idx * 10 + bm,
                bias=biases[(sym, bm)],
            )
        _write_perp_bundle(
            perp_root,
            f"{sym}_PERP_15m",
            bar_seconds=900,
            symbols=[sym],
            seed=80 + s_idx,
            bias=0.35 if sym == "BTCUSDT" else (-0.35 if sym == "ETHUSDT" else 0.05),
        )

    t0 = 1_700_006_400  # divisible by 3600
    close_sec = t0 + 25 * 3600
    now_sec = close_sec + 8  # < 45s into new bar across 1m, 5m, 15m
    df_sec = _build_synthetic_25h_1s(t0, 25 * 3600 + 12)

    klines_15m, funding_15m = _build_mock_klines_and_funding(
        MAJORS, close_sec=close_sec, bar_seconds=900, n_closed=120, n_funding=16, seed=123
    )

    def mock_http(url: str) -> Any:
        parsed = urllib.parse.urlsplit(url)
        qs = urllib.parse.parse_qs(parsed.query)
        sym = qs["symbol"][0]
        if parsed.path.endswith("/fapi/v1/klines"):
            assert qs["interval"][0] == "15m"
            return klines_15m[sym]
        if parsed.path.endswith("/fapi/v1/fundingRate"):
            return funding_15m[sym]
        raise AssertionError(f"Unexpected URL: {url}")

    hft_state = {
        "books": {
            "1m": {"positions": {"BTCUSDT": 0.3, "ETHUSDT": 0.0, "BNBUSDT": -0.3}},
            "5m": {"positions": {"BTCUSDT": 0.0, "ETHUSDT": 0.3}},
            "15m": {"positions": {"BTCUSDT": 0.3, "ETHUSDT": -0.3}},
        },
        "gated": {
            "1m": {"positions": {"BTCUSDT": 0.0, "ETHUSDT": -0.3}},
            "5m": {"positions": {"BTCUSDT": -0.3}},
            "15m": {"positions": {"BTCUSDT": 0.0, "ETHUSDT": 0.0, "BNBUSDT": 0.3}},
        },
    }
    arena_books = {
        hz: {
            "positions": dict(hft_state["books"][hz]["positions"]),
            "gated_positions": dict(hft_state["gated"][hz]["positions"]),
        }
        for hz in ("1m", "5m", "15m")
    }
    fresh_oi = [
        {"symbol": "BTCUSDT", "ts_sec": close_sec - 120, "squeeze_status": "LONG_SQUEEZE_RISK"},
        {"symbol": "ETHUSDT", "ts_sec": close_sec - 600, "squeeze_status": "SHORT_SQUEEZE_RISK"},
    ]
    oi_with_stale = fresh_oi + [
        {"symbol": "BNBUSDT", "ts_sec": close_sec - 1801, "squeeze_status": "LONG_SQUEEZE_RISK"},
        {"symbol": "BNBUSDT", "ts_sec": close_sec + 5, "squeeze_status": "SHORT_SQUEEZE_RISK"},
    ]

    ref_out: list[dict[str, Any]] = []
    arena.step_hft_horizons(
        {"books": arena_books},
        tmp_path,
        df_sec,
        hft_weights_root=hft_root,
        perp_weights_root=perp_root,
        oi_radar=fresh_oi,
        now_sec=now_sec,
        http_get_json=mock_http,
        forward_signals=ref_out,
        horizons=(1, 5, 15),
    )
    assert len(ref_out) == 9

    cache = BundleCache(hft_weights_root=hft_root, perp_weights_root=perp_root)
    counts = cache.preload()
    assert counts == {"hft": 9, "perp": 3}

    ring_caps = {1: 120, 5: 96, 15: 96}
    bar_cols = [
        "bucket_sec",
        "n_sec",
        "microprice_open",
        "microprice_high",
        "microprice_low",
        "microprice_close",
        "ofi_sum",
        "ofi_mean",
        "depth_imb_last",
        "depth_imb_mean",
        "trade_imb_sum",
        "trade_imb_abs_sum",
        "spread_bps_mean",
        "n_updates_sum",
    ]
    events: dict[int, dict[str, Any]] = {}
    for bm in (1, 5, 15):
        step_sec = bm * 60
        agg_map = aggregate_seconds_to_closed_bars(
            df_sec, bar_minutes=bm, max_closed_ts_sec=now_sec - 1
        )
        events[bm] = {
            "type": "bar_closed",
            "horizon": f"{bm}m",
            "bar_minutes": bm,
            "bucket_sec": close_sec - step_sec,
            "close_sec": close_sec,
            "bars": {
                sym: agg_map[sym][bar_cols].tail(ring_caps[bm]).to_dict("records")
                for sym in MAJORS
            },
        }

    perp_15m = asyncio.run(
        fetch_15m_perp_overlay(cache, events[15]["bars"], close_sec, http_get_json=mock_http)
    )
    assert perp_15m is not None
    assert set(perp_15m["overlay"].keys()) == set(MAJORS)
    assert set(perp_15m["atr_pct"].keys()) == set(MAJORS)

    stream_out: list[dict[str, Any]] = []
    for bm in (1, 5, 15):
        stream_out.extend(
            cache.evaluate_hft_bar_close(
                events[bm],
                hft_state,
                oi_radar=oi_with_stale,
                perp_15m_data=perp_15m if bm == 15 else None,
            )
        )

    live_events = [_with_rust_vectors(event) for event in events.values()]

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("pandas invoked on vector path")

    monkeypatch.setattr(pd.DataFrame, "__init__", forbidden)
    monkeypatch.setattr(pd.Series, "__init__", forbidden)
    monkeypatch.setattr(arena, "_tox_flags", forbidden)
    monkeypatch.setattr("app.highfreq.stream.bundle_cache.build_hybrid_microstructure_features", forbidden)
    live_out = [
        signal
        for event in live_events
        for signal in cache.evaluate_hft_bar_close(
            event, hft_state, oi_radar=oi_with_stale, perp_15m_data=perp_15m
        )
    ]
    assert live_out == stream_out
    assert len(stream_out) == 9

    monkeypatch.setattr("app.highfreq.stream.bundle_cache.live_toxicity", forbidden)
    for event in live_events:
        expected = [s for s in stream_out if s["horizon"] == event["horizon"]]
        native = dict(event, toxicity={s["symbol"]: s["tox"] for s in expected})
        if event["bar_minutes"] != 15:
            del native["bars"]
        assert cache.evaluate_hft_bar_close(
            native, hft_state, oi_radar=oi_with_stale, perp_15m_data=perp_15m
        ) == expected
        if event["bar_minutes"] == 15:
            del native["bars"]
            assert cache.evaluate_hft_bar_close(native, {}, perp_15m_data=perp_15m) == []

    for ref, got in zip(ref_out, stream_out):
        assert got["horizon"] == ref["horizon"]
        assert got["symbol"] == ref["symbol"]
        assert got["close_sec"] == ref["close_sec"] == close_sec
        assert got["tox"] is ref["tox"]
        assert abs(got["prob_up"] - ref["prob_up"]) <= 1e-11
        assert abs(got["pred_bps"] - ref["pred_bps"]) <= 1e-11
        assert abs(got["weight"] - ref["weight"]) <= 1e-11
        assert abs(got["gated_weight"] - ref["gated_weight"]) <= 1e-11
        if ref["horizon"] == "15m":
            assert got["atr_pct"] is not None and ref["atr_pct"] is not None
            assert abs(got["atr_pct"] - ref["atr_pct"]) <= 1e-11
        else:
            assert got["atr_pct"] is None and ref["atr_pct"] is None


def test_exact_1h_perp_parity_against_arena(tmp_path: Path) -> None:
    hft_root = tmp_path / "hft_weights"
    perp_root = tmp_path / "perp_weights"
    universe = arena.DEFAULT_UNIVERSE_15

    _write_perp_bundle(
        perp_root,
        "PERP_15P_1h",
        bar_seconds=3600,
        symbols=list(universe),
        seed=303,
        bias=0.22,
    )

    close_sec = 1_700_280_000  # divisible by 3600
    klines_1h, funding_1h = _build_mock_klines_and_funding(
        universe, close_sec=close_sec, bar_seconds=3600, n_closed=168, n_funding=24, seed=404
    )

    def mock_http_1h(url: str) -> Any:
        parsed = urllib.parse.urlsplit(url)
        if parsed.path.endswith("/fapi/v1/time"):
            return {"serverTime": close_sec * 1000 + 4000}
        qs = urllib.parse.parse_qs(parsed.query)
        sym = qs["symbol"][0]
        if parsed.path.endswith("/fapi/v1/klines"):
            assert qs["interval"][0] == "1h"
            return klines_1h[sym]
        if parsed.path.endswith("/fapi/v1/fundingRate"):
            return funding_1h[sym]
        raise AssertionError(f"Unexpected URL: {url}")

    ref_1h: list[dict[str, Any]] = []
    arena.step_1h_crypto_swing(
        {"books": {"1h": {"last_bar_key": None}}},
        tmp_path,
        symbols=universe,
        perp_weights_root=perp_root,
        http_get_json=mock_http_1h,
        sleep_sec=0.0,
        forward_signals=ref_1h,
    )
    assert [r["symbol"] for r in ref_1h] == ["BNBUSDT", "BTCUSDT", "ETHUSDT"]

    cache = BundleCache(hft_weights_root=hft_root, perp_weights_root=perp_root)
    assert cache.preload() == {"hft": 0, "perp": 1}

    got_1h = asyncio.run(
        fetch_1h_perp_signals(cache, close_sec, symbols=universe, http_get_json=mock_http_1h)
    )
    assert len(got_1h) == len(ref_1h) == 3

    for ref, got in zip(ref_1h, got_1h):
        assert got["horizon"] == "1h"
        assert got["symbol"] == ref["symbol"]
        assert got["close_sec"] == ref["close_sec"] == close_sec
        assert got["weight"] == 0.0
        assert abs(got["prob_up"] - ref["prob_up"]) <= 1e-11
        assert abs(got["pred_bps"] - ref["pred_bps"]) <= 1e-11
        assert abs(got["atr_pct"] - ref["atr_pct"]) <= 1e-11


def test_hot_reload_ram_cache_and_perp_rest_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hft_root = tmp_path / "hft_weights"
    perp_root = tmp_path / "perp_weights"

    _write_hft_bundle(hft_root, "BTCUSDT", 1, version="v1", seed=11, bias=-0.8)
    for idx, sym in enumerate(MAJORS):
        _write_perp_bundle(
            perp_root, f"{sym}_PERP_15m", bar_seconds=900, symbols=[sym], seed=50 + idx, bias=0.1
        )

    hft_loads = 0
    perp_loads = 0
    orig_hft_load = PortableHFTBundle.load
    orig_perp_load = PortablePerpMLBundle.load

    def spy_hft_load(bdir: str | Path) -> PortableHFTBundle:
        nonlocal hft_loads
        hft_loads += 1
        return orig_hft_load(bdir)

    def spy_perp_load(bdir: str | Path) -> PortablePerpMLBundle:
        nonlocal perp_loads
        perp_loads += 1
        return orig_perp_load(bdir)

    monkeypatch.setattr(PortableHFTBundle, "load", spy_hft_load)
    monkeypatch.setattr(PortablePerpMLBundle, "load", spy_perp_load)

    cache = BundleCache(hft_weights_root=hft_root, perp_weights_root=perp_root)
    assert cache.get_hft_bundle("ETHUSDT", 1) is None

    b1 = cache.get_hft_bundle("BTCUSDT", 1)
    assert b1 is not None and b1.spec["bundle_version"] == "v1"
    assert hft_loads == 1

    # Unchanged .active.json hits RAM cache with zero disk bundle reloads
    assert cache.get_hft_bundle("BTCUSDT", 1) is b1
    assert cache.get_hft_bundle("BTCUSDT", 1) is b1
    assert hft_loads == 1

    # Hot-reload on bundle_relpath change even if mtime_ns stays identical (coarse FS tick)
    ptr_fp = hft_root / "BTCUSDT_1m/.active.json"
    old_stat = ptr_fp.stat()
    _write_hft_bundle(hft_root, "BTCUSDT", 1, version="v2", seed=22, bias=0.9)
    os.utime(ptr_fp, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))

    b2 = cache.get_hft_bundle("BTCUSDT", 1)
    assert b2 is not None and b2 is not b1
    assert b2.spec["bundle_version"] == "v2"
    assert hft_loads == 2

    # Hot-reload on mtime_ns bump with same bundle_relpath
    cur_stat = ptr_fp.stat()
    os.utime(ptr_fp, ns=(cur_stat.st_atime_ns, cur_stat.st_mtime_ns + 5_000_000))
    b3 = cache.get_hft_bundle("BTCUSDT", 1)
    assert b3 is not None and b3 is not b2
    assert hft_loads == 3

    # Verify REST retry when first 15m klines response lags by 1 bar
    close_sec = 1_700_096_400
    klines_15m, funding_15m = _build_mock_klines_and_funding(
        MAJORS, close_sec=close_sec, bar_seconds=900, n_closed=64, n_funding=16, seed=77
    )
    spot_bars_15m = {
        sym: [
            {"bucket_sec": close_sec - (64 - i) * 900, "microprice_close": 1000.0 + i}
            for i in range(64)
        ]
        for sym in MAJORS
    }
    kline_attempts: dict[str, int] = {sym: 0 for sym in MAJORS}

    def lagging_http(url: str) -> Any:
        parsed = urllib.parse.urlsplit(url)
        qs = urllib.parse.parse_qs(parsed.query)
        sym = qs["symbol"][0]
        if parsed.path.endswith("/fapi/v1/klines"):
            kline_attempts[sym] += 1
            # First attempt lags by 1 closed bar (drops last closed + in-flight bar)
            if kline_attempts[sym] == 1:
                return klines_15m[sym][:-2]
            return klines_15m[sym]
        if parsed.path.endswith("/fapi/v1/fundingRate"):
            return funding_15m[sym]
        raise AssertionError(f"Unexpected URL: {url}")

    overlay = asyncio.run(
        fetch_15m_perp_overlay(
            cache,
            spot_bars_15m,
            close_sec,
            http_get_json=lagging_http,
            retries=2,
            retry_delay_sec=0.01,
        )
    )
    assert overlay is not None
    assert all(kline_attempts[sym] == 2 for sym in MAJORS)
    assert perp_loads == 3

    # Second overlay call hits warm RAM perp bundles (zero extra perp disk loads)
    overlay2 = asyncio.run(
        fetch_15m_perp_overlay(
            cache,
            spot_bars_15m,
            close_sec,
            http_get_json=lagging_http,
            retries=0,
            retry_delay_sec=0.01,
        )
    )
    assert overlay2 is not None
    assert perp_loads == 3

    # If REST still lags after all retries, returns None and 15m HFT evaluation returns []
    always_lag_http = lambda url: (  # noqa: E731
        klines_15m[urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["symbol"][0]][:-2]
        if "/klines" in url
        else funding_15m[urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["symbol"][0]]
    )
    assert (
        asyncio.run(
            fetch_15m_perp_overlay(
                cache,
                spot_bars_15m,
                close_sec,
                http_get_json=always_lag_http,
                retries=1,
                retry_delay_sec=0.01,
            )
        )
        is None
    )
    dummy_event_15m = {
        "horizon": "15m",
        "bar_minutes": 15,
        "bucket_sec": close_sec - 900,
        "close_sec": close_sec,
        "bars": {sym: [] for sym in MAJORS},
    }
    assert cache.evaluate_hft_bar_close(dummy_event_15m, {}, perp_15m_data=None) == []


def test_bar_close_validation_guards_and_1h_retry(tmp_path: Path) -> None:
    hft_root = tmp_path / "hft_weights"
    perp_root = tmp_path / "perp_weights"
    for idx, sym in enumerate(MAJORS):
        _write_hft_bundle(hft_root, sym, 1, seed=10 + idx)

    # Corrupt pointer in unused slot should not break preload()
    bad_slot = hft_root / "BTCUSDT_5m"
    bad_slot.mkdir(parents=True)
    (bad_slot / ".active.json").write_text("{corrupt-json", encoding="utf-8")

    cache = BundleCache(hft_weights_root=hft_root, perp_weights_root=perp_root)
    assert cache.preload() == {"hft": 3, "perp": 0}

    def _bar(bsec: int, n_sec: int = 58) -> dict[str, Any]:
        return {
            "bucket_sec": bsec,
            "n_sec": n_sec,
            "microprice_open": 100.0,
            "microprice_high": 100.5,
            "microprice_low": 99.5,
            "microprice_close": 100.1,
            "ofi_sum": 0.5,
            "ofi_mean": 0.01,
            "depth_imb_last": 0.1,
            "depth_imb_mean": 0.08,
            "trade_imb_sum": 1.0,
            "trade_imb_abs_sum": 3.0,
            "spread_bps_mean": 0.3,
            "n_updates_sum": 200,
        }

    close_sec = 1_700_010_000
    last = close_sec - 60
    valid_bars = [_bar(last - (60 - i) * 60) for i in range(61)]
    valid_event = {
        "horizon": "1m",
        "bar_minutes": 1,
        "bucket_sec": last,
        "close_sec": close_sec,
        "bars": {sym: list(valid_bars) for sym in MAJORS},
    }
    reference = cache.evaluate_hft_bar_close(valid_event, {})
    assert len(reference) == 3
    live = _with_rust_vectors(valid_event)
    assert cache.evaluate_hft_bar_close(live, {}) == reference
    assert not any(signal["tox"] for signal in reference)
    flags = {sym: sym == "ETHUSDT" for sym in MAJORS}
    for raw in (live["bars"], None):
        signals = cache.evaluate_hft_bar_close(dict(live, bars=raw, toxicity=flags), {})
        assert {s["symbol"]: s["tox"] for s in signals} == flags
    for invalid in (None, [], {}, {"BTCUSDT": True}, dict(flags, EXTRA=False),
                    dict(flags, BTCUSDT=0), dict(flags, ETHUSDT="true"), dict(flags, BNBUSDT=None)):
        assert cache.evaluate_hft_bar_close(dict(live, toxicity=invalid), {}) == []
    assert cache.evaluate_hft_bar_close(dict(valid_event, toxicity=flags), {}) == []
    assert cache.evaluate_hft_bar_close(dict(live, bars=None), {}) == []
    spiking = valid_bars[:-1] + [dict(valid_bars[-1], ofi_sum=100.0)]
    bars = dict(live["bars"], BTCUSDT=spiking)
    assert [s["tox"] for s in cache.evaluate_hft_bar_close(dict(live, bars=bars), {})] == [True, False, False]
    for invalid in (None, 2, True, 1.0, "1"):
        assert cache.evaluate_hft_bar_close(dict(live, feature_schema=invalid), {}) == []
    for invalid in (None, -1, True, 1.5, "1"):
        assert cache.evaluate_hft_bar_close(dict(live, feature_ns=invalid), {}) == []
    for field in ("feature_schema", "features", "feature_ns"):
        assert cache.evaluate_hft_bar_close({k: v for k, v in live.items() if k != field}, {}) == []
    malformed = [[value] + [0.0] * 39 for value in (True, "0", np.nan, np.inf, [0.0])]
    for bad_vector in (None, [0.0] * 39, [0.0] * 41, *malformed):
        features = dict(live["features"], BTCUSDT=bad_vector)
        assert cache.evaluate_hft_bar_close(dict(live, features=features), {}) == []
    for bad_map in (None, {}, {"BNBUSDT": live["features"]["BNBUSDT"]}, dict(live["features"], NEW=[])):
        assert cache.evaluate_hft_bar_close(dict(live, features=bad_map), {}) == []
    for bad_bar in (dict(valid_bars[-1], n_sec=47), dict(valid_bars[-1], bucket_sec=last - 60),
                    dict(valid_bars[-1], ofi_sum=np.nan), {}):
        bars = dict(live["bars"], BTCUSDT=valid_bars[:-1] + [bad_bar])
        assert cache.evaluate_hft_bar_close(dict(live, bars=bars), {}) == []

    # A model trained in a different column order still sees its own order.
    bundle = cache.get_hft_bundle("BTCUSDT", 1)
    assert bundle is not None
    bundle.spec["feature_columns"].reverse()
    assert cache.evaluate_hft_bar_close(live, {}) == cache.evaluate_hft_bar_close(valid_event, {})
    bundle.spec["feature_columns"][0] = "unknown"
    assert cache.evaluate_hft_bar_close(live, {}) == []
    bundle.spec["feature_columns"] = _hft_feature_cols("BTCUSDT")


    # Missing 3rd symbol
    assert (
        cache.evaluate_hft_bar_close(
            dict(valid_event, bars={"BTCUSDT": valid_bars, "ETHUSDT": valid_bars}), {}
        )
        == []
    )
    # Fewer than 61 bars
    assert (
        cache.evaluate_hft_bar_close(
            dict(
                valid_event,
                bars={**valid_event["bars"], "BTCUSDT": valid_bars[1:]},
            ),
            {},
        )
        == []
    )
    # Gap in trailing 61 bucket_sec
    gapped = [dict(b) for b in valid_bars]
    gapped[0]["bucket_sec"] -= 60
    assert (
        cache.evaluate_hft_bar_close(
            dict(valid_event, bars={**valid_event["bars"], "ETHUSDT": gapped}), {}
        )
        == []
    )
    # Low n_sec coverage (< 60 * 0.8 = 48)
    low_cov = [dict(b) for b in valid_bars]
    low_cov[-1]["n_sec"] = 47
    assert (
        cache.evaluate_hft_bar_close(
            dict(valid_event, bars={**valid_event["bars"], "BNBUSDT": low_cov}), {}
        )
        == []
    )

    # 1h missing bundle returns []
    assert asyncio.run(fetch_1h_perp_signals(cache, close_sec)) == []

    # 1h retry when one peer symbol lags on first REST call
    universe = arena.DEFAULT_UNIVERSE_15
    _write_perp_bundle(perp_root, "PERP_15P_1h", bar_seconds=3600, symbols=list(universe), seed=91)
    klines_1h, funding_1h = _build_mock_klines_and_funding(
        universe, close_sec=close_sec, bar_seconds=3600, n_closed=90, n_funding=8, seed=92
    )
    sol_calls = 0

    def retry_1h_http(url: str) -> Any:
        nonlocal sol_calls
        parsed = urllib.parse.urlsplit(url)
        qs = urllib.parse.parse_qs(parsed.query)
        sym = qs["symbol"][0]
        if parsed.path.endswith("/fapi/v1/klines"):
            if sym == "SOLUSDT":
                sol_calls += 1
                if sol_calls == 1:
                    return klines_1h[sym][:-2]
            return klines_1h[sym]
        return funding_1h[sym]

    got_1h = asyncio.run(
        fetch_1h_perp_signals(
            cache, close_sec, symbols=universe, http_get_json=retry_1h_http, retries=1, retry_delay_sec=0.01
        )
    )
    assert sol_calls == 2
    assert [r["symbol"] for r in got_1h] == ["BNBUSDT", "BTCUSDT", "ETHUSDT"]


def test_array_prediction_uses_bundle_order_and_matches_frames(tmp_path: Path) -> None:
    bundle = PortableHFTBundle.load(_write_hft_bundle(tmp_path, "BTCUSDT", 1))
    columns = bundle.feature_columns
    values = np.random.default_rng(42).normal(size=(3, len(columns)))
    values[1, 0] = np.nan
    frame = pd.DataFrame(values, columns=columns)
    expected = bundle.predict_proba_up(frame[columns[::-1]])
    np.testing.assert_allclose(bundle.predict_proba_up_array(values), expected, atol=1e-14)
    np.testing.assert_allclose(bundle.predict_proba_up_array(values[0]), expected[:1], atol=1e-14)
    with pytest.raises(ValueError, match="shape"):
        bundle.predict_proba_up_array(values[:, :-1])


def test_legacy_dataframe_keeps_catboost_thread_default(tmp_path, monkeypatch):
    bundle = PortableHFTBundle.load(_write_hft_bundle(tmp_path, "BTCUSDT", 1))
    frame = pd.DataFrame([np.zeros(len(bundle.feature_columns))], columns=bundle.feature_columns)
    threads = []
    predict = bundle.cb_model.predict_proba

    def track(x, **kwargs):
        threads.append(kwargs.get("thread_count", -1))
        return predict(x, **kwargs)

    monkeypatch.setattr(bundle.cb_model, "predict_proba", track)
    bundle.predict_proba_up(frame)
    bundle.predict_proba_up_array(frame.to_numpy()[0])
    assert threads == [-1, 1]


def test_toxicity_near_quantile_tie_matches_legacy():
    from app.highfreq.stream.bundle_cache import _z_roll
    from app.highfreq.stream.toxicity import live_toxicity

    rows = [dict(bucket_sec=i*60, n_sec=60, ofi_sum=i*0.01, spread_bps_mean=0.25,
                 microprice_high=100, microprice_low=100, microprice_close=100) for i in range(90)]
    for n in range(61, 91):
        z = _z_roll(pd.Series([r["ofi_sum"] for r in rows[:n]]))
        z[:9] = np.nan
        assert live_toxicity(rows[:n], (n-1)*60, 60) == bool(arena._tox_flags(z)[-1]), n
