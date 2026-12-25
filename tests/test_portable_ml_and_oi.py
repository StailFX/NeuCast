"""Unit tests for pickle-free PortableHFTBundle, live_ml_runner, and oi_crowding_collector."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.highfreq.live_ml_runner import evaluate_live_bundles, format_ml_prometheus_metrics
from app.highfreq.oi_crowding_collector import fetch_symbol_oi_crowding_15m
from app.highfreq.portable_ml_bundle import (
    PortableHFTBundle,
    aggregate_seconds_to_closed_bars,
    train_portable_hft_bundle,
)


def _synthetic_1s_l2(n_minutes: int = 360, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_sec = 1_766_600_000  # divisible by 60 -> 1766599980 + 20; align cleanly:
    base_sec = (base_sec // 900) * 900
    rows = []
    for sym, px0 in (("BTCUSDT", 50_000.0), ("ETHUSDT", 1_600.0)):
        px = px0
        # Sample 20 seconds per minute to keep unit tests fast while meeting min_coverage_ratio=0.25
        for m in range(n_minutes):
            ofi_drift = rng.normal(0.0, 2.0)
            for s_off in range(0, 60, 3):
                ts = base_sec + m * 60 + s_off
                # Subtle causal signal: positive lag OFI nudges next minute up slightly
                px *= 1.0 + 0.00004 * ofi_drift + rng.normal(0.0, 0.00015)
                rows.append((
                    ts,
                    sym,
                    ofi_drift + rng.normal(0.0, 0.5),
                    px,
                    float(np.clip(0.1 * ofi_drift + rng.normal(0.0, 0.2), -0.95, 0.95)),
                    0.05,
                    0.3 * ofi_drift + rng.normal(0.0, 0.4),
                    0.2,
                    8,
                ))
    return pd.DataFrame(
        rows,
        columns=["ts_sec", "symbol", "ofi", "microprice", "depth_imb", "spread_bps", "trade_imb", "vpin", "n_updates"],
    )


def test_aggregate_seconds_drops_zero_book_and_inflight_bar() -> None:
    df = _synthetic_1s_l2(n_minutes=10)
    max_ts = int(df["ts_sec"].max())
    # Inject a corrupted zero-microprice row and a partial in-flight minute (+5s past boundary)
    bad = pd.DataFrame([
        (max_ts - 30, "BTCUSDT", 1.0, 0.0, 0.0, 0.1, 0.0, 0.1, 0),
        (max_ts + 10, "BTCUSDT", 1.0, 50_100.0, 0.1, 0.1, 1.0, 0.1, 5),
    ], columns=df.columns)
    full = pd.concat([df, bad], ignore_index=True)

    bars = aggregate_seconds_to_closed_bars(full, bar_minutes=1, max_closed_ts_sec=max_ts + 10)
    assert len(bars["BTCUSDT"]) == 10
    assert float(bars["BTCUSDT"]["microprice_low"].min()) > 0.0


def test_portable_bundle_train_load_sha256_tamper_and_ks_drift(tmp_path: Path) -> None:
    df_sec = _synthetic_1s_l2(n_minutes=340, seed=17)
    bars = aggregate_seconds_to_closed_bars(df_sec, bar_minutes=1)
    ptr = train_portable_hft_bundle(
        bars, symbol="BTCUSDT", bar_minutes=1, output_root=tmp_path, bundle_version="test_v1",
    )
    assert (tmp_path / "BTCUSDT_1m" / ".active.json").exists()
    bdir = tmp_path / ptr["bundle_relpath"]
    assert (bdir / "model.cbm").exists()
    assert (bdir / "bundle.json").exists()
    assert (bdir / "manifest.json").exists()

    # Load and run live evaluation + Prometheus export
    state = evaluate_live_bundles(
        df_sec,
        weights_root=tmp_path,
        fut_latest={"BTCUSDT": {"fut_microprice": 50_025.0}},
    )
    assert state["n_active_bundles"] == 1
    sig = state["signals"][0]
    assert 0.01 <= sig["prob_up"] <= 0.99
    assert sig["conformal_90_bps"][0] < sig["conformal_90_bps"][1]
    assert sig["drift"]["status"] in ("OK", "WARN", "DRIFT")
    prom = format_ml_prometheus_metrics(state)
    assert 'neucast_ml_prob_up{symbol="BTCUSDT",horizon="1m"}' in prom

    # Massive distribution shift on features must trigger DRIFT status
    bundle = PortableHFTBundle.load(bdir)
    X_shifted = pd.DataFrame(
        np.full((60, len(bundle.feature_columns)), 999.0),
        columns=bundle.feature_columns,
    )
    drift_bad = bundle.compute_ks_drift(X_shifted)
    assert drift_bad["status"] == "DRIFT"
    assert drift_bad["median_ks"] > 0.50

    # Tampering with bundle.json MUST fail SHA-256 verification on load
    tampered = json.loads((bdir / "bundle.json").read_text(encoding="utf-8"))
    tampered["logreg_intercept"] += 1.0
    (bdir / "bundle.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        PortableHFTBundle.load(bdir)


def test_oi_crowding_collector_parses_binance_endpoints() -> None:
    def fake_get(url: str) -> Any:
        if "openInterestHist" in url:
            return [{"timestamp": 1766680800000, "sumOpenInterest": "85000.5", "sumOpenInterestValue": "4250025000.0"}]
        if "topLongShortPositionRatio" in url:
            return [{"timestamp": 1766680800000, "longShortRatio": "1.42"}]
        if "globalLongShortAccountRatio" in url:
            return [{"timestamp": 1766680800000, "longShortRatio": "1.85"}]
        if "takerlongshortRatio" in url:
            return [{"timestamp": 1766680800000, "buySellRatio": "0.94", "buyVol": "1200.0", "sellVol": "1276.6"}]
        raise AssertionError(url)

    recs = fetch_symbol_oi_crowding_15m("BTCUSDT", limit=1, http_get_json=fake_get)
    assert len(recs) == 1
    ts_s, sym, oi_c, oi_u, top_ls, glob_ls, tk_r, tk_b, tk_s = recs[0]
    assert sym == "BTCUSDT"
    assert oi_u == pytest.approx(4_250_025_000.0)
    assert top_ls == pytest.approx(1.42)
    assert glob_ls == pytest.approx(1.85)
    assert tk_r == pytest.approx(0.94)


def test_daily_prediction_gracefully_handles_missing_or_disabled_tensorflow(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.prediction as pred_mod

    monkeypatch.setenv("DISABLE_TF_TCN", "1")
    m, mtype, is_mt = pred_mod._get_model()
    assert m is None
    assert mtype == "returns"
    assert is_mt is False
