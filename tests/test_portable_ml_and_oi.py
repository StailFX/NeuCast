"""Unit tests for pickle-free PortableHFTBundle, live_ml_runner, and oi_crowding_collector."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.highfreq.live_ml_runner import evaluate_live_bundles, format_ml_prometheus_metrics
from app.highfreq.oi_crowding_collector import classify_squeeze_risk, fetch_symbol_oi_crowding_15m
from app.highfreq.portable_daily_bundle import (
    PortableDailyBundle,
    forecast_daily_live,
    train_portable_daily_bundle,
)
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


def test_squeeze_radar_classification_and_live_py_x_scoreboard(tmp_path: Path) -> None:
    tag_long, sc_l = classify_squeeze_risk(
        oi_chg_24h_pct=12.0, oi_zscore=2.1, top_ls_ratio=2.5, global_ls_ratio=2.4, taker_buy_sell_ratio=1.0,
    )
    assert tag_long == "LONG_SQUEEZE_RISK" and sc_l > 2.0

    tag_short, _ = classify_squeeze_risk(
        oi_chg_24h_pct=9.0, oi_zscore=1.7, top_ls_ratio=0.75, global_ls_ratio=0.80, taker_buy_sell_ratio=1.0,
    )
    assert tag_short == "SHORT_SQUEEZE_RISK"

    tag_norm, _ = classify_squeeze_risk(
        oi_chg_24h_pct=0.5, oi_zscore=0.1, top_ls_ratio=1.1, global_ls_ratio=1.2, taker_buy_sell_ratio=1.0,
    )
    assert tag_norm == "NORMAL"

    # Train 1m bundle and advance clock across two sequential live ticks to verify P(Y|X) settlement
    df_full = _synthetic_1s_l2(n_minutes=345, seed=23)
    w_dir = tmp_path / "w_hft"
    s_dir = tmp_path / "state"
    bars = aggregate_seconds_to_closed_bars(df_full, bar_minutes=1)
    train_portable_hft_bundle(bars, symbol="BTCUSDT", bar_minutes=1, output_root=w_dir, bundle_version="v1")

    all_ts = sorted(df_full["ts_sec"].unique())
    t_tick1 = int(all_ts[-40])  # ~2 minutes before end
    df_tick1 = df_full[df_full["ts_sec"] <= t_tick1]
    st1 = evaluate_live_bundles(
        df_tick1,
        weights_root=w_dir,
        oi_radar=[{"symbol": "SOLUSDT", "squeeze_status": "LONG_SQUEEZE_RISK", "squeeze_score": 3.4, "open_interest_usd": 5e8}],
        now_sec=t_tick1,
        state_dir=s_dir,
    )
    assert st1["live_scoreboard"]["total_pending"] >= 1
    assert len(st1["oi_squeeze_alerts"]) == 1

    # Tick 2: new minutes have closed -> previously pending bar MUST now settle into scoreboard!
    st2 = evaluate_live_bundles(df_full, weights_root=w_dir, state_dir=s_dir)
    assert st2["live_scoreboard"]["total_settled"] > st1["live_scoreboard"]["total_settled"]
    assert (s_dir / "ml_live_scoreboard.jsonl").exists()


def test_portable_daily_bundle_train_tamper_and_4tab_web_api(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from app.highfreq.portfolio_web import create_portfolio_web_app

    rng = np.random.default_rng(77)
    n_days = 420
    dates = pd.bdate_range("2025-01-02", periods=n_days, tz="UTC")
    closes = 200.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.014, size=n_days))
    df_daily = pd.DataFrame({
        "date": dates,
        "open": closes * 0.998,
        "high": closes * 1.008,
        "low": closes * 0.992,
        "close": closes,
        "volume": rng.uniform(1e7, 5e7, size=n_days),
    })

    d_weights = tmp_path / "daily_w"
    ptr = train_portable_daily_bundle(
        df_daily,
        ticker="AAPL",
        asset="Apple",
        asset_class="Акции (Tech)",
        output_root=d_weights,
        bundle_version="d_v1",
    )
    bdir = d_weights / ptr["bundle_relpath"]

    def fake_yahoo(_url: str) -> dict[str, Any]:
        ts = [int(pd.Timestamp(d).timestamp()) for d in df_daily["date"].tail(120)]
        cl = [float(x) for x in df_daily["close"].tail(120)]
        return {
            "chart": {
                "result": [{
                    "timestamp": ts,
                    "indicators": {
                        "quote": [{"open": cl, "high": cl, "low": cl, "close": cl, "volume": [1e7] * len(cl)}],
                        "adjclose": [{"adjclose": cl}],
                    },
                }]
            }
        }

    fc = forecast_daily_live("AAPL", weights_root=d_weights, days_ahead=20, http_get_json=fake_yahoo)
    assert fc["ticker"] == "AAPL"
    assert len(fc["forecast_fan"]) == 20
    assert fc["pred_end_90_interval"][0] < fc["pred_end_p50"] < fc["pred_end_90_interval"][1]

    # Verify 4-tab Quant Terminal endpoints
    client = TestClient(create_portfolio_web_app(state_dir=tmp_path / "s", daily_weights_dir=d_weights))
    assert client.get("/health").json()["status"] == "ok"
    assert len(client.get("/api/daily/tickers").json()) == 27
    assert "4. Daily Forecast (27 Global Assets)" in client.get("/").text

    # Tampering with bundle.json MUST fail SHA-256 verification
    bad = json.loads((bdir / "bundle.json").read_text(encoding="utf-8"))
    bad["ridge_intercept"] += 0.5
    (bdir / "bundle.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        PortableDailyBundle.load(bdir)
