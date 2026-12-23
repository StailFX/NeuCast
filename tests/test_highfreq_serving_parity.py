"""TDD regression suite for NC-005B (F08 + F09): online serving parity,
explicit ``as_of`` freshness gating, duplicate-second rejection, feature-set
warmup lookbacks, and strict predictor feature schema validation.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.highfreq.feature_pipeline import (
    FEATURE_COLUMNS,
    aggregate_to_minute,
    build_latest_feature_row,
    build_latest_inference_bar,
)
from app.highfreq.feature_pipeline_cross_asset import (
    CROSS_ASSET_FEATURE_COLUMNS,
    build_latest_inference_bar_cross_asset,
    feature_columns_for,
)
from app.highfreq.feature_pipeline_long_horizon import (
    build_latest_inference_bar_long_horizon,
    build_long_horizon_features,
)
from app.highfreq.feature_pipeline_microstructure_v2 import (
    MICROSTRUCTURE_V2_FEATURE_COLUMNS,
    build_latest_inference_bar_microstructure_v2,
    build_microstructure_v2_features,
)
from app.highfreq.feature_pipeline_microstructure_v3 import (
    build_futures_basis_block,
    build_latest_inference_bar_microstructure_v3,
)
from app.highfreq.paper_trader import PaperTrader
from app.highfreq.paper_trader_runner import process_one_tick
from app.highfreq.predictor import LivePredictor
from app.highfreq.web import (
    _ENSEMBLE_CACHE,
    _get_db,
    _get_forecast_predictor,
    router,
)

UTC = timezone.utc


def _make_seconds(
    n_minutes: int,
    *,
    start: str = "2026-05-01 00:00:00",
    symbol: str = "BTCUSDT",
    seconds_per_minute: int = 60,
    base_price: float = 100.0,
    price_step: float = 0.5,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start, tz="UTC")
    rows = []
    for m in range(n_minutes):
        bar_price = base_price + m * price_step
        for s in range(seconds_per_minute):
            # Make last second of minute m land cleanly on bar_price so close assertions are exact.
            mp = bar_price if s == seconds_per_minute - 1 else bar_price - 0.05 + 0.001 * s
            rows.append({
                "ts": t0 + pd.Timedelta(minutes=m, seconds=s),
                "symbol": symbol,
                "ofi": float(rng.normal(0.0, 0.4) + 0.05 * ((m % 3) - 1)),
                "microprice": float(mp),
                "depth_imb": float(rng.uniform(-0.2, 0.2)),
                "spread_bps": float(0.8 + 0.05 * (m % 5)),
                "trade_imb": float(rng.normal(0.0, 0.02) + 0.01 * ((m % 2) * 2 - 1)),
                "n_updates": int(8 + (m % 4)),
            })
    return pd.DataFrame(rows)


def _make_futures_seconds(
    spot_seconds: pd.DataFrame,
    *,
    basis_bps_base: float = 4.0,
) -> pd.DataFrame:
    rows = []
    t0 = pd.to_datetime(spot_seconds["ts"], utc=True).min()
    for _, row in spot_seconds.iterrows():
        ts = pd.Timestamp(row["ts"])
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        minute_idx = int((ts - t0).total_seconds() // 60)
        basis_bps = basis_bps_base + 0.5 * minute_idx
        fut_p = float(row["microprice"]) * (1.0 + basis_bps / 1e4)
        rows.append({
            "ts": ts,
            "symbol": row["symbol"],
            "ofi": float(row["ofi"]) * 0.8 + 0.1,
            "microprice": fut_p,
            "depth_imb": float(row["depth_imb"]),
            "spread_bps": float(row["spread_bps"]) * 0.9,
            "trade_imb": float(row["trade_imb"]),
            "n_updates": int(row["n_updates"]),
            "mark_price": fut_p * 1.00005,
            "funding_rate": 0.0001 + 0.00001 * (minute_idx % 3),
        })
    return pd.DataFrame(rows)


# ────────────────────────────────────────────────────────────────────────────
# F08b: Duplicate-second coverage & sum inflation
# ────────────────────────────────────────────────────────────────────────────


def test_aggregate_to_minute_rejects_duplicate_second_coverage_bypass():
    """35 duplicate copies of a single 1-second timestamp represent 1 unique
    second (< 30) and must be dropped rather than passing coverage."""
    ts = pd.Timestamp("2026-05-01 00:00:00", tz="UTC")
    df = pd.DataFrame([
        {
            "ts": ts,
            "symbol": "BTCUSDT",
            "ofi": 1.0,
            "microprice": 100.0,
            "depth_imb": 0.1,
            "spread_bps": 0.5,
            "trade_imb": 0.2,
            "n_updates": 5,
        }
        for _ in range(35)
    ])
    bars = aggregate_to_minute(df, bar_minutes=1)
    assert bars.empty


def test_aggregate_to_minute_deduplicates_subsecond_rows_in_same_second():
    """35 sub-second ticks inside a single 1-second bucket still represent 1
    unique second and must not bypass MIN_SECONDS_PER_MINUTE."""
    base_ts = pd.Timestamp("2026-05-01 00:00:00", tz="UTC")
    df = pd.DataFrame([
        {
            "ts": base_ts + pd.Timedelta(milliseconds=i * 10),
            "symbol": "BTCUSDT",
            "ofi": 1.0,
            "microprice": 100.0 + i * 0.01,
            "depth_imb": 0.1,
            "spread_bps": 0.5,
            "trade_imb": 0.2,
            "n_updates": 5,
        }
        for i in range(35)
    ])
    bars = aggregate_to_minute(df, bar_minutes=1)
    assert bars.empty


def test_aggregate_to_minute_deduplicates_sums_and_keeps_latest_value():
    """Duplicate rows for existing seconds must not double-count sums or
    inflate seconds_observed; the latest row for each second wins."""
    base = _make_seconds(1, seconds_per_minute=60)
    expected = aggregate_to_minute(base, bar_minutes=1)

    # Append 10 duplicate copies of the first 10 seconds with updated ofi (+5.0)
    # so we verify BOTH no double-counting AND keep='last' semantics.
    dups = base.iloc[:10].copy()
    dups["ofi"] = dups["ofi"] + 5.0
    with_dups = pd.concat([base, dups], ignore_index=True)
    got = aggregate_to_minute(with_dups, bar_minutes=1)

    assert len(got) == 1
    assert int(got.iloc[0]["seconds_observed"]) == 60
    assert got.iloc[0]["ofi_sum"] == pytest.approx(expected.iloc[0]["ofi_sum"] + 50.0)
    assert got.iloc[0]["n_updates_sum"] == pytest.approx(expected.iloc[0]["n_updates_sum"])
    assert got.iloc[0]["trade_imb_sum"] == pytest.approx(expected.iloc[0]["trade_imb_sum"])


def test_v3_futures_block_handles_string_ts_and_deduplicates_extra_means():
    """Futures funding/mark means must accept ISO string timestamps and must
    not be skewed by duplicate futures second rows."""
    spot_secs = _make_seconds(3)
    fut_secs = _make_futures_seconds(spot_secs)
    spot_bars = aggregate_to_minute(spot_secs, bar_minutes=1)
    ref = build_futures_basis_block(spot_bars, fut_secs, bar_minutes=1)

    # Repeat the first second 50 times with the same timestamp and convert ts to str.
    fut_dup = pd.concat([fut_secs, pd.concat([fut_secs.iloc[[0]]] * 50)], ignore_index=True)
    fut_dup["ts"] = fut_dup["ts"].astype(str)
    got = build_futures_basis_block(spot_bars, fut_dup, bar_minutes=1)

    pd.testing.assert_frame_equal(got, ref)


# ────────────────────────────────────────────────────────────────────────────
# F08a: Explicit as_of cutoff & freshness gate across all inference helpers
# ────────────────────────────────────────────────────────────────────────────


def test_as_of_keeps_just_closed_bar_before_next_tick_arrives_all_families():
    """Canonical F08 scenario: complete bars end at 00:02:59 (or later for
    longer warmups) and serving runs at as_of = close + 1s BEFORE any tick of
    the new bar has arrived. Every pipeline must score the just-closed bar,
    NOT drop it as in-flight and serve a 1-bar-stale bar."""
    # 1) Base microstructure (bars 00:00, 00:01, 00:02; as_of = 00:03:01)
    df3 = _make_seconds(3, start="2026-05-01 00:00:00", base_price=100.0, price_step=0.5)
    as_of_3 = pd.Timestamp("2026-05-01 00:03:01", tz="UTC")
    expected_open_3 = pd.Timestamp("2026-05-01 00:02:00", tz="UTC")
    expected_close_3 = pd.Timestamp("2026-05-01 00:03:00", tz="UTC")

    feat_v1 = build_latest_feature_row(df3, as_of=as_of_3)
    assert feat_v1 is not None
    assert feat_v1.attrs["bar_open_ts"] == expected_open_3
    assert feat_v1.attrs["bar_close_ts"] == expected_close_3

    inf_v1 = build_latest_inference_bar(df3, as_of=as_of_3)
    assert inf_v1 is not None
    row_v1, price_v1 = inf_v1
    assert price_v1 == pytest.approx(101.0)
    assert row_v1.attrs["bar_open_ts"] == expected_open_3
    assert row_v1.attrs["bar_close_ts"] == expected_close_3

    # Adding an in-flight tick at 00:03:00 with wild price must not change result.
    in_flight_3 = _make_seconds(
        1, start="2026-05-01 00:03:00", seconds_per_minute=5, base_price=9999.0,
    )
    inf_v1_with_inflight = build_latest_inference_bar(
        pd.concat([df3, in_flight_3], ignore_index=True), as_of=as_of_3,
    )
    assert inf_v1_with_inflight is not None
    pd.testing.assert_series_equal(inf_v1_with_inflight[0], row_v1)
    assert inf_v1_with_inflight[1] == pytest.approx(price_v1)

    # 2) v2, v3, cross_asset (5 complete bars 00:00..00:04; as_of = 00:05:01)
    df5 = _make_seconds(5, start="2026-05-01 00:00:00", base_price=100.0, price_step=1.0)
    fut5 = _make_futures_seconds(df5)
    eth5 = _make_seconds(
        5, start="2026-05-01 00:00:00", symbol="ETHUSDT", base_price=200.0, price_step=2.0, seed=11,
    )
    as_of_5 = pd.Timestamp("2026-05-01 00:05:01", tz="UTC")
    expected_open_5 = pd.Timestamp("2026-05-01 00:04:00", tz="UTC")
    expected_close_5 = pd.Timestamp("2026-05-01 00:05:00", tz="UTC")

    inf_v2 = build_latest_inference_bar_microstructure_v2(df5, as_of=as_of_5)
    assert inf_v2 is not None
    assert inf_v2[1] == pytest.approx(104.0)
    assert inf_v2[0].attrs["bar_open_ts"] == expected_open_5
    assert inf_v2[0].attrs["bar_close_ts"] == expected_close_5

    inf_v3 = build_latest_inference_bar_microstructure_v3(df5, fut5, as_of=as_of_5)
    assert inf_v3 is not None
    assert inf_v3[1] == pytest.approx(104.0)
    assert inf_v3[0].attrs["bar_open_ts"] == expected_open_5
    assert inf_v3[0].attrs["bar_close_ts"] == expected_close_5

    inf_ca = build_latest_inference_bar_cross_asset(
        eth5, bar_minutes=1, reference_df_seconds=df5, reference_symbol="BTCUSDT",
        as_of=as_of_5,
    )
    assert inf_ca is not None
    assert inf_ca[1] == pytest.approx(208.0)
    assert inf_ca[0].attrs["bar_open_ts"] == expected_open_5
    assert inf_ca[0].attrs["bar_close_ts"] == expected_close_5

    # 3) long_horizon (25 complete bars 00:00..00:24; as_of = 00:25:01)
    df25 = _make_seconds(25, start="2026-05-01 00:00:00", base_price=100.0, price_step=0.25)
    as_of_25 = pd.Timestamp("2026-05-01 00:25:01", tz="UTC")
    inf_lh = build_latest_inference_bar_long_horizon(df25, bar_minutes=1, as_of=as_of_25)
    assert inf_lh is not None
    assert inf_lh[1] == pytest.approx(106.0)
    assert inf_lh[0].attrs["bar_open_ts"] == pd.Timestamp("2026-05-01 00:24:00", tz="UTC")
    assert inf_lh[0].attrs["bar_close_ts"] == pd.Timestamp("2026-05-01 00:25:00", tz="UTC")


def test_as_of_rejects_stale_stream_by_default_all_families():
    """When ingest stalled ≥1 bar before as_of, max_staleness_bars=0 (default)
    must return None across all helpers rather than silently scoring stale data."""
    df5 = _make_seconds(5, start="2026-05-01 00:00:00")
    fut5 = _make_futures_seconds(df5)
    eth5 = _make_seconds(5, start="2026-05-01 00:00:00", symbol="ETHUSDT", seed=13)
    df25 = _make_seconds(25, start="2026-05-01 00:00:00")

    stale_5 = pd.Timestamp("2026-05-01 00:07:01", tz="UTC")  # 2 bars stale
    stale_25 = pd.Timestamp("2026-05-01 00:27:01", tz="UTC")  # 2 bars stale

    assert build_latest_feature_row(df5, as_of=stale_5) is None
    assert build_latest_inference_bar(df5, as_of=stale_5) is None
    assert build_latest_inference_bar_microstructure_v2(df5, as_of=stale_5) is None
    assert build_latest_inference_bar_microstructure_v3(df5, fut5, as_of=stale_5) is None
    assert build_latest_inference_bar_cross_asset(
        eth5, bar_minutes=1, reference_df_seconds=df5, reference_symbol="BTCUSDT",
        as_of=stale_5,
    ) is None
    assert build_latest_inference_bar_long_horizon(
        df25, bar_minutes=1, as_of=stale_25,
    ) is None

    # Explicitly allowing 2 bars staleness returns the bar with its TRUE timestamps.
    allowed = build_latest_inference_bar(df5, as_of=stale_5, max_staleness_bars=2)
    assert allowed is not None
    assert allowed[0].attrs["bar_open_ts"] == pd.Timestamp("2026-05-01 00:04:00", tz="UTC")
    assert allowed[0].attrs["bar_close_ts"] == pd.Timestamp("2026-05-01 00:05:00", tz="UTC")

    with pytest.raises(ValueError, match="max_staleness_bars"):
        build_latest_inference_bar(df5, as_of=stale_5, max_staleness_bars=-1)
    with pytest.raises(ValueError, match="max_staleness_bars"):
        build_latest_inference_bar(df5, as_of=stale_5, max_staleness_bars=True)


def test_build_latest_inference_bar_rejects_nonpositive_close_price():
    """Trade-only bar with microprice==0.0 must not be served as a valid bar."""
    df = _make_seconds(3, start="2026-05-01 00:00:00")
    df.loc[df["ts"] >= pd.Timestamp("2026-05-01 00:02:00", tz="UTC"), "microprice"] = 0.0
    as_of = pd.Timestamp("2026-05-01 00:03:01", tz="UTC")
    assert build_latest_inference_bar(df, as_of=as_of) is None
    assert build_latest_feature_row(df, as_of=as_of) is None


def test_v3_clips_inflight_futures_seconds_at_cutoff():
    """In-flight futures ticks at or after cutoff_floor must not affect the
    completed bar's futures features."""
    spot = _make_seconds(4, start="2026-05-01 00:00:00")
    fut = _make_futures_seconds(spot)
    as_of = pd.Timestamp("2026-05-01 00:04:01", tz="UTC")

    clean = build_latest_inference_bar_microstructure_v3(spot, fut, as_of=as_of)
    assert clean is not None

    # Add extreme in-flight futures ticks at 00:04:00..00:04:10
    inflight_fut = fut.iloc[:10].copy()
    inflight_fut["ts"] = [
        pd.Timestamp("2026-05-01 00:04:00", tz="UTC") + pd.Timedelta(seconds=s)
        for s in range(10)
    ]
    inflight_fut["microprice"] = 999_999.0
    inflight_fut["funding_rate"] = 5.0
    inflight_fut["mark_price"] = 999_999.0

    with_inflight = build_latest_inference_bar_microstructure_v3(
        spot, pd.concat([fut, inflight_fut], ignore_index=True), as_of=as_of,
    )
    assert with_inflight is not None
    pd.testing.assert_series_equal(with_inflight[0], clean[0])


# ────────────────────────────────────────────────────────────────────────────
# F09a: Lookback / warmup windows & serving parity
# ────────────────────────────────────────────────────────────────────────────


def test_required_lookback_seconds_covers_all_feature_families():
    from app.highfreq.feature_pipeline import required_lookback_seconds

    assert required_lookback_seconds("microstructure", 1) >= 240
    assert required_lookback_seconds("microstructure_v2", 1) >= 420
    assert required_lookback_seconds("microstructure_v3", 1) >= 300
    assert required_lookback_seconds("cross_asset", 1) >= 420
    assert required_lookback_seconds("long_horizon", 1) >= 61 * 60 + 60
    assert required_lookback_seconds("long_horizon", 15) >= 61 * 15 * 60 + 60
    assert required_lookback_seconds("long_horizon", 60) >= 61 * 60 * 60 + 60

    with pytest.raises(ValueError, match="bar_minutes"):
        required_lookback_seconds("microstructure", 0)
    with pytest.raises(ValueError, match="bar_minutes"):
        required_lookback_seconds("microstructure", True)


def test_microstructure_v2_succeeds_with_required_lookback_and_matches_offline():
    """With the old 180s lookback v2 ALWAYS returned None. With
    required_lookback_seconds('microstructure_v2', 1), live serving succeeds
    and matches full-history offline features exactly."""
    from app.highfreq.feature_pipeline import required_lookback_seconds

    full = _make_seconds(10, start="2026-05-01 00:00:00")
    as_of = pd.Timestamp("2026-05-01 00:10:01", tz="UTC")

    # Old 180s slice fails for v2:
    old_window = full.loc[full["ts"] > as_of - pd.Timedelta(seconds=180)].copy()
    assert build_latest_inference_bar_microstructure_v2(old_window, as_of=as_of) is None

    # New required_lookback_seconds succeeds and matches offline exactly:
    lb = required_lookback_seconds("microstructure_v2", 1)
    live_window = full.loc[full["ts"] > as_of - pd.Timedelta(seconds=lb)].copy()
    online = build_latest_inference_bar_microstructure_v2(live_window, as_of=as_of)
    assert online is not None

    offline_bars = aggregate_to_minute(full, bar_minutes=1)
    offline_feats = build_microstructure_v2_features(offline_bars)
    pd.testing.assert_series_equal(
        online[0].reset_index(drop=True),
        offline_feats.iloc[-1].reset_index(drop=True),
        check_names=False,
    )


def test_long_horizon_1m_warmup_matches_offline_vol_rank_and_ema():
    """long_horizon at bar_minutes=1 must fetch >=60 bars (not 180s!) so
    vol_pct_rank_50 matches full-history offline exactly and EMA(20) converges."""
    from app.highfreq.feature_pipeline import required_lookback_seconds

    full = _make_seconds(80, start="2026-05-01 00:00:00", base_price=50_000.0, price_step=1.2)
    as_of = pd.Timestamp("2026-05-01 01:20:01", tz="UTC")

    lb = required_lookback_seconds("long_horizon", 1)
    live_window = full.loc[full["ts"] > as_of - pd.Timedelta(seconds=lb)].copy()
    online = build_latest_inference_bar_long_horizon(live_window, bar_minutes=1, as_of=as_of)
    assert online is not None

    offline_bars = aggregate_to_minute(full, bar_minutes=1)
    offline_last = build_long_horizon_features(offline_bars).iloc[-1]

    # vol_pct_rank_50 uses exact 50-bar rolling window -> exact equality;
    # bb_z_20 rolling std over 50k prices can differ by ~1e-11 due to float accumulation.
    assert online[0]["vol_pct_rank_50"] == pytest.approx(offline_last["vol_pct_rank_50"], abs=1e-12)
    assert online[0]["bb_z_20"] == pytest.approx(offline_last["bb_z_20"], abs=1e-9)
    assert online[0]["roc_10_bps"] == pytest.approx(offline_last["roc_10_bps"], abs=1e-12)
    # EMA(20) / RSI(14) converge tightly over 60 bars vs 80 bars.
    assert online[0]["ema_20_dist_bps"] == pytest.approx(offline_last["ema_20_dist_bps"], abs=0.05)


def test_cross_asset_missing_reference_zero_fills_without_keyerror():
    """When ETH/BNB cross_asset serving has no BTC reference (None or empty),
    it must zero-fill CROSS_ASSET_FEATURE_COLUMNS instead of raising KeyError."""
    eth = _make_seconds(6, start="2026-05-01 00:00:00", symbol="ETHUSDT")
    as_of = pd.Timestamp("2026-05-01 00:06:01", tz="UTC")

    out = build_latest_inference_bar_cross_asset(
        eth,
        bar_minutes=1,
        reference_df_seconds=None,
        reference_symbol="BTCUSDT",
        as_of=as_of,
    )
    assert out is not None
    feats, _price = out
    assert list(feats.index) == feature_columns_for("BTCUSDT")
    for col in CROSS_ASSET_FEATURE_COLUMNS:
        assert feats[col] == 0.0


# ────────────────────────────────────────────────────────────────────────────
# End-to-end serving callers: paper_trader_runner & web endpoints
# ────────────────────────────────────────────────────────────────────────────


class _StubPredictorWithFS:
    def __init__(self, *, feature_set: str, bar_minutes: int = 1, prob_up: float = 0.8) -> None:
        self._fs = feature_set
        self._bm = bar_minutes
        self._prob_up = prob_up
        self.predict_calls = 0
        self.last_features: pd.Series | None = None

    def feature_set(self) -> str:
        return self._fs

    def bar_minutes(self) -> int:
        return self._bm

    def status(self):
        s = MagicMock()
        s.has_model = True
        s.is_calibrated = True
        s.model_age_seconds = 60.0
        s.dir_acc_ci_low = 0.56
        s.to_dict.return_value = {
            "has_model": True,
            "is_calibrated": True,
            "feature_set": self._fs,
            "bar_minutes": self._bm,
        }
        return s

    def predict(self, feat: pd.Series) -> float:
        self.predict_calls += 1
        self.last_features = feat
        return self._prob_up

    def conformal_interval(self, prob: float, alpha: float = 0.10):
        return None

    def conformal_quantile(self, alpha: float = 0.10):
        return None


def test_paper_trader_runner_v2_uses_sufficient_lookback_and_rejects_stale():
    """process_one_tick must pass required_lookback_seconds for v2, score a
    fresh bar at as_of, and skip when the stream is stale."""
    from app.highfreq.feature_pipeline import required_lookback_seconds

    df6 = _make_seconds(6, start="2026-05-01 00:00:00")
    captured_lookbacks: list[int] = []

    async def fake_fetch(pool, symbol, lookback_seconds=180):
        captured_lookbacks.append(lookback_seconds)
        return df6

    predictor = _StubPredictorWithFS(feature_set="microstructure_v2", bar_minutes=1)
    trader = PaperTrader("BTCUSDT")
    pool = MagicMock()

    with patch("app.highfreq.paper_trader_runner.fetch_recent_seconds", side_effect=fake_fetch), \
         patch("app.highfreq.predictions_log.log_prediction_async", new=AsyncMock()), \
         patch("app.highfreq.predictions_backfill.backfill_inline_async", new=AsyncMock()):
        # Fresh tick at 00:06:01 -> scores bar 00:05 (closes 00:06:00).
        asyncio.run(process_one_tick(
            pool=pool,
            predictor=predictor,
            trader=trader,
            symbol="BTCUSDT",
            now=datetime(2026, 5, 1, 0, 6, 1, tzinfo=UTC),
        ))
        assert captured_lookbacks[-1] >= required_lookback_seconds("microstructure_v2", 1)
        assert predictor.predict_calls == 1
        assert list(predictor.last_features.index) == MICROSTRUCTURE_V2_FEATURE_COLUMNS
        assert trader.state.open_position is not None
        assert trader.state.open_position.entry_ts == datetime(2026, 5, 1, 0, 6, 0, tzinfo=UTC)

        # Stale tick at 00:08:01 with the same old bars -> MUST skip (no 2nd predict).
        asyncio.run(process_one_tick(
            pool=pool,
            predictor=predictor,
            trader=trader,
            symbol="BTCUSDT",
            now=datetime(2026, 5, 1, 0, 8, 1, tzinfo=UTC),
        ))
        assert predictor.predict_calls == 1


def test_web_forecast_endpoint_as_of_freshness_and_v2_lookback():
    """/api/highfreq/forecast must use _utc_now() as as_of, enforce freshness,
    use required_lookback_seconds for v2 / 1m long_horizon, and expose
    bar_open_ts / bar_close_ts."""
    from app.highfreq.feature_pipeline import required_lookback_seconds

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[_get_db] = lambda: MagicMock()

    df6 = _make_seconds(6, start="2026-05-01 00:00:00", base_price=100.0, price_step=1.0)
    captured_lookbacks: list[int] = []

    def fake_fetch(db, sym, lookback_seconds=180):
        captured_lookbacks.append(lookback_seconds)
        return df6

    predictor = _StubPredictorWithFS(feature_set="microstructure_v2", bar_minutes=1, prob_up=0.65)
    app.dependency_overrides[_get_forecast_predictor] = lambda: predictor

    try:
        client = TestClient(app)
        with patch("app.highfreq.web._fetch_recent_seconds", side_effect=fake_fetch), \
             patch(
                 "app.highfreq.web._utc_now",
                 return_value=datetime(2026, 5, 1, 0, 6, 1, tzinfo=UTC),
             ):
            r = client.get("/api/highfreq/forecast?symbol=BTCUSDT")
            assert r.status_code == 200
            body = r.json()
            assert body["ok"] is True
            assert body["bar_open_ts"] == "2026-05-01T00:05:00+00:00"
            assert body["bar_close_ts"] == "2026-05-01T00:06:00+00:00"
            assert captured_lookbacks[-1] >= required_lookback_seconds("microstructure_v2", 1)

        # Stale clock -> 503 instead of silently serving bar 00:05 as fresh.
        with patch("app.highfreq.web._fetch_recent_seconds", side_effect=fake_fetch), \
             patch(
                 "app.highfreq.web._utc_now",
                 return_value=datetime(2026, 5, 1, 0, 9, 1, tzinfo=UTC),
             ):
            r_stale = client.get("/api/highfreq/forecast?symbol=BTCUSDT")
            assert r_stale.status_code == 503
            assert r_stale.json()["reason"] == "not_enough_recent_data"
    finally:
        app.dependency_overrides.clear()


def test_web_forecast_endpoint_long_horizon_1m_uses_full_lookback():
    """long_horizon with bar_minutes=1 must NOT fall back to 180s."""
    from app.highfreq.feature_pipeline import required_lookback_seconds

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[_get_db] = lambda: MagicMock()
    predictor = _StubPredictorWithFS(feature_set="long_horizon", bar_minutes=1, prob_up=0.60)
    app.dependency_overrides[_get_forecast_predictor] = lambda: predictor

    df65 = _make_seconds(65, start="2026-05-01 00:00:00")
    seen_lookbacks: list[int] = []

    def fake_fetch(db, sym, lookback_seconds=180):
        seen_lookbacks.append(lookback_seconds)
        return df65

    try:
        client = TestClient(app)
        with patch("app.highfreq.web._fetch_recent_seconds", side_effect=fake_fetch), \
             patch(
                 "app.highfreq.web._utc_now",
                 return_value=datetime(2026, 5, 1, 1, 5, 1, tzinfo=UTC),
             ):
            r = client.get("/api/highfreq/forecast?symbol=BTCUSDT")
            assert r.status_code == 200
            assert seen_lookbacks[-1] >= required_lookback_seconds("long_horizon", 1)
    finally:
        app.dependency_overrides.clear()


def test_web_forecast_ensemble_prefetch_lookback_covers_15m_long_horizon():
    from app.highfreq.feature_pipeline import required_lookback_seconds

    _ENSEMBLE_CACHE.clear()
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[_get_db] = lambda: MagicMock()
    seen_lookbacks: list[int] = []

    def fake_fetch(db, sym, lookback_seconds=180):
        seen_lookbacks.append(lookback_seconds)
        return pd.DataFrame()

    try:
        with patch("app.highfreq.web._fetch_recent_seconds", side_effect=fake_fetch), \
             patch("app.highfreq.web._fetch_recent_futures_seconds", return_value=pd.DataFrame()), \
             patch(
                 "app.highfreq.web._predict_for_horizon",
                 side_effect=[(0.6, {"has_model": True}), (0.55, {"has_model": True})],
             ):
            r = TestClient(app).get("/api/highfreq/forecast_ensemble?symbol=BTCUSDT")
            assert r.status_code == 200
            assert seen_lookbacks[0] >= required_lookback_seconds("long_horizon", 15)
    finally:
        _ENSEMBLE_CACHE.clear()
        app.dependency_overrides.clear()


def test_web_forecast_joint_enforces_as_of_freshness():
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[_get_db] = lambda: MagicMock()

    df3 = _make_seconds(3, start="2026-05-01 00:00:00")
    fake_clf = MagicMock()
    fake_clf.predict_proba.return_value = np.array([[0.35, 0.65]])

    try:
        client = TestClient(app)
        with patch(
            "app.highfreq.web._load_joint_model",
            return_value=(fake_clf, None, {"has_model": True}),
        ), patch("app.highfreq.web._fetch_recent_seconds", return_value=df3), patch(
            "app.highfreq.web._utc_now",
            return_value=datetime(2026, 5, 1, 0, 3, 1, tzinfo=UTC),
        ):
            r = client.get("/api/highfreq/forecast_joint?symbol=BTCUSDT")
            assert r.status_code == 200
            body = r.json()
            assert body["ok"] is True
            assert body["bar_open_ts"] == "2026-05-01T00:02:00+00:00"
            assert body["bar_close_ts"] == "2026-05-01T00:03:00+00:00"

        with patch(
            "app.highfreq.web._load_joint_model",
            return_value=(fake_clf, None, {"has_model": True}),
        ), patch("app.highfreq.web._fetch_recent_seconds", return_value=df3), patch(
            "app.highfreq.web._utc_now",
            return_value=datetime(2026, 5, 1, 0, 6, 1, tzinfo=UTC),
        ):
            r_stale = client.get("/api/highfreq/forecast_joint?symbol=BTCUSDT")
            assert r_stale.status_code == 200
            assert r_stale.json()["ok"] is False
    finally:
        app.dependency_overrides.clear()


# ────────────────────────────────────────────────────────────────────────────
# F09b: LivePredictor._prepare_features rejects missing columns / duplicate idx
# ────────────────────────────────────────────────────────────────────────────


class _DummyModel:
    def predict_proba(self, x):
        return np.array([[0.4, 0.6]])


def test_predictor_rejects_missing_columns_in_series_and_dict(tmp_path: Path, monkeypatch):
    """Missing expected columns must raise ValueError instead of silently
    filling 0.0 and masking schema mismatches between pipeline and weights."""
    weights = tmp_path / "btcusdt_1m.cbm"
    weights.write_bytes(b"stub")
    metrics = tmp_path / "btcusdt_1m_metrics.json"
    metrics.write_text(json.dumps({
        "feature_set": "microstructure_v2",
        "bar_minutes": 1,
        "dir_acc_ci_low": 0.56,
    }))
    monkeypatch.setattr(LivePredictor, "_load_model", lambda self, _path: _DummyModel())

    p = LivePredictor(weights_path=weights, metrics_path=metrics)

    # 1) Passing 18-col base microstructure Series into a 22-col v2 predictor -> ValueError.
    v1_series = pd.Series({c: 1.0 for c in FEATURE_COLUMNS})
    with pytest.raises(ValueError, match="missing expected feature columns"):
        p.predict(v1_series)

    # 2) Passing a dict missing one required column -> ValueError.
    v2_dict = {c: 1.0 for c in MICROSTRUCTURE_V2_FEATURE_COLUMNS[:-1]}
    with pytest.raises(ValueError, match="missing expected feature columns"):
        p.predict(v2_dict)

    # 3) Duplicate index labels in pd.Series -> ValueError (never silent positional fallback).
    dup_index = list(MICROSTRUCTURE_V2_FEATURE_COLUMNS) + [MICROSTRUCTURE_V2_FEATURE_COLUMNS[0]]
    dup_series = pd.Series([1.0] * len(dup_index), index=dup_index)
    with pytest.raises(ValueError, match="duplicate"):
        p.predict(dup_series)

    # 4) Complete v2 Series and dict succeed cleanly.
    full_v2 = {c: 1.0 for c in MICROSTRUCTURE_V2_FEATURE_COLUMNS}
    assert p.predict(pd.Series(full_v2)) == pytest.approx(0.6)
    assert p.predict(full_v2) == pytest.approx(0.6)


def test_paper_trader_runner_15m_uses_actual_15m_bar_close_ts():
    """For a 15m long_horizon model invoked at 20:05:01Z, the latest complete
    15m bar is 19:45..19:59:59 whose true close timestamp is 20:00:00Z, NOT
    wall-clock 20:05:00Z."""
    from app.highfreq.feature_pipeline import required_lookback_seconds

    # Build 22 complete 15-minute bars: 14:30 .. 19:59 (last bar 19:45, close 20:00).
    # Use 30s per minute (450s per 15m bar = MIN_SECONDS_PER_MINUTE * 15) to keep fast.
    rows = []
    t0 = pd.Timestamp("2026-05-01 14:30:00", tz="UTC")
    rng = np.random.default_rng(42)
    for b in range(22):
        bar_start = t0 + pd.Timedelta(minutes=15 * b)
        base_p = 70_000.0 + b * 25.0
        for s in range(0, 15 * 60, 2):  # 450 unique seconds per 15m bar
            rows.append({
                "ts": bar_start + pd.Timedelta(seconds=s),
                "symbol": "BTCUSDT",
                "ofi": float(rng.normal(0.0, 0.3)),
                "microprice": float(base_p + 0.01 * s),
                "depth_imb": 0.05,
                "spread_bps": 0.9,
                "trade_imb": 0.01,
                "n_updates": 6,
            })
    df_15m = pd.DataFrame(rows)
    seen_lookbacks: list[int] = []
    logged_ts: list[datetime] = []

    async def fake_fetch(pool, symbol, lookback_seconds=180):
        seen_lookbacks.append(lookback_seconds)
        return df_15m

    async def fake_log_pred(pool, *, ts, **kwargs):
        logged_ts.append(ts)

    predictor = _StubPredictorWithFS(feature_set="long_horizon", bar_minutes=15, prob_up=0.8)
    trader = PaperTrader("BTCUSDT")
    pool = MagicMock()

    with patch("app.highfreq.paper_trader_runner.fetch_recent_seconds", side_effect=fake_fetch), \
         patch("app.highfreq.predictions_log.log_prediction_async", side_effect=fake_log_pred), \
         patch("app.highfreq.predictions_backfill.backfill_inline_async", new=AsyncMock()):
        asyncio.run(process_one_tick(
            pool=pool,
            predictor=predictor,
            trader=trader,
            symbol="BTCUSDT",
            now=datetime(2026, 5, 1, 20, 5, 1, tzinfo=UTC),
        ))

    assert seen_lookbacks[-1] >= required_lookback_seconds("long_horizon", 15)
    assert predictor.predict_calls == 1
    expected_close = datetime(2026, 5, 1, 20, 0, 0, tzinfo=UTC)
    assert logged_ts == [expected_close]
    assert trader.state.open_position is not None
    assert trader.state.open_position.entry_ts == expected_close


def test_web_forecast_cross_asset_eth_degrades_gracefully_when_btc_ref_missing():
    """ETHUSDT cross_asset forecast must not 500 with KeyError when BTC
    reference seconds are unavailable."""
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[_get_db] = lambda: MagicMock()
    predictor = _StubPredictorWithFS(feature_set="cross_asset", bar_minutes=1, prob_up=0.61)
    app.dependency_overrides[_get_forecast_predictor] = lambda: predictor

    eth6 = _make_seconds(6, start="2026-05-01 00:00:00", symbol="ETHUSDT")

    def fake_fetch(db, sym, lookback_seconds=180):
        return eth6 if sym == "ETHUSDT" else None

    try:
        client = TestClient(app)
        with patch("app.highfreq.web._fetch_recent_seconds", side_effect=fake_fetch), \
             patch(
                 "app.highfreq.web._utc_now",
                 return_value=datetime(2026, 5, 1, 0, 6, 1, tzinfo=UTC),
             ):
            r = client.get("/api/highfreq/forecast?symbol=ETHUSDT")
            assert r.status_code == 200
            body = r.json()
            assert body["ok"] is True
            assert body["bar_close_ts"] == "2026-05-01T00:06:00+00:00"
    finally:
        app.dependency_overrides.clear()


# ────────────────────────────────────────────────────────────────────────────
# Adversarial review regressions (Blockers 1–5 & items 6–7)
# ────────────────────────────────────────────────────────────────────────────


def test_all_null_or_pd_na_microprice_returns_none_without_typeerror():
    """All-None / pd.NA microprice bars must return None cleanly across all
    inference helpers and /forecast_joint instead of crashing with TypeError."""
    for null_val in (None, pd.NA):
        df25 = _make_seconds(25, start="2026-05-01 00:00:00")
        df25["microprice"] = pd.Series([null_val] * len(df25), dtype=object)
        fut25 = _make_futures_seconds(_make_seconds(25, start="2026-05-01 00:00:00"))
        as_of = pd.Timestamp("2026-05-01 00:25:01", tz="UTC")

        assert build_latest_feature_row(df25, as_of=as_of) is None
        assert build_latest_inference_bar(df25, as_of=as_of) is None
        assert build_latest_inference_bar_microstructure_v2(df25, as_of=as_of) is None
        assert build_latest_inference_bar_microstructure_v3(df25, fut25, as_of=as_of) is None
        assert build_latest_inference_bar_cross_asset(
            df25, bar_minutes=1, reference_df_seconds=None, reference_symbol=None, as_of=as_of,
        ) is None
        assert build_latest_inference_bar_long_horizon(
            df25, bar_minutes=1, as_of=as_of,
        ) is None

    # /api/highfreq/forecast_joint must degrade cleanly with no_complete_minute_yet.
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[_get_db] = lambda: MagicMock()
    df3_null = _make_seconds(3, start="2026-05-01 00:00:00")
    df3_null["microprice"] = pd.Series([None] * len(df3_null), dtype=object)
    fake_clf = MagicMock()
    try:
        with patch(
            "app.highfreq.web._load_joint_model",
            return_value=(fake_clf, None, {"has_model": True}),
        ), patch("app.highfreq.web._fetch_recent_seconds", return_value=df3_null), patch(
            "app.highfreq.web._utc_now",
            return_value=datetime(2026, 5, 1, 0, 3, 1, tzinfo=UTC),
        ):
            r = TestClient(app).get("/api/highfreq/forecast_joint?symbol=BTCUSDT")
            assert r.status_code == 200
            body = r.json()
            assert body["ok"] is False
            assert body["reason"] == "no_complete_minute_yet"
    finally:
        app.dependency_overrides.clear()


def test_is_latest_bar_fresh_handles_naive_cutoff_nat_and_future_bars():
    """is_latest_bar_fresh must normalize naive cutoff_floor, reject NaT even
    with max_staleness_bars=None, and reject in-flight or future bars."""
    from app.highfreq.feature_pipeline import is_latest_bar_fresh

    cutoff_utc = pd.Timestamp("2026-05-01 00:03:00", tz="UTC")
    cutoff_naive = pd.Timestamp("2026-05-01 00:03:00")
    bar_open = pd.Timestamp("2026-05-01 00:02:00", tz="UTC")

    assert is_latest_bar_fresh(bar_open, cutoff_floor=cutoff_naive, bar_minutes=1) is True
    assert is_latest_bar_fresh(pd.NaT, cutoff_floor=cutoff_utc, max_staleness_bars=None) is False
    assert is_latest_bar_fresh(cutoff_utc, cutoff_floor=cutoff_utc, bar_minutes=1) is False
    assert (
        is_latest_bar_fresh(
            cutoff_utc + pd.Timedelta(minutes=5),
            cutoff_floor=cutoff_utc,
            bar_minutes=1,
            max_staleness_bars=None,
        )
        is False
    )
    with pytest.raises(ValueError, match="cutoff_floor"):
        is_latest_bar_fresh(bar_open, cutoff_floor=pd.NaT, bar_minutes=1)


def test_strict_integer_validation_rejects_floats_np_bool_and_strings():
    """Floats, numpy booleans, and strings must raise ValueError everywhere
    bar_minutes / max_staleness_bars / min_seconds are validated."""
    from app.highfreq.feature_pipeline import (
        is_latest_bar_fresh,
        required_lookback_seconds,
    )

    df5 = _make_seconds(5, start="2026-05-01 00:00:00")
    as_of = pd.Timestamp("2026-05-01 00:05:01", tz="UTC")

    for bad_bm in (0, -1, 1.5, True, np.bool_(True), "2"):
        with pytest.raises(ValueError, match="bar_minutes"):
            required_lookback_seconds("microstructure", bad_bm)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bar_minutes"):
            build_latest_inference_bar(df5, bar_minutes=bad_bm, as_of=as_of)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bar_minutes"):
            build_latest_inference_bar_cross_asset(
                df5,
                bar_minutes=bad_bm,  # type: ignore[arg-type]
                reference_df_seconds=None,
                reference_symbol=None,
                as_of=as_of,
            )
        with pytest.raises(ValueError, match="bar_minutes"):
            build_latest_inference_bar_long_horizon(
                df5, bar_minutes=bad_bm, as_of=as_of,  # type: ignore[arg-type]
            )

    for bad_stale in (-1, 1.5, True, np.bool_(True), "0"):
        with pytest.raises(ValueError, match="max_staleness_bars"):
            is_latest_bar_fresh(
                pd.Timestamp("2026-05-01 00:02:00", tz="UTC"),
                cutoff_floor=pd.Timestamp("2026-05-01 00:03:00", tz="UTC"),
                max_staleness_bars=bad_stale,  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match="min_seconds"):
        required_lookback_seconds("microstructure", 1, min_seconds=1.5)  # type: ignore[arg-type]


def test_predictor_prepare_features_handles_none_and_pd_na_consistently(
    tmp_path: Path, monkeypatch,
):
    """Present columns containing None or pd.NA (including nullable Float64
    Series and dict) must consistently coerce to 0.0, while non-numeric strings
    still raise ValueError."""
    weights = tmp_path / "btcusdt_1m.cbm"
    weights.write_bytes(b"stub")
    metrics = tmp_path / "btcusdt_1m_metrics.json"
    metrics.write_text(json.dumps({
        "feature_set": "microstructure",
        "bar_minutes": 1,
        "dir_acc_ci_low": 0.56,
    }))
    monkeypatch.setattr(LivePredictor, "_load_model", lambda self, _path: _DummyModel())
    p = LivePredictor(weights_path=weights, metrics_path=metrics)

    base_dict = {c: 1.0 for c in FEATURE_COLUMNS}
    dict_with_none = dict(base_dict, **{FEATURE_COLUMNS[0]: None})
    dict_with_na = dict(base_dict, **{FEATURE_COLUMNS[0]: pd.NA})
    series_obj_na = pd.Series(dict_with_na, dtype=object)
    series_float64_na = pd.Series(
        [pd.NA] + [1.0] * (len(FEATURE_COLUMNS) - 1),
        index=FEATURE_COLUMNS,
        dtype="Float64",
    )

    for inp in (dict_with_none, dict_with_na, series_obj_na, series_float64_na):
        arr = p._prepare_features(inp)
        assert arr[0] == 0.0
        assert np.all(arr[1:] == 1.0)

    bad_dict = dict(base_dict, **{FEATURE_COLUMNS[0]: "bad-number"})
    with pytest.raises(ValueError, match="non-numeric"):
        p._prepare_features(bad_dict)


def test_web_ensemble_cache_respects_utc_now_and_bar_rollover():
    """/api/highfreq/forecast_ensemble must use _utc_now() for ts and cache
    invalidation across minute boundaries so stale feeds are never masked."""
    _ENSEMBLE_CACHE.clear()
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[_get_db] = lambda: MagicMock()

    try:
        client = TestClient(app)
        t1 = datetime(2026, 5, 1, 0, 3, 10, tzinfo=UTC)
        t2_next_min = datetime(2026, 5, 1, 0, 4, 1, tzinfo=UTC)

        with patch("app.highfreq.web._fetch_recent_seconds", return_value=pd.DataFrame()), \
             patch("app.highfreq.web._fetch_recent_futures_seconds", return_value=pd.DataFrame()), \
             patch("app.highfreq.web._utc_now", return_value=t1), \
             patch(
                 "app.highfreq.web._predict_for_horizon",
                 side_effect=[(0.62, {"has_model": True}), (0.58, {"has_model": True})],
             ) as mock_pred:
            r1 = client.get("/api/highfreq/forecast_ensemble?symbol=BTCUSDT")
            assert r1.status_code == 200
            assert r1.json()["ts"] == t1.isoformat()
            assert mock_pred.call_count == 2

        # Next minute rollover: cache MUST miss and surface 503 when components are unavailable.
        with patch("app.highfreq.web._fetch_recent_seconds", return_value=pd.DataFrame()), \
             patch("app.highfreq.web._fetch_recent_futures_seconds", return_value=pd.DataFrame()), \
             patch("app.highfreq.web._utc_now", return_value=t2_next_min), \
             patch(
                 "app.highfreq.web._predict_for_horizon",
                 side_effect=[(None, {"has_model": True}), (None, {"has_model": True})],
             ) as mock_pred_2:
            r2 = client.get("/api/highfreq/forecast_ensemble?symbol=BTCUSDT")
            assert r2.status_code == 503
            assert r2.json()["ts"] == t2_next_min.isoformat()
            assert mock_pred_2.call_count == 2
    finally:
        _ENSEMBLE_CACHE.clear()
        app.dependency_overrides.clear()


def test_web_dashboard_shares_single_as_of_across_symbols():
    """/api/highfreq/dashboard must capture _utc_now() once and pass the exact
    same as_of to every symbol's _predict_for_horizon call."""
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[_get_db] = lambda: MagicMock()
    fixed_now = datetime(2026, 5, 1, 0, 10, 5, tzinfo=UTC)
    seen_as_of: list[datetime | None] = []

    def fake_pred(sym, horizon, db, *, as_of=None, **kwargs):
        seen_as_of.append(as_of)
        return (0.6, {"has_model": True})

    try:
        with patch("app.highfreq.web._utc_now", return_value=fixed_now), \
             patch("app.highfreq.web._predict_for_horizon", side_effect=fake_pred), \
             patch("app.highfreq.web._fetch_recent_seconds", return_value=pd.DataFrame()), \
             patch("app.highfreq.web._read_json_cached", return_value=None):
            r = TestClient(app).get(
                "/api/highfreq/dashboard?symbols=BTCUSDT,ETHUSDT"
            )
            assert r.status_code == 200
            assert r.json()["ts"] == fixed_now.isoformat()
            assert seen_as_of == [fixed_now, fixed_now]
    finally:
        app.dependency_overrides.clear()


def test_multi_symbol_frame_rejected_in_single_symbol_inference_helpers():
    """Passing 2 bars of BTC + 2 bars of ETH must NOT silently pass the >=4 bar
    warmup gate in single-symbol inference helpers."""
    btc2 = _make_seconds(2, start="2026-05-01 00:00:00", symbol="BTCUSDT")
    eth2 = _make_seconds(2, start="2026-05-01 00:00:00", symbol="ETHUSDT")
    mixed = pd.concat([btc2, eth2], ignore_index=True)
    as_of = pd.Timestamp("2026-05-01 00:02:01", tz="UTC")

    with pytest.raises(ValueError, match="multiple symbols"):
        build_latest_inference_bar(mixed, as_of=as_of)
    with pytest.raises(ValueError, match="multiple symbols"):
        build_latest_inference_bar_microstructure_v2(mixed, as_of=as_of)
    with pytest.raises(ValueError, match="multiple symbols"):
        build_latest_inference_bar_microstructure_v3(mixed, None, as_of=as_of)
    with pytest.raises(ValueError, match="multiple symbols"):
        build_latest_inference_bar_cross_asset(
            mixed,
            bar_minutes=1,
            reference_df_seconds=None,
            reference_symbol=None,
            as_of=as_of,
        )
    with pytest.raises(ValueError, match="multiple symbols"):
        build_latest_inference_bar_long_horizon(mixed, bar_minutes=1, as_of=as_of)


def test_mixed_iso8601_string_timestamps_with_fractional_seconds():
    """Mixing whole-second and fractional-second ISO-8601 timestamp strings
    must parse cleanly without ValueError in pandas 2.1."""
    df = _make_seconds(2, start="2026-05-01 00:00:00")
    ts_strs = [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in df["ts"]]
    ts_strs[5] = "2026-05-01T00:00:05.500Z"
    df["ts"] = ts_strs

    bars = aggregate_to_minute(df, bar_minutes=1)
    assert len(bars) == 2

    res = build_latest_inference_bar(
        df, as_of=pd.Timestamp("2026-05-01 00:02:01", tz="UTC"),
    )
    assert res is not None
    assert res[0].attrs["bar_open_ts"] == pd.Timestamp("2026-05-01 00:01:00", tz="UTC")
