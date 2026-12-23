"""Temporal feature history must be independent of label eligibility."""
import numpy as np
import pandas as pd
import pytest

from app.highfreq.feature_pipeline import (
    aggregate_to_minute,
    build_features,
    build_latest_inference_bar,
    make_supervised,
    select_supervised_rows,
)
from app.highfreq.feature_pipeline_cross_asset import build_latest_inference_bar_cross_asset
from app.highfreq.feature_pipeline_long_horizon import build_latest_inference_bar_long_horizon
from app.highfreq.feature_pipeline_microstructure_v2 import build_latest_inference_bar_microstructure_v2
from app.highfreq.feature_pipeline_microstructure_v3 import build_latest_inference_bar_microstructure_v3
from app.highfreq.trainer import _make_supervised_for_feature_set, build_bar_features


FAMILIES = ["microstructure_v2", "microstructure_v3", "cross_asset", "long_horizon"]
START = pd.Timestamp("2026-01-01", tz="UTC")


def seconds(prices, symbol="ETHUSDT"):
    minute = np.repeat(np.arange(len(prices)), 60)
    return pd.DataFrame({
        "ts": pd.date_range(START, periods=len(minute), freq="s"),
        "symbol": symbol,
        "microprice": np.repeat(prices, 60),
        "ofi": minute + 1.0,
        "trade_imb": np.where(minute % 2, -1.0, 1.0),
        "spread_bps": 1.0,
        "depth_imb": 0.1,
        "n_updates": 10,
    })


def reference_streams(n):
    btc = seconds(200.0 + np.arange(n), "BTCUSDT")
    futures = seconds(101.0 + 2 * np.arange(n))
    futures["mark_price"] = futures["microprice"]
    futures["funding_rate"] = 0.0001
    return btc, futures


def training_rows(family, spot, **kwargs):
    btc, futures = reference_streams(len(spot) // 60)
    X, y, meta = _make_supervised_for_feature_set(
        spot, feature_set=family, bar_minutes=1, target_symbol="ETHUSDT",
        reference_df_secs=btc, futures_df_secs=futures, **kwargs,
    )
    assert X.index.equals(y.index) and X.index.equals(meta.index)
    assert y.dtype == np.int8
    assert not {
        "y", "microprice_future", "return_bps", "label_end", "in_neutral_band",
    }.intersection(X)
    return X.set_index(meta.minute), y, meta


@pytest.mark.parametrize("family", FAMILIES)
def test_future_neutrality_cannot_change_existing_prefix(family):
    # Changing t+1 removes the t-1 label for H=2. Its bar must stay in X's history.
    before, _, _ = training_rows(family, seconds([100, 101, 102, 103, 104, 105]), horizon=2)
    after, _, _ = training_rows(family, seconds([100, 101, 102, 101, 104, 105]), horizon=2)
    assert before.index.minute.tolist() == [0, 1, 2, 3]
    assert after.index.minute.tolist() == [0, 2, 3]
    common_prefix = after.index[:2]
    pd.testing.assert_frame_equal(before.loc[common_prefix], after.loc[common_prefix])
    t2 = START + pd.Timedelta(minutes=2)
    if family == "cross_asset":
        assert after.loc[t2, "ofi_sum_lag1"] == 120.0
    if family == "microstructure_v2":
        assert after.loc[t2, "trade_buy_ratio_lag1"] == -1.0


@pytest.mark.parametrize("family", FAMILIES)
def test_one_bar_training_matches_serving_after_neutral_bar(family):
    prices = np.arange(100.0, 126.0)
    prices[22] = prices[21]
    spot = seconds(prices)
    X, _, meta = training_rows(family, spot)
    full, _, _ = training_rows(family, spot, neutral_band_bps=0)
    assert 21 not in X.index.minute and 21 in full.index.minute
    pd.testing.assert_frame_equal(X, full.loc[X.index])

    # Serving discards the in-flight minute. No later prices are visible.
    prefix = spot.iloc[:23 * 60 + 1]
    btc, futures = reference_streams(23)
    if family == "microstructure_v2":
        online = build_latest_inference_bar_microstructure_v2(prefix)
    elif family == "microstructure_v3":
        online = build_latest_inference_bar_microstructure_v3(prefix, futures)
    elif family == "cross_asset":
        online = build_latest_inference_bar_cross_asset(
            prefix, bar_minutes=1, reference_df_seconds=btc, reference_symbol="BTCUSDT",
        )
    else:
        online = build_latest_inference_bar_long_horizon(prefix, bar_minutes=1)
    features, close = online
    assert close == prices[22]
    pd.testing.assert_series_equal(
        X.loc[START + pd.Timedelta(minutes=22)], features,
        check_names=False, rtol=1e-9, atol=1e-12,
    )
    assert meta.label_end.equals(meta.minute + pd.Timedelta(minutes=2))


@pytest.mark.parametrize("family", FAMILIES)
def test_censored_rows_preserve_empty_schema(family):
    valid, _, meta = training_rows(family, seconds([100, 101, 102]))
    for spot in [seconds([]), seconds([100, 100, 100])]:
        empty, y, empty_meta = training_rows(family, spot)
        assert empty.empty and y.empty and empty_meta.empty
        assert empty.columns.equals(valid.columns)
        assert empty_meta.columns.equals(meta.columns)


def test_censored_label_does_not_remove_observed_history():
    spot = seconds([100, 101, 102, 103, 104])
    spot = spot[spot.ts.dt.minute != 2]
    X, _, _ = training_rows("cross_asset", spot, horizon=2)
    assert X.index.minute.tolist() == [1]
    assert X.iloc[0].ofi_sum_lag1 == 60.0


def test_pretrain_uses_full_history_of_unsorted_hourly_candles():
    from app.highfreq.pretrain import _build_supervised

    spot = seconds([100, 101, 101, 103, 104])
    expected, _, _ = training_rows("long_horizon", spot)
    bars = aggregate_to_minute(spot)
    bars["minute"] = pd.date_range(START, periods=5, freq="h")
    X, y, meta = _build_supervised(
        bars.iloc[::-1], horizon=1, bar_minutes=60, neutral_band_bps=1,
    )
    assert meta.minute.dt.hour.tolist() == [0, 2, 3]
    assert y.tolist() == [1, 1, 1]
    np.testing.assert_allclose(X.ema_5_dist_bps, expected.ema_5_dist_bps)


def test_joint_features_retain_history_per_symbol_before_chronological_sort():
    from app.highfreq.feature_pipeline_joint import make_joint_supervised

    eth = seconds([100, 101, 101, 103, 104])
    btc = seconds([205, 204, 203, 202, 201], "BTCUSDT")
    expected, _, _ = training_rows("long_horizon", eth)
    X, y, meta = make_joint_supervised(
        {"ETHUSDT": eth, "BTCUSDT": btc}, use_long_horizon_features=True,
    )
    assert meta.minute.is_monotonic_increasing
    assert X.is_eth.tolist() == [0, 1, 0, 0, 1, 0, 1]
    assert y.tolist() == X.is_eth.tolist()
    pd.testing.assert_frame_equal(
        X.loc[X.is_eth == 1, expected.columns].reset_index(drop=True),
        expected.reset_index(drop=True),
    )
    assert meta.label_end.equals(meta.minute + pd.Timedelta(minutes=2))


def test_v3_basis_change_does_not_cross_symbol_boundaries():
    eth = seconds([100, 102, 104])
    btc = seconds([200, 202, 204], "BTCUSDT")
    futures = pd.concat([btc, eth], ignore_index=True)
    futures["microprice"] += 1
    futures["mark_price"] = futures["microprice"]
    futures["funding_rate"] = 0.0001
    X, _, meta = _make_supervised_for_feature_set(
        pd.concat([eth, btc]), feature_set="microstructure_v3",
        bar_minutes=1, futures_df_secs=futures,
    )
    assert X.loc[meta.minute == START, "basis_change_bps"].tolist() == [0, 0]


@pytest.mark.parametrize("tool", ["multi_horizon", "sweep"])
def test_evaluation_tools_compute_features_without_label_columns(monkeypatch, tool):
    from app.highfreq import feature_pipeline_long_horizon as pipeline
    from tools.hyperparam_sweep import evaluate_one_combo
    from tools.multi_horizon_eval import evaluate_one_horizon

    original = pipeline.build_long_horizon_features
    inputs = []

    def record_bars(bars):
        inputs.append(bars)
        return original(bars)

    monkeypatch.setattr(pipeline, "build_long_horizon_features", record_bars)
    spot = seconds([100, 101, 101, 103, 104])
    # Insufficient history for a fold, so no model is trained.
    params = dict(
        symbol="ETHUSDT", feature_set="long_horizon", bar_minutes=1,
        initial_train_bars=100, test_fold_bars=5, step_bars=5, neutral_band_bps=1,
    )
    if tool == "sweep":
        report = evaluate_one_combo(
            spot, **params, reference_df_secs=None, depth=3,
            iterations=10, learning_rate=0.1, l2_leaf_reg=1,
        )
    else:
        report = evaluate_one_horizon(spot, **params)
    assert report.n_bars_after_neutral_drop == 3
    assert len(inputs) == 1
    pd.testing.assert_frame_equal(inputs[0], aggregate_to_minute(spot))


def test_time_stop_filters_labels_without_changing_lags():
    from tools.tbl_vs_direction_eval import _build_supervised_with_tbl

    X, y, meta = _build_supervised_with_tbl(
        seconds([100, 101, 101, 103, 102], "BTCUSDT"),
        target_symbol="BTCUSDT", feature_set="cross_asset", bar_minutes=1,
        tp_bps=10, sl_bps=10, time_stop_bars=1,
    )
    assert meta.minute.dt.minute.tolist() == [0, 2, 3]
    assert y.tolist() == [1, 1, 0]
    assert X.ofi_sum_lag1.tolist() == [0.0, 120.0, 180.0]


@pytest.mark.parametrize("family", FAMILIES)
def test_tail_extension_and_repeatability_preserve_prefix(family):
    short_spot = seconds([100, 101, 102, 103, 104])
    long_spot = seconds([100, 101, 102, 103, 104, 120, 90])
    X_short, y_short, m_short = training_rows(family, short_spot, horizon=2)
    X_repeat, y_repeat, m_repeat = training_rows(family, short_spot, horizon=2)
    X_long, _, _ = training_rows(family, long_spot, horizon=2)
    assert X_short.index.minute.tolist() == [0, 1, 2]
    pd.testing.assert_frame_equal(X_short, X_repeat)
    pd.testing.assert_series_equal(y_short, y_repeat)
    pd.testing.assert_frame_equal(m_short, m_repeat)
    pd.testing.assert_frame_equal(X_short, X_long.loc[X_short.index])


@pytest.mark.parametrize("family", FAMILIES)
def test_invalid_future_price_censors_label_but_keeps_bar_in_history(family):
    # Minute 2 has price 0 -> minute 0 label is censored (H=2), but minute 0 stays in history.
    full, _, _ = training_rows(family, seconds([100, 101, 102, 103, 104]), horizon=2)
    broken, _, _ = training_rows(family, seconds([100, 101, 0, 103, 104]), horizon=2)
    assert broken.index.minute.tolist() == [1]
    t1 = START + pd.Timedelta(minutes=1)
    pd.testing.assert_series_equal(full.loc[t1], broken.loc[t1], rtol=1e-9, atol=1e-12)


def test_v1_make_supervised_matches_online_and_preserves_label_end():
    spot = seconds([100, 101, 101, 103, 104])
    X, y, meta = make_supervised(spot)
    assert meta.minute.dt.minute.tolist() == [0, 2, 3]
    assert meta.label_end.equals(meta.minute + pd.Timedelta(minutes=2))
    assert y.dtype == np.int8
    online_feats, close = build_latest_inference_bar(spot.iloc[:3 * 60 + 1])
    assert close == 101.0
    pd.testing.assert_series_equal(
        X.iloc[1], online_feats, check_names=False, rtol=1e-9, atol=1e-12,
    )


def test_select_supervised_rows_accepts_non_range_index_and_empty_datetime_index():
    bars = aggregate_to_minute(seconds([100, 101, 102, 103]))
    empty_dt = bars.iloc[0:0].set_index(pd.DatetimeIndex([], tz="UTC"))
    X_empty, y_empty, m_empty = select_supervised_rows(
        empty_dt, build_features(empty_dt), horizon=1, neutral_band_bps=1.0, bar_minutes=1,
    )
    assert X_empty.empty and y_empty.empty and m_empty.empty
    assert y_empty.dtype == np.int8

    sliced = bars.iloc[1:].copy()
    X_v1, y_v1, m_v1 = select_supervised_rows(
        sliced, build_features(sliced), horizon=1, neutral_band_bps=1.0, bar_minutes=1,
    )
    X_lh, y_lh, m_lh = select_supervised_rows(
        sliced, build_bar_features(sliced, feature_set="long_horizon", bar_minutes=1),
        horizon=1, neutral_band_bps=1.0, bar_minutes=1,
    )
    assert len(X_v1) == len(y_v1) == len(m_v1) == 2
    assert len(X_lh) == len(y_lh) == len(m_lh) == 2

    with pytest.raises(ValueError, match="sorted"):
        select_supervised_rows(
            bars.iloc[::-1].reset_index(drop=True),
            build_features(bars.iloc[::-1].reset_index(drop=True)),
            horizon=1, neutral_band_bps=1.0, bar_minutes=1,
        )


def test_pretrain_empty_non_range_index_and_joint_empty_inputs():
    from app.highfreq.feature_pipeline_joint import JOINT_FEATURE_COLUMNS, make_joint_supervised
    from app.highfreq.feature_pipeline_long_horizon import LONG_HORIZON_FEATURE_COLUMNS
    from app.highfreq.pretrain import _build_supervised

    bars = aggregate_to_minute(seconds([100, 101]))
    empty_dt = bars.iloc[0:0].set_index(pd.DatetimeIndex([], tz="UTC"))
    X_pre, y_pre, m_pre = _build_supervised(empty_dt, horizon=1, neutral_band_bps=1.0, bar_minutes=60)
    assert X_pre.empty and list(X_pre.columns) == LONG_HORIZON_FEATURE_COLUMNS
    assert y_pre.empty and y_pre.dtype == np.int8 and m_pre.empty

    X_j, y_j, m_j = make_joint_supervised({})
    assert X_j.empty and list(X_j.columns) == JOINT_FEATURE_COLUMNS
    assert y_j.empty and y_j.dtype == np.int8 and "label_end" in m_j.columns


def test_cross_asset_empty_columnless_reference_zero_fills_without_keyerror():
    spot = seconds([100, 101, 102, 103])
    X, y, meta = _make_supervised_for_feature_set(
        spot, feature_set="cross_asset", bar_minutes=1,
        target_symbol="ETHUSDT", reference_df_secs=pd.DataFrame(),
    )
    assert len(X) == len(y) == len(meta) == 3
    assert (X["ref_ofi_sum"] == 0.0).all()


@pytest.mark.parametrize("family", ["microstructure_v2", "cross_asset"])
def test_multi_symbol_lags_remain_isolated_per_symbol(family):
    eth = seconds([100, 102, 104], "ETHUSDT")
    btc = seconds([200, 202, 204], "BTCUSDT")
    pooled = pd.concat([eth, btc], ignore_index=True)
    X, _, meta = _make_supervised_for_feature_set(
        pooled, feature_set=family, bar_minutes=1,
        target_symbol="ETHUSDT", reference_df_secs=btc,
    )
    first_rows = X.loc[meta.minute == START]
    assert len(first_rows) == 2
    col = "trade_buy_ratio_lag1" if family == "microstructure_v2" else "ofi_sum_lag1"
    assert first_rows[col].tolist() == [0.0, 0.0]
