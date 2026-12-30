"""UTC grid and prefix contracts for the offline hybrid features."""

import numpy as np
import pandas as pd
import pytest

from app.highfreq.feature_pipeline_hybrid import (
    HYBRID_BASE_COLUMNS,
    build_hybrid_microstructure_features as build,
)


def _bars(slots, minutes=1, price=100.0):
    x = np.arange(len(slots), dtype=float) + 1
    close = price + x + x % 4 / 8
    return pd.DataFrame(
        {
            "minute": pd.Timestamp("2026-01-01", tz="UTC")
            + pd.to_timedelta(slots, unit="min") * minutes,
            "microprice_open": close - 0.25,
            "microprice_high": close + 0.5,
            "microprice_low": close - 1,
            "microprice_close": close,
            "ofi_sum": x,
            "ofi_mean": x / 10,
            "depth_imb_last": x / 20,
            "depth_imb_mean": x / 30,
            "trade_imb_sum": x * 2,
            "trade_imb_abs_sum": x * 3 + 1,
            "spread_bps_mean": x / 5,
            "n_updates_sum": x + 5,
        }
    )


@pytest.mark.parametrize("minutes", [1, 5, 15])
def test_missing_slots_do_not_turn_into_adjacent_bars(minutes):
    bars = _bars([0, 1, 2, 10, 11], minutes)
    result = build(bars.iloc[::-1])
    assert list(result) == HYBRID_BASE_COLUMNS
    assert result.index.equals(pd.RangeIndex(len(bars)))
    assert (result.loc[3, ["ret_1", "ret_3", "depth_diff", "trd_accel"]] == 0).all()
    assert result.loc[3, "ofi_3bar"] == bars.loc[3, "ofi_sum"]
    close = bars.microprice_close
    assert result.loc[4, "ret_1"] == (close[4] / close[3] - 1) * 1e4
    assert result.loc[4, "ret_3"] == 0
    assert result.loc[3, "ret_10"] == (close[3] / close[0] - 1) * 1e4


@pytest.mark.parametrize("minutes", [5, 15])
def test_peer_uses_its_own_observations_on_target_grid(minutes):
    bars = _bars([0, 1, 5, 6, 7], minutes)
    peer = _bars([0, 1, 2, 4, 5, 7], minutes, price=200.0)
    result = build(bars, peer_bars={"ETHUSDT": peer})
    close = peer.microprice_close
    assert result.loc[2, "eth_ret1"] == (close[4] / close[3] - 1) * 1e4
    assert result.loc[2, "eth_ret3"] == (close[4] / close[2] - 1) * 1e4
    assert result.loc[4, "eth_ret1"] == 0
    assert result.loc[4, "eth_ret3"] == (close[5] / close[3] - 1) * 1e4
    assert result.loc[2, "eth_rel1"] == 0


def test_contiguous_120_bar_parity_and_prefix_invariance(monkeypatch):
    bars = _bars([*range(120), 125, 126, 128, 130, 131])
    peer = _bars(range(132), price=200.0)
    full = build(bars, peer_bars={"ETH": peer})
    for stop in (80, 120, 122, 123):
        prefix = build(
            bars.iloc[:stop],
            peer_bars={"ETH": peer[peer.minute <= bars.minute[stop - 1]]},
        )
        pd.testing.assert_frame_equal(prefix, full.iloc[:stop], check_exact=True)

    def unexpected_reindex(*args, **kwargs):
        pytest.fail("contiguous target bars must bypass grid expansion")

    monkeypatch.setattr(pd.DataFrame, "reindex", unexpected_reindex)
    contiguous = build(bars.iloc[:120])
    pd.testing.assert_frame_equal(
        contiguous, full.loc[:119, HYBRID_BASE_COLUMNS], check_exact=True
    )


def test_compressed_grid_matches_dense_windows_and_preserves_sparse_prefix():
    slots = [*range(40), 43, 45, 50, 51, 52, 200, 201]
    bars = _bars(slots)
    peer = _bars([*range(50), 52, 197, 199, 200, 201], price=200.0)
    peers = {"ETH": peer}
    dense = bars.set_index("minute").asfreq("min").reset_index()
    expected = build(dense, peer_bars=peers).iloc[slots].reset_index(drop=True)
    actual = build(bars, peer_bars=peers)
    pd.testing.assert_frame_equal(actual, expected, rtol=0, atol=1e-11)
    prefix = build(bars.iloc[:-2], peer_bars=peers)
    pd.testing.assert_frame_equal(prefix, actual.iloc[:-2], check_exact=True)


@pytest.mark.parametrize("gap", [75, 30 * 24 * 60, 365 * 24 * 60])
def test_large_gap_bounds_the_grid_and_decays_ema_over_elapsed_time(monkeypatch, gap):
    bars = _bars([0, 1, gap, gap + 1])
    original = pd.DataFrame.reindex

    def bounded_reindex(frame, index, **kwargs):
        assert len(index) <= len(bars) + 65
        return original(frame, index, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "reindex", bounded_reindex)
    result = build(bars)
    assert result.loc[2, "ret_1"] == 0
    assert result.loc[2, "ofi_10bar"] == bars.ofi_sum[2]
    for span in (5, 20):
        close = bars.microprice_close.set_axis(bars.minute)
        ema = close.asfreq("min").ewm(span=span, adjust=False).mean().loc[close.index]
        np.testing.assert_allclose(
            result[f"ema{span}_dist"], (close / ema - 1) * 1e4, rtol=0, atol=1e-11
        )


def test_explicit_cadence_handles_sparse_prefix_and_duplicates():
    bars = _bars([0, 3, 3, 4], minutes=5)
    result = build(bars, bar_seconds=300)
    assert len(result) == len(bars)
    assert result.loc[1, "ret_1"] == 0
    pd.testing.assert_series_equal(result.iloc[1], result.iloc[2], check_names=False)
    close = bars.microprice_close
    assert result.loc[3, "ret_1"] == (close[3] / close[2] - 1) * 1e4
    prefix = build(bars.iloc[:3], bar_seconds=300)
    pd.testing.assert_frame_equal(prefix, result.iloc[:3], check_exact=True)


def test_irregular_timestamps_are_preserved():
    bars = _bars([0, 3, 5, 7])
    assert build(bars).ofi_sum.tolist() == bars.ofi_sum.tolist()
    bars["minute"] = [
        "2026-01-01T10:00:00+00:00",
        "2026-01-01T11:00:00+02:00",
        "2026-01-01T12:00:00+00:00",
        "2026-01-01T13:00:00+00:00",
    ]
    assert build(bars).ofi_sum.tolist() == bars.ofi_sum.tolist()


@pytest.mark.parametrize("seconds", [0, -60])
def test_invalid_step_is_rejected(seconds):
    with pytest.raises(ValueError, match="bar_seconds"):
        build(_bars([0]), bar_seconds=seconds)
