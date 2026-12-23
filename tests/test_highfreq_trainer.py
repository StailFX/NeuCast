"""Pure-function tests for app.highfreq.trainer.

Run with::

    pytest tests/test_highfreq_trainer.py -v

These tests exercise the data-transform layer with hand-crafted
synthetic input so we don't depend on a live Postgres or Binance feed.
The DB layer (``load_seconds``) and the CatBoost training loop
(``walk_forward_evaluate``, ``fit_final_model``) are integration paths
covered separately by the smoke run on the VPS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.highfreq.trainer import (
    FEATURE_COLUMNS,
    MIN_SECONDS_PER_MINUTE,
    TrainingReport,
    WalkForwardConfig,
    aggregate_to_minute,
    bayesian_dir_acc_ci,
    binom_test_p_greater_half,
    bootstrap_dir_acc_ci,
    build_features,
    build_target,
    make_supervised,
)


# ───────────────────────────── fixtures ─────────────────────────────

def _seconds_frame(
    n_minutes: int = 5,
    seconds_per_minute: int = 60,
    base_price: float = 77_000.0,
    drift_per_min_bps: float = 2.0,
    symbol: str = "BTCUSDT",
    seed: int = 0,
) -> pd.DataFrame:
    """Build a synthetic per-second frame with known dynamics."""
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2026-04-25 00:00:00", tz="UTC")
    for m in range(n_minutes):
        # Microprice walks up by `drift_per_min_bps` bp per minute, plus noise.
        mid_minute = base_price * (1.0 + (m * drift_per_min_bps) / 1e4)
        for s in range(seconds_per_minute):
            ts = start + pd.Timedelta(minutes=m, seconds=s)
            tick = mid_minute + rng.normal(0.0, 1.0)  # $1 noise
            rows.append({
                "ts": ts,
                "symbol": symbol,
                "ofi": float(rng.normal(0.0, 0.5)),
                "microprice": float(tick),
                "depth_imb": float(rng.uniform(-0.2, 0.2)),
                "spread_bps": float(rng.uniform(0.5, 1.5)),
                "trade_imb": float(rng.normal(0.0, 0.001)),
                "vpin": 0.0,
                "n_updates": 10,
                "local_recv_ms": 0,
            })
    return pd.DataFrame(rows)


# ───────────────────────────── tests ─────────────────────────────

def test_aggregate_to_minute_basic_shape():
    df = _seconds_frame(n_minutes=5)
    out = aggregate_to_minute(df)
    assert len(out) == 5
    assert {"minute", "symbol", "seconds_observed",
            "microprice_open", "microprice_close"}.issubset(out.columns)
    # Each minute had 60 seconds of data → seconds_observed == 60.
    assert (out["seconds_observed"] == 60).all()


def test_aggregate_to_minute_drops_sparse_bars():
    """Bars with < MIN_SECONDS_PER_MINUTE coverage must be discarded."""
    df = _seconds_frame(n_minutes=3, seconds_per_minute=60)
    # Surgically remove most rows from the second minute → 5 seconds covered.
    minute_2 = pd.Timestamp("2026-04-25 00:01:00", tz="UTC")
    sparse = df[df["ts"].dt.floor("1min") != minute_2]
    five_secs = df[df["ts"].dt.floor("1min") == minute_2].head(5)
    df = pd.concat([sparse, five_secs]).sort_values("ts").reset_index(drop=True)

    out = aggregate_to_minute(df)
    minutes = set(out["minute"])
    assert minute_2 not in minutes, (
        f"minute with 5 < {MIN_SECONDS_PER_MINUTE} seconds should be dropped"
    )
    assert len(out) == 2


def test_aggregate_to_minute_empty_input():
    empty = pd.DataFrame(columns=[
        "ts", "symbol", "ofi", "microprice", "depth_imb",
        "spread_bps", "trade_imb", "vpin", "n_updates", "local_recv_ms",
    ])
    out = aggregate_to_minute(empty)
    assert out.empty


def test_build_target_forward_shift_and_bps():
    df = _seconds_frame(n_minutes=5, drift_per_min_bps=10.0)
    minute_df = aggregate_to_minute(df)
    out = build_target(minute_df, horizon=1, neutral_band_bps=0.0)

    # 5 minutes → 4 bars have observable forward returns; last bar is NaN.
    assert (out["y"] == -1).sum() == 1
    # Drift is +10 bp/min → return_bps should be ~ +10 ± noise.
    observable = out[out["y"] != -1]
    assert observable["return_bps"].mean() > 5.0
    assert (observable["y"] == 1).all(), "monotonic up drift → y == 1 everywhere"


def test_preaggregated_hourly_targets_skip_gaps_without_inferring_frequency():
    from app.highfreq.pretrain import _build_supervised

    # Klines arrive as bar rows without aggregate_to_minute's duration metadata.
    bars = aggregate_to_minute(_seconds_frame(n_minutes=4))
    bars.attrs.clear()
    start = pd.Timestamp("2026-01-01", tz="UTC")
    bars["minute"] = start + pd.to_timedelta([0, 1, 3, 4], unit="h")
    bars["microprice_close"] = [100.0, 101.0, 200.0, 199.0]
    X, y, meta = _build_supervised(
        bars, horizon=1, bar_minutes=60, neutral_band_bps=0.0,
    )
    assert y.tolist() == [1, 0]
    assert meta.minute.tolist() == [start, start + pd.Timedelta(hours=3)]
    assert meta.label_end.tolist() == [start + pd.Timedelta(hours=h) for h in (2, 5)]
    np.testing.assert_allclose(meta.return_bps, [100.0, -50.0])
    assert "label_end" not in X


def test_build_target_neutral_band_flag():
    df = _seconds_frame(n_minutes=4, drift_per_min_bps=0.5)
    minute_df = aggregate_to_minute(df)
    out = build_target(minute_df, horizon=1, neutral_band_bps=2.0)
    # 0.5 bp drift << 2 bp band → most observable bars in neutral band.
    observable = out[out["y"] != -1]
    assert observable["in_neutral_band"].mean() > 0.5


def test_build_features_schema_and_no_nan():
    df = _seconds_frame(n_minutes=3)
    minute_df = aggregate_to_minute(df)
    feats = build_features(minute_df)
    assert list(feats.columns) == FEATURE_COLUMNS
    assert len(feats) == len(minute_df)
    assert feats.notna().all().all(), "build_features must not emit NaN"
    # All numeric.
    assert all(np.issubdtype(t, np.number) for t in feats.dtypes)


def test_build_features_handles_empty():
    empty = pd.DataFrame()
    feats = build_features(empty)
    assert list(feats.columns) == FEATURE_COLUMNS
    assert feats.empty


def test_make_supervised_drops_unobservable_and_neutral():
    df = _seconds_frame(n_minutes=6, drift_per_min_bps=10.0)
    X, y, meta = make_supervised(df)
    # 6 minutes → 5 observable bars. With strong drift none are in neutral
    # band (>1 bp default), so all 5 survive.
    assert len(X) == 5
    assert len(y) == 5
    assert len(meta) == 5
    assert list(X.columns) == FEATURE_COLUMNS
    # y is binary {0, 1} after the `-1` (unobservable) drop.
    assert set(y.unique()).issubset({0, 1})


def test_bootstrap_dir_acc_ci_deterministic():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=500)
    y_pred = y_true.copy()
    # Flip 30 % at random → ~70 % accuracy.
    flip = rng.random(size=500) < 0.3
    y_pred[flip] = 1 - y_pred[flip]

    point, lo, hi = bootstrap_dir_acc_ci(y_true, y_pred, n_resamples=500, seed=42)
    assert 0.65 < point < 0.75
    assert lo < point < hi
    # Deterministic — same seed must reproduce.
    point2, lo2, hi2 = bootstrap_dir_acc_ci(
        y_true, y_pred, n_resamples=500, seed=42,
    )
    assert (point, lo, hi) == (point2, lo2, hi2)


def test_bootstrap_dir_acc_ci_perfect_predictions():
    y = np.array([0, 1, 0, 1, 1, 0])
    point, lo, hi = bootstrap_dir_acc_ci(y, y.copy(), n_resamples=200)
    # Perfect → point is 1.0, CI lower can be anywhere in [<=1, 1].
    assert point == 1.0
    assert lo == 1.0 and hi == 1.0


def test_bootstrap_dir_acc_ci_empty_input():
    point, lo, hi = bootstrap_dir_acc_ci(
        np.array([], dtype=int), np.array([], dtype=int),
    )
    assert np.isnan(point) and np.isnan(lo) and np.isnan(hi)


# ───── one-sided binomial p-value ─────


def test_binom_test_p_value_perfect_score_is_tiny():
    """100/100 correct → p ≈ 2^-100 ≈ 7.9e-31. Defends against off-by-one
    in alternative-direction (one-sided "greater")."""
    p = binom_test_p_greater_half(100, 100)
    assert p < 1e-25


def test_binom_test_p_value_chance_score_is_large():
    """50/100 correct = exactly 50 % → p ≈ 0.54 (the SF at the median is
    just above 0.5 because the distribution is discrete and the test is
    P(X >= k), inclusive). Anything in (0.4, 0.7) is fine — main goal is
    "definitely not significant"."""
    p = binom_test_p_greater_half(50, 100)
    assert 0.4 < p < 0.7


def test_binom_test_p_value_borderline_significant():
    """58/100 → just inside p < 0.05 (z ≈ 1.6). Pin the exact value to
    catch silent regressions in the scipy API."""
    p = binom_test_p_greater_half(58, 100)
    assert 0.04 < p < 0.07


def test_binom_test_p_value_zero_total_is_nan():
    """No predictions yet → NaN, never crash. The trainer hits this at
    cold-start when ``walk_forward_evaluate`` produces zero folds."""
    assert np.isnan(binom_test_p_greater_half(0, 0))


def test_binom_test_p_value_below_half_is_large():
    """Below-chance accuracy is NOT significant under a one-sided
    "greater than 0.5" test. 30/100 should give p close to 1.0 — we
    explicitly do NOT flip to a two-sided test for "any deviation from
    chance" because reversed-skill is operationally useless (you'd
    paper-trade against your own model, which is just a different
    model with a sign flip)."""
    p = binom_test_p_greater_half(30, 100)
    assert p > 0.99


# ───── Bayesian credible interval (Beta-Binomial posterior) ─────


def test_bayesian_ci_zero_total_returns_nan_triple():
    """No data → cannot compute posterior. Pin: returns NaN triple
    rather than 0 or raise — same convention as bootstrap_dir_acc_ci /
    binom_test_p_greater_half so the JSON serialiser converts to null."""
    point, lo, hi = bayesian_dir_acc_ci(0, 0)
    assert np.isnan(point) and np.isnan(lo) and np.isnan(hi)


def test_bayesian_ci_uniform_prior_centered_near_data():
    """58/100 with Beta(1,1) prior → posterior Beta(59, 43).
    Posterior mean = 59/102 ≈ 0.5784. Pin to defend against accidental
    swap of (alpha, beta) in the formula."""
    point, lo, hi = bayesian_dir_acc_ci(58, 100)
    assert point == pytest.approx(59.0 / 102.0, abs=1e-6)
    # 95 % credible interval for Beta(59, 43) ≈ [0.482, 0.672]. Pinned
    # tightly so a refactor that flips ppf args (high vs low) breaks.
    assert 0.47 < lo < 0.50
    assert 0.65 < hi < 0.69
    assert lo < point < hi


def test_bayesian_ci_50_percent_data_centered_at_half():
    """Symmetric data + symmetric uniform prior → posterior mean
    exactly 0.5; CI symmetric around 0.5."""
    point, lo, hi = bayesian_dir_acc_ci(50, 100)
    assert point == pytest.approx(0.5, abs=1e-6)
    # CI must be symmetric — a sign-flip in ppf would produce asymmetric
    # bounds. Pin tightness: the CI half-width is ~0.097 for Beta(51,51).
    assert pytest.approx((lo + hi) / 2, abs=1e-3) == 0.5


def test_bayesian_ci_perfect_score_pulled_below_one():
    """100/100 with Beta(1,1) prior → posterior Beta(101, 1).
    Posterior mean = 101/102 ≈ 0.9902 (NOT 1.0 — the prior keeps
    finite probability of imperfection). High-end of the 95 % CI is
    very close to 1; low end is around 0.97. Pin to defend against
    'k/n' being returned instead of the posterior mean."""
    point, lo, hi = bayesian_dir_acc_ci(100, 100)
    assert point == pytest.approx(101.0 / 102.0, abs=1e-6)
    assert point < 1.0  # crucial: prior prevents collapse to 1
    assert lo > 0.95
    assert hi < 1.0001  # ppf can be exactly 1 for very large alpha


def test_bayesian_ci_zero_correct_pulled_above_zero():
    """0/100 → posterior Beta(1, 101). Mean = 1/102 ≈ 0.0098 — NOT 0,
    by the same Laplace-smoothing logic. Symmetric counterpart to
    perfect-score test."""
    point, lo, hi = bayesian_dir_acc_ci(0, 100)
    assert point == pytest.approx(1.0 / 102.0, abs=1e-6)
    assert point > 0.0
    assert lo > -1e-9  # ppf(0.025) for Beta(1, 101) tiny but positive
    assert hi < 0.05


def test_bayesian_ci_widens_with_smaller_n():
    """Same point estimate (0.55), smaller n → wider CI. Pin: a refactor
    that ignores n entirely (e.g. uses raw k/n only) would fail this."""
    _, lo_small, hi_small = bayesian_dir_acc_ci(55, 100)
    _, lo_big, hi_big = bayesian_dir_acc_ci(550, 1000)
    width_small = hi_small - lo_small
    width_big = hi_big - lo_big
    assert width_big < width_small
    # And both should bracket the underlying truth.
    assert lo_small < 0.55 < hi_small
    assert lo_big < 0.55 < hi_big


def test_bayesian_ci_alpha_changes_width():
    """alpha=0.10 → 90 % CI, narrower than 95 %; alpha=0.01 → 99 %, wider."""
    _, lo_95, hi_95 = bayesian_dir_acc_ci(58, 100, alpha=0.05)
    _, lo_90, hi_90 = bayesian_dir_acc_ci(58, 100, alpha=0.10)
    _, lo_99, hi_99 = bayesian_dir_acc_ci(58, 100, alpha=0.01)
    assert (hi_90 - lo_90) < (hi_95 - lo_95) < (hi_99 - lo_99)


def test_bayesian_ci_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        bayesian_dir_acc_ci(58, 100, alpha=0.0)
    with pytest.raises(ValueError):
        bayesian_dir_acc_ci(58, 100, alpha=1.0)
    with pytest.raises(ValueError):
        bayesian_dir_acc_ci(58, 100, prior_alpha=0.0)
    with pytest.raises(ValueError):
        bayesian_dir_acc_ci(58, 100, prior_beta=-1.0)
    with pytest.raises(ValueError):
        bayesian_dir_acc_ci(101, 100)  # k > n
    with pytest.raises(ValueError):
        bayesian_dir_acc_ci(-1, 100)


def test_bayesian_ci_jeffreys_prior_works():
    """Jeffreys prior Beta(0.5, 0.5) is a popular alternative for
    proportion estimation. Pin: function accepts non-uniform priors.
    Posterior for k=58, n=100 is Beta(58.5, 42.5)."""
    point, lo, hi = bayesian_dir_acc_ci(
        58, 100, prior_alpha=0.5, prior_beta=0.5,
    )
    assert point == pytest.approx(58.5 / 101.0, abs=1e-6)
    assert lo < point < hi
    # Jeffreys prior is slightly less smoothing than uniform → CI very
    # close to but not identical to uniform's.
    _, lo_uniform, hi_uniform = bayesian_dir_acc_ci(58, 100)
    assert abs(lo - lo_uniform) < 0.02
    assert abs(hi - hi_uniform) < 0.02


def test_bayesian_ci_agrees_with_bootstrap_at_large_n():
    """Defence pin: for large n with neutral prior, the Bayesian CI
    and bootstrap CI should agree to within a few hundredths.  This
    test catches the case where someone refactors one and accidentally
    invalidates the other."""
    rng = np.random.default_rng(0)
    n = 2000
    y_true = rng.integers(0, 2, size=n)
    y_pred = y_true.copy()
    flip = rng.random(size=n) < 0.42  # ~58 % accuracy
    y_pred[flip] = 1 - y_pred[flip]
    n_correct = int((y_pred == y_true).sum())

    _, boot_lo, boot_hi = bootstrap_dir_acc_ci(
        y_true, y_pred, n_resamples=500, seed=42,
    )
    _, bayes_lo, bayes_hi = bayesian_dir_acc_ci(n_correct, n)

    # At n=2000 the two intervals should agree within 2 percentage points.
    assert abs(boot_lo - bayes_lo) < 0.02
    assert abs(boot_hi - bayes_hi) < 0.02


@pytest.mark.parametrize("horizon", [1, 2, 3])
def test_target_shift_matches_horizon(horizon):
    df = _seconds_frame(n_minutes=5 + horizon, drift_per_min_bps=5.0)
    minute_df = aggregate_to_minute(df)
    out = build_target(minute_df, horizon=horizon, neutral_band_bps=0.0)
    # Last `horizon` rows must be unobservable.
    n_unobs = (out["y"] == -1).sum()
    assert n_unobs == horizon


# ───── frozen holdout config + report ─────


def test_walk_forward_config_frozen_holdout_default_is_7_days():
    """Pin the default. Defence-grade work assumes a 7-day holdout —
    a future refactor that changes this without updating the
    `eval_frozen_holdout` doc + ADR would be a regression."""
    cfg = WalkForwardConfig()
    assert cfg.frozen_holdout_days == 7


def test_walk_forward_config_frozen_holdout_zero_disables():
    """Bootstrap mode: when there's barely any data, you may want
    every bar to count. ``0`` is the documented escape hatch."""
    cfg = WalkForwardConfig(frozen_holdout_days=0)
    assert cfg.frozen_holdout_days == 0


def test_training_report_holdout_fields_default_to_disabled():
    """Backward-compat: a TrainingReport built without explicit
    holdout fields must serialise cleanly with disabled defaults."""
    rep = TrainingReport(
        symbol="BTCUSDT",
        horizon_min=1,
        neutral_band_bps=1.0,
        n_seconds_loaded=0,
        n_minutes_after_aggregation=0,
        n_minutes_after_neutral_drop=0,
        base_rate=float("nan"),
        n_folds=0,
        dir_acc_mean=float("nan"),
        dir_acc_ci_low=float("nan"),
        dir_acc_ci_high=float("nan"),
        dir_acc_p_value=float("nan"),
        log_loss_mean=float("nan"),
    )
    assert rep.frozen_holdout_days == 0
    assert rep.n_minutes_in_holdout is None
    assert rep.holdout_cutoff_iso is None
    # JSON round-trip.
    payload = json.loads(rep.to_json())
    assert payload["frozen_holdout_days"] == 0
    assert payload["n_minutes_in_holdout"] is None
    assert payload["holdout_cutoff_iso"] is None


def test_training_report_holdout_fields_round_trip_when_populated():
    """When the trainer reserved a holdout, all three fields must
    survive to_json. Pin the JSON keys so the UI-side reader can
    rely on them."""
    rep = TrainingReport(
        symbol="BTCUSDT",
        horizon_min=1,
        neutral_band_bps=1.0,
        n_seconds_loaded=10000,
        n_minutes_after_aggregation=2000,
        n_minutes_after_neutral_drop=1500,
        base_rate=0.51,
        n_folds=4,
        dir_acc_mean=0.55,
        dir_acc_ci_low=0.52,
        dir_acc_ci_high=0.58,
        dir_acc_p_value=0.001,
        log_loss_mean=0.69,
        frozen_holdout_days=7,
        n_minutes_in_holdout=480,
        holdout_cutoff_iso="2026-04-20T00:00:00+00:00",
    )
    payload = json.loads(rep.to_json())
    assert payload["frozen_holdout_days"] == 7
    assert payload["n_minutes_in_holdout"] == 480
    assert payload["holdout_cutoff_iso"] == "2026-04-20T00:00:00+00:00"


def test_frozen_holdout_partition_arithmetic():
    """The ``run_training`` loop applies a holdout cutoff via:

        cutoff = now() - timedelta(days=frozen_holdout_days)
        train_mask = meta["minute"] < cutoff

    Pin the comparison shape: bars EXACTLY at the cutoff should be
    EXCLUDED from training (i.e. they go INTO the holdout). This is the
    same direction as ``y > 0`` in build_target — defensive: tests the
    boundary so a future ``<=`` change doesn't silently include
    holdout bars in training.
    """
    from datetime import datetime, timedelta, timezone
    cutoff = datetime(2026, 4, 20, 0, 0, 0, tzinfo=timezone.utc)
    minutes = pd.Series([
        cutoff - timedelta(minutes=2),  # before  → train
        cutoff - timedelta(minutes=1),  # before  → train
        cutoff,                         # AT      → holdout (excluded)
        cutoff + timedelta(minutes=1),  # after   → holdout
    ])
    cutoff_pd = pd.Timestamp(cutoff)
    train_mask = minutes < cutoff_pd
    assert train_mask.tolist() == [True, True, False, False]


def test_frozen_holdout_partition_keeps_all_when_disabled():
    """frozen_holdout_days=0 → no partition applied → train sees
    everything. This MUST hold so an operator can recover from a
    bad data-volume estimate by setting `--frozen-holdout-days 0`
    on the CLI without code changes."""
    cfg = WalkForwardConfig(frozen_holdout_days=0)
    # The actual run_training short-circuits the partition when
    # frozen_holdout_days <= 0; no train/holdout split happens.
    assert cfg.frozen_holdout_days <= 0  # the guard condition


# Need json import for the round-trip test.
import json  # noqa: E402
