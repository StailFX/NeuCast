"""TDD regression suite for NC-008 / Audit F15:
- Autocorrelation-aware circular block bootstrap vs naive i.i.d. bootstrap
- Effective sample size (Bartlett lag window) & block-length sensitivity
- Paired block-bootstrap lift CI on identical timestamps
- Classification metrics with coverage/abstentions, balanced accuracy, Brier/ECE,
  and explicit separation of causal train-majority vs test-majority oracle
- Honest causal baselines & feature-group ablations on identical purged splits
  preserving negative/null results
- Trainer, LivePredictor (skill gate vs probability calibration quality), and
  frozen holdout evaluator integration.
"""
from __future__ import annotations

import json
import math
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from app.highfreq.feature_pipeline import FEATURE_COLUMNS
from app.highfreq.predictor import LivePredictor
from app.highfreq.trainer import (
    WalkForwardConfig,
    bootstrap_dir_acc_ci,
    run_training,
    walk_forward_evaluate,
)


_DEFAULT_FIXTURE: dict = {
    "fixture_id": "neucast_evaluation_sample_v1",
    "seed": 42,
    "autocorrelated_regime": {
        "n_regimes": 20,
        "regime_length": 20,
        "win_regime_hit_rate": 0.90,
        "loss_regime_hit_rate": 0.25,
    },
    "benchmark_fixture": {
        "n_bars": 420,
        "bar_minutes": 1,
        "horizon": 1,
        "initial_train_minutes": 180,
        "test_fold_minutes": 60,
        "step_minutes": 60,
        "min_train_samples": 120,
        "block_lengths": [1, 5, 15, 30],
        "ofi_signal_strength": 1.6,
    },
}


def _load_fixture() -> dict:
    return _DEFAULT_FIXTURE


def _make_synthetic_supervised(
    n_bars: int = 420,
    *,
    bar_minutes: int = 1,
    horizon: int = 1,
    ofi_signal_strength: float = 1.6,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build deterministic (X, y, meta) spanning multiple UTC sessions where
    OFI carries real directional signal and price-only features are noise."""
    rng = np.random.default_rng(seed)
    minutes = pd.date_range(
        "2026-05-01T00:00:00Z", periods=n_bars, freq=f"{bar_minutes}min", tz="UTC",
    )
    label_end = minutes + pd.Timedelta(minutes=bar_minutes * (horizon + 1))

    ofi = rng.normal(0.0, 1.0, size=n_bars)
    noise = rng.normal(0.0, 1.0, size=n_bars)
    latent = ofi_signal_strength * ofi + noise
    y_arr = (latent >= 0.0).astype(np.int8)

    data: dict[str, np.ndarray] = {col: rng.normal(0.0, 1.0, size=n_bars) for col in FEATURE_COLUMNS}
    data["ofi_sum"] = ofi * 10.0
    data["ofi_mean"] = ofi
    data["ofi_std"] = np.abs(rng.normal(0.5, 0.1, size=n_bars))
    data["microprice_return_bps"] = rng.normal(0.0, 2.0, size=n_bars)
    data["microprice_high_low_bps"] = np.abs(rng.normal(5.0, 1.0, size=n_bars))
    data["hour_of_day"] = minutes.hour.to_numpy(dtype=float)
    data["minute_of_hour"] = minutes.minute.to_numpy(dtype=float)
    data["day_of_week"] = minutes.dayofweek.to_numpy(dtype=float)
    data["hour_of_week"] = (minutes.dayofweek * 24 + minutes.hour).to_numpy(dtype=float)

    X = pd.DataFrame(data, columns=FEATURE_COLUMNS)
    y = pd.Series(y_arr, name="y")
    meta = pd.DataFrame({
        "symbol": ["BTCUSDT"] * n_bars,
        "minute": minutes,
        "label_end": label_end,
        "microprice_close": 100.0 + np.cumsum(rng.normal(0.0, 0.05, size=n_bars)),
        "return_bps": latent * 3.0,
    })
    return X, y, meta


def _fast_logistic_factory(cfg: WalkForwardConfig):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=500, random_state=cfg.random_seed),
    )


# ────────────────────────────────────────────────────────────────────────────
# 1. Block bootstrap vs i.i.d., effective N, and paired lift CI
# ────────────────────────────────────────────────────────────────────────────


def test_f15_block_bootstrap_widens_ci_on_autocorrelated_regimes_and_tracks_neff():
    from app.highfreq.evaluation import (
        block_length_sensitivity,
        circular_block_bootstrap_mean_ci,
        effective_sample_size,
    )

    fx = _load_fixture()["autocorrelated_regime"]
    rng = np.random.default_rng(42)
    blocks = []
    for i in range(fx["n_regimes"]):
        p = fx["win_regime_hit_rate"] if (i % 2 == 0) else fx["loss_regime_hit_rate"]
        blocks.append((rng.random(fx["regime_length"]) < p).astype(float))
    corr = np.concatenate(blocks)

    ci_iid = circular_block_bootstrap_mean_ci(corr, block_length=1, n_resamples=1000, seed=7)
    ci_blk = circular_block_bootstrap_mean_ci(corr, block_length=20, n_resamples=1000, seed=7)
    neff = effective_sample_size(corr)

    assert ci_iid.point == pytest.approx(float(corr.mean()))
    assert ci_blk.point == pytest.approx(float(corr.mean()))
    assert ci_blk.method == "circular_block_bootstrap"
    # On regime-clustered accuracy, block bootstrap CI MUST be substantially wider than i.i.d.!
    assert (ci_blk.ci_high - ci_blk.ci_low) > 1.5 * (ci_iid.ci_high - ci_iid.ci_low)
    assert neff < len(corr) * 0.4

    # Deterministic replay with same seed
    ci_blk2 = circular_block_bootstrap_mean_ci(corr, block_length=20, n_resamples=1000, seed=7)
    assert ci_blk == ci_blk2

    # Sensitivity table across multiple block lengths
    sens = block_length_sensitivity(corr, block_lengths=(1, 5, 15, 20), n_resamples=600, seed=7)
    assert list(sens.keys()) == [1, 5, 15, 20]
    assert sens[20]["width"] > sens[1]["width"]

    # Reject invalid / bool / non-finite inputs
    with pytest.raises(ValueError, match="bool|numeric"):
        circular_block_bootstrap_mean_ci(np.array([True, False, True]), block_length=1)
    with pytest.raises(ValueError, match="finite"):
        circular_block_bootstrap_mean_ci(np.array([1.0, float("nan"), 0.0]), block_length=1)
    with pytest.raises(ValueError, match="block_length"):
        circular_block_bootstrap_mean_ci(corr, block_length=0)


def test_f15_paired_block_bootstrap_cancels_common_regime_noise():
    from app.highfreq.evaluation import (
        circular_block_bootstrap_mean_ci,
        paired_block_bootstrap_diff_ci,
    )

    # Strong shared regime shock (alternating 20-bar blocks of 0.85 and 0.25)
    # while model A consistently beats baseline B by +0.10.
    rng = np.random.default_rng(11)
    a_parts, b_parts = [], []
    for i in range(20):
        base_p = 0.75 if (i % 2 == 0) else 0.25
        u = rng.random(20)
        b_parts.append((u < base_p).astype(float))
        a_parts.append((u < min(1.0, base_p + 0.10)).astype(float))
    a = np.concatenate(a_parts)
    b = np.concatenate(b_parts)

    paired = paired_block_bootstrap_diff_ci(a, b, block_length=20, n_resamples=1000, seed=42)
    ci_a = circular_block_bootstrap_mean_ci(a, block_length=20, n_resamples=1000, seed=42)

    assert paired.point_diff == pytest.approx(float((a - b).mean()))
    assert paired.ci_low > 0.0
    assert paired.p_value_one_sided < 0.05
    # Paired diff CI must be tighter than standalone model A CI under shared regime shocks!
    assert (paired.ci_high - paired.ci_low) < (ci_a.ci_high - ci_a.ci_low)

    # Identical scores -> zero diff, p=1.0
    eq = paired_block_bootstrap_diff_ci(a, a.copy(), block_length=10, n_resamples=200, seed=42)
    assert eq.point_diff == 0.0
    assert eq.ci_low == 0.0 and eq.ci_high == 0.0
    assert eq.p_value_one_sided == pytest.approx(1.0)


# ────────────────────────────────────────────────────────────────────────────
# 2. Classification coverage, calibration, and oracle vs causal majority
# ────────────────────────────────────────────────────────────────────────────


def test_f15_classification_metrics_reports_abstentions_balanced_acc_and_oracle():
    from app.highfreq.evaluation import compute_classification_metrics

    y_true = np.array([1, 1, 1, 1, 0, 0, 1, 0, 1, 0])
    # 4 high-confidence correct, 2 high-confidence wrong, 4 abstained (in (0.35, 0.65))
    proba = np.array([0.85, 0.80, 0.50, 0.52, 0.15, 0.20, 0.25, 0.75, 0.48, 0.55])

    m = compute_classification_metrics(y_true, proba, confidence_threshold=0.65)
    assert m.n_total == 10
    assert m.n_covered == 6
    assert m.coverage_rate == pytest.approx(0.6)
    assert m.abstention_rate == pytest.approx(0.4)
    assert m.dir_acc == pytest.approx(4 / 6)
    assert math.isfinite(m.balanced_accuracy)
    assert math.isfinite(m.f1_macro)
    assert math.isfinite(m.log_loss)
    assert math.isfinite(m.brier_score)
    assert math.isfinite(m.ece)
    # 6 positives out of 10 -> descriptive test-majority oracle = 0.6
    assert m.test_majority_oracle_rate == pytest.approx(0.6)

    # All abstained -> clean NaNs, zero coverage
    m_none = compute_classification_metrics(y_true, np.full(10, 0.5), confidence_threshold=0.7)
    assert m_none.n_covered == 0
    assert m_none.coverage_rate == 0.0
    assert m_none.abstention_rate == 1.0
    assert math.isnan(m_none.dir_acc)
    assert math.isnan(m_none.balanced_accuracy)


def test_f15_causal_train_majority_diverges_from_oracle_on_regime_flip():
    """Train fold is 80% class 1, test fold flips to 80% class 0: causal
    train_majority predicts 1 and scores 0.20, whereas test_majority_oracle_rate
    is 0.80 — proving zero target peeking."""
    from app.highfreq.evaluation import run_benchmark_suite

    X, _, meta = _make_synthetic_supervised(n_bars=260, ofi_signal_strength=0.0, seed=3)
    # First 180 bars: 80% ones; last 80 bars: 80% zeros.
    y_arr = np.zeros(260, dtype=np.int8)
    y_arr[:144] = 1
    y_arr[180:196] = 1
    rng = np.random.default_rng(5)
    rng.shuffle(y_arr[:180])
    rng.shuffle(y_arr[180:])
    y = pd.Series(y_arr, name="y")

    cfg = WalkForwardConfig(
        initial_train_minutes=180,
        test_fold_minutes=60,
        step_minutes=60,
        min_train_samples=120,
        horizon=1,
        bar_minutes=1,
        embargo_bars=1,
        purge_bars=0,
        random_seed=42,
    )
    report = run_benchmark_suite(
        X,
        y,
        meta,
        config=cfg,
        model_factory=_fast_logistic_factory,
        block_lengths=(1, 5, 15),
        n_resamples=200,
    )
    tm = report.variants["train_majority"]
    assert tm.metrics.dir_acc < 0.35
    assert tm.metrics.test_majority_oracle_rate > 0.65
    assert tm.metrics.test_majority_oracle_rate - tm.metrics.dir_acc > 0.40


# ────────────────────────────────────────────────────────────────────────────
# 3. Full benchmark & ablation suite on identical purged timestamps
# ────────────────────────────────────────────────────────────────────────────


def test_f15_benchmark_suite_identical_timestamps_ofi_lift_and_negative_preservation():
    from app.highfreq.evaluation import run_benchmark_suite

    fx = _load_fixture()["benchmark_fixture"]
    X, y, meta = _make_synthetic_supervised(
        n_bars=fx["n_bars"],
        bar_minutes=fx["bar_minutes"],
        horizon=fx["horizon"],
        ofi_signal_strength=fx["ofi_signal_strength"],
        seed=42,
    )
    cfg = WalkForwardConfig(
        initial_train_minutes=fx["initial_train_minutes"],
        test_fold_minutes=fx["test_fold_minutes"],
        step_minutes=fx["step_minutes"],
        min_train_samples=fx["min_train_samples"],
        bar_minutes=fx["bar_minutes"],
        horizon=fx["horizon"],
        embargo_bars=1,
        purge_bars=0,
        random_seed=42,
    )

    rep1 = run_benchmark_suite(
        X,
        y,
        meta,
        config=cfg,
        model_factory=_fast_logistic_factory,
        block_lengths=tuple(fx["block_lengths"]),
        n_resamples=400,
    )
    rep2 = run_benchmark_suite(
        X,
        y,
        meta,
        config=cfg,
        model_factory=_fast_logistic_factory,
        block_lengths=tuple(fx["block_lengths"]),
        n_resamples=400,
    )

    expected_variants = {
        "random_uniform",
        "train_majority",
        "last_return_persistence",
        "price_only_logistic",
        "price_only",
        "ofi_only",
        "microstructure_no_ofi",
        "full_microstructure",
    }
    assert expected_variants.issubset(set(rep1.variants.keys()))
    assert rep1.all_variants_identical_timestamps is True
    assert rep1.preserves_negative_results is True
    assert rep1.data_fingerprint == rep2.data_fingerprint
    assert rep1.n_oos_samples > 0

    # Every variant was evaluated on the exact same number of OOS samples.
    counts = {v.metrics.n_total for v in rep1.variants.values()}
    assert counts == {rep1.n_oos_samples}

    # OFI-carrying variants significantly beat price-only & no-OFI ablations!
    full = rep1.variants["full_microstructure"]
    assert full.metrics.dir_acc > 0.70
    assert full.paired_vs_train_majority is not None
    assert full.paired_vs_train_majority.ci_low > 0.0
    assert full.paired_vs_price_only is not None
    assert full.paired_vs_price_only.ci_low > 0.0
    assert rep1.marginal_ofi_lift is not None
    assert rep1.marginal_ofi_lift.ci_low > 0.0

    # Block-length sensitivity & time-regime slices populated.
    assert set(full.block_sensitivity.keys()) == set(fx["block_lengths"])
    assert "chronological_halves" in full.regime_breakdown
    assert "utc_sessions" in full.regime_breakdown

    # Negative/null variants are preserved (e.g. random_uniform / price_only_logistic).
    assert rep1.n_negative_or_null_variants >= 1

    # Strict RFC-7159 JSON serialization round-trip.
    parsed = json.loads(rep1.to_json())
    assert parsed["data_fingerprint"] == rep1.data_fingerprint
    assert parsed["all_variants_identical_timestamps"] is True
    assert parsed["preserves_negative_results"] is True


# ────────────────────────────────────────────────────────────────────────────
# 4. Trainer, LivePredictor & Frozen Holdout integration
# ────────────────────────────────────────────────────────────────────────────


def test_f15_trainer_block_bootstrap_and_causal_baseline_in_report(tmp_path):
    # Direct bootstrap_dir_acc_ci widens on autocorrelated errors with default block bootstrap.
    y_true = np.ones(400, dtype=int)
    y_pred = np.concatenate([np.ones(20, dtype=int) if i % 2 == 0 else np.zeros(20, dtype=int) for i in range(20)])
    _, lo_iid, hi_iid = bootstrap_dir_acc_ci(y_true, y_pred, n_resamples=600, seed=42, block_length=1)
    _, lo_auto, hi_auto = bootstrap_dir_acc_ci(y_true, y_pred, n_resamples=600, seed=42)
    assert (hi_auto - lo_auto) > (hi_iid - lo_iid)

    # walk_forward_evaluate records causal train_majority_pred and fold baselines.
    X, y, meta = _make_synthetic_supervised(n_bars=260, ofi_signal_strength=1.5, seed=9)
    cfg = WalkForwardConfig(
        initial_train_minutes=140,
        test_fold_minutes=40,
        step_minutes=40,
        min_train_samples=100,
        catboost_iterations=20,
        catboost_depth=3,
        frozen_holdout_days=0,
        embargo_bars=1,
        random_seed=42,
    )
    folds, preds = walk_forward_evaluate(X, y, meta, config=cfg)
    assert len(folds) >= 2
    assert "train_majority_pred" in preds.columns
    assert all(0.0 <= f.train_majority_acc <= 1.0 for f in folds)
    assert all(0.5 <= f.test_majority_oracle_rate <= 1.0 for f in folds)

    # Full run_training report carries F15 fields and valid RFC-7159 JSON.
    # Synthesize 260 minutes x 60 seconds with slight monotonic + OFI signal.
    rng = np.random.default_rng(12)
    n_min = 240
    ts = pd.date_range("2026-05-01T00:00:00Z", periods=n_min * 60, freq="1s", tz="UTC")
    ofi_min = rng.normal(0.0, 1.0, size=n_min)
    prices_min = 100.0 + np.cumsum(np.r_[0.0, ofi_min[:-1] * 0.05 + rng.normal(0.0, 0.02, size=n_min - 1)])
    df_secs = pd.DataFrame({
        "ts": ts,
        "symbol": "BTCUSDT",
        "ofi": np.repeat(ofi_min, 60),
        "microprice": np.repeat(prices_min, 60) + rng.normal(0.0, 1e-4, size=n_min * 60),
        "depth_imb": rng.uniform(-0.2, 0.2, size=n_min * 60),
        "spread_bps": 1.0,
        "trade_imb": 0.0,
        "vpin": 0.0,
        "n_updates": 5,
        "local_recv_ms": 0,
    })

    out_cbm = tmp_path / "btcusdt_1m.cbm"
    with patch("app.highfreq.trainer.load_seconds", return_value=df_secs):
        rep = run_training(
            "postgresql://unused",
            symbol="BTCUSDT",
            since_hours=6.0,
            out_path=out_cbm,
            config=cfg,
        )

    assert rep.n_folds >= 1
    assert rep.dir_acc_ci_method == "circular_block_bootstrap"
    assert rep.dir_acc_bootstrap_block_length is not None and rep.dir_acc_bootstrap_block_length >= 1
    assert rep.dir_acc_effective_n is not None and rep.dir_acc_effective_n >= 1.0
    assert rep.dir_acc_ci_sensitivity is not None and "1" in rep.dir_acc_ci_sensitivity
    assert rep.train_majority_acc is not None and math.isfinite(rep.train_majority_acc)
    assert rep.test_majority_oracle_rate is not None and 0.5 <= rep.test_majority_oracle_rate <= 1.0
    assert rep.dir_acc_lift_vs_train_majority is not None
    assert rep.statistical_skill_gate_passed == (rep.dir_acc_ci_low > 0.5)
    parsed = json.loads(rep.to_json())
    assert parsed["dir_acc_ci_method"] == "circular_block_bootstrap"
    assert "statistical_skill_gate_passed" in parsed


def test_f15_predictor_distinguishes_statistical_skill_gate_from_calibration_quality(tmp_path):
    weights = tmp_path / "btcusdt_1m.cbm"
    metrics = tmp_path / "btcusdt_1m_metrics.json"
    metrics.write_text(json.dumps({
        "dir_acc_mean": 0.58,
        "dir_acc_ci_low": 0.53,
        "dir_acc_ci_high": 0.63,
        "dir_acc_ci_method": "circular_block_bootstrap",
        "dir_acc_bootstrap_block_length": 15,
        "calibrator_brier": 0.245,
        "calibrator_ece": 0.042,
        "calibrator_brier_post": 0.238,
        "calibrator_ece_post": 0.015,
        "conformal_probability_scale": "calibrated",
        "statistical_skill_gate_passed": True,
    }))

    pred = LivePredictor(weights_path=weights, metrics_path=metrics)
    assert pred.has_statistical_skill() is True
    assert pred.is_calibrated() is True  # backward-compatible alias

    cq = pred.calibration_quality()
    assert cq["statistical_skill_gate_passed"] is True
    assert cq["has_calibrator"] is False  # no .calibrator.joblib loaded
    assert cq["calibrator_brier"] == pytest.approx(0.245)
    assert cq["calibrator_ece_post"] == pytest.approx(0.015)
    assert cq["conformal_probability_scale"] == "calibrated"
    assert cq["dir_acc_ci_method"] == "circular_block_bootstrap"
    assert cq["dir_acc_bootstrap_block_length"] == 15


def test_f15_frozen_holdout_reports_block_bootstrap_and_calibration_diagnostics():
    from tools.eval_frozen_holdout import evaluate_holdout_seconds

    rng = np.random.default_rng(21)
    n_min = 90
    ts = pd.date_range("2026-05-01T00:00:00Z", periods=n_min * 60, freq="1s", tz="UTC")
    prices_min = 100.0 + np.cumsum(rng.normal(0.0, 0.04, size=n_min))
    df_secs = pd.DataFrame({
        "ts": ts,
        "symbol": "BTCUSDT",
        "ofi": rng.normal(0.0, 1.0, size=n_min * 60),
        "microprice": np.repeat(prices_min, 60) + rng.normal(0.0, 1e-4, size=n_min * 60),
        "depth_imb": 0.0,
        "spread_bps": 1.0,
        "trade_imb": 0.0,
        "vpin": 0.0,
        "n_updates": 5,
        "local_recv_ms": 0,
    })

    class _StubModel:
        def predict_proba(self, X):
            p = np.full(len(X), 0.62)
            return np.column_stack([1.0 - p, p])

    report, _, _ = evaluate_holdout_seconds(
        df_secs,
        model=_StubModel(),
        symbol="BTCUSDT",
        cutoff_iso="2026-05-01T00:30:00Z",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
    )
    assert report.n_eligible > 0
    assert report.dir_acc_ci_method == "circular_block_bootstrap"
    assert report.dir_acc_bootstrap_block_length is not None and report.dir_acc_bootstrap_block_length >= 1
    assert report.dir_acc_effective_n is not None
    assert report.dir_acc_ci_sensitivity is not None and "1" in report.dir_acc_ci_sensitivity
    assert report.balanced_accuracy is not None and math.isfinite(report.balanced_accuracy)
    assert report.brier_score is not None and math.isfinite(report.brier_score)
    assert report.ece is not None and math.isfinite(report.ece)
    assert report.test_majority_oracle_rate == pytest.approx(report.base_rate)
    parsed = json.loads(report.to_json())
    assert parsed["dir_acc_ci_method"] == "circular_block_bootstrap"


# ────────────────────────────────────────────────────────────────────────────
# 5. Adversarial regression tests for review findings #1–#12
# ────────────────────────────────────────────────────────────────────────────


def test_f15_review_paired_sensitivity_scale_invariance_and_single_class_f1():
    """Findings #1, #6, #8: paired_block_length_sensitivity, scale-invariant
    effective_sample_size (1e-8 and 1e200), and single-class perfect f1_macro."""
    from app.highfreq.evaluation import (
        compute_classification_metrics,
        effective_sample_size,
        paired_block_length_sensitivity,
    )

    # #1: paired_block_length_sensitivity exists and reports width + p_value
    rng = np.random.default_rng(17)
    a = np.repeat([1.0, 0.0], 40)
    b = np.clip(a - rng.choice([0.0, 1.0], size=80, p=[0.8, 0.2]), 0.0, 1.0)
    psens = paired_block_length_sensitivity(
        a, b, block_lengths=(1, 5, 15), n_resamples=300, seed=42,
    )
    assert list(psens.keys()) == [1, 5, 15]
    assert all(
        {"point_diff", "ci_low", "ci_high", "width", "se", "p_value_one_sided", "effective_block_length"}
        <= set(v.keys())
        for v in psens.values()
    )

    # #6: single-class perfect predictions -> f1_macro == 1.0 (matches sklearn)
    m_ones = compute_classification_metrics(np.ones(5, dtype=int), np.full(5, 0.9))
    assert m_ones.f1_pos == pytest.approx(1.0)
    assert m_ones.f1_macro == pytest.approx(1.0)
    m_zeros = compute_classification_metrics(np.zeros(5, dtype=int), np.full(5, 0.1))
    assert m_zeros.f1_macro == pytest.approx(1.0)

    # #8: scale-invariant effective_sample_size across tiny and huge scales
    base = np.repeat([1.0, -1.0], 50)
    neff_1 = effective_sample_size(base)
    neff_tiny = effective_sample_size(base * 1e-8)
    neff_huge = effective_sample_size(base * 1e200)
    assert neff_1 < 25.0
    assert neff_tiny == pytest.approx(neff_1, rel=1e-9)
    assert neff_huge == pytest.approx(neff_1, rel=1e-9)


def test_f15_review_validation_fingerprint_baselines_and_extended_groups():
    """Findings #2, #3, #4, #7, #9, #10: fingerprint sensitivity to X/symbol,
    reserved baseline protection, NaN predict_proba abstention, strict 1-D/bool/
    complex/seed/n/dup-column checks, overlapping fold rejection, named v2/v3/
    cross_asset ablation groups, and timestamp-aligned chronological halves."""
    from app.highfreq.evaluation import (
        _compute_data_fingerprint,
        circular_block_bootstrap_mean_ci,
        compute_classification_metrics,
        default_ablation_groups,
        effective_sample_size,
        evaluate_by_time_regime,
        paired_block_bootstrap_diff_ci,
        recommended_block_length,
        run_benchmark_suite,
    )
    from app.highfreq.feature_pipeline_cross_asset import feature_columns_for
    from app.highfreq.feature_pipeline_microstructure_v2 import MICROSTRUCTURE_V2_FEATURE_COLUMNS
    from app.highfreq.feature_pipeline_microstructure_v3 import microstructure_v3_feature_columns

    # #2: fingerprint reacts to X values, symbol, and avoids '|' collision
    X, y, meta = _make_synthetic_supervised(n_bars=260, ofi_signal_strength=0.0, seed=19)
    cfg = WalkForwardConfig(
        initial_train_minutes=140,
        test_fold_minutes=40,
        step_minutes=40,
        min_train_samples=100,
        horizon=1,
        bar_minutes=1,
        embargo_bars=1,
        random_seed=42,
    )
    X_zero = X.copy()
    X_zero.iloc[:, :] = 0.0
    meta_eth = meta.copy()
    meta_eth["symbol"] = "ETHUSDT"
    fp_base = _compute_data_fingerprint(meta["minute"], meta["label_end"], y, X, symbol=meta["symbol"])
    fp_x0 = _compute_data_fingerprint(meta["minute"], meta["label_end"], y, X_zero, symbol=meta["symbol"])
    fp_eth = _compute_data_fingerprint(meta["minute"], meta["label_end"], y, X, symbol=meta_eth["symbol"])
    assert fp_base != fp_x0
    assert fp_base != fp_eth

    df_a = pd.DataFrame({"a|b": [1.0, 2.0], "c": [3.0, 4.0]})
    df_b = pd.DataFrame({"a": [1.0, 2.0], "b|c": [3.0, 4.0]})
    t2 = pd.Series(pd.date_range("2026-05-01T00:00:00Z", periods=2, freq="1min", tz="UTC"))
    le2 = t2 + pd.Timedelta(minutes=2)
    y2 = pd.Series([0, 1], dtype=np.int8)
    assert _compute_data_fingerprint(t2, le2, y2, df_a) != _compute_data_fingerprint(t2, le2, y2, df_b)

    # #3: ablation_groups cannot overwrite reserved baseline names
    with pytest.raises(ValueError, match="reserved|baseline"):
        run_benchmark_suite(
            X, y, meta, config=cfg,
            ablation_groups={"train_majority": ["ofi_sum", "ofi_mean"]},
            model_factory=_fast_logistic_factory, n_resamples=100,
        )

    # #4: NaN predict_proba maps to abstention (-1), never covered class 0
    class _NanModel:
        def fit(self, X_tr, y_tr, **kw):
            return self

        def predict_proba(self, X_te):
            return np.full((len(X_te), 2), np.nan)

    rep_nan = run_benchmark_suite(
        X, y, meta, config=cfg,
        ablation_groups={"ofi_only": ["ofi_sum", "ofi_mean", "ofi_std"]},
        model_factory=lambda _c: _NanModel(),
        block_lengths=(1, 5), n_resamples=100,
    )
    nan_var = rep_nan.variants["ofi_only"]
    assert nan_var.metrics.n_covered == 0
    assert nan_var.metrics.coverage_rate == 0.0
    assert math.isnan(nan_var.metrics.dir_acc)
    assert nan_var.paired_vs_train_majority is not None
    assert math.isnan(nan_var.paired_vs_train_majority.point_diff)

    # #7: strict validation (ndim != 1, complex, bool proba, neg seed, bad n, dup X cols)
    with pytest.raises(ValueError, match="1-D|1D|ndim"):
        paired_block_bootstrap_diff_ci(np.ones((5, 2)), np.zeros(10))
    with pytest.raises(ValueError, match="1-D|1D|ndim"):
        compute_classification_metrics(np.array([[1, 0], [1, 0]]), np.array([0.9, 0.1, 0.9, 0.1]))
    with pytest.raises(ValueError, match="complex|numeric"):
        effective_sample_size(np.array([1 + 2j, 3 + 4j]))
    with pytest.raises(ValueError, match="seed"):
        circular_block_bootstrap_mean_ci([], seed=-1)
    with pytest.raises(ValueError, match="n"):
        recommended_block_length(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n"):
        recommended_block_length(-5)
    with pytest.raises(ValueError, match="block_length"):
        bootstrap_dir_acc_ci(np.array([]), np.array([]), block_length=0)
    with pytest.raises(ValueError, match="1-D|1D|ndim"):
        bootstrap_dir_acc_ci(np.array([[1, 0], [0, 1]]), np.array([1, 0]))
    with pytest.raises(ValueError, match="finite"):
        bootstrap_dir_acc_ci(np.array([1.0, np.nan, 0.0]), np.array([1.0, 0.0, 0.0]))

    bool_pred_df = pd.DataFrame({
        "minute": pd.date_range("2026-05-01T00:00:00Z", periods=4, freq="1min", tz="UTC"),
        "y_true": [1, 0, 1, 0],
        "proba": [True, False, True, False],
        "y_pred": [1, 0, 1, 0],
    })
    with pytest.raises(ValueError, match="bool|numeric"):
        evaluate_by_time_regime(bool_pred_df, n_resamples=50)

    X_dup = pd.concat([X, X[["microprice_return_bps"]]], axis=1)
    with pytest.raises(ValueError, match="duplicate"):
        run_benchmark_suite(X_dup, y, meta, config=cfg, model_factory=_fast_logistic_factory, n_resamples=50)

    # #9: overlapping test folds rejected; named v2/v3/cross_asset groups detected; null count honest
    cfg_overlap = WalkForwardConfig(
        initial_train_minutes=140, test_fold_minutes=60, step_minutes=20,
        min_train_samples=100, horizon=1, bar_minutes=1,
    )
    with pytest.raises(ValueError, match="overlap|step"):
        run_benchmark_suite(X, y, meta, config=cfg_overlap, model_factory=_fast_logistic_factory, n_resamples=50)

    union_cols = list(dict.fromkeys(
        list(MICROSTRUCTURE_V2_FEATURE_COLUMNS)
        + list(feature_columns_for("BTCUSDT"))
        + list(microstructure_v3_feature_columns())
    ))
    grps = default_ablation_groups(union_cols)
    assert {"microstructure_v2", "cross_asset", "microstructure_v3"}.issubset(set(grps.keys()))

    # On pure noise, train_majority has ci_low <= 0.5 -> all null variants counted!
    rep_noise = run_benchmark_suite(
        X, y, meta, config=cfg,
        ablation_groups={"ofi_only": ["ofi_sum", "ofi_mean", "ofi_std"]},
        model_factory=_fast_logistic_factory, block_lengths=(1, 5), n_resamples=200,
    )
    expected_null = sum(
        1 for v in rep_noise.variants.values()
        if (not math.isfinite(v.dir_acc_ci.ci_low)) or v.dir_acc_ci.ci_low <= 0.5
        or (v.paired_vs_train_majority is not None and v.paired_vs_train_majority.ci_low <= 0.0)
    )
    assert rep_noise.n_negative_or_null_variants == expected_null

    # #10: evaluate_by_time_regime never splits simultaneous multi-symbol timestamps across halves
    ts3 = pd.date_range("2026-05-01T00:00:00Z", periods=3, freq="1min", tz="UTC")
    multi_df = pd.DataFrame({
        "minute": np.repeat(ts3, 3),
        "symbol": ["BTCUSDT", "ETHUSDT", "BNBUSDT"] * 3,
        "y_true": [1, 0, 1, 0, 1, 0, 1, 0, 1],
        "proba": [0.8, 0.2, 0.8, 0.2, 0.8, 0.2, 0.8, 0.2, 0.8],
        "y_pred": [1, 0, 1, 0, 1, 0, 1, 0, 1],
    })
    reg = evaluate_by_time_regime(multi_df, n_resamples=100)
    h1 = reg["chronological_halves"]["first_half"]["n_samples"]
    h2 = reg["chronological_halves"]["second_half"]["n_samples"]
    assert h1 % 3 == 0 and h2 % 3 == 0 and (h1 + h2) == 9


def test_f15_review_predictor_corrupt_metrics_and_strict_rfc7159_json(tmp_path):
    """Findings #11 & #12: LivePredictor handles non-dict metrics.json & clears
    calibrator when weights vanish; TrainingReport/HoldoutReport scrub np.floating."""
    from app.highfreq.trainer import TrainingReport
    from tools.eval_frozen_holdout import HoldoutReport, evaluate_holdout_seconds

    weights = tmp_path / "m.cbm"
    metrics = tmp_path / "m_metrics.json"
    metrics.write_text("[1, 2, 3]")
    pred = LivePredictor(weights_path=weights, metrics_path=metrics)
    assert pred.has_statistical_skill() is False
    cq = pred.calibration_quality()
    assert cq["statistical_skill_gate_passed"] is False
    assert cq["has_calibrator"] is False

    # Simulate loaded model + calibrator, then weights file vanishes -> calibrator cleared
    pred._model = object()
    pred._calibrator = object()
    pred._weights_mtime = 1.0
    cq2 = pred.calibration_quality()
    assert cq2["has_calibrator"] is False

    # #12: np.float32("nan") serialized as JSON null, never string "nan"
    tr = TrainingReport(
        symbol="BTCUSDT", horizon_min=1, neutral_band_bps=1.0,
        n_seconds_loaded=0, n_minutes_after_aggregation=0,
        n_minutes_after_neutral_drop=0, base_rate=float("nan"), n_folds=0,
        dir_acc_mean=float("nan"), dir_acc_ci_low=float("nan"),
        dir_acc_ci_high=float("nan"), dir_acc_p_value=float("nan"),
        log_loss_mean=float("nan"),
        dir_acc_effective_n=np.float32("nan"),  # type: ignore[arg-type]
    )
    assert json.loads(tr.to_json())["dir_acc_effective_n"] is None

    hr = HoldoutReport(
        symbol="BTCUSDT", evaluated_at="2026-05-01T00:00:00+00:00",
        weights_path="", weights_mtime_iso="", holdout_cutoff_iso=None,
        n_seconds_loaded=0, n_minutes_after_aggregation=0,
        n_minutes_after_neutral_drop=0, n_eligible=0,
        base_rate=float("nan"), dir_acc=float("nan"),
        dir_acc_ci_low=float("nan"), dir_acc_ci_high=float("nan"),
        dir_acc_p_value=float("nan"), log_loss=float("nan"),
        elapsed_seconds=0.0,
        dir_acc_effective_n=np.float32("nan"),  # type: ignore[arg-type]
    )
    assert json.loads(hr.to_json())["dir_acc_effective_n"] is None

    # #4 in holdout: NaN predict_proba abstains instead of predicting class 0
    rng = np.random.default_rng(29)
    n_min = 60
    ts = pd.date_range("2026-05-01T00:00:00Z", periods=n_min * 60, freq="1s", tz="UTC")
    prices_min = 100.0 + np.cumsum(rng.normal(0.0, 0.05, size=n_min))
    df_secs = pd.DataFrame({
        "ts": ts, "symbol": "BTCUSDT",
        "ofi": rng.normal(0.0, 1.0, size=n_min * 60),
        "microprice": np.repeat(prices_min, 60) + rng.normal(0.0, 1e-4, size=n_min * 60),
        "depth_imb": 0.0, "spread_bps": 1.0, "trade_imb": 0.0,
        "vpin": 0.0, "n_updates": 5, "local_recv_ms": 0,
    })

    class _NanHoldoutModel:
        def predict_proba(self, X_in):
            return np.full((len(X_in), 2), np.nan)

    hrep, _, _ = evaluate_holdout_seconds(
        df_secs, model=_NanHoldoutModel(), symbol="BTCUSDT",
        cutoff_iso="2026-05-01T00:20:00Z", bar_minutes=1, horizon=1,
    )
    assert math.isnan(hrep.dir_acc)
    assert math.isnan(hrep.dir_acc_p_value)

    # Re-audit fixes: raw +/-inf & out-of-range rejected even WITH calibrator active,
    # non-string column keys in fingerprint, reordered FEATURE_COLUMNS no duplicate
    # full_extended, and empty block_lengths rejected.
    from app.highfreq.calibration import _PassthroughCalibrator
    from app.highfreq.evaluation import (
        _compute_data_fingerprint,
        block_length_sensitivity,
        default_ablation_groups,
        paired_block_length_sensitivity,
    )

    class _InfHoldoutModel:
        def predict_proba(self, X_in):
            return np.full((len(X_in), 2), np.inf)

    class _OutOfRangeHoldoutModel:
        def predict_proba(self, X_in):
            return np.full((len(X_in), 2), 2.5)

    with pytest.raises(ValueError, match="inf"):
        evaluate_holdout_seconds(
            df_secs, model=_InfHoldoutModel(), calibrator=_PassthroughCalibrator(),
            symbol="BTCUSDT", cutoff_iso="2026-05-01T00:20:00Z", bar_minutes=1, horizon=1,
        )
    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]|outside"):
        evaluate_holdout_seconds(
            df_secs, model=_OutOfRangeHoldoutModel(), calibrator=_PassthroughCalibrator(),
            symbol="BTCUSDT", cutoff_iso="2026-05-01T00:20:00Z", bar_minutes=1, horizon=1,
        )

    t2 = pd.Series(pd.date_range("2026-05-01T00:00:00Z", periods=2, freq="1min", tz="UTC"))
    le2 = t2 + pd.Timedelta(minutes=2)
    y2 = pd.Series([0, 1], dtype=np.int8)
    fp_int_cols = _compute_data_fingerprint(t2, le2, y2, pd.DataFrame({0: [1.0, 2.0], 1: [3.0, 4.0]}))
    assert isinstance(fp_int_cols, str) and len(fp_int_cols) == 64

    reordered_grps = default_ablation_groups(sorted(FEATURE_COLUMNS))
    assert "full_extended" not in reordered_grps

    with pytest.raises(ValueError, match="block_lengths"):
        block_length_sensitivity(np.array([1.0, 0.0]), block_lengths=())
    with pytest.raises(ValueError, match="block_lengths"):
        paired_block_length_sensitivity(np.array([1.0, 0.0]), np.array([0.0, 1.0]), block_lengths=())
