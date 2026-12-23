"""Temporal split, purging, fixed UTC holdout, and calibration isolation tests (NC-006B / F06)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from app.highfreq.feature_pipeline import aggregate_to_minute
from app.highfreq.feature_pipeline_joint import make_joint_supervised
from app.highfreq.temporal_splits import (
    iter_purged_walk_forward_folds,
    purged_train_mask,
    resolve_holdout_bounds,
    split_calibration_and_conformal,
    split_holdout_by_label_end,
    validate_init_checkpoint,
)
from app.highfreq.trainer import (
    WalkForwardConfig,
    _make_supervised_for_feature_set,
    fit_final_model,
    run_training,
    walk_forward_evaluate,
)


START = pd.Timestamp("2026-04-20T00:00:00Z")


def _seconds_series(
    n_bars: int,
    *,
    bar_minutes: int = 1,
    symbol: str = "BTCUSDT",
    start: pd.Timestamp = START,
    seed: int = 0,
    drift_bps: float = 5.0,
) -> pd.DataFrame:
    """Deterministic 1-second frame spanning ``n_bars`` complete bars with alternating moves."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    price = 50_000.0 if symbol == "BTCUSDT" else (3_000.0 if symbol == "ETHUSDT" else 600.0)
    secs_per_bar = 60 * bar_minutes
    for b in range(n_bars):
        sign = 1.0 if (b % 2 == 0) else -1.0
        # Ensure strong enough signal across bars so CatBoost sees both classes.
        step = sign * drift_bps + rng.normal(0.0, 2.0)
        price = price * (1.0 + step / 1e4)
        bar_t0 = start + pd.Timedelta(minutes=b * bar_minutes)
        for s in range(secs_per_bar):
            rows.append({
                "ts": bar_t0 + pd.Timedelta(seconds=s),
                "symbol": symbol,
                "ofi": float(sign * 1.5 + rng.normal(0.0, 0.2)),
                "microprice": float(price + rng.normal(0.0, 0.05)),
                "depth_imb": float(sign * 0.2 + rng.normal(0.0, 0.02)),
                "spread_bps": 1.0,
                "trade_imb": float(sign * 0.5),
                "n_updates": 10,
            })
    return pd.DataFrame(rows)


def _bars_meta(
    n_bars: int,
    *,
    symbols: list[str] | None = None,
    bar_minutes: int = 1,
    horizon: int = 1,
    start: pd.Timestamp = START,
) -> pd.DataFrame:
    symbols = symbols or ["BTCUSDT"]
    dur = pd.Timedelta(minutes=bar_minutes)
    rows = []
    for b in range(n_bars):
        minute = start + b * dur
        label_end = minute + (horizon + 1) * dur
        for sym in symbols:
            rows.append({
                "symbol": sym,
                "minute": minute,
                "microprice_close": 100.0 + b,
                "return_bps": 10.0 if b % 2 == 0 else -10.0,
                "label_end": label_end,
            })
    return pd.DataFrame(rows)


# ─────────────────────── 1. Purged train mask & holdout bounds ───────────────────────


def test_purged_train_mask_excludes_overlapping_label_intervals_across_horizons():
    cutoff = pd.Timestamp("2026-04-20T00:10:00Z")

    # H=1, bar=1m: bar 00:08 ends at 00:10 (allowed); bar 00:09 ends at 00:11 (purged).
    m1 = _bars_meta(15, bar_minutes=1, horizon=1)
    mask1 = purged_train_mask(m1, eval_start=cutoff, bar_minutes=1, horizon=1, embargo_bars=0)
    assert m1.loc[mask1, "minute"].max() == pd.Timestamp("2026-04-20T00:08:00Z")
    assert (m1.loc[mask1, "label_end"] <= cutoff).all()

    # H=3, bar=1m: bars 00:07, 00:08, 00:09 all have label_end > 00:10 -> all 3 purged.
    m3 = _bars_meta(15, bar_minutes=1, horizon=3)
    mask3 = purged_train_mask(m3, eval_start=cutoff, bar_minutes=1, horizon=3, embargo_bars=0)
    assert m3.loc[mask3, "minute"].max() == pd.Timestamp("2026-04-20T00:06:00Z")
    assert (m3.loc[mask3, "label_end"] <= cutoff).all()

    # Additional embargo_bars=1 pushes max(label_end) strictly before cutoff by 1 bar.
    mask1_emb = purged_train_mask(m1, eval_start=cutoff, bar_minutes=1, horizon=1, embargo_bars=1)
    assert m1.loc[mask1_emb, "label_end"].max() == pd.Timestamp("2026-04-20T00:09:00Z")
    assert (m1.loc[mask1_emb, "label_end"] < cutoff).all()

    # Hourly bars (bar_minutes=60, H=1): cutoff at 05:00 -> bar 04:00 ends 06:00 (purged).
    mh = _bars_meta(8, bar_minutes=60, horizon=1)
    cutoff_h = pd.Timestamp("2026-04-20T05:00:00Z")
    mask_h = purged_train_mask(mh, eval_start=cutoff_h, bar_minutes=60, horizon=1, embargo_bars=0)
    assert mh.loc[mask_h, "minute"].max() == pd.Timestamp("2026-04-20T03:00:00Z")
    assert (mh.loc[mask_h, "label_end"] <= cutoff_h).all()


def test_holdout_split_rejects_naive_cutoff_and_enforces_fixed_bounds():
    meta = _bars_meta(15, symbols=["BTCUSDT", "ETHUSDT", "BNBUSDT"], bar_minutes=1, horizon=1)
    with pytest.raises(ValueError, match="timezone|UTC|naive"):
        resolve_holdout_bounds(holdout_cutoff_iso="2026-04-20T00:10:00")

    split = split_holdout_by_label_end(
        meta,
        cutoff="2026-04-20T00:10:00+00:00",
        end="2026-04-20T00:14:00+00:00",
        bar_minutes=1,
        horizon=1,
    )
    # All 3 symbols at minute 00:09 have label_end=00:11 > 00:10 -> all 3 purged.
    assert split.n_purged == 3
    assert not (split.train_mask & split.holdout_mask).any()
    assert (meta.loc[split.train_mask, "label_end"] <= split.cutoff).all()
    assert (meta.loc[split.holdout_mask, "minute"] >= split.cutoff).all()
    # Bar 00:13 has label_end=00:15 > 00:14 -> excluded by fixed upper bound end!
    assert (meta.loc[split.holdout_mask, "label_end"] <= split.end).all()
    assert meta.loc[split.holdout_mask, "minute"].max() == pd.Timestamp("2026-04-20T00:12:00Z")


# ─────────────────────── 2. Joint multi-symbol walk-forward CV ───────────────────────


def test_iter_purged_walk_forward_folds_isolates_multi_symbol_timestamps():
    meta = _bars_meta(20, symbols=["BTCUSDT", "ETHUSDT", "BNBUSDT"], bar_minutes=1, horizon=2)
    folds = list(iter_purged_walk_forward_folds(
        meta,
        initial_train_bars=18,  # 6 minutes * 3 symbols
        test_fold_bars=6,       # 2 minutes * 3 symbols
        step_bars=6,
        min_train_samples=6,
        bar_minutes=1,
        horizon=2,
        embargo_bars=0,
    ))
    assert len(folds) >= 3
    seen_test_minutes: set[pd.Timestamp] = set()
    for fold in folds:
        tr_meta = meta.iloc[fold.train_idx]
        te_meta = meta.iloc[fold.test_idx]
        test_start = te_meta["minute"].min()
        # No simultaneous timestamp split across train/test AND strict label_end purge!
        assert (tr_meta["minute"] < test_start).all()
        assert (tr_meta["label_end"] <= test_start).all()
        assert len(set(tr_meta["minute"]) & set(te_meta["minute"])) == 0
        # Every timestamp in test fold includes ALL 3 symbols (never split mid-minute).
        counts_per_min = te_meta.groupby("minute")["symbol"].count()
        assert (counts_per_min == 3).all()
        # Test folds cover disjoint timestamps.
        fold_mins = set(te_meta["minute"])
        assert seen_test_minutes.isdisjoint(fold_mins)
        seen_test_minutes.update(fold_mins)


# ─────────────────────── 3. Cold-start CV vs warm-start accumulation ───────────────────────


def test_walk_forward_evaluate_cold_starts_by_default_and_purges_by_label_end(monkeypatch):
    pytest.importorskip("catboost")
    from catboost import CatBoostClassifier

    cfg = WalkForwardConfig(
        initial_train_minutes=10,
        test_fold_minutes=3,
        step_minutes=3,
        min_train_samples=4,
        catboost_iterations=12,
        catboost_depth=2,
        bar_minutes=1,
        horizon=2,
        embargo_bars=0,
        sample_weight_half_life_bars=0,
        frozen_holdout_days=0,
    )
    assert cfg.warm_start_cv is False

    spot = _seconds_series(25, bar_minutes=1, seed=7)
    X, y, meta = _make_supervised_for_feature_set(
        spot, feature_set="microstructure", bar_minutes=1, horizon=2, neutral_band_bps=0.0,
    )

    init_models_seen: list[object] = []
    orig_fit = CatBoostClassifier.fit

    def spy_fit(self, *args, **kwargs):
        init_models_seen.append(kwargs.get("init_model"))
        return orig_fit(self, *args, **kwargs)

    monkeypatch.setattr(CatBoostClassifier, "fit", spy_fit)
    folds, preds = walk_forward_evaluate(X, y, meta, config=cfg)

    assert len(folds) >= 3
    # Cold start by default: no fold receives init_model (no tree accumulation!).
    assert all(m is None for m in init_models_seen)
    assert "label_end" in preds.columns
    for f in folds:
        assert f.train_max_label_end is not None
        assert f.train_max_label_end <= f.test_start


# ─────────────────────── 4. run_training: fixed holdout, calibration, init_from ───────────────────────


def test_run_training_fixed_holdout_calibration_scale_and_init_provenance(monkeypatch, tmp_path):
    pytest.importorskip("catboost")
    from app.highfreq import trainer as trainer_mod
    from app.highfreq.calibration import apply_calibrator, calibrator_path_for, load_calibrator

    spot = _seconds_series(60, bar_minutes=1, seed=11)
    monkeypatch.setattr(trainer_mod, "load_seconds", lambda *a, **kw: spot.copy())

    cutoff_iso = "2026-04-20T00:45:00+00:00"
    end_iso = "2026-04-20T00:55:00+00:00"
    cfg = WalkForwardConfig(
        initial_train_minutes=14,
        test_fold_minutes=4,
        step_minutes=4,
        min_train_samples=6,
        catboost_iterations=15,
        catboost_depth=2,
        bar_minutes=1,
        feature_set="microstructure",
        horizon=2,
        embargo_bars=0,
        sample_weight_half_life_bars=0,
        frozen_holdout_days=7,
        holdout_cutoff_iso=cutoff_iso,
        holdout_end_iso=end_iso,
    )

    out1 = tmp_path / "m1.cbm"
    rep1 = run_training(
        "postgresql://stub/none",
        symbol="BTCUSDT",
        since_hours=2.0,
        out_path=out1,
        config=cfg,
        now=datetime(2026, 4, 21, 0, 0, tzinfo=timezone.utc),
    )
    out2 = tmp_path / "m2.cbm"
    rep2 = run_training(
        "postgresql://stub/none",
        symbol="BTCUSDT",
        since_hours=2.0,
        out_path=out2,
        config=cfg,
        now=datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc),
    )

    # Fixed UTC cutoff is deterministic regardless of wall-clock `now`.
    assert rep1.holdout_cutoff_iso == cutoff_iso
    assert rep2.holdout_cutoff_iso == cutoff_iso
    assert rep1.holdout_end_iso == end_iso
    assert rep1.n_minutes_in_holdout == rep2.n_minutes_in_holdout
    assert rep1.n_minutes_purged_at_holdout == 2  # H=2 -> 00:43 and 00:44 purged
    assert pd.Timestamp(rep1.train_max_label_end_iso) <= pd.Timestamp(cutoff_iso)

    # Calibrator saved and conformal quantiles computed on the calibrated scale.
    cal = load_calibrator(calibrator_path_for(out1))
    assert cal is not None
    assert rep1.conformal_probability_scale == "calibrated"
    assert rep1.conformal_n_calibration is not None and rep1.conformal_n_calibration > 0
    assert rep1.calibrator_brier_post is not None
    assert rep1.calibrator_ece_post is not None
    # Sanity: calibrator outputs valid probabilities.
    assert 0.0 <= float(apply_calibrator(cal, 0.6)[0]) <= 1.0

    # Provenance check on --init-from: reject checkpoint that saw holdout data!
    leaky_cbm = tmp_path / "leaky.cbm"
    leaky_cbm.write_bytes(out1.read_bytes())
    leaky_cbm.with_suffix(".json").write_text(json.dumps({
        "feature_set": "microstructure",
        "bar_minutes": 1,
        "max_label_end_iso": "2026-04-20T00:50:00+00:00",
    }))
    with pytest.raises(ValueError, match="holdout|cutoff|label_end"):
        run_training(
            "postgresql://stub/none",
            symbol="BTCUSDT",
            since_hours=2.0,
            out_path=tmp_path / "m_bad.cbm",
            config=cfg,
            init_from=leaky_cbm,
        )

    # Reject checkpoint missing provenance metadata when holdout is active!
    bare_cbm = tmp_path / "bare.cbm"
    bare_cbm.write_bytes(out1.read_bytes())
    with pytest.raises(ValueError, match="provenance|metadata"):
        run_training(
            "postgresql://stub/none",
            symbol="BTCUSDT",
            since_hours=2.0,
            out_path=tmp_path / "m_bare.cbm",
            config=cfg,
            init_from=bare_cbm,
        )

    # Reject schema mismatch (wrong feature_set).
    wrong_fs_cbm = tmp_path / "wrong_fs.cbm"
    wrong_fs_cbm.write_bytes(out1.read_bytes())
    wrong_fs_cbm.with_suffix(".json").write_text(json.dumps({
        "feature_set": "long_horizon",
        "bar_minutes": 1,
        "max_label_end_iso": "2026-04-20T00:40:00+00:00",
    }))
    with pytest.raises(ValueError, match="feature_set"):
        validate_init_checkpoint(
            wrong_fs_cbm,
            max_allowed_label_end=pd.Timestamp(cutoff_iso),
            expected_feature_set="microstructure",
            expected_bar_minutes=1,
            require_provenance=True,
        )

    # Valid checkpoint strictly before cutoff with matching schema succeeds!
    good_cbm = tmp_path / "good.cbm"
    good_cbm.write_bytes(out1.read_bytes())
    good_cbm.with_suffix(".json").write_text(json.dumps({
        "feature_set": "microstructure",
        "bar_minutes": 1,
        "max_label_end_iso": "2026-04-20T00:45:00+00:00",
    }))
    rep_ok = run_training(
        "postgresql://stub/none",
        symbol="BTCUSDT",
        since_hours=2.0,
        out_path=tmp_path / "m_ok.cbm",
        config=cfg,
        init_from=good_cbm,
    )
    assert rep_ok.weights_path is not None


def test_split_calibration_and_conformal_is_strictly_purged_and_uses_calibrated_scale():
    n = 100
    dur = pd.Timedelta(minutes=1)
    minutes = [START + i * dur for i in range(n)]
    preds = pd.DataFrame({
        "minute": minutes,
        "label_end": [m + 3 * dur for m in minutes],  # H=2 -> 3m interval
        "y_true": [i % 2 for i in range(n)],
        "proba": [0.95 if i % 2 == 0 else 0.05 for i in range(n)],
    })
    cal_df, conf_df = split_calibration_and_conformal(
        preds, bar_minutes=1, horizon=2, cal_fraction=0.5,
    )
    assert not cal_df.empty and not conf_df.empty
    conf_start = conf_df["minute"].min()
    # Purging invariant between calibration fit and conformal evaluation!
    assert (cal_df["label_end"] <= conf_start).all()
    assert (cal_df["minute"] < conf_start).all()


# ─────────────────────── 5. Pretrain holdout purge & no holdout refit ───────────────────────


def test_pretrain_holdout_purges_boundary_and_excludes_holdout_from_saved_checkpoint(tmp_path):
    pytest.importorskip("catboost")
    from app.highfreq.pretrain import run_pretrain

    # Build 320 pre-aggregated hourly bars with clear alternating moves.
    n_bars = 320
    spot = _seconds_series(n_bars, bar_minutes=1, seed=3, drift_bps=8.0)
    bars = aggregate_to_minute(spot, bar_minutes=1)
    bars["minute"] = pd.date_range(START, periods=len(bars), freq="h", tz="UTC")
    pq = tmp_path / "btcusdt_1h.parquet"
    bars.to_parquet(pq, index=False)

    out_cbm = tmp_path / "btcusdt_60m_pretrained.cbm"
    report = run_pretrain(
        data_path=pq,
        symbol="BTCUSDT",
        out_path=out_cbm,
        bar_minutes=60,
        horizon=2,
        neutral_band_bps=0.0,
        catboost_iterations=15,
        catboost_depth=2,
        cv_mode="holdout",
        holdout_test_fraction=0.20,
    )
    assert out_cbm.exists()
    assert report.holdout_cutoff_iso is not None
    assert report.max_label_end_iso is not None
    assert report.n_purged_at_holdout == 2  # H=2 hourly bars purged at boundary
    assert pd.Timestamp(report.max_label_end_iso) <= pd.Timestamp(report.holdout_cutoff_iso)
    # Final model must NOT have been refit on holdout bars.
    assert report.n_in_holdout > 0
    assert report.n_train_bars == report.n_bars_after_neutral_drop - report.n_in_holdout - report.n_purged_at_holdout

    # Explicit fixed UTC cutoff also caps final fit even when cv_mode='none'.
    fixed_cutoff = (START + pd.Timedelta(hours=250)).isoformat()
    out_fixed = tmp_path / "btcusdt_60m_fixed.cbm"
    rep_fixed = run_pretrain(
        data_path=pq,
        symbol="BTCUSDT",
        out_path=out_fixed,
        bar_minutes=60,
        horizon=2,
        neutral_band_bps=0.0,
        catboost_iterations=15,
        catboost_depth=2,
        cv_mode="none",
        holdout_cutoff_iso=fixed_cutoff,
    )
    assert rep_fixed.holdout_cutoff_iso == fixed_cutoff
    assert rep_fixed.n_purged_at_holdout == 2
    assert pd.Timestamp(rep_fixed.max_label_end_iso) <= pd.Timestamp(fixed_cutoff)

    # Fixed cutoff with cv_mode='holdout' + include_holdout_in_final=True must still
    # evaluate holdout cleanly and NEVER breach the fixed UTC cutoff.
    out_fixed_cv = tmp_path / "btcusdt_60m_fixed_cv.cbm"
    rep_fixed_cv = run_pretrain(
        data_path=pq,
        symbol="BTCUSDT",
        out_path=out_fixed_cv,
        bar_minutes=60,
        horizon=2,
        neutral_band_bps=0.0,
        catboost_iterations=15,
        catboost_depth=2,
        cv_mode="holdout",
        holdout_cutoff_iso=fixed_cutoff,
        include_holdout_in_final=True,
    )
    assert rep_fixed_cv.n_folds == 1
    assert pd.Timestamp(rep_fixed_cv.max_label_end_iso) <= pd.Timestamp(fixed_cutoff)


def test_run_training_removes_stale_calibrator_when_falling_back_to_raw_scale(monkeypatch, tmp_path):
    pytest.importorskip("catboost")
    from app.highfreq import trainer as trainer_mod
    from app.highfreq.calibration import calibrator_path_for

    spot = _seconds_series(20, bar_minutes=1, seed=13)
    monkeypatch.setattr(trainer_mod, "load_seconds", lambda *a, **kw: spot.copy())

    out_cbm = tmp_path / "btcusdt_1m.cbm"
    stale_cal = calibrator_path_for(out_cbm)
    stale_cal.write_bytes(b"stale-calibrator-bytes")

    # Small window producing 0 CV folds -> final model saved, stale calibrator must be removed.
    cfg = WalkForwardConfig(
        initial_train_minutes=100,
        test_fold_minutes=10,
        step_minutes=10,
        min_train_samples=5,
        catboost_iterations=10,
        catboost_depth=2,
        frozen_holdout_days=0,
        sample_weight_half_life_bars=0,
    )
    rep = run_training(
        "postgresql://stub/none",
        symbol="BTCUSDT",
        since_hours=1.0,
        out_path=out_cbm,
        config=cfg,
    )
    assert rep.weights_path == str(out_cbm)
    assert not stale_cal.exists()


def test_eval_frozen_holdout_not_bootstrap_when_explicit_cutoff_present(tmp_path):
    from tools.eval_frozen_holdout import _is_bootstrap_mode_run

    m = tmp_path / "m_metrics.json"
    m.write_text(json.dumps({
        "frozen_holdout_days": 0,
        "holdout_cutoff_iso": "2026-04-20T00:00:00+00:00",
    }))
    assert _is_bootstrap_mode_run(m) is False

    m_boot = tmp_path / "m_boot_metrics.json"
    m_boot.write_text(json.dumps({"frozen_holdout_days": 0}))
    assert _is_bootstrap_mode_run(m_boot) is True

    m_blank = tmp_path / "m_blank_metrics.json"
    m_blank.write_text(json.dumps({"frozen_holdout_days": 0, "holdout_cutoff_iso": "   "}))
    assert _is_bootstrap_mode_run(m_blank) is True


def test_run_training_honors_embargo_and_purge_at_holdout_boundary(monkeypatch, tmp_path):
    pytest.importorskip("catboost")
    from app.highfreq import trainer as trainer_mod

    # Asymmetric period-4 steps (+30, +30, -20, -20 bps) -> 2-bar returns are +60/+10/-40/+10 bps (never neutral).
    rng = np.random.default_rng(17)
    rows = []
    price = 50_000.0
    for b in range(60):
        up = (b // 2) % 2 == 0
        step_bps = 30.0 if up else -20.0
        sign = 1.0 if up else -1.0
        price = price * (1.0 + step_bps / 1e4)
        bar_t0 = START + pd.Timedelta(minutes=b)
        for s in range(60):
            rows.append({
                "ts": bar_t0 + pd.Timedelta(seconds=s),
                "symbol": "BTCUSDT",
                "ofi": float(sign * 1.5 + rng.normal(0.0, 0.1)),
                "microprice": float(price),
                "depth_imb": float(sign * 0.2),
                "spread_bps": 1.0,
                "trade_imb": float(sign * 0.5),
                "n_updates": 10,
            })
    spot = pd.DataFrame(rows)
    monkeypatch.setattr(trainer_mod, "load_seconds", lambda *a, **kw: spot.copy())

    cutoff_iso = "2026-04-20T00:45:00+00:00"
    cfg = WalkForwardConfig(
        initial_train_minutes=14,
        test_fold_minutes=4,
        step_minutes=4,
        min_train_samples=6,
        catboost_iterations=10,
        catboost_depth=2,
        bar_minutes=1,
        horizon=2,
        embargo_bars=2,
        purge_bars=1,
        sample_weight_half_life_bars=0,
        holdout_cutoff_iso=cutoff_iso,
    )
    rep = run_training(
        "postgresql://stub/none",
        symbol="BTCUSDT",
        since_hours=2.0,
        out_path=tmp_path / "m_emb.cbm",
        config=cfg,
    )
    # H=2 (2 boundary bars) + embargo=2 + purge=1 => 5 bars purged, max label_end == 00:42:00Z.
    expected_max_le = pd.Timestamp(cutoff_iso) - pd.Timedelta(minutes=3)
    assert rep.n_minutes_purged_at_holdout == 5
    assert pd.Timestamp(rep.train_max_label_end_iso) == expected_max_le


def test_train_joint_cli_writes_horizon_1_enforces_embargo_and_cleans_stale_calibrator(
    monkeypatch, tmp_path,
):
    pytest.importorskip("catboost")
    from app.highfreq import cron_metrics, trainer as trainer_mod, training_history
    from app.highfreq.calibration import calibrator_path_for
    from tools import train_joint_1m

    # 68 bars of 15-minute data for 2 symbols -> 120 pre-cutoff rows (>= 96 initial + 5 test).
    btc = _seconds_series(68, bar_minutes=15, symbol="BTCUSDT", seed=4, drift_bps=25.0)
    eth = _seconds_series(68, bar_minutes=15, symbol="ETHUSDT", seed=5, drift_bps=25.0)
    by_sym = {"BTCUSDT": btc, "ETHUSDT": eth}

    monkeypatch.setenv("DATABASE_URL", "postgresql://stub/none")
    monkeypatch.setattr(trainer_mod, "load_seconds", lambda _dsn, *, symbol, **kw: by_sym[symbol].copy())
    monkeypatch.setattr(cron_metrics, "write_cron_success", lambda *a, **kw: None)
    monkeypatch.setattr(training_history, "persist_run_sync", lambda *a, **kw: None)
    monkeypatch.setattr(train_joint_1m, "_CATBOOST_ITERATIONS", 10)
    monkeypatch.setattr(train_joint_1m, "_CATBOOST_DEPTH", 2)

    out_cbm = tmp_path / "joint_15m.cbm"
    report_path = tmp_path / "joint_15m_metrics.json"
    cutoff_iso = (START + pd.Timedelta(minutes=62 * 15)).isoformat()

    # Pre-plant a stale calibrator and force calibration to fail so cleanup is verified.
    stale_cal = calibrator_path_for(out_cbm)
    stale_cal.write_bytes(b"stale-joint-cal")

    # Monkeypatch fit_platt_calibrator to simulate failure on first run.
    from app.highfreq import calibration as cal_mod
    orig_platt = cal_mod.fit_platt_calibrator
    monkeypatch.setattr(cal_mod, "fit_platt_calibrator", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))

    rc = train_joint_1m.main([
        "--symbols", "BTCUSDT", "ETHUSDT",
        "--bar-minutes", "15",
        "--neutral-band-bps", "0",
        "--holdout-cutoff", cutoff_iso,
        "--out", str(out_cbm),
        "--report", str(report_path),
    ])
    assert rc == 0
    assert not stale_cal.exists()

    rep = json.loads(report_path.read_text())
    assert rep["bar_minutes"] == 15
    assert rep["horizon_min"] == 1
    assert rep["conformal_probability_scale"] == "raw"
    # Holdout split must honor _EMBARGO_BARS=1 -> max label_end <= cutoff - 15m.
    expected_max_le = pd.Timestamp(cutoff_iso) - pd.Timedelta(minutes=15)
    assert pd.Timestamp(rep["train_max_label_end_iso"]) <= expected_max_le

    # Restore calibrator and confirm calibrated-scale OOS split works.
    monkeypatch.setattr(cal_mod, "fit_platt_calibrator", orig_platt)
    rc2 = train_joint_1m.main([
        "--symbols", "BTCUSDT", "ETHUSDT",
        "--bar-minutes", "15",
        "--neutral-band-bps", "0",
        "--holdout-cutoff", cutoff_iso,
        "--out", str(out_cbm),
        "--report", str(report_path),
    ])
    assert rc2 == 0
    rep2 = json.loads(report_path.read_text())
    assert rep2["conformal_probability_scale"] == "calibrated"
    assert rep2["calibrator_brier_post"] is not None
    assert stale_cal.exists()


def test_multi_horizon_eval_preserves_fold0_on_short_windows_and_forwards_joint_cli_args(
    monkeypatch, tmp_path,
):
    pytest.importorskip("catboost")
    from tools import multi_horizon_eval as mhe

    # 16 bars -> 15 observable rows; initial_train=12, test=3, embargo=0 -> Fold 0 has 11 purged train rows.
    btc = _seconds_series(16, bar_minutes=1, seed=9, drift_bps=12.0)
    row = mhe.evaluate_one_horizon(
        btc, symbol="BTCUSDT", bar_minutes=1,
        initial_train_bars=12, test_fold_bars=3, step_bars=3,
        neutral_band_bps=0.0, feature_set="microstructure",
        catboost_iterations=10, catboost_depth=2, embargo_bars=0,
    )
    assert row.n_folds == 1

    # Verify CLI forwards --embargo-bars and --sample-weight-half-life to evaluate_joint_horizon.
    captured: list[dict] = []

    def spy_joint(*args, **kwargs):
        captured.append(kwargs)
        return mhe.HorizonEvalRow(
            symbol="JOINT", bar_minutes=1, feature_set="joint",
            n_seconds_loaded=0, n_bars_after_aggregation=0,
            n_bars_after_neutral_drop=0, n_folds=0,
            dir_acc=None, dir_acc_ci_low=None, dir_acc_ci_high=None,
            dir_acc_p_value=None, base_rate=None, mean_abs_return_bps=None,
            pnl_per_trade_bps={},
        )

    from app.highfreq import trainer as trainer_mod
    monkeypatch.setenv("DATABASE_URL", "postgresql://stub/none")
    monkeypatch.setattr(trainer_mod, "load_seconds", lambda *a, **kw: btc.copy())
    monkeypatch.setattr(mhe, "evaluate_joint_horizon", spy_joint)
    rc = mhe.main([
        "--symbols", "BTCUSDT",
        "--horizons", "1",
        "--feature-sets", "joint",
        "--embargo-bars", "2",
        "--sample-weight-half-life", "360",
        "--out", str(tmp_path / "nc006b_test_mhe.json"),
    ])
    assert rc == 0
    assert len(captured) == 1
    assert captured[0]["embargo_bars"] == 2
    assert captured[0]["sample_weight_half_life"] == 360


def test_eval_frozen_holdout_refuses_cutoff_earlier_than_train_max_label_end(monkeypatch, tmp_path):
    from app.highfreq import trainer as trainer_mod
    from tools.eval_frozen_holdout import main as holdout_main

    monkeypatch.setenv("DATABASE_URL", "postgresql://stub/none")
    called: list[bool] = []
    monkeypatch.setattr(trainer_mod, "load_seconds", lambda *a, **kw: called.append(True))

    weights = tmp_path / "btcusdt_1m.cbm"
    weights.write_bytes(b"stub")
    metrics = tmp_path / "btcusdt_1m_metrics.json"
    metrics.write_text(json.dumps({
        "frozen_holdout_days": 7,
        "holdout_cutoff_iso": "2026-04-20T00:45:00+00:00",
        "train_max_label_end_iso": "2026-04-20T00:44:00+00:00",
        "feature_set": "microstructure",
    }))
    # Explicit --cutoff before train_max_label_end_iso would evaluate on training data -> refuse!
    rc = holdout_main([
        "--symbol", "BTCUSDT",
        "--weights", str(weights),
        "--cutoff", "2026-04-20T00:30:00+00:00",
    ])
    assert rc == 2
    assert not called


def test_temporal_splits_rejects_bool_holdout_days_and_empty_invalid_params(tmp_path):
    with pytest.raises(ValueError, match="frozen_holdout_days"):
        resolve_holdout_bounds(frozen_holdout_days=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="frozen_holdout_days"):
        resolve_holdout_bounds(frozen_holdout_days=-1)

    empty = pd.DataFrame(columns=["symbol", "minute", "label_end"])
    with pytest.raises(ValueError, match="bar_minutes"):
        split_holdout_by_label_end(empty, cutoff=START, bar_minutes=0)
    with pytest.raises(ValueError, match="embargo_bars"):
        split_holdout_by_label_end(empty, cutoff=START, embargo_bars=-1)

    ckpt = tmp_path / "bool_bm.cbm"
    ckpt.write_bytes(b"stub")
    ckpt.with_suffix(".json").write_text(json.dumps({
        "feature_set": "microstructure",
        "bar_minutes": True,
        "max_label_end_iso": "2026-04-20T00:10:00+00:00",
    }))
    with pytest.raises(ValueError, match="bar_minutes"):
        validate_init_checkpoint(
            ckpt, expected_bar_minutes=1, max_allowed_label_end=START + pd.Timedelta(hours=1),
        )


# ─────────────────────── 6. eval_frozen_holdout: strict cutoff, warmup, bar_minutes, upper bound ───────────────────────


def test_eval_frozen_holdout_refuses_missing_cutoff(tmp_path):
    from tools.eval_frozen_holdout import main as holdout_main

    weights = tmp_path / "btcusdt_1m.cbm"
    weights.write_bytes(b"stub")
    metrics = tmp_path / "btcusdt_1m_metrics.json"
    # Non-bootstrap metrics, but missing holdout_cutoff_iso!
    metrics.write_text(json.dumps({"frozen_holdout_days": 7, "feature_set": "microstructure"}))

    rc = holdout_main(["--symbol", "BTCUSDT", "--weights", str(weights)])
    assert rc != 0


def test_eval_frozen_holdout_uses_bar_minutes_causal_warmup_and_fixed_end(tmp_path):
    pytest.importorskip("catboost")
    from tools.eval_frozen_holdout import evaluate_holdout_seconds

    # 30 bars of 5-minute data (150 minutes total).
    spot = _seconds_series(30, bar_minutes=5, seed=21, drift_bps=8.0)
    cutoff_ts = START + pd.Timedelta(minutes=20 * 5)   # bar 20
    end_ts = START + pd.Timedelta(minutes=26 * 5)      # bar 26 (fixed upper bound)

    # Fit a real 5m microstructure_v2 model strictly on purged pre-cutoff bars.
    X_all, y_all, meta_all = _make_supervised_for_feature_set(
        spot, feature_set="microstructure_v2", bar_minutes=5, horizon=1, neutral_band_bps=0.0,
    )
    split = split_holdout_by_label_end(
        meta_all, cutoff=cutoff_ts, end=end_ts, bar_minutes=5, horizon=1,
    )
    cfg = WalkForwardConfig(
        catboost_iterations=15, catboost_depth=2, bar_minutes=5,
        feature_set="microstructure_v2", sample_weight_half_life_bars=0,
    )
    clf = fit_final_model(X_all.loc[split.train_mask], y_all.loc[split.train_mask], config=cfg)

    # Verify holdout eval receives causal warmup BEFORE cutoff and honors bar_minutes=5 + end_ts.
    report_a, holdout_X_a, holdout_meta_a = evaluate_holdout_seconds(
        spot,
        model=clf,
        symbol="BTCUSDT",
        cutoff_iso=cutoff_ts.isoformat(),
        end_iso=end_ts.isoformat(),
        bar_minutes=5,
        horizon=1,
        neutral_band_bps=0.0,
        feature_set="microstructure_v2",
        weights_path=tmp_path / "btcusdt_5m.cbm",
    )
    assert report_a.bar_minutes == 5
    assert report_a.holdout_end_iso == end_ts.isoformat()
    assert (holdout_meta_a["minute"] >= cutoff_ts).all()
    assert (holdout_meta_a["label_end"] <= end_ts).all()
    # First holdout bar (bar 20) MUST have identical lag/rolling features to full series!
    expected_holdout_X = X_all.loc[split.holdout_mask].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        holdout_X_a.reset_index(drop=True), expected_holdout_X, rtol=1e-9, atol=1e-12,
    )

    # Mutating prices AFTER end_ts must NOT affect holdout evaluation at all.
    spot_mut = spot.copy()
    spot_mut.loc[spot_mut["ts"] >= end_ts, "microprice"] *= 2.0
    report_b, holdout_X_b, _ = evaluate_holdout_seconds(
        spot_mut,
        model=clf,
        symbol="BTCUSDT",
        cutoff_iso=cutoff_ts.isoformat(),
        end_iso=end_ts.isoformat(),
        bar_minutes=5,
        horizon=1,
        neutral_band_bps=0.0,
        feature_set="microstructure_v2",
        weights_path=tmp_path / "btcusdt_5m.cbm",
    )
    assert report_a.n_eligible == report_b.n_eligible
    assert report_a.dir_acc == report_b.dir_acc
    pd.testing.assert_frame_equal(holdout_X_a, holdout_X_b)


# ─────────────────────── 7. Joint trainer & eval tools use purged splits ───────────────────────


def test_joint_trainer_multi_horizon_and_sweep_enforce_purged_folds():
    pytest.importorskip("catboost")
    from tools.hyperparam_sweep import evaluate_one_combo
    from tools.multi_horizon_eval import evaluate_joint_horizon, evaluate_one_horizon
    from tools.train_joint_1m import evaluate_joint_walk_forward

    btc = _seconds_series(30, symbol="BTCUSDT", seed=1, drift_bps=8.0)
    eth = _seconds_series(30, symbol="ETHUSDT", seed=2, drift_bps=8.0)
    bnb = _seconds_series(30, symbol="BNBUSDT", seed=3, drift_bps=8.0)
    X_j, y_j, meta_j = make_joint_supervised(
        {"BTCUSDT": btc, "ETHUSDT": eth, "BNBUSDT": bnb},
        horizon=2, neutral_band_bps=0.0, bar_minutes=1,
    )
    folds_meta, yt, yp, proba = evaluate_joint_walk_forward(
        X_j, y_j, meta_j,
        initial_train_bars=30, test_fold_bars=9, step_bars=9,
        bar_minutes=1, horizon=2, embargo_bars=0, min_train_samples=9,
        iterations=10, depth=2,
    )
    assert len(folds_meta) >= 2
    assert len(yt) == len(yp) == len(proba) > 0
    for f in folds_meta:
        assert pd.Timestamp(f["train_max_label_end"]) <= pd.Timestamp(f["test_start"])

    # multi_horizon_eval & hyperparam_sweep run cleanly with purged splits.
    r_one = evaluate_one_horizon(
        btc, symbol="BTCUSDT", bar_minutes=1,
        initial_train_bars=12, test_fold_bars=3, step_bars=3,
        neutral_band_bps=0.0, feature_set="microstructure",
        catboost_iterations=10, catboost_depth=2, embargo_bars=0,
    )
    assert r_one.n_bars_after_neutral_drop == 29

    r_joint = evaluate_joint_horizon(
        {"BTCUSDT": btc, "ETHUSDT": eth}, bar_minutes=1,
        initial_train_bars=20, test_fold_bars=6, step_bars=6,
        neutral_band_bps=0.0, catboost_iterations=10, catboost_depth=2,
        embargo_bars=0,
    )
    assert r_joint.n_bars_after_neutral_drop == 58

    r_sweep = evaluate_one_combo(
        btc, symbol="BTCUSDT", bar_minutes=1, feature_set="microstructure",
        reference_df_secs=None, depth=2, iterations=10, learning_rate=0.1,
        l2_leaf_reg=1.0, initial_train_bars=12, test_fold_bars=3, step_bars=3,
        neutral_band_bps=0.0,
    )
    assert r_sweep.n_folds >= 1
