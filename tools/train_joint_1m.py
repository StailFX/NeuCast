"""Joint multi-symbol trainer (production version).

Reads OFI seconds for BTC + ETH + BNB, builds a joint supervised set
with symbol-id one-hots (see ``app.highfreq.feature_pipeline_joint``),
runs walk-forward CV, fits a final pooled model on ALL bars, fits a
calibrator on the OOS predictions, and writes everything to disk in
the same shape per-symbol trainers use.

Why a separate tool
===================

``tools/multi_horizon_eval.py`` evaluates joint training but throws
the per-fold models away. Production needs the **persisted** weights
+ a calibrator file the predictor can load. This tool reuses the
joint feature pipeline / supervised builder, but wires in the same
"save .cbm + calibrator + metrics + heartbeat + history-row" tail as
``app.highfreq.trainer.run`` does for solo models.

Output contract
---------------

* ``--out`` (default ``weights/highfreq/joint_1m.cbm``) — final
  CatBoost classifier fit on the entire pooled dataset.
* ``<out>_calibrator.pkl`` — Platt or isotonic calibrator fit on
  OOS predictions.
* ``--report`` (default ``weights/highfreq/joint_1m_metrics.json``) —
  same schema as ``app.highfreq.trainer.TrainingReport`` so the
  dashboard / training_history / parsing layers don't care that this
  is a joint model. ``symbol`` is the literal string ``"JOINT"`` so
  downstream UIs can distinguish.

Defence-grade: dir_acc + Wilson 95 % CI + binomial p-value + Bayesian
beta-binomial CI + reliability (brier / ECE) + per-fold breakdown.
The CI/p story is on the **pooled** walk-forward predictions (n_folds
× test_fold_bars), not per-fold means — that's the honest sample size.

Run from Tokyo
--------------
::

    set -a; source /etc/neucast/env; set +a
    cd /opt/neucast
    sudo -u stailfx --preserve-env=DATABASE_URL \\
        /opt/neucast/venv/bin/python -m tools.train_joint_1m \\
        --since-hours 240 \\
        --out /opt/neucast/weights/highfreq/joint_1m.cbm \\
        --report /opt/neucast/weights/highfreq/joint_1m_metrics.json
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("train_joint_1m")


# Matching the eval tool's CV hyperparameters so spike → production
# numbers are directly comparable. These are also the values that
# produced the 0.5547 / p=7e-33 result on 09.05 fresh data.
_DEFAULT_INITIAL_TRAIN_BARS_PER_HOUR = 60   # 60 bars/h × 24h = 1440 (1m) → scaled
_DEFAULT_TEST_FOLD_BARS_PER_HOUR = 60       # 60 bars/h × 1h
_CATBOOST_ITERATIONS = 200
_CATBOOST_DEPTH = 5
_CATBOOST_LEARNING_RATE = 0.05
_CATBOOST_RANDOM_SEED = 42

# Production solo trainer defaults — keep parity for fair comparisons.
_SAMPLE_WEIGHT_HALF_LIFE_BARS = 720   # 12h at 1m
_EMBARGO_BARS = 1


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval — same impl as multi_horizon_eval."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _binom_p_value_greater_half(k: int, n: int) -> float:
    """One-sided p-value for H₀: p=0.5 vs H_a: p>0.5. Same as eval tool."""
    if n <= 0:
        return float("nan")
    from scipy.stats import binomtest
    res = binomtest(k=k, n=n, p=0.5, alternative="greater")
    return float(res.pvalue)


def _bayesian_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """95 % Beta-Binomial posterior credible interval (uniform prior)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    from scipy.stats import beta
    a = k + 1
    b = (n - k) + 1
    return (float(beta.ppf(alpha / 2, a, b)),
            float(beta.ppf(1 - alpha / 2, a, b)))


def evaluate_joint_walk_forward_oof(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    *,
    initial_train_bars: int,
    test_fold_bars: int,
    step_bars: int,
    bar_minutes: int = 1,
    horizon: int = 1,
    embargo_bars: int = _EMBARGO_BARS,
    purge_bars: int = 0,
    min_train_samples: int = 100,
    iterations: int = _CATBOOST_ITERATIONS,
    depth: int = _CATBOOST_DEPTH,
    learning_rate: float = _CATBOOST_LEARNING_RATE,
    sample_weight_half_life_bars: int = _SAMPLE_WEIGHT_HALF_LIFE_BARS,
    random_seed: int = _CATBOOST_RANDOM_SEED,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Purged timestamp-aligned walk-forward CV returning folds and timestamped OOS preds."""
    from catboost import CatBoostClassifier
    from app.highfreq.temporal_splits import iter_purged_walk_forward_folds, resolve_label_end

    meta_reset = meta.reset_index(drop=True)
    minutes = pd.to_datetime(meta_reset["minute"], utc=True)
    label_ends = resolve_label_end(meta_reset, bar_minutes=bar_minutes, horizon=horizon)
    X_reset = X.reset_index(drop=True)
    y_reset = y.reset_index(drop=True)

    folds_meta: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    purged_folds = iter_purged_walk_forward_folds(
        meta_reset,
        initial_train_bars=initial_train_bars,
        test_fold_bars=test_fold_bars,
        step_bars=step_bars,
        min_train_samples=min_train_samples,
        bar_minutes=bar_minutes,
        horizon=horizon,
        embargo_bars=embargo_bars,
        purge_bars=purge_bars,
    )
    for pf in purged_folds:
        X_tr = X_reset.iloc[pf.train_idx].to_numpy()
        y_tr = y_reset.iloc[pf.train_idx].to_numpy()
        X_te = X_reset.iloc[pf.test_idx].to_numpy()
        y_te = y_reset.iloc[pf.test_idx].to_numpy()
        if len(set(y_tr.tolist())) < 2:
            continue

        clf = CatBoostClassifier(
            iterations=iterations,
            depth=depth,
            learning_rate=learning_rate,
            loss_function="Logloss",
            thread_count=int(os.getenv("OMP_NUM_THREADS", "2")),
            random_seed=random_seed,
            verbose=False,
            allow_writing_files=False,
        )
        if sample_weight_half_life_bars > 0:
            n_tr = len(X_tr)
            age = np.arange(n_tr - 1, -1, -1, dtype=float)
            sw = np.power(2.0, -age / float(sample_weight_half_life_bars))
            clf.fit(X_tr, y_tr, sample_weight=sw)
        else:
            clf.fit(X_tr, y_tr)

        proba = clf.predict_proba(X_te)[:, 1]
        y_hat = (proba >= 0.5).astype(np.int8)
        n_correct = int((y_hat == y_te).sum())
        n_total = int(len(y_te))
        fold_dir_acc = n_correct / max(1, n_total)
        eps = 1e-15
        ll = -float(
            (y_te * np.log(np.clip(proba, eps, 1 - eps))
             + (1 - y_te) * np.log(np.clip(1 - proba, eps, 1 - eps)))
            .mean()
        )
        fold_idx = len(folds_meta)
        folds_meta.append({
            "fold_idx": fold_idx,
            "train_start": pf.train_start.isoformat(),
            "train_end": pf.train_end.isoformat(),
            "train_max_label_end": pf.train_max_label_end.isoformat(),
            "test_start": pf.test_start.isoformat(),
            "test_end": pf.test_end.isoformat(),
            "n_train": int(len(X_tr)),
            "n_test": n_total,
            "dir_acc": fold_dir_acc,
            "log_loss": ll,
        })
        for offset, row_pos in enumerate(pf.test_idx):
            pred_rows.append({
                "minute": minutes.iloc[int(row_pos)],
                "label_end": label_ends.iloc[int(row_pos)],
                "y_true": int(y_te[offset]),
                "y_pred": int(y_hat[offset]),
                "proba": float(proba[offset]),
                "fold_idx": fold_idx,
            })

    if not pred_rows:
        return folds_meta, pd.DataFrame(
            columns=["minute", "label_end", "y_true", "y_pred", "proba", "fold_idx"],
        )
    return folds_meta, pd.DataFrame(pred_rows)


def evaluate_joint_walk_forward(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    *,
    initial_train_bars: int,
    test_fold_bars: int,
    step_bars: int,
    bar_minutes: int = 1,
    horizon: int = 1,
    embargo_bars: int = _EMBARGO_BARS,
    purge_bars: int = 0,
    min_train_samples: int = 100,
    iterations: int = _CATBOOST_ITERATIONS,
    depth: int = _CATBOOST_DEPTH,
    learning_rate: float = _CATBOOST_LEARNING_RATE,
    sample_weight_half_life_bars: int = _SAMPLE_WEIGHT_HALF_LIFE_BARS,
    random_seed: int = _CATBOOST_RANDOM_SEED,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Purged timestamp-aligned walk-forward CV for multi-symbol joint data."""
    folds_meta, preds_df = evaluate_joint_walk_forward_oof(
        X, y, meta,
        initial_train_bars=initial_train_bars,
        test_fold_bars=test_fold_bars,
        step_bars=step_bars,
        bar_minutes=bar_minutes,
        horizon=horizon,
        embargo_bars=embargo_bars,
        purge_bars=purge_bars,
        min_train_samples=min_train_samples,
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        sample_weight_half_life_bars=sample_weight_half_life_bars,
        random_seed=random_seed,
    )
    if preds_df.empty:
        return (
            folds_meta,
            np.array([], dtype=np.int8),
            np.array([], dtype=np.int8),
            np.array([], dtype=float),
        )
    return (
        folds_meta,
        preds_df["y_true"].to_numpy(dtype=np.int8),
        preds_df["y_pred"].to_numpy(dtype=np.int8),
        preds_df["proba"].to_numpy(dtype=float),
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbols", nargs="+",
                   default=["BTCUSDT", "ETHUSDT", "BNBUSDT"],
                   help="symbols to pool. Default: all 3 production symbols.")
    p.add_argument("--since-hours", type=float, default=240.0,
                   help="hours of OFI history to load per symbol (default 240 "
                        "= 10 days; matches eval-tool default once we have "
                        "enough data accumulated).")
    p.add_argument("--bar-minutes", type=int, default=1,
                   help="bar size; 1 = 1m microstructure (production default). "
                        "5/15/60 use long-horizon TA features automatically.")
    p.add_argument("--neutral-band-bps", type=float, default=None,
                   help="override default. Auto-scales as sqrt(bar_minutes) "
                        "× 1bp if not given — preserves z-score across horizons.")
    p.add_argument("--out", default="weights/highfreq/joint_1m.cbm",
                   help="path to save the final fitted CatBoost model.")
    p.add_argument("--report", default="weights/highfreq/joint_1m_metrics.json",
                   help="path to save the metrics report JSON.")
    p.add_argument("--use-long-horizon-features", action="store_true",
                   help="use TA features (OHLC/EMA/RSI) instead of "
                        "microstructure. Recommended for bar-minutes >= 5.")
    p.add_argument("--frozen-holdout-days", type=int, default=0,
                   help="reserve last N days from training/CV (default 0).")
    p.add_argument("--holdout-cutoff", default=None,
                   help="explicit fixed UTC ISO-8601 holdout cutoff.")
    p.add_argument("--holdout-end", default=None,
                   help="optional fixed UTC ISO-8601 holdout upper bound.")
    p.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "INFO"))
    args = p.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        logger.error("DATABASE_URL is required")
        return 2

    started_at = datetime.now(tz=timezone.utc)
    t0 = time.monotonic()

    # ── 1. Load OFI seconds for all symbols ───────────────────────────
    from app.highfreq.trainer import load_seconds
    df_secs_by_symbol = {}
    for sym in args.symbols:
        df = load_seconds(dsn, symbol=sym, since_hours=args.since_hours)
        df_secs_by_symbol[sym] = df
        logger.info("%s: %d seconds loaded", sym, len(df))

    n_seconds_loaded = sum(len(df) for df in df_secs_by_symbol.values())

    # ── 2. Build joint supervised dataset ─────────────────────────────
    from app.highfreq.feature_pipeline_joint import (
        make_joint_supervised,
        JOINT_FEATURE_COLUMNS,
        joint_long_horizon_columns,
    )
    from app.highfreq.feature_pipeline import aggregate_to_minute
    from app.highfreq.temporal_splits import (
        resolve_holdout_bounds,
        resolve_label_end,
        split_calibration_and_conformal,
        split_holdout_by_label_end,
    )
    from app.highfreq.trainer import _compute_conformal_quantiles

    bm = int(args.bar_minutes)
    neutral_bps = (
        args.neutral_band_bps if args.neutral_band_bps is not None
        else 1.0 * math.sqrt(bm)
    )
    use_lh = bool(args.use_long_horizon_features) or bm >= 5
    feature_set_label = "joint_long_horizon" if use_lh else "joint"
    feature_columns = (
        joint_long_horizon_columns() if use_lh else JOINT_FEATURE_COLUMNS
    )
    logger.info(
        "config: bar_minutes=%d feature_set=%s neutral_band_bps=%.3f n_features=%d",
        bm, feature_set_label, neutral_bps, len(feature_columns),
    )

    frames = [df for df in df_secs_by_symbol.values() if not df.empty]
    pooled_secs = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    minute_df = aggregate_to_minute(pooled_secs, bar_minutes=bm)
    n_bars_agg = int(len(minute_df))

    X, y, meta = make_joint_supervised(
        df_secs_by_symbol,
        neutral_band_bps=neutral_bps,
        bar_minutes=bm,
        use_long_horizon_features=use_lh,
    )
    n_bars_kept = int(len(X))
    logger.info(
        "supervised: %d bars after aggregation, %d after neutral-band drop "
        "(%.1f %% kept)",
        n_bars_agg, n_bars_kept,
        100.0 * n_bars_kept / max(1, n_bars_agg),
    )

    cutoff_ts, end_ts = resolve_holdout_bounds(
        holdout_cutoff_iso=args.holdout_cutoff,
        holdout_end_iso=args.holdout_end,
        frozen_holdout_days=args.frozen_holdout_days,
        now=started_at,
    )
    holdout_cutoff_iso: str | None = None
    holdout_end_iso: str | None = end_ts.isoformat() if end_ts is not None else None
    n_in_holdout: int | None = None
    n_purged_at_holdout = 0
    train_max_label_end_iso: str | None = None
    if cutoff_ts is not None and not meta.empty:
        split = split_holdout_by_label_end(
            meta,
            cutoff=cutoff_ts,
            end=end_ts,
            bar_minutes=bm,
            horizon=1,
            embargo_bars=_EMBARGO_BARS,
        )
        holdout_cutoff_iso = split.cutoff.isoformat()
        n_in_holdout = split.n_holdout
        n_purged_at_holdout = split.n_purged
        train_max_label_end_iso = (
            split.train_max_label_end.isoformat()
            if split.train_max_label_end is not None else None
        )
        X = X.loc[split.train_mask].reset_index(drop=True)
        y = y.loc[split.train_mask].reset_index(drop=True)
        meta = meta.loc[split.train_mask].reset_index(drop=True)
    elif not meta.empty:
        train_max_label_end_iso = resolve_label_end(
            meta, bar_minutes=bm, horizon=1,
        ).max().isoformat()

    # ── 3. Purged multi-symbol Walk-forward CV ────────────────────────
    initial_train_bars = max(60, int(_DEFAULT_INITIAL_TRAIN_BARS_PER_HOUR * 24 / bm))
    test_fold_bars = max(5, int(_DEFAULT_TEST_FOLD_BARS_PER_HOUR / bm))
    step_bars = test_fold_bars

    if len(X) < initial_train_bars + test_fold_bars:
        logger.error(
            "not enough data: need >= %d bars (initial=%d + test=%d), have %d",
            initial_train_bars + test_fold_bars,
            initial_train_bars, test_fold_bars, len(X),
        )
        return 1

    from catboost import CatBoostClassifier

    n_syms = max(1, len(args.symbols))
    min_tr_joint = min(100, max(2, initial_train_bars - n_syms * (1 + _EMBARGO_BARS)))
    folds_meta, preds_df = evaluate_joint_walk_forward_oof(
        X, y, meta,
        initial_train_bars=initial_train_bars,
        test_fold_bars=test_fold_bars,
        step_bars=step_bars,
        bar_minutes=bm,
        horizon=1,
        embargo_bars=_EMBARGO_BARS,
        min_train_samples=min_tr_joint,
    )
    yt = preds_df["y_true"].to_numpy(dtype=np.int8) if not preds_df.empty else np.array([], dtype=np.int8)
    yp = preds_df["y_pred"].to_numpy(dtype=np.int8) if not preds_df.empty else np.array([], dtype=np.int8)
    pooled_proba = preds_df["proba"].to_numpy(dtype=float) if not preds_df.empty else np.array([], dtype=float)
    pooled_log_loss = [float(f["log_loss"]) for f in folds_meta]

    n_folds = len(folds_meta)
    if n_folds == 0:
        logger.error("no folds produced; aborting")
        return 1

    n_correct = int((yp == yt).sum())
    n_total = int(len(yt))
    dir_acc = n_correct / n_total
    ci_lo, ci_hi = _wilson_ci(n_correct, n_total)
    bayes_lo, bayes_hi = _bayesian_ci(n_correct, n_total)
    p_value = _binom_p_value_greater_half(n_correct, n_total)
    base_rate = float(max(yt.mean(), 1 - yt.mean()))
    log_loss_mean = float(np.mean(pooled_log_loss))
    low_skill = bool(ci_lo <= 0.5)

    logger.info(
        "WALK-FORWARD CV | folds=%d | dir_acc=%.4f [%.4f, %.4f] | p=%.2e | "
        "log_loss=%.4f | base_rate=%.4f | low_skill=%s",
        n_folds, dir_acc, ci_lo, ci_hi, p_value,
        log_loss_mean, base_rate, low_skill,
    )

    # ── 4. Final model on FULL pooled dataset ─────────────────────────
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Archive existing weights — same safety pattern as solo trainer.
    try:
        from app.highfreq.model_archive import archive_existing
        archive_existing(out_path, keep_last_n=7)
    except Exception:  # noqa: BLE001
        logger.warning(
            "model archive failed (non-fatal); proceeding with overwrite",
            exc_info=True,
        )

    final = CatBoostClassifier(
        iterations=_CATBOOST_ITERATIONS,
        depth=_CATBOOST_DEPTH,
        learning_rate=_CATBOOST_LEARNING_RATE,
        loss_function="Logloss",
        thread_count=int(os.getenv("OMP_NUM_THREADS", "2")),
        random_seed=_CATBOOST_RANDOM_SEED,
        verbose=False,
        allow_writing_files=False,
    )
    if _SAMPLE_WEIGHT_HALF_LIFE_BARS > 0:
        n_full = len(X)
        age = np.arange(n_full - 1, -1, -1, dtype=float)
        sw = np.power(2.0, -age / float(_SAMPLE_WEIGHT_HALF_LIFE_BARS))
        final.fit(X.to_numpy(), y.to_numpy(), sample_weight=sw)
    else:
        final.fit(X.to_numpy(), y.to_numpy())
    final.save_model(str(out_path), format="cbm")
    logger.info("saved final model to %s", out_path)

    # ── 5. Purged OOS calibration + split-conformal on matching scale ─
    calibrator_brier: float | None = None
    calibrator_ece: float | None = None
    calibrator_brier_post: float | None = None
    calibrator_ece_post: float | None = None
    conformal_q_alpha_0_10: float | None = None
    conformal_q_alpha_0_05: float | None = None
    conformal_n_calibration: int | None = None
    conformal_probability_scale: str | None = None
    saved_fresh_calibrator = False

    if len(preds_df) > 0:
        try:
            from app.highfreq.calibration import (
                apply_calibrator,
                calibrator_path_for,
                compute_reliability_curve,
                fit_isotonic_calibrator,
                fit_platt_calibrator,
                save_calibrator,
            )
            rc_raw = compute_reliability_curve(pooled_proba, yt, n_bins=10)
            calibrator_brier = float(rc_raw.brier_score)
            calibrator_ece = float(rc_raw.ece)
            logger.info(
                "raw model reliability: brier=%.4f ece=%.4f (lower is better)",
                calibrator_brier, calibrator_ece,
            )

            cal_df, conf_df = split_calibration_and_conformal(
                preds_df,
                bar_minutes=bm,
                horizon=1,
                cal_fraction=0.5,
                embargo_bars=_EMBARGO_BARS,
            )
            if len(cal_df) >= 2 and cal_df["y_true"].nunique() >= 2 and len(conf_df) >= 1:
                cal_type = os.getenv("HF_CALIBRATOR_TYPE", "auto").strip().lower()
                if cal_type == "platt":
                    cal_fit = fit_platt_calibrator
                elif cal_type == "isotonic":
                    cal_fit = fit_isotonic_calibrator
                else:  # auto
                    cal_fit = (
                        fit_isotonic_calibrator if len(cal_df) >= 1000
                        else fit_platt_calibrator
                    )
                logger.info(
                    "calibrator: %s (HF_CALIBRATOR_TYPE=%s, n_cal_fit=%d, n_conf=%d)",
                    cal_fit.__name__, cal_type, len(cal_df), len(conf_df),
                )
                cal = cal_fit(
                    cal_df["proba"].to_numpy(),
                    cal_df["y_true"].to_numpy(),
                )
                cal_proba_oos = apply_calibrator(cal, conf_df["proba"].to_numpy())
                y_conf = conf_df["y_true"].to_numpy()
                rc_post = compute_reliability_curve(cal_proba_oos, y_conf, n_bins=10)
                q10, q05, n_conf = _compute_conformal_quantiles(
                    np.abs(cal_proba_oos - y_conf),
                )
                cal_path = calibrator_path_for(out_path)
                save_calibrator(cal, cal_path)
                saved_fresh_calibrator = True
                logger.info("saved calibrator to %s", cal_path)

                calibrator_brier_post = float(rc_post.brier_score)
                calibrator_ece_post = float(rc_post.ece)
                conformal_q_alpha_0_10 = q10
                conformal_q_alpha_0_05 = q05
                conformal_n_calibration = n_conf
                conformal_probability_scale = "calibrated"
            else:
                logger.warning(
                    "calibration: insufficient purged OOS split (n_cal=%d, n_conf=%d) — "
                    "skipping calibrator save and scoring conformal on raw scale",
                    len(cal_df), len(conf_df),
                )
        except Exception:
            logger.warning(
                "calibration fit/save failed (model still saved); "
                "predictor will fall back to raw probabilities",
                exc_info=True,
            )

    if not saved_fresh_calibrator:
        from app.highfreq.calibration import calibrator_path_for
        stale_cal = calibrator_path_for(out_path)
        if stale_cal.exists():
            try:
                stale_cal.unlink()
                logger.info("removed stale calibrator %s", stale_cal)
            except OSError:
                logger.warning("failed to remove stale calibrator %s", stale_cal)

    if len(preds_df) > 0 and conformal_probability_scale is None:
        (
            conformal_q_alpha_0_10,
            conformal_q_alpha_0_05,
            conformal_n_calibration,
        ) = _compute_conformal_quantiles(np.abs(pooled_proba - yt))
        conformal_probability_scale = "raw"

    # ── 6. Build report (matches solo trainer's TrainingReport schema) ──
    elapsed = time.monotonic() - t0
    report = {
        "symbol": "JOINT",
        "horizon_min": 1,
        "neutral_band_bps": neutral_bps,
        "n_seconds_loaded": n_seconds_loaded,
        "n_minutes_after_aggregation": n_bars_agg,
        "n_minutes_after_neutral_drop": n_bars_kept,
        "base_rate": base_rate,
        "n_folds": n_folds,
        "dir_acc_mean": dir_acc,
        "dir_acc_ci_low": ci_lo,
        "dir_acc_ci_high": ci_hi,
        "dir_acc_p_value": p_value,
        "dir_acc_bayesian_ci_low": bayes_lo,
        "dir_acc_bayesian_ci_high": bayes_hi,
        "log_loss_mean": log_loss_mean,
        "folds": folds_meta,
        "low_directional_skill": low_skill,
        "weights_path": str(out_path),
        "elapsed_seconds": elapsed,
        "frozen_holdout_days": int(args.frozen_holdout_days),
        "n_minutes_in_holdout": n_in_holdout,
        "holdout_cutoff_iso": holdout_cutoff_iso,
        "holdout_end_iso": holdout_end_iso,
        "n_minutes_purged_at_holdout": n_purged_at_holdout,
        "train_max_label_end_iso": train_max_label_end_iso,
        "calibrator_brier": calibrator_brier,
        "calibrator_ece": calibrator_ece,
        "calibrator_brier_post": calibrator_brier_post,
        "calibrator_ece_post": calibrator_ece_post,
        "conformal_q_alpha_0_10": conformal_q_alpha_0_10,
        "conformal_q_alpha_0_05": conformal_q_alpha_0_05,
        "conformal_n_calibration": conformal_n_calibration,
        "conformal_probability_scale": conformal_probability_scale,
        "bar_minutes": bm,
        "feature_set": feature_set_label,
        # Joint-specific extras for the dashboard / thesis.
        "joint_symbols": list(args.symbols),
        "joint_n_features": len(feature_columns),
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    logger.info("metrics report written to %s", report_path)

    # ── 7. Heartbeat for the cron-stale Grafana rule ─────────────────
    try:
        from app.highfreq.cron_metrics import write_cron_success
        write_cron_success(
            metric_name="neucast_hf_trainer_joint_last_success_timestamp_seconds",
            file_stem=f"neucast_hf_trainer_joint_{bm}m",
        )
    except Exception:
        logger.warning("heartbeat write failed (non-fatal)", exc_info=True)

    # ── 8. training_history row (best-effort) ─────────────────────────
    try:
        from app.highfreq.training_history import persist_run_sync
        # Build a TrainingReport-compatible dataclass on the fly so we
        # can reuse the existing INSERT helper. Simpler than refactoring
        # persist_run_sync to take a dict.
        from dataclasses import make_dataclass
        FauxReport = make_dataclass("FauxReport", [(k, type(v)) for k, v in report.items()])
        persist_run_sync(
            dsn,
            FauxReport(**report),  # type: ignore[arg-type]
            run_started_at=started_at,
        )
    except Exception:
        logger.warning("training_history persist failed (non-fatal)", exc_info=True)

    logger.info(
        "TRAINING DONE | symbol=JOINT | bm=%dm | n_folds=%d | "
        "dir_acc=%.4f [%.4f, %.4f] | p=%.2e | base=%.4f | "
        "low_skill=%s | elapsed=%.1fs",
        bm, n_folds, dir_acc, ci_lo, ci_hi, p_value,
        base_rate, low_skill, elapsed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
