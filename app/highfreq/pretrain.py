"""Pre-train CatBoost on multi-year historical klines.

Pipeline
========

1. Load a parquet of minute-bars produced by
   ``tools.binance_klines_download``.
2. Build features via ``feature_pipeline_long_horizon`` — OHLC + EMA +
   RSI + Bollinger + calendar features. These don't need OFI / depth /
   spread (Klines doesn't carry those), so the pipeline is happy with
   the zero-filled neutral columns from the downloader.
3. Build targets and select observable, non-neutral rows.
4. Walk-forward CV (1-day folds across multi-year history → ~700+ folds).
5. Fit final CatBoost model on the FULL multi-year history.
6. Save .cbm + a small metrics.json.

The output ``.cbm`` is the **pre-trained checkpoint** that the live
trainer (``app.highfreq.trainer``) loads via ``--init-from`` and
fine-tunes on the recent live OFI data via CatBoost's ``init_model=``
parameter.

Why long_horizon (not microstructure)
-------------------------------------

Microstructure features (OFI, depth_imb, spread_bps, vpin) come from
L2 book updates which Binance Klines doesn't carry. We could fill
zeros and pretend, but the model would learn "OFI is always 0", which
HURTS at fine-tune time when real OFI shows up. Better: use the
already-implemented long_horizon pipeline (24 cols, OHLC-derived only)
that doesn't touch microstructure columns.

Trade-off: long_horizon is empirically -0.5pp vs microstructure on
1-min bars on small samples. The hypothesis is that years of pretrain
overcomes that gap by giving the model regime knowledge that 5 days
of training never could.

Run from any host
-----------------

::

    python -m app.highfreq.pretrain \\
        --data data/historical/btcusdt_1m_klines.parquet \\
        --symbol BTCUSDT \\
        --out weights/highfreq/btcusdt_1m_pretrained.cbm

The output .cbm is then consumed by the live trainer:

    python -m app.highfreq.trainer \\
        --symbol BTCUSDT --since-hours 93 --feature-set long_horizon \\
        --init-from weights/highfreq/btcusdt_1m_pretrained.cbm \\
        --out weights/highfreq/btcusdt_1m.cbm
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PretrainReport:
    """JSON-serialisable summary written next to the .cbm."""
    symbol: str
    pretrained_at: str
    data_path: str
    n_bars_loaded: int
    n_bars_after_neutral_drop: int
    n_folds: int
    dir_acc_mean: float | None
    dir_acc_ci_low: float | None
    dir_acc_ci_high: float | None
    log_loss_mean: float | None
    base_rate: float | None
    bar_minutes: int
    feature_set: str = "long_horizon"
    weights_path: str | None = None
    elapsed_seconds: float = 0.0
    n_train_bars: int = 0
    n_in_holdout: int = 0
    n_purged_at_holdout: int = 0
    holdout_cutoff_iso: str | None = None
    train_start_iso: str | None = None
    train_end_iso: str | None = None
    max_label_end_iso: str | None = None

    def to_json(self) -> str:
        def _scrub(o: Any) -> Any:
            if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
                return None
            if isinstance(o, dict):
                return {k: _scrub(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [_scrub(v) for v in o]
            return o
        return json.dumps(_scrub(asdict(self)), indent=2, default=str)


def _build_supervised(
    minute_df: pd.DataFrame,
    *,
    horizon: int,
    neutral_band_bps: float,
    bar_minutes: int = 1,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Same shape as trainer._make_supervised_for_feature_set, but
    operates on a minute-bar DataFrame already aggregated (klines, not
    seconds). Avoids re-running ``aggregate_to_minute`` since klines
    are pre-aggregated."""
    from app.highfreq.feature_pipeline import select_supervised_rows
    from app.highfreq.feature_pipeline_long_horizon import build_long_horizon_features

    bars = minute_df
    if not bars.empty:
        bars = bars.assign(minute=pd.to_datetime(bars["minute"], utc=True))
        bars = bars.sort_values(["symbol", "minute"], ignore_index=True)
    return select_supervised_rows(
        bars, build_long_horizon_features(bars), horizon=horizon,
        neutral_band_bps=neutral_band_bps, bar_minutes=bar_minutes,
    )


def run_pretrain(
    *,
    data_path: Path,
    symbol: str,
    out_path: Path | None,
    bar_minutes: int = 1,
    horizon: int = 1,
    neutral_band_bps: float = 1.0,
    catboost_iterations: int = 800,
    catboost_depth: int = 5,
    catboost_learning_rate: float = 0.05,
    random_seed: int = 42,
    walk_forward: bool = True,
    cv_mode: str = "walk_forward",
    holdout_test_fraction: float = 0.20,
    holdout_cutoff_iso: str | None = None,
    include_holdout_in_final: bool = False,
) -> PretrainReport:
    """Load parquet → build supervised → purged CV/holdout → fit checkpoint.

    When ``holdout_cutoff_iso`` is provided (fixed UTC boundary) or
    ``cv_mode='holdout'`` is selected, train rows are strictly purged by
    ``label_end <= cutoff`` and the saved checkpoint fits ONLY on the purged
    training partition (never refitting on holdout data unless
    ``include_holdout_in_final=True`` without a fixed cutoff).
    """
    from app.highfreq.temporal_splits import (
        resolve_label_end,
        split_chronological_holdout_purged,
        split_holdout_by_label_end,
    )
    from app.highfreq.trainer import (
        WalkForwardConfig,
        bootstrap_dir_acc_ci,
        walk_forward_evaluate,
    )
    from datetime import datetime, timezone

    started = time.monotonic()
    logger.info("loading parquet from %s", data_path)
    df = pd.read_parquet(data_path)
    logger.info("loaded %d minute-bars for %s", len(df), symbol)
    if df.empty:
        return PretrainReport(
            symbol=symbol,
            pretrained_at=datetime.now(tz=timezone.utc).isoformat(),
            data_path=str(data_path),
            n_bars_loaded=0,
            n_bars_after_neutral_drop=0,
            n_folds=0,
            dir_acc_mean=None,
            dir_acc_ci_low=None,
            dir_acc_ci_high=None,
            log_loss_mean=None,
            base_rate=None,
            bar_minutes=bar_minutes,
            elapsed_seconds=time.monotonic() - started,
        )

    # Filter to the right symbol if the parquet has multiple.
    df = df[df["symbol"].str.upper() == symbol.upper()].copy()

    X, y, meta = _build_supervised(
        df, horizon=horizon, neutral_band_bps=neutral_band_bps,
        bar_minutes=bar_minutes,
    )
    logger.info(
        "after target+neutral-band drop: %d bars (%.1f%% kept)",
        len(X), 100.0 * len(X) / max(1, len(df)),
    )
    if len(X) < 200:
        raise RuntimeError(
            f"only {len(X)} bars after target/neutral-band drop — "
            f"need ≥200 for any meaningful walk-forward"
        )

    # Resolve cv_mode: legacy walk_forward=False == cv_mode='none'.
    if not walk_forward and cv_mode == "walk_forward":
        cv_mode = "none"
    if cv_mode not in ("none", "holdout", "walk_forward"):
        raise ValueError(
            f"cv_mode must be 'none' / 'holdout' / 'walk_forward', "
            f"got {cv_mode!r}"
        )

    # Partition strictly before CV and final fit when a fixed UTC holdout
    # cutoff is supplied (or chronological holdout CV is requested).
    resolved_cutoff_iso: str | None = None
    n_in_holdout = 0
    n_purged_at_holdout = 0
    X_fit, y_fit, meta_fit = X, y, meta
    X_cv_train, y_cv_train = X, y
    X_holdout: pd.DataFrame | None = None
    y_holdout: pd.Series | None = None

    if holdout_cutoff_iso is not None and str(holdout_cutoff_iso).strip():
        split = split_holdout_by_label_end(
            meta,
            cutoff=holdout_cutoff_iso,
            bar_minutes=bar_minutes,
            horizon=horizon,
        )
        resolved_cutoff_iso = split.cutoff.isoformat()
        n_in_holdout = split.n_holdout
        n_purged_at_holdout = split.n_purged
        X_fit = X.loc[split.train_mask].reset_index(drop=True)
        y_fit = y.loc[split.train_mask].reset_index(drop=True)
        meta_fit = meta.loc[split.train_mask].reset_index(drop=True)
        X_cv_train, y_cv_train = X_fit, y_fit
        X_holdout = X.loc[split.holdout_mask].reset_index(drop=True)
        y_holdout = y.loc[split.holdout_mask].reset_index(drop=True)
    elif cv_mode == "holdout":
        split = split_chronological_holdout_purged(
            meta,
            test_fraction=holdout_test_fraction,
            bar_minutes=bar_minutes,
            horizon=horizon,
        )
        resolved_cutoff_iso = split.cutoff.isoformat()
        n_in_holdout = split.n_holdout
        n_purged_at_holdout = split.n_purged
        X_cv_train = X.loc[split.train_mask].reset_index(drop=True)
        y_cv_train = y.loc[split.train_mask].reset_index(drop=True)
        meta_tr_split = meta.loc[split.train_mask].reset_index(drop=True)
        X_holdout = X.loc[split.holdout_mask].reset_index(drop=True)
        y_holdout = y.loc[split.holdout_mask].reset_index(drop=True)
        if not include_holdout_in_final:
            X_fit, y_fit, meta_fit = X_cv_train, y_cv_train, meta_tr_split

    if len(X_fit) == 0:
        raise RuntimeError("0 training bars remain after purged holdout split")

    base_rate = float(max(y_fit.mean(), 1.0 - y_fit.mean()))

    # CV step.
    n_folds = 0
    dir_acc_mean = None
    ci_lo = ci_hi = None
    log_loss_mean = None
    if cv_mode == "walk_forward":
        cfg = WalkForwardConfig(
            initial_train_minutes=24 * 60,
            test_fold_minutes=60,
            step_minutes=60,
            min_train_samples=200,
            catboost_iterations=catboost_iterations,
            catboost_depth=catboost_depth,
            catboost_learning_rate=catboost_learning_rate,
            bar_minutes=bar_minutes,
            horizon=horizon,
            feature_set="long_horizon",
            sample_weight_half_life_bars=0,  # uniform on multi-year history
            frozen_holdout_days=0,
        )
        cfg_cv = WalkForwardConfig(**{**asdict(cfg), "catboost_iterations": 200})
        logger.info("walk-forward CV…")
        folds, preds = walk_forward_evaluate(X_fit, y_fit, meta_fit, config=cfg_cv)
        n_folds = len(folds)
        if folds:
            dir_acc_mean = float(np.array([f.dir_acc for f in folds]).mean())
            log_loss_mean = float(np.array([f.log_loss for f in folds]).mean())
            _, ci_lo, ci_hi = bootstrap_dir_acc_ci(
                preds["y_true"].to_numpy(), preds["y_pred"].to_numpy(),
                seed=random_seed,
            )
            logger.info(
                "walk-forward: %d folds, dir_acc=%.4f CI=[%.4f, %.4f] logloss=%.4f",
                n_folds, dir_acc_mean, ci_lo, ci_hi, log_loss_mean,
            )
    elif cv_mode == "holdout":
        from catboost import CatBoostClassifier

        assert X_holdout is not None and y_holdout is not None
        n_train = len(X_cv_train)
        n_test = len(X_holdout)
        if n_test < 50:
            raise RuntimeError(
                f"holdout test would be only {n_test} bars — too small "
                f"to trust. Need either more data or smaller fraction."
            )
        logger.info(
            "purged holdout split: %d train + %d purged + %d test (cutoff=%s)",
            n_train, n_purged_at_holdout, n_test, resolved_cutoff_iso,
        )
        clf_cv = CatBoostClassifier(
            iterations=catboost_iterations,
            depth=catboost_depth,
            learning_rate=catboost_learning_rate,
            loss_function="Logloss",
            thread_count=2,
            random_seed=random_seed,
            verbose=False,
            allow_writing_files=False,
        )
        clf_cv.fit(X_cv_train.values, y_cv_train.values)
        proba = clf_cv.predict_proba(X_holdout.values)[:, 1]
        y_pred = (proba >= 0.5).astype(np.int8)
        y_true = y_holdout.to_numpy()
        dir_acc_mean = float((y_pred == y_true).mean())
        n_folds = 1
        _, ci_lo, ci_hi = bootstrap_dir_acc_ci(
            y_true, y_pred, seed=random_seed,
        )
        eps = 1e-7
        p = np.clip(proba, eps, 1.0 - eps)
        log_loss_mean = float(
            -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))
        )
        logger.info(
            "holdout: dir_acc=%.4f CI=[%.4f, %.4f] logloss=%.4f n_test=%d",
            dir_acc_mean, ci_lo, ci_hi, log_loss_mean, n_test,
        )

    # Fit checkpoint strictly on X_fit / y_fit (excludes holdout by default).
    weights_path: str | None = None
    if out_path is not None:
        from catboost import CatBoostClassifier
        clf = CatBoostClassifier(
            iterations=catboost_iterations,
            depth=catboost_depth,
            learning_rate=catboost_learning_rate,
            loss_function="Logloss",
            thread_count=2,
            random_seed=random_seed,
            verbose=False,
            allow_writing_files=False,
        )
        logger.info("fitting pretrain checkpoint on %d bars…", len(X_fit))
        clf.fit(X_fit.values, y_fit.values)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        clf.save_model(str(out_path), format="cbm")
        weights_path = str(out_path)
        logger.info("saved pretrained checkpoint to %s", out_path)

    fit_minutes = pd.to_datetime(meta_fit["minute"], utc=True)
    fit_label_ends = resolve_label_end(meta_fit, bar_minutes=bar_minutes, horizon=horizon)
    return PretrainReport(
        symbol=symbol,
        pretrained_at=datetime.now(tz=timezone.utc).isoformat(),
        data_path=str(data_path),
        n_bars_loaded=len(df),
        n_bars_after_neutral_drop=len(X),
        n_folds=n_folds,
        dir_acc_mean=dir_acc_mean,
        dir_acc_ci_low=ci_lo,
        dir_acc_ci_high=ci_hi,
        log_loss_mean=log_loss_mean,
        base_rate=base_rate,
        bar_minutes=bar_minutes,
        weights_path=weights_path,
        elapsed_seconds=time.monotonic() - started,
        n_train_bars=len(X_fit),
        n_in_holdout=n_in_holdout,
        n_purged_at_holdout=n_purged_at_holdout,
        holdout_cutoff_iso=resolved_cutoff_iso,
        train_start_iso=fit_minutes.min().isoformat(),
        train_end_iso=fit_minutes.max().isoformat(),
        max_label_end_iso=fit_label_ends.max().isoformat(),
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True,
                   help="parquet path (output of tools.binance_klines_download)")
    p.add_argument("--symbol", required=True)
    p.add_argument("--out", default=None,
                   help="output .cbm path; default <data_dir>/<symbol>_pretrained.cbm")
    p.add_argument("--report", default=None,
                   help="output JSON path; default same dir as --out, .json")
    p.add_argument("--bar-minutes", type=int, default=1)
    p.add_argument("--horizon", type=int, default=1,
                   help="Forecast horizon in bars of --bar-minutes each.")
    p.add_argument("--neutral-band-bps", type=float, default=1.0)
    p.add_argument("--iterations", type=int, default=800)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--no-walk-forward", action="store_true",
                   help="legacy alias for --cv-mode none. Skip CV "
                        "entirely; only fit + save .cbm.")
    p.add_argument(
        "--cv-mode", default="walk_forward",
        choices=("none", "holdout", "walk_forward"),
        help="how to score the pretrained model. "
             "'walk_forward' (default) fires the trainer's k-fold "
             "walk-forward CV — slow on millions of bars (26K+ folds "
             "at 1m × 3y). "
             "'holdout' does ONE chronological train/test split "
             "(default 80/20) — fast, large test sample, tight CI. "
             "'none' skips CV.",
    )
    p.add_argument(
        "--holdout-test-fraction", type=float, default=0.20,
        help="fraction of bars used as holdout test set (default 0.20). "
             "Test partition is chronologically the LAST X% — closest "
             "in distribution to live serving.",
    )
    p.add_argument(
        "--holdout-cutoff", default=None,
        help="explicit fixed UTC ISO-8601 holdout cutoff; both CV and final "
             "checkpoint are strictly bounded by label_end <= cutoff.",
    )
    p.add_argument(
        "--include-holdout-in-final", action="store_true",
        help="explicitly refit final checkpoint on all bars even when "
             "--cv-mode holdout is used (ignored when --holdout-cutoff is set).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "INFO"))
    args = p.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    data_path = Path(args.data)
    if not data_path.exists():
        logger.error("data file not found: %s", data_path)
        return 2

    out_path = Path(args.out) if args.out else (
        data_path.parent / f"{args.symbol.lower()}_{args.bar_minutes}m_pretrained.cbm"
    )
    report_path = Path(args.report) if args.report else out_path.with_suffix(".json")

    report = run_pretrain(
        data_path=data_path,
        symbol=args.symbol,
        out_path=out_path,
        bar_minutes=args.bar_minutes,
        horizon=args.horizon,
        neutral_band_bps=args.neutral_band_bps,
        catboost_iterations=args.iterations,
        catboost_depth=args.depth,
        catboost_learning_rate=args.learning_rate,
        random_seed=args.seed,
        walk_forward=not args.no_walk_forward,
        cv_mode=args.cv_mode,
        holdout_test_fraction=args.holdout_test_fraction,
        holdout_cutoff_iso=args.holdout_cutoff,
        include_holdout_in_final=args.include_holdout_in_final,
    )
    report_path.write_text(report.to_json())
    logger.info(
        "PRETRAIN DONE | %s | bars=%d folds=%d dir_acc=%.4f → %s",
        report.symbol, report.n_bars_after_neutral_drop, report.n_folds,
        report.dir_acc_mean if report.dir_acc_mean is not None else float("nan"),
        out_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
