"""Evaluate the deployed CatBoost model on the frozen holdout.

Why this exists
===============

The trainer (``app.highfreq.trainer``) does walk-forward CV — that's
out-of-sample for individual folds, but hyperparameters (CatBoost
depth, learning rate, neutral-band threshold) were chosen by looking
at the CV outputs. This is a small but real leak: the "OOS" CV
accuracy is conditioned on choices that saw earlier CV results.

A *frozen* holdout closes this gap. Set ``--frozen-holdout-days 7`` in
the trainer (default since 2026-04-27) and the trainer literally
cannot load the last 7 days. This script then loads exactly those
7 days and evaluates the deployed ``.cbm`` against them. The number
it prints is the **only** dir_acc number that has nothing in common
with hyperparameter tuning — academic-grade defence answer to "how
do I know you didn't overfit your CV?".

What it does
------------

1. Load the deployed CatBoost model from ``weights/highfreq/<symbol>_1m.cbm``.
2. Read the model's metrics.json to discover its training cutoff
   (``holdout_cutoff_iso``). Use that as the **lower** bound of the
   evaluation window — anything before is data the model already
   saw at training.
3. Load 1-second OFI rows from Postgres for the holdout window.
4. Run the canonical feature pipeline (same code paths as the trainer
   uses — that's the whole reason ``feature_pipeline`` is a separate
   module).
5. Predict on every minute in the holdout. Compare against the actual
   ``y`` ( ``sign(return_1m)`` after neutral-band drop, same as
   trainer).
6. Compute & emit:
   * ``dir_acc`` (point estimate)
   * Bootstrap 95 % CI (1000 resamples, seed=42 — matches trainer)
   * One-sided binomial p-value (``p > 0.5``)
   * Sample size, base rate, log-loss
7. Write a JSON report next to the model:
   ``weights/highfreq/<symbol>_1m_holdout.json`` — picked up by the
   web UI (``/api/highfreq/training_report?include_holdout=1``).

Run from Tokyo
--------------

::

    # Default: evaluate yesterday's deployed model on the holdout.
    python -m tools.eval_frozen_holdout --symbol BTCUSDT

    # Override the model path / report path (testing different cbm).
    python -m tools.eval_frozen_holdout \\
        --symbol BTCUSDT \\
        --weights weights/highfreq/btcusdt_1m.cbm \\
        --report  weights/highfreq/btcusdt_1m_holdout.json

Schedule on Tokyo via the systemd timer
``neucast-highfreq-holdout-eval@.timer`` (runs weekly, e.g. Mondays
04:30 UTC — staggered after the daily trainer at 04:00 UTC so it picks
up the freshly retrained model).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class HoldoutReport:
    """Match the on-disk JSON shape — readable by the web UI."""
    symbol: str
    evaluated_at: str
    weights_path: str
    weights_mtime_iso: str
    holdout_cutoff_iso: str | None
    n_seconds_loaded: int
    n_minutes_after_aggregation: int
    n_minutes_after_neutral_drop: int
    n_eligible: int
    base_rate: float
    dir_acc: float
    dir_acc_ci_low: float
    dir_acc_ci_high: float
    dir_acc_p_value: float
    log_loss: float
    elapsed_seconds: float
    holdout_end_iso: str | None = None
    bar_minutes: int = 1
    horizon_min: int = 1
    feature_set: str = "microstructure"
    n_warmup_bars: int = 0
    calibrated: bool = False
    # F15: autocorrelation-aware uncertainty & calibration diagnostics
    dir_acc_ci_method: str = "circular_block_bootstrap"
    dir_acc_bootstrap_block_length: int | None = None
    dir_acc_effective_n: float | None = None
    dir_acc_ci_sensitivity: dict[str, dict[str, float]] | None = None
    balanced_accuracy: float | None = None
    brier_score: float | None = None
    ece: float | None = None
    test_majority_oracle_rate: float | None = None

    def to_json(self) -> str:
        import numpy as np

        def _scrub(o: Any) -> Any:
            if isinstance(o, (float, np.floating)):
                v = float(o)
                return None if (math.isnan(v) or math.isinf(v)) else v
            if isinstance(o, np.integer):
                return int(o)
            if isinstance(o, np.bool_):
                return bool(o)
            if isinstance(o, dict):
                return {str(k): _scrub(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [_scrub(v) for v in o]
            return o
        return json.dumps(_scrub(asdict(self)), indent=2, allow_nan=False, default=str)


def _read_metrics_json(metrics_path: Path) -> dict[str, Any]:
    if not metrics_path.exists():
        return {}
    try:
        data = json.loads(metrics_path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _read_holdout_cutoff_from_metrics(metrics_path: Path) -> Optional[str]:
    """Look up ``holdout_cutoff_iso`` from the trainer's metrics.json."""
    raw = _read_metrics_json(metrics_path).get("holdout_cutoff_iso")
    cleaned = str(raw).strip() if raw is not None else ""
    return cleaned or None


def _is_bootstrap_mode_run(metrics_path: Path) -> bool:
    """True when the latest trainer run reserved no holdout."""
    if not metrics_path.exists():
        return False
    d = _read_metrics_json(metrics_path)
    if not d:
        return False
    raw_cutoff = d.get("holdout_cutoff_iso")
    if raw_cutoff is not None and str(raw_cutoff).strip():
        return False
    holdout_days = d.get("frozen_holdout_days")
    if holdout_days is None:
        return True
    return int(holdout_days) <= 0


def _clip_seconds_before(df_secs: Any, end_ts: Any) -> Any:
    import pandas as pd

    if df_secs is None or df_secs.empty or end_ts is None:
        return df_secs
    ts = pd.to_datetime(df_secs["ts"], utc=True)
    return df_secs.loc[ts < end_ts].copy()


def evaluate_holdout_seconds(
    df_secs: Any,
    *,
    model: Any,
    symbol: str,
    cutoff_iso: str,
    end_iso: str | None = None,
    bar_minutes: int = 1,
    horizon: int = 1,
    neutral_band_bps: float | None = None,
    feature_set: str = "microstructure",
    reference_df_secs: Any = None,
    futures_df_secs: Any = None,
    calibrator: Any = None,
    weights_path: Path | None = None,
):
    """Evaluate ``model`` on the exact UTC holdout ``[cutoff_iso, end_iso)``.

    Pre-cutoff ticks in ``df_secs`` (and reference/futures streams) are retained
    strictly as causal warm-up for lag/rolling features, while ticks at or after
    ``end_iso`` are discarded BEFORE aggregation so no post-holdout data enters
    features or labels.
    """
    import numpy as np
    import pandas as pd
    from app.highfreq.evaluation import (
        _to_1d_real_float_array,
        block_length_sensitivity,
        circular_block_bootstrap_mean_ci,
        compute_classification_metrics,
    )
    from app.highfreq.feature_pipeline import NEUTRAL_BAND_BPS, aggregate_to_minute
    from app.highfreq.temporal_splits import split_holdout_by_label_end, to_utc_timestamp
    from app.highfreq.trainer import (
        _make_supervised_for_feature_set,
        binom_test_p_greater_half,
    )

    started = time.monotonic()
    cutoff_ts = to_utc_timestamp(cutoff_iso, name="cutoff_iso")
    end_ts = to_utc_timestamp(end_iso, name="end_iso") if end_iso is not None else None
    if end_ts is not None and end_ts <= cutoff_ts:
        raise ValueError(
            f"end_iso ({end_ts.isoformat()}) must be strictly after "
            f"cutoff_iso ({cutoff_ts.isoformat()})"
        )

    bm = max(1, int(bar_minutes))
    nb = NEUTRAL_BAND_BPS if neutral_band_bps is None else float(neutral_band_bps)
    weights_str = str(weights_path) if weights_path is not None else ""
    weights_mtime_iso = (
        pd.Timestamp(weights_path.stat().st_mtime, unit="s", tz="UTC").isoformat()
        if weights_path is not None and weights_path.exists()
        else ""
    )

    # Hard upper bound BEFORE aggregation/features so future prices after end_ts
    # can never influence holdout features or target lookup.
    spot_bounded = _clip_seconds_before(df_secs, end_ts)
    ref_bounded = _clip_seconds_before(reference_df_secs, end_ts)
    fut_bounded = _clip_seconds_before(futures_df_secs, end_ts)

    if spot_bounded.empty:
        empty_X = pd.DataFrame()
        empty_meta = pd.DataFrame()
        return (
            HoldoutReport(
                symbol=symbol,
                evaluated_at=pd.Timestamp.now(tz="UTC").isoformat(),
                weights_path=weights_str,
                weights_mtime_iso=weights_mtime_iso,
                holdout_cutoff_iso=cutoff_ts.isoformat(),
                holdout_end_iso=end_ts.isoformat() if end_ts is not None else None,
                n_seconds_loaded=0,
                n_minutes_after_aggregation=0,
                n_minutes_after_neutral_drop=0,
                n_eligible=0,
                base_rate=float("nan"),
                dir_acc=float("nan"),
                dir_acc_ci_low=float("nan"),
                dir_acc_ci_high=float("nan"),
                dir_acc_p_value=float("nan"),
                log_loss=float("nan"),
                elapsed_seconds=time.monotonic() - started,
                bar_minutes=bm,
                horizon_min=int(horizon),
                feature_set=feature_set,
                n_warmup_bars=0,
                calibrated=calibrator is not None,
            ),
            empty_X,
            empty_meta,
        )

    spot_ts = pd.to_datetime(spot_bounded["ts"], utc=True)
    n_secs_holdout = int((spot_ts >= cutoff_ts).sum())

    bars = aggregate_to_minute(spot_bounded, bar_minutes=bm)
    if not bars.empty:
        bar_mins = pd.to_datetime(bars["minute"], utc=True)
        n_warmup_bars = int((bar_mins < cutoff_ts).sum())
        n_holdout_agg = int((bar_mins >= cutoff_ts).sum())
    else:
        n_warmup_bars = 0
        n_holdout_agg = 0

    X_full, y_full, meta_full = _make_supervised_for_feature_set(
        spot_bounded,
        feature_set=feature_set,
        bar_minutes=bm,
        horizon=int(horizon),
        neutral_band_bps=nb,
        reference_df_secs=ref_bounded,
        target_symbol=symbol,
        futures_df_secs=fut_bounded,
    )
    split = split_holdout_by_label_end(
        meta_full,
        cutoff=cutoff_ts,
        end=end_ts,
        bar_minutes=bm,
        horizon=int(horizon),
    )
    X_eval = X_full.loc[split.holdout_mask].reset_index(drop=True)
    y_eval = y_full.loc[split.holdout_mask].reset_index(drop=True)
    meta_eval = meta_full.loc[split.holdout_mask].reset_index(drop=True)
    n_eligible = int(len(X_eval))

    if n_eligible == 0:
        return (
            HoldoutReport(
                symbol=symbol,
                evaluated_at=pd.Timestamp.now(tz="UTC").isoformat(),
                weights_path=weights_str,
                weights_mtime_iso=weights_mtime_iso,
                holdout_cutoff_iso=cutoff_ts.isoformat(),
                holdout_end_iso=end_ts.isoformat() if end_ts is not None else None,
                n_seconds_loaded=n_secs_holdout,
                n_minutes_after_aggregation=n_holdout_agg,
                n_minutes_after_neutral_drop=0,
                n_eligible=0,
                base_rate=float("nan"),
                dir_acc=float("nan"),
                dir_acc_ci_low=float("nan"),
                dir_acc_ci_high=float("nan"),
                dir_acc_p_value=float("nan"),
                log_loss=float("nan"),
                elapsed_seconds=time.monotonic() - started,
                bar_minutes=bm,
                horizon_min=int(horizon),
                feature_set=feature_set,
                n_warmup_bars=n_warmup_bars,
                calibrated=calibrator is not None,
            ),
            X_eval,
            meta_eval,
        )

    proba = np.asarray(model.predict_proba(X_eval.to_numpy()))
    if proba.ndim == 2 and proba.shape[1] >= 2:
        p_up = _to_1d_real_float_array("model.predict_proba", proba[:, 1], allow_nan=True)
    elif proba.ndim == 1:
        p_up = _to_1d_real_float_array("model.predict_proba", proba, allow_nan=True)
    else:
        raise ValueError(f"model.predict_proba returned unsupported shape {proba.shape}")

    finite_raw = np.isfinite(p_up)
    if np.any(finite_raw & ((p_up < 0.0) | (p_up > 1.0))):
        raise ValueError("model.predict_proba returned probabilities outside [0.0, 1.0]")

    if calibrator is not None:
        from app.highfreq.calibration import apply_calibrator
        if finite_raw.all():
            p_up = _to_1d_real_float_array(
                "calibrator output", apply_calibrator(calibrator, p_up), allow_nan=True,
            )
        else:
            p_cal = np.full_like(p_up, np.nan)
            if finite_raw.any():
                p_cal[finite_raw] = _to_1d_real_float_array(
                    "calibrator output",
                    apply_calibrator(calibrator, p_up[finite_raw]),
                    allow_nan=True,
                )
            p_up = p_cal

    finite_p = np.isfinite(p_up)
    if np.any(finite_p & ((p_up < 0.0) | (p_up > 1.0))):
        raise ValueError("calibrated probabilities outside [0.0, 1.0]")

    y_pred = np.where(finite_p, (p_up >= 0.5).astype(np.int8), -1).astype(np.int8)
    y_true = y_eval.to_numpy().astype(np.int8)
    covered = (y_pred == 0) | (y_pred == 1)
    cls_metrics = compute_classification_metrics(y_true, p_up, y_pred=y_pred)
    correct_arr = (y_pred[covered] == y_true[covered]).astype(np.float64)
    n_covered = int(covered.sum())
    n_correct = int(correct_arr.sum()) if n_covered > 0 else 0
    ll = cls_metrics.log_loss if n_covered > 0 else float("nan")
    ci_res = circular_block_bootstrap_mean_ci(
        correct_arr, horizon=int(horizon),
    )
    sens_raw = block_length_sensitivity(
        correct_arr, block_lengths=(1, 5, 15, 60),
    )
    p_value = binom_test_p_greater_half(n_correct, n_covered)
    base_rate = cls_metrics.test_majority_oracle_rate

    report = HoldoutReport(
        symbol=symbol,
        evaluated_at=pd.Timestamp.now(tz="UTC").isoformat(),
        weights_path=weights_str,
        weights_mtime_iso=weights_mtime_iso,
        holdout_cutoff_iso=cutoff_ts.isoformat(),
        holdout_end_iso=end_ts.isoformat() if end_ts is not None else None,
        n_seconds_loaded=n_secs_holdout,
        n_minutes_after_aggregation=n_holdout_agg,
        n_minutes_after_neutral_drop=n_eligible,
        n_eligible=n_eligible,
        base_rate=base_rate,
        dir_acc=ci_res.point,
        dir_acc_ci_low=ci_res.ci_low,
        dir_acc_ci_high=ci_res.ci_high,
        dir_acc_p_value=p_value,
        log_loss=ll,
        elapsed_seconds=time.monotonic() - started,
        bar_minutes=bm,
        horizon_min=int(horizon),
        feature_set=feature_set,
        n_warmup_bars=n_warmup_bars,
        calibrated=calibrator is not None,
        dir_acc_ci_method=ci_res.method,
        dir_acc_bootstrap_block_length=ci_res.effective_block_length,
        dir_acc_effective_n=ci_res.effective_n,
        dir_acc_ci_sensitivity={str(k): v for k, v in sens_raw.items()},
        balanced_accuracy=cls_metrics.balanced_accuracy,
        brier_score=cls_metrics.brier_score,
        ece=cls_metrics.ece,
        test_majority_oracle_rate=cls_metrics.test_majority_oracle_rate,
    )
    return report, X_eval, meta_eval


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tools.eval_frozen_holdout",
                                description=__doc__)
    p.add_argument("--symbol", default="BTCUSDT", help="trading pair (default: BTCUSDT)")
    p.add_argument("--weights", default=None,
                   help="path to .cbm; default = weights/highfreq/<sym>_1m.cbm")
    p.add_argument("--report", default=None,
                   help="path to write JSON report; default = <weights>_holdout.json")
    p.add_argument("--cutoff", default=None,
                   help="explicit fixed UTC ISO-8601 holdout lower bound "
                        "(overrides metrics.json holdout_cutoff_iso)")
    p.add_argument("--end", default=None,
                   help="optional fixed UTC ISO-8601 holdout upper bound "
                        "(overrides metrics.json holdout_end_iso)")
    p.add_argument("--warmup-bars", type=int, default=60,
                   help="causal pre-cutoff bars to fetch for lag/rolling warm-up (default 60)")
    p.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "INFO"))
    args = p.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    symbol = args.symbol.upper()
    weights_path = (
        Path(args.weights) if args.weights
        else Path(f"weights/highfreq/{symbol.lower()}_1m.cbm")
    )
    if not weights_path.exists():
        logger.error("model weights not found: %s — has the trainer run yet?", weights_path)
        return 2

    metrics_path = weights_path.with_suffix("").with_name(weights_path.stem + "_metrics.json")

    # Refuse to run if the trainer was in bootstrap mode (no holdout
    # was reserved) — evaluating the model on the data it was trained
    # on would leak and produce a meaningless ~99 % dir_acc number,
    # which is much WORSE than no number at all (bootstrap regression
    # 2026-04-27).
    if _is_bootstrap_mode_run(metrics_path):
        logger.warning(
            "trainer is in bootstrap mode (frozen_holdout_days=0) — "
            "no honest holdout to evaluate against. Skipping eval. "
            "Once enough data accumulates, raise --frozen-holdout-days "
            "in the trainer's systemd ExecStart."
        )
        # Still write a stub report so the heartbeat fires + the UI
        # surfaces "bootstrap" rather than missing-data.
        report = HoldoutReport(
            symbol=symbol,
            evaluated_at=__import__("pandas").Timestamp.utcnow().isoformat(),
            weights_path=str(weights_path),
            weights_mtime_iso=__import__("pandas").Timestamp(
                weights_path.stat().st_mtime, unit="s", tz="UTC",
            ).isoformat(),
            holdout_cutoff_iso=None,
            n_seconds_loaded=0,
            n_minutes_after_aggregation=0,
            n_minutes_after_neutral_drop=0,
            n_eligible=0,
            base_rate=float("nan"),
            dir_acc=float("nan"),
            dir_acc_ci_low=float("nan"),
            dir_acc_ci_high=float("nan"),
            dir_acc_p_value=float("nan"),
            log_loss=float("nan"),
            elapsed_seconds=0.0,
        )
        report_path = (
            Path(args.report) if args.report
            else weights_path.with_suffix("").with_name(
                weights_path.stem + "_holdout.json"
            )
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report.to_json())
        try:
            from app.highfreq.cron_metrics import write_cron_success
            write_cron_success(
                "neucast_hf_holdout_eval_last_success_timestamp_seconds",
                file_stem=f"neucast_hf_holdout_{symbol.lower()}",
                labels={"symbol": symbol, "mode": "bootstrap_skip"},
            )
        except Exception:
            pass
        return 0

    metrics_json = _read_metrics_json(metrics_path)
    cli_cutoff = str(args.cutoff).strip() if args.cutoff else ""
    cutoff_iso = cli_cutoff or _read_holdout_cutoff_from_metrics(metrics_path)
    if cutoff_iso is None:
        logger.error(
            "metrics.json (%s) lacks holdout_cutoff_iso and --cutoff was not supplied; "
            "refusing to guess a fallback window that could overlap training data",
            metrics_path,
        )
        return 2

    from app.highfreq.temporal_splits import to_utc_timestamp

    cutoff_ts = to_utc_timestamp(cutoff_iso, name="cutoff")
    train_max_le_raw = metrics_json.get("train_max_label_end_iso")
    if train_max_le_raw is not None and str(train_max_le_raw).strip():
        train_max_le_ts = to_utc_timestamp(
            str(train_max_le_raw).strip(), name="train_max_label_end_iso",
        )
        if cutoff_ts < train_max_le_ts:
            logger.error(
                "refusing holdout evaluation: cutoff=%s is earlier than model's "
                "train_max_label_end_iso=%s (would evaluate on training data)",
                cutoff_ts.isoformat(), train_max_le_ts.isoformat(),
            )
            return 2

    end_iso = args.end or metrics_json.get("holdout_end_iso") or None
    bar_minutes = max(1, int(metrics_json.get("bar_minutes", 1)))
    horizon_min = max(1, int(metrics_json.get("horizon_min", 1)))
    neutral_band_bps = metrics_json.get("neutral_band_bps")
    feature_set_for_eval = str(metrics_json.get("feature_set", "microstructure"))
    logger.info(
        "evaluating holdout: cutoff=%s end=%s feature_set=%s bar_minutes=%d horizon=%d",
        cutoff_iso, end_iso, feature_set_for_eval, bar_minutes, horizon_min,
    )

    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        logger.error("DATABASE_URL is required")
        return 2

    import pandas as pd
    from catboost import CatBoostClassifier
    from app.highfreq.calibration import calibrator_path_for, load_calibrator
    from app.highfreq.trainer import load_seconds

    end_ts = to_utc_timestamp(end_iso, name="end") if end_iso is not None else None
    warmup_td = pd.Timedelta(minutes=max(1, int(args.warmup_bars)) * bar_minutes)
    fetch_start = cutoff_ts - warmup_td
    now_utc = pd.Timestamp.now(tz="UTC")
    since_hours = max(1.0, (now_utc - fetch_start).total_seconds() / 3600.0 + 1.0)

    df_secs = load_seconds(dsn, symbol=symbol, since_hours=since_hours)
    df_secs = df_secs.loc[pd.to_datetime(df_secs["ts"], utc=True) >= fetch_start].copy()

    ref_df_secs = None
    if feature_set_for_eval == "cross_asset" and symbol.upper() != "BTCUSDT":
        try:
            ref_df_secs = load_seconds(dsn, symbol="BTCUSDT", since_hours=since_hours)
            ref_df_secs = ref_df_secs.loc[
                pd.to_datetime(ref_df_secs["ts"], utc=True) >= fetch_start
            ].copy()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "failed to load BTC reference for cross_asset; zero-filling: %s", exc,
            )
            ref_df_secs = pd.DataFrame()

    futures_df_secs = None
    if feature_set_for_eval == "microstructure_v3":
        try:
            futures_df_secs = load_seconds(
                dsn, symbol=symbol, since_hours=since_hours, venue="futures",
            )
            futures_df_secs = futures_df_secs.loc[
                pd.to_datetime(futures_df_secs["ts"], utc=True) >= fetch_start
            ].copy()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "failed to load %s futures seconds for microstructure_v3; zero-filling: %s",
                symbol, exc,
            )
            futures_df_secs = None

    clf = CatBoostClassifier()
    clf.load_model(str(weights_path))
    cal = load_calibrator(calibrator_path_for(weights_path))

    report, _X_eval, _meta_eval = evaluate_holdout_seconds(
        df_secs,
        model=clf,
        symbol=symbol,
        cutoff_iso=cutoff_ts.isoformat(),
        end_iso=end_ts.isoformat() if end_ts is not None else None,
        bar_minutes=bar_minutes,
        horizon=horizon_min,
        neutral_band_bps=neutral_band_bps,
        feature_set=feature_set_for_eval,
        reference_df_secs=ref_df_secs,
        futures_df_secs=futures_df_secs,
        calibrator=cal,
        weights_path=weights_path,
    )
    if report.n_eligible > 0:
        logger.info(
            "HOLDOUT EVAL | symbol=%s | n=%d | dir_acc=%.4f [%.4f, %.4f] | "
            "p=%.4f | logloss=%.4f | base_rate=%.4f",
            symbol, report.n_eligible,
            report.dir_acc, report.dir_acc_ci_low, report.dir_acc_ci_high,
            report.dir_acc_p_value, report.log_loss, report.base_rate,
        )
    else:
        logger.warning("0 eligible bars in holdout window [%s, %s)", cutoff_iso, end_iso)

    report_path = (
        Path(args.report) if args.report
        else weights_path.with_suffix("").with_name(weights_path.stem + "_holdout.json")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.to_json())
    logger.info("holdout report written to %s", report_path)

    # Heartbeat for the cron-stale alert framework.
    try:
        from app.highfreq.cron_metrics import write_cron_success
        write_cron_success(
            "neucast_hf_holdout_eval_last_success_timestamp_seconds",
            file_stem=f"neucast_hf_holdout_{symbol.lower()}",
            labels={"symbol": symbol},
        )
    except Exception:
        # Heartbeat is best-effort.
        logger.warning("holdout heartbeat write failed", exc_info=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
