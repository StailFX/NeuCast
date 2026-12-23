"""Autocorrelation-aware statistical evaluation, causal baselines & ablations.

Addresses audit finding F15 (NC-008):

* **Circular block bootstrap (Politis & Romano 1992):** accounts for serial
  dependence and overlapping forecast horizons with equal marginal inclusion
  probability across all observations, paired block resampling for baseline
  lift, Bartlett lag-window effective sample size (``N_eff``), and explicit
  block-length sensitivity reporting.
* **Honest causal baselines vs descriptive oracle:** evaluates
  ``random_uniform``, strictly causal ``train_majority``,
  ``last_return_persistence``, and ``price_only_logistic`` on the **exact same
  purged walk-forward folds and timestamps** as candidate feature ablations,
  keeping ``test_majority_oracle_rate`` explicitly labelled as descriptive.
* **Zero cherry-picking:** preserves all null and negative variant results,
  reports abstentions/coverage, balanced accuracy, F1, log loss, Brier, ECE,
  temporal session/half regimes, and a reproducible SHA-256 data fingerprint.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from app.highfreq.calibration import compute_reliability_curve
from app.highfreq.feature_pipeline import FEATURE_COLUMNS
from app.highfreq.temporal_splits import (
    iter_purged_walk_forward_folds,
    resolve_label_end,
)

EVALUATION_PROTOCOL_VERSION: str = "2026-12-23.v1"

_BOOL_TYPES = (bool, np.bool_)
_MAX_VECTORIZED_ELEMENTS: int = 2_000_000

PRICE_ONLY_COLUMNS: tuple[str, ...] = (
    "microprice_return_bps",
    "microprice_high_low_bps",
    "hour_of_day",
    "minute_of_hour",
    "day_of_week",
    "hour_of_week",
)
OFI_ONLY_COLUMNS: tuple[str, ...] = (
    "ofi_sum",
    "ofi_mean",
    "ofi_std",
)
MICROSTRUCTURE_NO_OFI_COLUMNS: tuple[str, ...] = tuple(
    c for c in FEATURE_COLUMNS if c not in OFI_ONLY_COLUMNS
)
FULL_MICROSTRUCTURE_COLUMNS: tuple[str, ...] = tuple(FEATURE_COLUMNS)


# ────────────────────────────────────────────────────────────────────────────
# Validation helpers
# ────────────────────────────────────────────────────────────────────────────


def _check_positive_int(name: str, value: object) -> int:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _check_non_negative_int(name: str, value: object) -> int:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _check_alpha(alpha: object) -> float:
    if isinstance(alpha, _BOOL_TYPES):
        raise ValueError(f"alpha must be a float in (0, 1), got bool {alpha!r}")
    try:
        a = float(alpha)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}") from exc
    if not math.isfinite(a) or not (0.0 < a < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {a!r}")
    return a


def _to_1d_real_float_array(name: str, values: Any, *, allow_nan: bool = False) -> np.ndarray:
    arr_raw = np.asarray(values)
    if arr_raw.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {arr_raw.ndim}-D array")
    if np.iscomplexobj(arr_raw):
        raise ValueError(f"{name} must be real numeric, got complex array")
    if arr_raw.dtype == np.bool_:
        raise ValueError(f"{name} must be numeric, got boolean array")
    if arr_raw.dtype == object:
        for item in arr_raw:
            if isinstance(item, _BOOL_TYPES):
                raise ValueError(f"{name} must be numeric, got bool element {item!r}")
            if isinstance(item, complex):
                raise ValueError(f"{name} must be real numeric, got complex element {item!r}")
    try:
        arr = np.asarray(arr_raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if len(arr) > 0:
        if np.any(np.isinf(arr)):
            raise ValueError(f"{name} must not contain +/-inf values")
        if not allow_nan and not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite numeric values")
    return arr


def _to_finite_float_array(name: str, values: Any) -> np.ndarray:
    return _to_1d_real_float_array(name, values, allow_nan=False)


def _to_binary_int_array(name: str, values: Any) -> np.ndarray:
    arr = _to_finite_float_array(name, values)
    if len(arr) > 0 and not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError(f"{name} must contain only binary {{0, 1}} values")
    return arr.astype(np.int8)


def _scrub_json(obj: Any) -> Any:
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _scrub_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub_json(v) for v in obj]
    return obj


# ────────────────────────────────────────────────────────────────────────────
# Autocorrelation-aware circular block bootstrap & effective sample size
# ────────────────────────────────────────────────────────────────────────────


def recommended_block_length(n: int, *, horizon: int = 1) -> int:
    """Deterministic autocorrelation-aware block length for sample size ``n``.

    Uses ``max(horizon, round(n ** (1/3)))`` capped strictly below ``n``
    (for ``n > 1``) so circular block resampling never degenerates into a
    constant permutation of the full series.
    """
    n_val = _check_non_negative_int("n", n)
    h = _check_positive_int("horizon", horizon)
    if n_val <= 1:
        return 1
    cubic = max(1, int(round(n_val ** (1.0 / 3.0))))
    upper = max(1, n_val // 2)
    return max(1, min(upper, max(h, cubic)))


def effective_sample_size(
    values: Any,
    *,
    max_lag: int | None = None,
) -> float:
    """Bartlett lag-window autocorrelation-adjusted effective sample size.

    Computes ``N_eff = N / max(1, 1 + 2 * sum_{k=1..L} (1 - k/(L+1)) * rho_k)``
    clamped to ``[1.0, N]`` (returns ``0.0`` for empty input). Normalises
    residuals by max-abs scale so the estimate is invariant across tiny and
    huge floating-point magnitudes.
    """
    arr = _to_finite_float_array("values", values)
    n = len(arr)
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0

    centered = arr - float(arr.mean())
    scale = float(np.max(np.abs(centered)))
    if not math.isfinite(scale) or scale == 0.0:
        return float(n)

    z = centered / scale
    var = float(np.dot(z, z) / n)
    if not math.isfinite(var) or var <= 0.0:
        return float(n)

    if max_lag is None:
        lag_cap = min(n - 1, max(1, int(round(2.0 * (n ** (1.0 / 3.0))))))
    else:
        lag_cap = min(n - 1, _check_positive_int("max_lag", max_lag))

    gamma = 1.0
    for k in range(1, lag_cap + 1):
        rho_k = float(np.dot(z[:-k], z[k:]) / (n * var))
        weight = 1.0 - (k / float(lag_cap + 1))
        gamma += 2.0 * weight * rho_k

    neff = n / max(1.0, gamma)
    return float(max(1.0, min(float(n), neff)))


def _circular_block_resample_means(
    arr: np.ndarray,
    *,
    block_length: int,
    n_resamples: int,
    seed: int,
) -> np.ndarray:
    """Vectorized circular block bootstrap resample means (memory-bounded)."""
    n = len(arr)
    eff_bl = min(block_length, max(1, n - 1)) if n > 1 else 1
    n_blocks = (n + eff_bl - 1) // eff_bl
    rng = np.random.default_rng(seed)

    chunk = max(1, _MAX_VECTORIZED_ELEMENTS // max(1, n_blocks * eff_bl))
    out = np.empty(n_resamples, dtype=np.float64)
    offsets = np.arange(eff_bl, dtype=np.int64)
    pos = 0
    while pos < n_resamples:
        b = min(chunk, n_resamples - pos)
        starts = rng.integers(0, n, size=(b, n_blocks))
        idx = (starts[:, :, None] + offsets[None, None, :]) % n
        idx_2d = idx.reshape(b, n_blocks * eff_bl)[:, :n]
        out[pos:pos + b] = arr[idx_2d].mean(axis=1)
        pos += b
    return out


@dataclass(frozen=True)
class BlockBootstrapCI:
    """Autocorrelation-aware circular block-bootstrap confidence interval."""

    point: float
    ci_low: float
    ci_high: float
    se: float
    block_length: int
    effective_block_length: int
    n_samples: int
    effective_n: float
    n_resamples: int
    alpha: float
    method: str = "circular_block_bootstrap"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def circular_block_bootstrap_mean_ci(
    values: Any,
    *,
    block_length: int | None = None,
    horizon: int = 1,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> BlockBootstrapCI:
    """Compute a ``(1 - alpha)`` circular block-bootstrap CI for the mean."""
    arr = _to_finite_float_array("values", values)
    h = _check_positive_int("horizon", horizon)
    n_rep = _check_positive_int("n_resamples", n_resamples)
    a = _check_alpha(alpha)
    s = _check_non_negative_int("seed", seed)

    n = len(arr)
    if block_length is not None:
        req_bl = _check_positive_int("block_length", block_length)
    else:
        req_bl = recommended_block_length(n, horizon=h) if n > 0 else 1

    if n == 0:
        return BlockBootstrapCI(
            point=float("nan"),
            ci_low=float("nan"),
            ci_high=float("nan"),
            se=float("nan"),
            block_length=req_bl,
            effective_block_length=0,
            n_samples=0,
            effective_n=0.0,
            n_resamples=n_rep,
            alpha=a,
        )

    eff_bl = min(req_bl, max(1, n - 1)) if n > 1 else 1
    point = float(arr.mean())
    neff = effective_sample_size(arr)
    boot_means = _circular_block_resample_means(
        arr, block_length=eff_bl, n_resamples=n_rep, seed=s,
    )
    lo = float(np.quantile(boot_means, a / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - a / 2.0))
    se = float(boot_means.std(ddof=1)) if n_rep > 1 else 0.0
    return BlockBootstrapCI(
        point=point,
        ci_low=lo,
        ci_high=hi,
        se=se,
        block_length=req_bl,
        effective_block_length=eff_bl,
        n_samples=n,
        effective_n=neff,
        n_resamples=n_rep,
        alpha=a,
    )


@dataclass(frozen=True)
class PairedLiftCI:
    """Paired circular block-bootstrap CI for ``mean(scores_a - scores_b)``."""

    point_diff: float
    ci_low: float
    ci_high: float
    se: float
    p_value_one_sided: float
    block_length: int
    effective_block_length: int
    n_samples: int
    effective_n: float
    n_resamples: int
    alpha: float
    method: str = "paired_circular_block_bootstrap"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def paired_block_bootstrap_diff_ci(
    scores_a: Any,
    scores_b: Any,
    *,
    block_length: int | None = None,
    horizon: int = 1,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> PairedLiftCI:
    """Synchronous circular block bootstrap on paired differences ``a_t - b_t``.

    Preserves identical block indices across both series so shared market
    regime shocks cancel out. ``p_value_one_sided`` tests ``H0: E[a - b] <= 0``
    via the centered bootstrap null distribution with finite-sample ``+1``
    correction.
    """
    arr_a = _to_finite_float_array("scores_a", scores_a)
    arr_b = _to_finite_float_array("scores_b", scores_b)
    if len(arr_a) != len(arr_b):
        raise ValueError(
            f"scores_a ({len(arr_a)}) and scores_b ({len(arr_b)}) must have equal length"
        )
    h = _check_positive_int("horizon", horizon)
    n_rep = _check_positive_int("n_resamples", n_resamples)
    a = _check_alpha(alpha)
    s = _check_non_negative_int("seed", seed)

    n = len(arr_a)
    req_bl = (
        _check_positive_int("block_length", block_length)
        if block_length is not None
        else (recommended_block_length(n, horizon=h) if n > 0 else 1)
    )
    if n == 0:
        return PairedLiftCI(
            point_diff=float("nan"),
            ci_low=float("nan"),
            ci_high=float("nan"),
            se=float("nan"),
            p_value_one_sided=float("nan"),
            block_length=req_bl,
            effective_block_length=0,
            n_samples=0,
            effective_n=0.0,
            n_resamples=n_rep,
            alpha=a,
        )

    diffs = arr_a - arr_b
    eff_bl = min(req_bl, max(1, n - 1)) if n > 1 else 1
    point = float(diffs.mean())
    neff = effective_sample_size(diffs)

    if np.all(diffs == 0.0):
        return PairedLiftCI(
            point_diff=0.0,
            ci_low=0.0,
            ci_high=0.0,
            se=0.0,
            p_value_one_sided=1.0,
            block_length=req_bl,
            effective_block_length=eff_bl,
            n_samples=n,
            effective_n=neff,
            n_resamples=n_rep,
            alpha=a,
        )

    boot_diffs = _circular_block_resample_means(
        diffs, block_length=eff_bl, n_resamples=n_rep, seed=s,
    )
    lo = float(np.quantile(boot_diffs, a / 2.0))
    hi = float(np.quantile(boot_diffs, 1.0 - a / 2.0))
    se = float(boot_diffs.std(ddof=1)) if n_rep > 1 else 0.0
    centered_null = boot_diffs - point
    p_val = float((int(np.sum(centered_null >= point)) + 1) / float(n_rep + 1))

    return PairedLiftCI(
        point_diff=point,
        ci_low=lo,
        ci_high=hi,
        se=se,
        p_value_one_sided=p_val,
        block_length=req_bl,
        effective_block_length=eff_bl,
        n_samples=n,
        effective_n=neff,
        n_resamples=n_rep,
        alpha=a,
    )


def block_length_sensitivity(
    values: Any,
    *,
    block_lengths: tuple[int, ...] = (1, 5, 15, 60),
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[int, dict[str, float]]:
    """Report circular block-bootstrap CI across multiple block lengths."""
    if not block_lengths:
        raise ValueError("block_lengths must be non-empty")
    out: dict[int, dict[str, float]] = {}
    for bl in block_lengths:
        req = _check_positive_int("block_length", bl)
        ci = circular_block_bootstrap_mean_ci(
            values,
            block_length=req,
            n_resamples=n_resamples,
            seed=seed,
            alpha=alpha,
        )
        out[req] = {
            "point": ci.point,
            "ci_low": ci.ci_low,
            "ci_high": ci.ci_high,
            "width": float(ci.ci_high - ci.ci_low) if math.isfinite(ci.ci_high) else float("nan"),
            "se": ci.se,
            "effective_block_length": float(ci.effective_block_length),
        }
    return out


def paired_block_length_sensitivity(
    scores_a: Any,
    scores_b: Any,
    *,
    block_lengths: tuple[int, ...] = (1, 5, 15, 60),
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[int, dict[str, float]]:
    """Report paired circular block-bootstrap lift CI across multiple block lengths."""
    if not block_lengths:
        raise ValueError("block_lengths must be non-empty")
    out: dict[int, dict[str, float]] = {}
    for bl in block_lengths:
        req = _check_positive_int("block_length", bl)
        ci = paired_block_bootstrap_diff_ci(
            scores_a,
            scores_b,
            block_length=req,
            n_resamples=n_resamples,
            seed=seed,
            alpha=alpha,
        )
        out[req] = {
            "point_diff": ci.point_diff,
            "ci_low": ci.ci_low,
            "ci_high": ci.ci_high,
            "width": float(ci.ci_high - ci.ci_low) if math.isfinite(ci.ci_high) else float("nan"),
            "se": ci.se,
            "p_value_one_sided": ci.p_value_one_sided,
            "effective_block_length": float(ci.effective_block_length),
        }
    return out


# ────────────────────────────────────────────────────────────────────────────
# Classification, coverage, calibration & temporal regime metrics
# ────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ClassificationMetrics:
    """Comprehensive OOS classification, coverage, and calibration diagnostics."""

    n_total: int
    n_covered: int
    coverage_rate: float
    abstention_rate: float
    dir_acc: float
    balanced_accuracy: float
    f1_pos: float
    f1_macro: float
    log_loss: float
    brier_score: float
    ece: float
    test_majority_oracle_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_classification_metrics(
    y_true: Any,
    proba: Any,
    *,
    y_pred: Any | None = None,
    confidence_threshold: float = 0.5,
    n_bins: int = 10,
) -> ClassificationMetrics:
    """Compute directional/balanced accuracy, F1, log loss, Brier, ECE, coverage
    (including abstentions), and the explicitly labelled descriptive
    ``test_majority_oracle_rate``."""
    yt = _to_binary_int_array("y_true", y_true)
    n_total = len(yt)
    if isinstance(confidence_threshold, _BOOL_TYPES):
        raise ValueError("confidence_threshold must be numeric in [0.5, 1.0]")
    thr = float(confidence_threshold)
    if not math.isfinite(thr) or not (0.5 <= thr <= 1.0):
        raise ValueError(f"confidence_threshold must be in [0.5, 1.0], got {thr!r}")
    nb = _check_positive_int("n_bins", n_bins)

    p_arr = _to_1d_real_float_array("proba", proba, allow_nan=True)
    if len(p_arr) != n_total:
        raise ValueError(f"y_true ({n_total}) and proba ({len(p_arr)}) must have equal length")

    finite_p = np.isfinite(p_arr)
    if np.any(finite_p & ((p_arr < 0.0) | (p_arr > 1.0))):
        raise ValueError("finite proba values must lie in [0.0, 1.0]")

    if n_total == 0:
        return ClassificationMetrics(
            n_total=0,
            n_covered=0,
            coverage_rate=0.0,
            abstention_rate=0.0,
            dir_acc=float("nan"),
            balanced_accuracy=float("nan"),
            f1_pos=float("nan"),
            f1_macro=float("nan"),
            log_loss=float("nan"),
            brier_score=float("nan"),
            ece=float("nan"),
            test_majority_oracle_rate=float("nan"),
        )

    oracle_rate = float(max(float(yt.mean()), 1.0 - float(yt.mean())))

    if y_pred is not None:
        yp_raw = _to_1d_real_float_array("y_pred", y_pred, allow_nan=True)
        if len(yp_raw) != n_total:
            raise ValueError(f"y_pred ({len(yp_raw)}) must match y_true ({n_total})")
        finite_yp = np.isfinite(yp_raw)
        valid_vals = (yp_raw == -1.0) | (yp_raw == 0.0) | (yp_raw == 1.0)
        if np.any(finite_yp & ~valid_vals):
            raise ValueError("y_pred values must be in {-1, 0, 1} (or NaN for abstention)")
        covered = finite_yp & ((yp_raw == 0.0) | (yp_raw == 1.0))
        yp = np.where(covered, yp_raw, -1).astype(np.int8)
    else:
        if thr == 0.5:
            covered = finite_p
            yp = np.where(covered, (p_arr >= 0.5).astype(np.int8), -1).astype(np.int8)
        else:
            is_long = finite_p & (p_arr >= thr)
            is_short = finite_p & (p_arr <= 1.0 - thr)
            covered = is_long | is_short
            yp = np.where(is_long, 1, np.where(is_short, 0, -1)).astype(np.int8)

    n_covered = int(covered.sum())
    cov_rate = float(n_covered / n_total)
    abs_rate = float(1.0 - cov_rate)
    if n_covered == 0:
        return ClassificationMetrics(
            n_total=n_total,
            n_covered=0,
            coverage_rate=0.0,
            abstention_rate=1.0,
            dir_acc=float("nan"),
            balanced_accuracy=float("nan"),
            f1_pos=float("nan"),
            f1_macro=float("nan"),
            log_loss=float("nan"),
            brier_score=float("nan"),
            ece=float("nan"),
            test_majority_oracle_rate=oracle_rate,
        )

    yt_c = yt[covered]
    yp_c = yp[covered]
    p_c = p_arr[covered]

    dir_acc = float((yp_c == yt_c).mean())
    tp = int(((yt_c == 1) & (yp_c == 1)).sum())
    tn = int(((yt_c == 0) & (yp_c == 0)).sum())
    fp = int(((yt_c == 0) & (yp_c == 1)).sum())
    fn = int(((yt_c == 1) & (yp_c == 0)).sum())

    n_pos_true = tp + fn
    n_neg_true = tn + fp
    if n_pos_true > 0 and n_neg_true > 0:
        bal_acc = 0.5 * ((tp / float(n_pos_true)) + (tn / float(n_neg_true)))
    else:
        bal_acc = dir_acc

    denom_pos = 2 * tp + fp + fn
    f1_pos = (2.0 * tp / float(denom_pos)) if denom_pos > 0 else 0.0
    denom_neg = 2 * tn + fn + fp
    f1_neg = (2.0 * tn / float(denom_neg)) if denom_neg > 0 else 0.0
    present_f1s: list[float] = []
    if denom_pos > 0:
        present_f1s.append(f1_pos)
    if denom_neg > 0:
        present_f1s.append(f1_neg)
    f1_macro = float(np.mean(present_f1s)) if present_f1s else 0.0

    if np.all(np.isfinite(p_c)):
        eps = 1e-7
        p_clip = np.clip(p_c, eps, 1.0 - eps)
        ll = float(-np.mean(yt_c * np.log(p_clip) + (1 - yt_c) * np.log(1.0 - p_clip)))
        rc = compute_reliability_curve(p_c, yt_c, n_bins=nb)
        brier = float(rc.brier_score)
        ece = float(rc.ece)
    else:
        ll = float("nan")
        brier = float("nan")
        ece = float("nan")

    return ClassificationMetrics(
        n_total=n_total,
        n_covered=n_covered,
        coverage_rate=cov_rate,
        abstention_rate=abs_rate,
        dir_acc=dir_acc,
        balanced_accuracy=float(bal_acc),
        f1_pos=float(f1_pos),
        f1_macro=float(f1_macro),
        log_loss=ll,
        brier_score=brier,
        ece=ece,
        test_majority_oracle_rate=oracle_rate,
    )


def evaluate_by_time_regime(
    predictions: pd.DataFrame,
    *,
    block_length: int | None = None,
    horizon: int = 1,
    seed: int = 42,
    n_resamples: int = 500,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Break down OOS performance across UTC sessions, chronological halves,
    and per-symbol slices so regime concentration cannot be hidden."""
    required = {"minute", "y_true", "proba", "y_pred"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"predictions missing required columns: {sorted(missing)}")

    if predictions.empty:
        return {"utc_sessions": {}, "chronological_halves": {}, "per_symbol": {}}

    df = predictions.copy()
    df["_minute"] = pd.to_datetime(df["minute"], utc=True)
    if df["_minute"].isna().any():
        raise ValueError("predictions['minute'] contains invalid/NaT timestamps")
    df = df.sort_values("_minute", kind="mergesort").reset_index(drop=True)

    def _slice_summary(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n_samples": 0, "n_covered": 0, "coverage_rate": 0.0}
        yt = _to_binary_int_array("y_true", sub["y_true"].to_numpy())
        pr_raw = sub["proba"].to_numpy()
        yp_raw = sub["y_pred"].to_numpy()
        m = compute_classification_metrics(yt, pr_raw, y_pred=yp_raw)
        yp_f = _to_1d_real_float_array("y_pred", yp_raw, allow_nan=True)
        cov_mask = np.isfinite(yp_f) & ((yp_f == 0.0) | (yp_f == 1.0))
        correct = (yp_f[cov_mask].astype(np.int8) == yt[cov_mask]).astype(float)
        ci = circular_block_bootstrap_mean_ci(
            correct,
            block_length=block_length,
            horizon=horizon,
            n_resamples=n_resamples,
            seed=seed,
        )
        return {
            "n_samples": int(len(sub)),
            "n_covered": m.n_covered,
            "coverage_rate": m.coverage_rate,
            "dir_acc": m.dir_acc,
            "balanced_accuracy": m.balanced_accuracy,
            "log_loss": m.log_loss,
            "brier_score": m.brier_score,
            "ece": m.ece,
            "ci_low": ci.ci_low,
            "ci_high": ci.ci_high,
            "block_length": ci.effective_block_length,
            "effective_n": ci.effective_n,
        }

    hours = df["_minute"].dt.hour
    utc_sessions = {
        "asia_00_08": _slice_summary(df.loc[(hours >= 0) & (hours < 8)]),
        "europe_08_16": _slice_summary(df.loc[(hours >= 8) & (hours < 16)]),
        "us_16_24": _slice_summary(df.loc[hours >= 16]),
    }

    unique_mins = df["_minute"].drop_duplicates().to_numpy()
    if len(unique_mins) < 2:
        first_half_df = df
        second_half_df = df.iloc[0:0]
    else:
        split_ts = unique_mins[len(unique_mins) // 2]
        first_half_df = df.loc[df["_minute"] < split_ts]
        second_half_df = df.loc[df["_minute"] >= split_ts]
    chronological_halves = {
        "first_half": _slice_summary(first_half_df),
        "second_half": _slice_summary(second_half_df),
    }

    per_symbol: dict[str, dict[str, Any]] = {}
    if "symbol" in df.columns:
        for sym, grp in df.groupby("symbol", sort=True):
            per_symbol[str(sym)] = _slice_summary(grp)

    return {
        "utc_sessions": utc_sessions,
        "chronological_halves": chronological_halves,
        "per_symbol": per_symbol,
    }


# ────────────────────────────────────────────────────────────────────────────
# Honest causal baselines & feature-group ablation benchmark suite
# ────────────────────────────────────────────────────────────────────────────


_RESERVED_BASELINE_NAMES: frozenset[str] = frozenset({
    "random_uniform",
    "train_majority",
    "last_return_persistence",
    "price_only_logistic",
})


def default_ablation_groups(columns: list[str] | pd.Index) -> dict[str, list[str]]:
    """Return canonical ablation feature groups whose columns are present in ``X``."""
    from app.highfreq.feature_pipeline_cross_asset import (
        CROSS_ASSET_FEATURE_COLUMNS,
        LAGGED_FEATURE_COLUMNS,
    )
    from app.highfreq.feature_pipeline_microstructure_v2 import (
        MICROSTRUCTURE_V2_FEATURE_COLUMNS,
        TRADE_FLOW_FEATURE_COLUMNS,
    )
    from app.highfreq.feature_pipeline_microstructure_v3 import (
        FUTURES_BASIS_FEATURE_COLUMNS,
    )

    col_list = list(columns)
    col_set = set(col_list)
    candidates: dict[str, list[str]] = {
        "price_only": [c for c in PRICE_ONLY_COLUMNS if c in col_set],
        "ofi_only": [c for c in OFI_ONLY_COLUMNS if c in col_set],
        "microstructure_no_ofi": [c for c in MICROSTRUCTURE_NO_OFI_COLUMNS if c in col_set],
        "full_microstructure": [c for c in FULL_MICROSTRUCTURE_COLUMNS if c in col_set],
    }
    groups: dict[str, list[str]] = {}
    for name, cols in candidates.items():
        if name == "full_microstructure" and len(cols) != len(FULL_MICROSTRUCTURE_COLUMNS):
            continue
        if name == "microstructure_no_ofi" and len(cols) != len(MICROSTRUCTURE_NO_OFI_COLUMNS):
            continue
        if name == "ofi_only" and len(cols) != len(OFI_ONLY_COLUMNS):
            continue
        if cols:
            groups[name] = cols

    if "full_microstructure" in groups:
        if set(TRADE_FLOW_FEATURE_COLUMNS).issubset(col_set):
            groups["microstructure_v2"] = list(MICROSTRUCTURE_V2_FEATURE_COLUMNS)
        if set(LAGGED_FEATURE_COLUMNS).issubset(col_set):
            ca_cols = list(FULL_MICROSTRUCTURE_COLUMNS) + list(LAGGED_FEATURE_COLUMNS)
            if set(CROSS_ASSET_FEATURE_COLUMNS).issubset(col_set):
                ca_cols += list(CROSS_ASSET_FEATURE_COLUMNS)
            groups["cross_asset"] = ca_cols
        if set(FUTURES_BASIS_FEATURE_COLUMNS).issubset(col_set):
            groups["microstructure_v3"] = (
                list(FULL_MICROSTRUCTURE_COLUMNS) + list(FUTURES_BASIS_FEATURE_COLUMNS)
            )
        if frozenset(col_set) not in {frozenset(v) for v in groups.values()}:
            groups["full_extended"] = col_list

    return groups


def _default_catboost_factory(cfg: Any) -> Any:
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=cfg.catboost_iterations,
        depth=cfg.catboost_depth,
        learning_rate=cfg.catboost_learning_rate,
        loss_function="Logloss",
        thread_count=cfg.catboost_thread_count,
        random_seed=cfg.random_seed,
        verbose=False,
        allow_writing_files=False,
    )


def _hash_length_prefixed(hasher: Any, tag: bytes, payload: bytes) -> None:
    hasher.update(len(tag).to_bytes(4, "big"))
    hasher.update(tag)
    hasher.update(len(payload).to_bytes(8, "big"))
    hasher.update(payload)


def _extract_feature_matrix(
    X: pd.DataFrame,
    cols: list[str],
    *,
    context: str,
) -> np.ndarray:
    """Extract a validated 2-D finite real float64 feature matrix."""
    sub = X[cols]
    out_cols: list[np.ndarray] = []
    for col in cols:
        s = sub[col]
        arr = _to_1d_real_float_array(f"{context}[{col!r}]", s.to_numpy(), allow_nan=False)
        out_cols.append(arr)
    if not out_cols:
        return np.empty((len(X), 0), dtype=np.float64)
    return np.column_stack(out_cols)


def _compute_data_fingerprint(
    minutes: pd.Series,
    label_ends: pd.Series,
    y: pd.Series,
    X: pd.DataFrame,
    *,
    symbol: pd.Series | None = None,
) -> str:
    h = hashlib.sha256()
    mins = pd.to_datetime(minutes, utc=True).dt.as_unit("ns").astype("int64").to_numpy()
    _hash_length_prefixed(h, b"minutes", mins.tobytes())
    les = pd.to_datetime(label_ends, utc=True).dt.as_unit("ns").astype("int64").to_numpy()
    _hash_length_prefixed(h, b"label_ends", les.tobytes())
    _hash_length_prefixed(h, b"y", np.asarray(y, dtype=np.int8).tobytes())

    if symbol is not None:
        sym_parts = []
        for s_val in symbol:
            b = str(s_val).encode("utf-8")
            sym_parts.append(len(b).to_bytes(4, "big") + b)
        _hash_length_prefixed(h, b"symbol", b"".join(sym_parts))
    else:
        _hash_length_prefixed(h, b"symbol", b"<none>")

    _hash_length_prefixed(h, b"x_shape", f"{len(X)}x{len(X.columns)}".encode("ascii"))
    for col in X.columns:
        b = str(col).encode("utf-8")
        _hash_length_prefixed(h, b"col_name", b)
        col_arr = X[col].to_numpy()
        try:
            col_bytes = np.ascontiguousarray(col_arr, dtype=np.float64).tobytes()
        except (TypeError, ValueError):
            col_bytes = b"".join(
                len(str(v).encode("utf-8")).to_bytes(4, "big") + str(v).encode("utf-8")
                for v in col_arr
            )
        _hash_length_prefixed(h, b"col_vals", col_bytes)
    return h.hexdigest()


def _fit_estimator(
    estimator: Any,
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> Any:
    """Fit an estimator or sklearn Pipeline with sample weights when supported."""
    if sample_weight is None:
        estimator.fit(X_arr, y_arr)
        return estimator

    steps = getattr(estimator, "steps", None)
    if isinstance(steps, list) and len(steps) > 0:
        final_step_name = steps[-1][0]
        try:
            estimator.fit(X_arr, y_arr, **{f"{final_step_name}__sample_weight": sample_weight})
            return estimator
        except (TypeError, ValueError):
            estimator.fit(X_arr, y_arr)
            return estimator

    try:
        estimator.fit(X_arr, y_arr, sample_weight=sample_weight)
    except TypeError:
        estimator.fit(X_arr, y_arr)
    return estimator


@dataclass(frozen=True)
class BenchmarkVariantResult:
    """OOS evaluation summary for one baseline or feature-group ablation."""

    name: str
    kind: str  # "baseline" | "ablation"
    feature_columns: list[str]
    metrics: ClassificationMetrics
    dir_acc_ci: BlockBootstrapCI
    block_sensitivity: dict[int, dict[str, float]]
    paired_vs_train_majority: PairedLiftCI | None
    paired_vs_price_only: PairedLiftCI | None
    regime_breakdown: dict[str, dict[str, dict[str, Any]]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "feature_columns": list(self.feature_columns),
            "metrics": self.metrics.to_dict(),
            "dir_acc_ci": self.dir_acc_ci.to_dict(),
            "block_sensitivity": {str(k): v for k, v in self.block_sensitivity.items()},
            "paired_vs_train_majority": (
                self.paired_vs_train_majority.to_dict()
                if self.paired_vs_train_majority is not None
                else None
            ),
            "paired_vs_price_only": (
                self.paired_vs_price_only.to_dict()
                if self.paired_vs_price_only is not None
                else None
            ),
            "regime_breakdown": self.regime_breakdown,
        }


@dataclass
class BenchmarkReport:
    """Complete, zero-cherry-picking benchmark & ablation report on identical splits."""

    protocol_version: str
    data_fingerprint: str
    seed: int
    bar_minutes: int
    horizon: int
    n_folds: int
    n_oos_samples: int
    primary_block_length: int
    block_lengths: list[int]
    all_variants_identical_timestamps: bool
    preserves_negative_results: bool
    n_negative_or_null_variants: int
    marginal_ofi_lift: PairedLiftCI | None
    variants: dict[str, BenchmarkVariantResult] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "data_fingerprint": self.data_fingerprint,
            "seed": self.seed,
            "bar_minutes": self.bar_minutes,
            "horizon": self.horizon,
            "n_folds": self.n_folds,
            "n_oos_samples": self.n_oos_samples,
            "primary_block_length": self.primary_block_length,
            "block_lengths": list(self.block_lengths),
            "all_variants_identical_timestamps": self.all_variants_identical_timestamps,
            "preserves_negative_results": self.preserves_negative_results,
            "n_negative_or_null_variants": self.n_negative_or_null_variants,
            "marginal_ofi_lift": (
                self.marginal_ofi_lift.to_dict() if self.marginal_ofi_lift is not None else None
            ),
            "variants": {k: v.to_dict() for k, v in self.variants.items()},
        }

    def to_json(self) -> str:
        return json.dumps(_scrub_json(self.to_dict()), indent=2, allow_nan=False, default=str)


def _predict_proba_pos(estimator: Any, X_arr: np.ndarray) -> np.ndarray:
    raw = np.asarray(estimator.predict_proba(X_arr))
    if raw.ndim == 2 and raw.shape[1] >= 2:
        p = _to_1d_real_float_array("predict_proba", raw[:, 1], allow_nan=True)
    elif raw.ndim == 1:
        p = _to_1d_real_float_array("predict_proba", raw, allow_nan=True)
    else:
        raise ValueError(f"predict_proba returned unsupported shape {raw.shape}")
    finite_p = np.isfinite(p)
    if np.any(finite_p & ((p < 0.0) | (p > 1.0))):
        raise ValueError("predict_proba returned finite probabilities outside [0.0, 1.0]")
    return p


def _proba_to_predictions(proba: np.ndarray) -> np.ndarray:
    """Convert probabilities to {0, 1} predictions, mapping NaN to abstention (-1)."""
    finite_p = np.isfinite(proba)
    return np.where(finite_p, (proba >= 0.5).astype(np.int8), -1).astype(np.int8)


def run_benchmark_suite(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    *,
    config: Any | None = None,
    ablation_groups: dict[str, list[str]] | None = None,
    model_factory: Callable[[Any], Any] | None = None,
    block_lengths: tuple[int, ...] = (1, 5, 15, 60),
    primary_block_length: int | None = None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
) -> BenchmarkReport:
    """Evaluate causal baselines and feature-group ablations on identical purged
    walk-forward folds and timestamps. Never drops negative or null variants."""
    from app.highfreq.trainer import WalkForwardConfig, _exponential_sample_weights

    cfg = config or WalkForwardConfig()
    if len(X) != len(y) or len(X) != len(meta):
        raise ValueError(
            f"X ({len(X)}), y ({len(y)}), and meta ({len(meta)}) must have equal length"
        )
    if "minute" not in meta.columns:
        raise ValueError("meta must contain 'minute' column")

    bm = _check_positive_int("bar_minutes", cfg.bar_minutes)
    horizon = _check_positive_int("horizon", cfg.horizon)
    n_rep = _check_positive_int("n_resamples", n_resamples)
    a = _check_alpha(alpha)
    bl_tuple = tuple(_check_positive_int("block_length", b) for b in block_lengths)
    if not bl_tuple:
        raise ValueError("block_lengths must be non-empty")

    X_reset = X.reset_index(drop=True)
    if X_reset.columns.duplicated().any():
        dups = list(X_reset.columns[X_reset.columns.duplicated()].unique())
        raise ValueError(f"X contains duplicate column names: {dups}")
    y_reset = pd.Series(_to_binary_int_array("y", y.to_numpy()), name="y")
    meta_reset = meta.reset_index(drop=True)
    minutes = pd.to_datetime(meta_reset["minute"], utc=True)
    if minutes.isna().any():
        raise ValueError("meta['minute'] contains invalid/NaT timestamps")
    label_ends = resolve_label_end(meta_reset, bar_minutes=bm, horizon=horizon)
    seed_int = _check_non_negative_int("random_seed", cfg.random_seed)
    sym_series = meta_reset["symbol"] if "symbol" in meta_reset.columns else None
    fingerprint = _compute_data_fingerprint(
        minutes, label_ends, y_reset, X_reset, symbol=sym_series,
    )

    initial_train_bars = max(cfg.min_train_samples, cfg.initial_train_minutes // bm)
    test_fold_bars = max(1, cfg.test_fold_minutes // bm)
    step_bars = max(1, cfg.step_minutes // bm)
    if step_bars < test_fold_bars:
        raise ValueError(
            f"overlapping test folds not allowed in benchmark suite "
            f"(step_bars={step_bars} < test_fold_bars={test_fold_bars})"
        )

    raw_folds = list(
        iter_purged_walk_forward_folds(
            meta_reset,
            initial_train_bars=initial_train_bars,
            test_fold_bars=test_fold_bars,
            step_bars=step_bars,
            min_train_samples=cfg.min_train_samples,
            bar_minutes=bm,
            horizon=horizon,
            embargo_bars=cfg.embargo_bars,
            purge_bars=cfg.purge_bars,
        )
    )
    valid_folds = [pf for pf in raw_folds if y_reset.iloc[pf.train_idx].nunique() >= 2]

    groups = (
        dict(ablation_groups)
        if ablation_groups is not None
        else default_ablation_groups(X_reset.columns)
    )
    for gname, cols in groups.items():
        if gname in _RESERVED_BASELINE_NAMES:
            raise ValueError(
                f"ablation group name {gname!r} conflicts with reserved baseline name"
            )
        if isinstance(cols, (str, bytes)) or not isinstance(cols, (list, tuple)):
            raise ValueError(f"ablation group {gname!r} columns must be a list/tuple of names")
        if not cols:
            raise ValueError(f"ablation group {gname!r} has no columns")
        if len(set(cols)) != len(cols):
            raise ValueError(f"ablation group {gname!r} contains duplicate columns")
        missing_cols = [c for c in cols if c not in X_reset.columns]
        if missing_cols:
            raise ValueError(f"ablation group {gname!r} missing columns: {missing_cols}")

    if not valid_folds:
        req_bl = (
            _check_positive_int("primary_block_length", primary_block_length)
            if primary_block_length is not None
            else 1
        )
        return BenchmarkReport(
            protocol_version=EVALUATION_PROTOCOL_VERSION,
            data_fingerprint=fingerprint,
            seed=seed_int,
            bar_minutes=bm,
            horizon=horizon,
            n_folds=0,
            n_oos_samples=0,
            primary_block_length=req_bl,
            block_lengths=list(bl_tuple),
            all_variants_identical_timestamps=True,
            preserves_negative_results=True,
            n_negative_or_null_variants=0,
            marginal_ofi_lift=None,
            variants={},
        )

    factory = model_factory or _default_catboost_factory

    # Build canonical OOS timestamp index across all valid purged folds.
    oos_indices = np.concatenate([pf.test_idx for pf in valid_folds])
    if len(np.unique(oos_indices)) != len(oos_indices):
        raise ValueError("walk-forward test folds produced overlapping OOS indices")
    oos_fold_ids = np.concatenate([
        np.full(len(pf.test_idx), f_idx, dtype=np.int64)
        for f_idx, pf in enumerate(valid_folds)
    ])
    oos_minutes = minutes.iloc[oos_indices].reset_index(drop=True)
    oos_label_ends = label_ends.iloc[oos_indices].reset_index(drop=True)
    oos_y_true = y_reset.iloc[oos_indices].to_numpy(dtype=np.int8)
    oos_symbols = (
        meta_reset["symbol"].iloc[oos_indices].reset_index(drop=True)
        if "symbol" in meta_reset.columns
        else None
    )
    n_oos = int(len(oos_indices))

    # Determine causal backward-return column for last_return_persistence.
    ret_col: str | None = None
    for cand in ("microprice_return_bps", "ret_1bar_bps"):
        if cand in X_reset.columns:
            ret_col = cand
            break
    price_cols = [c for c in PRICE_ONLY_COLUMNS if c in X_reset.columns]

    # Collect per-variant (kind, columns, proba, y_pred, eval_timestamps) strictly
    # on the EXACT SAME valid_folds.
    raw_preds: dict[str, tuple[str, list[str], np.ndarray, np.ndarray, pd.Series]] = {}

    # 1. random_uniform baseline
    rng_rand = np.random.default_rng(seed_int)
    rand_y = rng_rand.integers(0, 2, size=n_oos).astype(np.int8)
    raw_preds["random_uniform"] = (
        "baseline",
        [],
        np.full(n_oos, 0.5, dtype=float),
        rand_y,
        oos_minutes,
    )

    # 2. Causal train_majority baseline (STRICTLY y_tr only, zero peeking at y_te!)
    tm_proba = np.empty(n_oos, dtype=float)
    tm_pred = np.empty(n_oos, dtype=np.int8)
    offset = 0
    for pf in valid_folds:
        y_tr_f = y_reset.iloc[pf.train_idx].to_numpy(dtype=np.int8)
        m_len = len(pf.test_idx)
        p_pos = float(y_tr_f.mean())
        tm_proba[offset:offset + m_len] = p_pos
        tm_pred[offset:offset + m_len] = 1 if p_pos >= 0.5 else 0
        offset += m_len
    raw_preds["train_majority"] = ("baseline", [], tm_proba, tm_pred, oos_minutes)

    # 3. Causal last_return_persistence baseline
    if ret_col is not None:
        lr_proba = np.empty(n_oos, dtype=float)
        lr_pred = np.empty(n_oos, dtype=np.int8)
        ret_vals = _to_1d_real_float_array(
            f"last_return_persistence[{ret_col!r}]",
            X_reset[ret_col].to_numpy(),
            allow_nan=False,
        )
        offset = 0
        for pf in valid_folds:
            m_len = len(pf.test_idx)
            y_tr_f = y_reset.iloc[pf.train_idx].to_numpy(dtype=np.int8)
            r_tr = ret_vals[pf.train_idx]
            r_te = ret_vals[pf.test_idx]
            hits_tr = int(((r_tr >= 0.0).astype(np.int8) == y_tr_f).sum())
            p_persist = (hits_tr + 1.0) / float(len(y_tr_f) + 2.0)
            y_hat_te = (r_te >= 0.0).astype(np.int8)
            lr_pred[offset:offset + m_len] = y_hat_te
            lr_proba[offset:offset + m_len] = np.where(
                y_hat_te == 1, max(0.5, p_persist), min(0.5, 1.0 - p_persist),
            )
            offset += m_len
        raw_preds["last_return_persistence"] = (
            "baseline", [ret_col], lr_proba, lr_pred, oos_minutes,
        )

    # 4. Causal price_only_logistic baseline
    if price_cols:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        pl_proba = np.empty(n_oos, dtype=float)
        pl_pred = np.empty(n_oos, dtype=np.int8)
        X_price = _extract_feature_matrix(
            X_reset, price_cols, context="price_only_logistic",
        )
        offset = 0
        for pf in valid_folds:
            m_len = len(pf.test_idx)
            y_tr_f = y_reset.iloc[pf.train_idx].to_numpy(dtype=np.int8)
            sw = _exponential_sample_weights(
                n=len(pf.train_idx), half_life=cfg.sample_weight_half_life_bars,
            )
            est = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=500, random_state=seed_int),
            )
            _fit_estimator(est, X_price[pf.train_idx], y_tr_f, sample_weight=sw)
            p_te = _predict_proba_pos(est, X_price[pf.test_idx])
            pl_proba[offset:offset + m_len] = p_te
            pl_pred[offset:offset + m_len] = _proba_to_predictions(p_te)
            offset += m_len
        raw_preds["price_only_logistic"] = (
            "baseline", list(price_cols), pl_proba, pl_pred, oos_minutes,
        )

    # 5. Feature-group ablations fitted on identical purged folds (cold-start)
    for gname, cols in groups.items():
        g_proba = np.empty(n_oos, dtype=float)
        g_pred = np.empty(n_oos, dtype=np.int8)
        X_sub = _extract_feature_matrix(
            X_reset, list(cols), context=f"ablation[{gname}]",
        )
        offset = 0
        for pf in valid_folds:
            m_len = len(pf.test_idx)
            y_tr_f = y_reset.iloc[pf.train_idx].to_numpy(dtype=np.int8)
            clf = factory(cfg)
            sw = _exponential_sample_weights(
                n=len(pf.train_idx), half_life=cfg.sample_weight_half_life_bars,
            )
            _fit_estimator(clf, X_sub[pf.train_idx], y_tr_f, sample_weight=sw)
            p_te = _predict_proba_pos(clf, X_sub[pf.test_idx])
            g_proba[offset:offset + m_len] = p_te
            g_pred[offset:offset + m_len] = _proba_to_predictions(p_te)
            offset += m_len
        raw_preds[gname] = ("ablation", list(cols), g_proba, g_pred, oos_minutes)

    # Verify strict timestamp parity across every single evaluated variant.
    identical_ts = all(v[4].equals(oos_minutes) for v in raw_preds.values())
    if not identical_ts:  # pragma: no cover — defensive invariant guard
        raise RuntimeError("benchmark variants diverged in evaluation timestamps")

    eff_primary_bl = (
        _check_positive_int("primary_block_length", primary_block_length)
        if primary_block_length is not None
        else recommended_block_length(n_oos, horizon=horizon)
    )

    covered_by_variant: dict[str, np.ndarray] = {
        name: (y_hat == 0) | (y_hat == 1)
        for name, (_, _, _, y_hat, _) in raw_preds.items()
    }
    correct_by_variant: dict[str, np.ndarray] = {
        name: (y_hat == oos_y_true).astype(float)
        for name, (_, _, _, y_hat, _) in raw_preds.items()
    }
    tm_cov = covered_by_variant["train_majority"]
    tm_correct = correct_by_variant["train_majority"]
    po_cov = covered_by_variant.get("price_only_logistic")
    po_correct = correct_by_variant.get("price_only_logistic")

    variants: dict[str, BenchmarkVariantResult] = {}
    n_neg_or_null = 0
    for name, (kind, cols, p_arr, y_hat, ts_s) in raw_preds.items():
        metrics = compute_classification_metrics(oos_y_true, p_arr, y_pred=y_hat)
        cov = covered_by_variant[name]
        corr_cov = correct_by_variant[name][cov]
        ci = circular_block_bootstrap_mean_ci(
            corr_cov,
            block_length=eff_primary_bl,
            horizon=horizon,
            n_resamples=n_rep,
            seed=seed_int,
            alpha=a,
        )
        sens = block_length_sensitivity(
            corr_cov,
            block_lengths=bl_tuple,
            n_resamples=n_rep,
            seed=seed_int,
            alpha=a,
        )
        if name != "train_majority":
            joint_tm = cov & tm_cov
            paired_tm = paired_block_bootstrap_diff_ci(
                correct_by_variant[name][joint_tm],
                tm_correct[joint_tm],
                block_length=eff_primary_bl,
                horizon=horizon,
                n_resamples=n_rep,
                seed=seed_int,
                alpha=a,
            )
        else:
            paired_tm = None

        if po_correct is not None and po_cov is not None and name != "price_only_logistic":
            joint_po = cov & po_cov
            paired_po = paired_block_bootstrap_diff_ci(
                correct_by_variant[name][joint_po],
                po_correct[joint_po],
                block_length=eff_primary_bl,
                horizon=horizon,
                n_resamples=n_rep,
                seed=seed_int,
                alpha=a,
            )
        else:
            paired_po = None

        pred_df = pd.DataFrame({
            "minute": ts_s,
            "label_end": oos_label_ends,
            "y_true": oos_y_true,
            "proba": p_arr,
            "y_pred": y_hat,
            "fold_idx": oos_fold_ids,
        })
        if oos_symbols is not None:
            pred_df["symbol"] = oos_symbols
        regimes = evaluate_by_time_regime(
            pred_df,
            block_length=eff_primary_bl,
            horizon=horizon,
            seed=seed_int,
            n_resamples=min(n_rep, 500),
        )
        is_neg_or_null = (
            not math.isfinite(metrics.dir_acc)
            or not math.isfinite(ci.ci_low)
            or ci.ci_low <= 0.5
            or (
                paired_tm is not None
                and (not math.isfinite(paired_tm.ci_low) or paired_tm.ci_low <= 0.0)
            )
        )
        if is_neg_or_null:
            n_neg_or_null += 1

        variants[name] = BenchmarkVariantResult(
            name=name,
            kind=kind,
            feature_columns=cols,
            metrics=metrics,
            dir_acc_ci=ci,
            block_sensitivity=sens,
            paired_vs_train_majority=paired_tm,
            paired_vs_price_only=paired_po,
            regime_breakdown=regimes,
        )

    marginal_ofi: PairedLiftCI | None = None
    if "full_microstructure" in correct_by_variant and "microstructure_no_ofi" in correct_by_variant:
        joint_ofi = (
            covered_by_variant["full_microstructure"]
            & covered_by_variant["microstructure_no_ofi"]
        )
        marginal_ofi = paired_block_bootstrap_diff_ci(
            correct_by_variant["full_microstructure"][joint_ofi],
            correct_by_variant["microstructure_no_ofi"][joint_ofi],
            block_length=eff_primary_bl,
            horizon=horizon,
            n_resamples=n_rep,
            seed=seed_int,
            alpha=a,
        )

    return BenchmarkReport(
        protocol_version=EVALUATION_PROTOCOL_VERSION,
        data_fingerprint=fingerprint,
        seed=seed_int,
        bar_minutes=bm,
        horizon=horizon,
        n_folds=len(valid_folds),
        n_oos_samples=n_oos,
        primary_block_length=eff_primary_bl,
        block_lengths=list(bl_tuple),
        all_variants_identical_timestamps=identical_ts,
        preserves_negative_results=True,
        n_negative_or_null_variants=n_neg_or_null,
        marginal_ofi_lift=marginal_ofi,
        variants=variants,
    )
