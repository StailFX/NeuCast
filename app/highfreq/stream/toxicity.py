"""Causal toxicity gate for closed Rust rings, independent of pandas."""
from operator import itemgetter
from typing import Any

import numpy as np


def _scores(series: np.ndarray) -> np.ndarray:
    """Match rolling(60, min_periods=10) mean and sample deviation.

    A fresh sum over the last window can flip a strict quantile comparison.
    Keep independent insertion/eviction errors for Kahan and Welford updates.
    """
    values = series.tolist()
    means = np.empty(len(values))
    variances = np.empty(len(values))
    total = mean = ss = 0.0
    sum_error = [0.0, 0.0]
    mean_error = [0.0, 0.0]

    def update(x: float, n: int, removing: bool) -> None:
        nonlocal total, mean, ss
        sign = -1 if removing else 1
        y = sign * x - sum_error[removing]
        new_total = total + y
        sum_error[removing] = (new_total - total) - y
        total = new_total

        previous = mean - mean_error[removing]
        y = x - mean_error[removing]
        delta = y - mean
        mean_error[removing] = (delta + mean) - y
        mean += sign * delta / n
        ss += sign * (x - previous) * (x - mean)

    run = 0
    for i, x in enumerate(values):
        n = min(i + 1, 60)
        if i >= 60:
            update(values[i - 60], 59, True)
        update(x, n, False)
        run = run + 1 if i and x == values[i - 1] else 1
        means[i] = x if run >= n else total / n
        variances[i] = 0.0 if run >= n else ss / (n - 1)
    return (series[9:] - means[9:]) / np.sqrt(np.maximum(variances[9:], 1e-12))


_TOX_INPUTS = itemgetter("ofi_sum", "spread_bps_mean", "microprice_high", "microprice_low", "microprice_close")


def live_toxicity(rows: list[dict[str, Any]], last: int, step: int) -> bool | None:
    """Check Rust's ordered ring and evaluate the last causal toxicity flag."""
    if not isinstance(rows, list) or len(rows) < 61:
        return None
    try:
        for i, row in enumerate(reversed(rows[-61:])):
            if (type(row["bucket_sec"]) is not int or row["bucket_sec"] != last - i * step
                    or type(row["n_sec"]) is not int or row["n_sec"] < step * 0.8):
                return None
        data = np.asarray(list(map(_TOX_INPUTS, rows)))
        if data.dtype.kind not in "iuf" or data.ndim != 2 or not np.isfinite(data).all():
            return None
    except (TypeError, KeyError, ValueError, OverflowError):
        return None
    ofi, spread, high, low, close = data.astype(float, copy=False).T
    values = np.stack((np.abs(ofi), np.maximum(spread, 0.1), (high - low) / np.maximum(close, 1e-8) * 1e4))

    tox = _scores(values[0]) + _scores(values[1]) + _scores(values[2])
    # At least 61 bars passed validation, providing >15 prior scores.
    return bool(tox[-1] > np.quantile(tox[:-1], 0.82))
