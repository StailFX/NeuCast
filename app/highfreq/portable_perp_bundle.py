"""Portable Pickle-Free Intraday Perpetual Futures ML Bundle (15m & 1h Horizons).

Designed specifically to capture BOTH intraday perpetual regimes on Binance USDM:
  1. Short-horizon overextension & taker-exhaustion mean-reversion (1-4 bars)
  2. Volatility-expansion, funding/basis & cross-asset BTC/ETH lead-lag trends

Trains offline on MacBook across multi-year Binance USDM Perpetual klines
(with exact ``taker_buy_base``, ``qvol``, ``n_trades``, 8h/4h ``funding_rate``,
and optional ``spot_close`` basis) and serializes pickle-free ``model.cbm +
bundle.json + manifest.json`` with SHA-256 integrity verification and zero
idle RAM footprint on the serving VPS.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter

PERP_INTRADAY_FEATURES: list[str] = [
    "ret_1", "ret_2", "ret_3", "ret_6", "ret_12", "ret_24", "ret_48",
    "zret_1", "zret_lag1", "zret_2", "zret_4", "zret_12", "zret_24",
    "rv_6", "rv_24", "rv_72", "vol_ratio_6_48",
    "bb_z20", "rsi_14", "ema8_24_diff", "ema24_72_diff",
    "hl_range", "close_loc_in_bar", "upper_wick_frac", "lower_wick_frac",
    "taker_imb_1", "taker_imb_ema4", "taker_imb_ema12", "taker_accel",
    "signed_qvol_z24", "px_vs_taker_div4", "qvol_z24", "trades_z24",
    "funding_last", "funding_ema24h", "funding_z3d",
    "basis_bps", "basis_chg4", "basis_z24",
    "btc_zret_1", "btc_zret_4", "eth_zret_1", "mkt_ret_1",
    "btc_taker_imb_1", "eth_taker_imb_1", "mkt_taker_imb_1",
    "resid_ret_1", "resid_ret_6",
    "cs_disp_1", "cs_zret_1", "cs_rank_ret_1", "cs_rank_taker_1",
    "hr_sin", "hr_cos", "dow_sin", "dow_cos",
]
_PERP_FEATURE_INDEX: dict[str, int] = {name: i for i, name in enumerate(PERP_INTRADAY_FEATURES)}
_N_PERP_FEATURES: int = len(PERP_INTRADAY_FEATURES)
_ROLLING_CHUNK_ROWS: int = 2048


@dataclass(slots=True)
class _PerpBarArrays:
    """Contiguous NumPy representation of a single symbol's perpetual bars."""

    open_sec: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    vol: np.ndarray
    qvol: np.ndarray
    n_trades: np.ndarray
    taker_buy: np.ndarray
    funding_obs: np.ndarray | None
    spot_close: np.ndarray | None
    unique_sorted: bool = False


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    if len(y_true) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        m = (prob >= edges[b]) & (prob <= edges[b + 1] if b == n_bins - 1 else prob < edges[b + 1])
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_true[m])) - float(np.mean(prob[m])))
    return float(ece)


def _is_strictly_increasing_i64(arr: np.ndarray) -> bool:
    return arr.size <= 1 or bool(np.all(arr[1:] > arr[:-1]))


def _is_nondecreasing_i64(arr: np.ndarray) -> bool:
    return arr.size <= 1 or bool(np.all(arr[1:] >= arr[:-1]))


def _dedup_sort_int64_first(keys: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match ``drop_duplicates(key, keep='first').sort_values(key)`` in pure NumPy."""
    if _is_strictly_increasing_i64(keys):
        return keys, vals
    order = np.argsort(keys, kind="mergesort")
    k_s = keys[order]
    v_s = vals[order]
    keep = np.empty(k_s.size, dtype=bool)
    keep[0] = True
    keep[1:] = k_s[1:] != k_s[:-1]
    return k_s[keep], v_s[keep]


def _dedup_sort_indices_first(keys: np.ndarray) -> np.ndarray | None:
    """Return index permutation for ``drop_duplicates(keep='first').sort_values()``, or None if already sorted & unique."""
    if _is_strictly_increasing_i64(keys):
        return None
    order = np.argsort(keys, kind="mergesort")
    k_s = keys[order]
    keep = np.empty(k_s.size, dtype=bool)
    keep[0] = True
    keep[1:] = k_s[1:] != k_s[:-1]
    return order[keep]


def _asof_backward_funding(close_ms: np.ndarray, funding_rows: Sequence[Any]) -> np.ndarray:
    """Fast exact equivalent of backward ``pd.merge_asof`` for funding rates."""
    n_f = len(funding_rows)
    if n_f == 0:
        return np.zeros(close_ms.size, dtype=np.float64)
    f_ms = np.fromiter((int(r[0]) for r in funding_rows), dtype=np.int64, count=n_f)
    rates = np.fromiter((float(r[1]) for r in funding_rows), dtype=np.float64, count=n_f)
    f_ms, rates = _dedup_sort_int64_first(f_ms, rates)
    idx = np.searchsorted(f_ms, close_ms, side="right") - 1
    out = np.zeros(close_ms.size, dtype=np.float64)
    valid = idx >= 0
    if np.any(valid):
        matched = rates[idx[valid]]
        out[valid] = np.where(np.isnan(matched), 0.0, matched)
    return out


def _asof_backward_spot(close_sec: np.ndarray, bar_seconds: int, spot_rows: Sequence[Any]) -> np.ndarray:
    """Fast exact equivalent of backward ``pd.merge_asof(..., tolerance=bar_seconds)`` for spot close."""
    n_s = len(spot_rows)
    out = np.full(close_sec.size, np.nan, dtype=np.float64)
    if n_s == 0:
        return out
    bar_s = int(bar_seconds)
    s_close = np.fromiter((int(r[0]) + bar_s for r in spot_rows), dtype=np.int64, count=n_s)
    s_vals = np.fromiter((float(r[1]) for r in spot_rows), dtype=np.float64, count=n_s)
    s_close, s_vals = _dedup_sort_int64_first(s_close, s_vals)
    idx = np.searchsorted(s_close, close_sec, side="right") - 1
    valid = idx >= 0
    if np.any(valid):
        pos = np.flatnonzero(valid)
        matched_idx = idx[pos]
        within = (close_sec[pos] - s_close[matched_idx]) <= bar_s
        if np.any(within):
            out[pos[within]] = s_vals[matched_idx[within]]
    return out


def _build_perp_bar_arrays_from_rows(
    rows: Sequence[Sequence[float]],
    *,
    bar_seconds: int,
    funding_rows: Sequence[Any] | None = None,
    spot_rows: Sequence[Any] | None = None,
) -> _PerpBarArrays:
    """Construct deduplicated, sorted ``_PerpBarArrays`` directly from raw kline rows without pandas."""
    n = len(rows)
    if n == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return _PerpBarArrays(
            open_sec=empty_i,
            open=empty_f,
            high=empty_f,
            low=empty_f,
            close=empty_f,
            vol=empty_f,
            qvol=empty_f,
            n_trades=empty_f,
            taker_buy=empty_f,
            funding_obs=empty_f,
            spot_close=empty_f if spot_rows is not None else None,
            unique_sorted=True,
        )

    mat = np.asarray(rows, dtype=np.float64)
    open_sec = np.fromiter((int(r[0]) for r in rows), dtype=np.int64, count=n)
    perm = _dedup_sort_indices_first(open_sec)
    if perm is not None:
        open_sec = open_sec[perm]
        mat = mat[perm]

    close_sec = open_sec + int(bar_seconds)
    if funding_rows:
        funding_obs = _asof_backward_funding(close_sec * 1000, funding_rows)
    else:
        funding_obs = np.zeros(open_sec.size, dtype=np.float64)

    spot_close = _asof_backward_spot(close_sec, bar_seconds, spot_rows) if spot_rows else None

    return _PerpBarArrays(
        open_sec=open_sec,
        open=np.ascontiguousarray(mat[:, 1]),
        high=np.ascontiguousarray(mat[:, 2]),
        low=np.ascontiguousarray(mat[:, 3]),
        close=np.ascontiguousarray(mat[:, 4]),
        vol=np.ascontiguousarray(mat[:, 5]),
        qvol=np.ascontiguousarray(mat[:, 6]),
        n_trades=np.ascontiguousarray(mat[:, 7]),
        taker_buy=np.ascontiguousarray(mat[:, 8]),
        funding_obs=funding_obs,
        spot_close=spot_close,
        unique_sorted=True,
    )


def _extract_bar_arrays_from_df(df: pd.DataFrame, *, peer_only: bool = False) -> _PerpBarArrays:
    """Zero-copy where possible extraction from a DataFrame into ``_PerpBarArrays``."""
    n = len(df)
    if n == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return _PerpBarArrays(
            open_sec=empty_i,
            open=empty_f,
            high=empty_f,
            low=empty_f,
            close=empty_f,
            vol=empty_f,
            qvol=empty_f,
            n_trades=empty_f,
            taker_buy=empty_f,
            funding_obs=None,
            spot_close=None,
            unique_sorted=True,
        )

    cols = df.columns
    osec = df["open_sec"].to_numpy(dtype=np.int64, copy=False)
    unique_sorted = _is_strictly_increasing_i64(osec)
    c = df["close"].to_numpy(dtype=np.float64, copy=False)
    vol = df["vol"].to_numpy(dtype=np.float64, copy=False)
    tb = df["taker_buy"].to_numpy(dtype=np.float64, copy=False) if "taker_buy" in cols else (0.5 * np.maximum(vol, 1e-9))

    if peer_only:
        empty_f = np.empty(0, dtype=np.float64)
        return _PerpBarArrays(
            open_sec=osec,
            open=empty_f,
            high=empty_f,
            low=empty_f,
            close=c,
            vol=vol,
            qvol=empty_f,
            n_trades=empty_f,
            taker_buy=tb,
            funding_obs=None,
            spot_close=None,
            unique_sorted=unique_sorted,
        )

    o = df["open"].to_numpy(dtype=np.float64, copy=False)
    h = df["high"].to_numpy(dtype=np.float64, copy=False)
    lo = df["low"].to_numpy(dtype=np.float64, copy=False)
    qvol = df["qvol"].to_numpy(dtype=np.float64, copy=False) if "qvol" in cols else (np.maximum(vol, 1e-9) * np.maximum(c, 1e-9))
    ntrades = df["n_trades"].to_numpy(dtype=np.float64, copy=False) if "n_trades" in cols else np.full(n, 100.0, dtype=np.float64)
    funding_obs = df["funding_obs"].to_numpy(dtype=np.float64, copy=False) if "funding_obs" in cols else None
    spot_close = df["spot_close"].to_numpy(dtype=np.float64, copy=False) if "spot_close" in cols else None
    return _PerpBarArrays(
        open_sec=osec,
        open=o,
        high=h,
        low=lo,
        close=c,
        vol=vol,
        qvol=qvol,
        n_trades=ntrades,
        taker_buy=tb,
        funding_obs=funding_obs,
        spot_close=spot_close,
        unique_sorted=unique_sorted,
    )


def attach_funding_and_spot_to_perp_bars(
    perp_df: pd.DataFrame,
    *,
    bar_seconds: int,
    funding_rows: list[tuple[int, float]] | list[list[Any]] | None = None,
    spot_rows: list[tuple[int, float]] | list[list[Any]] | None = None,
) -> pd.DataFrame:
    """Use funding through the exact close millisecond and spot at most one bar old."""
    if perp_df.empty:
        df = perp_df.drop_duplicates("open_sec").sort_values("open_sec").reset_index(drop=True).copy()
        df["funding_obs"] = pd.Series(dtype=float)
        df["spot_close"] = pd.Series(dtype=float)
        return df

    osec_raw = perp_df["open_sec"].to_numpy(dtype=np.int64, copy=False)
    perm = _dedup_sort_indices_first(osec_raw)
    if perm is None:
        df = perp_df.reset_index(drop=True).copy() if not isinstance(perp_df.index, pd.RangeIndex) or perp_df.index.start != 0 or perp_df.index.step != 1 else perp_df.copy()
        osec = osec_raw
    else:
        df = perp_df.iloc[perm].reset_index(drop=True).copy()
        osec = osec_raw[perm]

    close_sec = osec + int(bar_seconds)
    if funding_rows:
        df["funding_obs"] = _asof_backward_funding(close_sec * 1000, funding_rows)
    elif "funding_obs" not in df.columns:
        df["funding_obs"] = 0.0

    if spot_rows:
        df["spot_close"] = _asof_backward_spot(close_sec, bar_seconds, spot_rows)
    return df


def _shift1d(arr: np.ndarray, k: int, fill: float = np.nan) -> np.ndarray:
    n = arr.size
    out = np.full(n, fill, dtype=np.float64)
    if k < n:
        out[k:] = arr[:-k]
    return out


def _ewm_mean_np(x: np.ndarray, span: int) -> np.ndarray:
    """Exact NumPy equivalent of ``pd.Series(x).ewm(span=span, adjust=False).mean()``."""
    n = x.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    alpha = 2.0 / (float(span) + 1.0)
    one_m_a = 1.0 - alpha
    if np.isfinite(x).all():
        y, _ = lfilter([alpha], [1.0, -one_m_a], x, zi=[x[0] * one_m_a])
        return np.asarray(y, dtype=np.float64)

    out = np.full(n, np.nan, dtype=np.float64)
    weighted = np.nan
    nobs = 0
    old_wt = 1.0
    for i in range(n):
        cur = float(x[i])
        is_obs = not np.isnan(cur)
        if nobs == 0:
            if is_obs:
                weighted = cur
                nobs = 1
                old_wt = 1.0
                out[i] = weighted
        else:
            old_wt *= one_m_a
            if is_obs:
                if weighted != cur:
                    weighted = (old_wt * weighted + alpha * cur) / (old_wt + alpha)
                old_wt = 1.0
                nobs += 1
            out[i] = weighted
    return out


def _window_mean_scalar(seg: np.ndarray, min_periods: int) -> float:
    if seg.size < min_periods:
        return np.nan
    if not np.isnan(seg).any():
        return float(seg.mean())
    valid = seg[~np.isnan(seg)]
    if valid.size < min_periods:
        return np.nan
    return float(valid.mean())


def _window_std_scalar(seg: np.ndarray, min_periods: int) -> float:
    if seg.size < min_periods:
        return np.nan
    if not np.isnan(seg).any():
        cnt = seg.size
        if cnt <= 1:
            return np.nan
        d = seg - seg.mean()
        return float(np.sqrt(max(0.0, float(np.dot(d, d)) / (cnt - 1))))
    valid = seg[~np.isnan(seg)]
    cnt = valid.size
    if cnt < min_periods or cnt <= 1:
        return np.nan
    d = valid - valid.mean()
    return float(np.sqrt(max(0.0, float(np.dot(d, d)) / (cnt - 1))))


def _window_mean_std_scalar(seg: np.ndarray, min_periods: int) -> tuple[float, float]:
    if seg.size < min_periods:
        return np.nan, np.nan
    if not np.isnan(seg).any():
        cnt = seg.size
        m = float(seg.mean())
        if cnt <= 1:
            return m, np.nan
        d = seg - m
        return m, float(np.sqrt(max(0.0, float(np.dot(d, d)) / (cnt - 1))))
    valid = seg[~np.isnan(seg)]
    cnt = valid.size
    if cnt < min_periods:
        return np.nan, np.nan
    m = float(valid.mean())
    if cnt <= 1:
        return m, np.nan
    d = valid - m
    return m, float(np.sqrt(max(0.0, float(np.dot(d, d)) / (cnt - 1))))


def _window_cov_var_scalar(x_seg: np.ndarray, y_seg: np.ndarray, min_periods: int) -> tuple[float, float]:
    """Exact scalar equivalent of ``x.rolling(W, min_periods=M).cov(y)`` and ``y.rolling(W, min_periods=M).var()``."""
    if y_seg.size < min_periods:
        return np.nan, np.nan
    # var(y)
    if not np.isnan(y_seg).any():
        ycnt = y_seg.size
        if ycnt <= 1:
            var_y = np.nan
        else:
            dy = y_seg - y_seg.mean()
            var_y = max(0.0, float(np.dot(dy, dy)) / (ycnt - 1))
    else:
        yv = y_seg[~np.isnan(y_seg)]
        if yv.size < min_periods or yv.size <= 1:
            var_y = np.nan
        else:
            dy = yv - yv.mean()
            var_y = max(0.0, float(np.dot(dy, dy)) / (yv.size - 1))

    # pairwise cov(x, y)
    mask = ~(np.isnan(x_seg) | np.isnan(y_seg))
    if bool(mask.all()):
        cnt = x_seg.size
        if cnt < min_periods or cnt <= 1:
            cov_xy = np.nan
        else:
            cov_xy = float(np.dot(x_seg - x_seg.mean(), y_seg - y_seg.mean()) / (cnt - 1))
    else:
        cnt = int(mask.sum())
        if cnt < min_periods or cnt <= 1:
            cov_xy = np.nan
        else:
            xv = x_seg[mask]
            yv = y_seg[mask]
            cov_xy = float(np.dot(xv - xv.mean(), yv - yv.mean()) / (cnt - 1))
    return cov_xy, var_y


def _rolling_sum_np(x: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    isnan = np.isnan(x)
    if not isnan.any():
        pre_end = min(n, window - 1)
        if pre_end >= min_periods:
            cs = np.cumsum(x[:pre_end])
            out[min_periods - 1 : pre_end] = cs[min_periods - 1 : pre_end]
        if n >= window:
            out[window - 1 :] = sliding_window_view(x, window).sum(axis=1)
        return out

    valid = ~isnan
    x0 = np.where(valid, x, 0.0)
    pre_end = min(n, window - 1)
    if pre_end > 0:
        cs_x = np.cumsum(x0[:pre_end])
        cs_c = np.cumsum(valid[:pre_end])
        ok = cs_c >= min_periods
        out[:pre_end] = np.where(ok, cs_x, np.nan)
    if n >= window:
        vx = sliding_window_view(x0, window)
        vc = sliding_window_view(valid, window)
        cnt = vc.sum(axis=1)
        s = vx.sum(axis=1)
        out[window - 1 :] = np.where(cnt >= min_periods, s, np.nan)
    return out


def _rolling_mean_np(x: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    isnan = np.isnan(x)
    if not isnan.any():
        pre_end = min(n, window - 1)
        if pre_end >= min_periods:
            cs = np.cumsum(x[:pre_end])
            idx = np.arange(min_periods, pre_end + 1, dtype=np.float64)
            out[min_periods - 1 : pre_end] = cs[min_periods - 1 : pre_end] / idx
        if n >= window:
            v = sliding_window_view(x, window)
            m = v.shape[0]
            if m <= _ROLLING_CHUNK_ROWS:
                out[window - 1 :] = v.mean(axis=1)
            else:
                for start in range(0, m, _ROLLING_CHUNK_ROWS):
                    end = min(m, start + _ROLLING_CHUNK_ROWS)
                    out[window - 1 + start : window - 1 + end] = v[start:end].mean(axis=1)
        return out

    valid = ~isnan
    x0 = np.where(valid, x, 0.0)
    pre_end = min(n, window - 1)
    if pre_end > 0:
        cs_x = np.cumsum(x0[:pre_end])
        cs_c = np.cumsum(valid[:pre_end])
        out[:pre_end] = np.where(cs_c >= min_periods, cs_x / np.maximum(cs_c, 1), np.nan)
    if n >= window:
        vx = sliding_window_view(x0, window)
        vc = sliding_window_view(valid, window)
        m = vx.shape[0]
        for start in range(0, m, _ROLLING_CHUNK_ROWS):
            end = min(m, start + _ROLLING_CHUNK_ROWS)
            cnt = vc[start:end].sum(axis=1)
            s = vx[start:end].sum(axis=1)
            out[window - 1 + start : window - 1 + end] = np.where(cnt >= min_periods, s / np.maximum(cnt, 1), np.nan)
    return out


def _rolling_mean_std_np(
    x: np.ndarray,
    window: int,
    min_periods: int,
    *,
    return_mean: bool = False,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    n = x.size
    mean_out = np.full(n, np.nan, dtype=np.float64) if return_mean else None
    std_out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return (mean_out, std_out) if return_mean else std_out  # type: ignore[return-value]

    isnan = np.isnan(x)
    has_any_nan = bool(isnan.any())
    only_first_nan = has_any_nan and n > 1 and not bool(isnan[1:].any())

    if not has_any_nan or only_first_nan:
        offset = 1 if only_first_nan else 0
        xs = x[offset:]
        ns = xs.size
        pre_end = min(ns, window - 1)
        for i in range(pre_end):
            cnt = i + 1
            if cnt >= min_periods:
                seg = xs[:cnt]
                m_val = float(seg.mean())
                if mean_out is not None:
                    mean_out[offset + i] = m_val
                if cnt > 1:
                    d = seg - m_val
                    std_out[offset + i] = float(np.sqrt(max(0.0, float(np.dot(d, d)) / (cnt - 1))))
        if ns >= window:
            v = sliding_window_view(xs, window)
            m_rows = v.shape[0]
            denom = float(window - 1)
            for start in range(0, m_rows, _ROLLING_CHUNK_ROWS):
                end = min(m_rows, start + _ROLLING_CHUNK_ROWS)
                vc = v[start:end]
                mc = vc.mean(axis=1)
                if mean_out is not None:
                    mean_out[offset + window - 1 + start : offset + window - 1 + end] = mc
                if window > 1:
                    dc = vc - mc[:, None]
                    ss = np.einsum("ij,ij->i", dc, dc)
                    std_out[offset + window - 1 + start : offset + window - 1 + end] = np.sqrt(np.maximum(ss / denom, 0.0))
        return (mean_out, std_out) if return_mean else std_out  # type: ignore[return-value]

    valid = ~isnan
    x0 = np.where(valid, x, 0.0)
    pre_end = min(n, window - 1)
    for i in range(pre_end):
        m_val, s_val = _window_mean_std_scalar(x[: i + 1], min_periods)
        if mean_out is not None:
            mean_out[i] = m_val
        std_out[i] = s_val
    if n >= window:
        vx = sliding_window_view(x0, window)
        vm = sliding_window_view(valid, window)
        m_rows = vx.shape[0]
        for start in range(0, m_rows, _ROLLING_CHUNK_ROWS):
            end = min(m_rows, start + _ROLLING_CHUNK_ROWS)
            vxc = vx[start:end]
            vmc = vm[start:end]
            cnt = vmc.sum(axis=1)
            mc = np.where(cnt > 0, vxc.sum(axis=1) / np.maximum(cnt, 1), 0.0)
            if mean_out is not None:
                mean_out[window - 1 + start : window - 1 + end] = np.where(cnt >= min_periods, mc, np.nan)
            dc = np.where(vmc, vxc - mc[:, None], 0.0)
            ss = np.einsum("ij,ij->i", dc, dc)
            std_out[window - 1 + start : window - 1 + end] = np.where(
                (cnt >= min_periods) & (cnt > 1),
                np.sqrt(np.maximum(ss / np.maximum(cnt - 1, 1), 0.0)),
                np.nan,
            )
    return (mean_out, std_out) if return_mean else std_out  # type: ignore[return-value]


def _rolling_cov_var_np(x: np.ndarray, y: np.ndarray, window: int, min_periods: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy equivalent of ``x.rolling(W, min_periods=M).cov(y)`` and ``y.rolling(W, min_periods=M).var()``."""
    n = x.size
    cov_out = np.full(n, np.nan, dtype=np.float64)
    var_out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return cov_out, var_out

    x_nan = np.isnan(x)
    y_nan = np.isnan(y)
    # Fast path when y has no NaNs and x has at most x[0] NaN
    if not y_nan.any() and (not x_nan.any() or (n > 1 and not x_nan[1:].any())):
        pre_end = min(n, window)
        for i in range(pre_end):
            c_val, v_val = _window_cov_var_scalar(x[: i + 1], y[: i + 1], min_periods)
            cov_out[i] = c_val
            var_out[i] = v_val
        if n > window:
            vx = sliding_window_view(x[1:], window)
            vy = sliding_window_view(y[1:], window)
            m_rows = vx.shape[0]
            denom = float(window - 1)
            for start in range(0, m_rows, _ROLLING_CHUNK_ROWS):
                end = min(m_rows, start + _ROLLING_CHUNK_ROWS)
                vxc = vx[start:end]
                vyc = vy[start:end]
                dx = vxc - vxc.mean(axis=1, keepdims=True)
                dy = vyc - vyc.mean(axis=1, keepdims=True)
                cov_out[window + start : window + end] = np.einsum("ij,ij->i", dx, dy) / denom
                var_out[window + start : window + end] = np.maximum(np.einsum("ij,ij->i", dy, dy) / denom, 0.0)
        return cov_out, var_out

    for i in range(n):
        a = max(0, i - window + 1)
        c_val, v_val = _window_cov_var_scalar(x[a : i + 1], y[a : i + 1], min_periods)
        cov_out[i] = c_val
        var_out[i] = v_val
    return cov_out, var_out


def _reindex_int64_fill0(
    src_keys: np.ndarray,
    src_vals: np.ndarray,
    target_keys: np.ndarray,
) -> np.ndarray:
    """Exact NumPy equivalent of ``pd.Series(src_vals, index=src_keys).reindex(target_keys).fillna(0.0)``."""
    out = np.zeros(target_keys.size, dtype=np.float64)
    if src_keys.size == 0 or target_keys.size == 0:
        return out
    if src_keys.size == target_keys.size and np.array_equal(src_keys, target_keys):
        return np.where(np.isnan(src_vals), 0.0, src_vals)
    pos = np.searchsorted(src_keys, target_keys)
    in_bounds = pos < src_keys.size
    safe_pos = np.where(in_bounds, pos, 0)
    matched = in_bounds & (src_keys[safe_pos] == target_keys)
    if np.any(matched):
        vals = src_vals[safe_pos[matched]]
        out[matched] = np.where(np.isnan(vals), 0.0, vals)
    return out


def _lookup_sorted_i64(keys: np.ndarray, target: int) -> int:
    """Return index of ``target`` in unique sorted int64 ``keys``, or -1 if absent."""
    n = keys.size
    if n == 0:
        return -1
    if int(keys[-1]) == target:
        return n - 1
    pos = int(np.searchsorted(keys, target))
    if pos < n and int(keys[pos]) == target:
        return pos
    return -1


def _peer_dedup_sorted(arr: _PerpBarArrays) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(open_sec, close_clipped, vol_clipped, taker_buy)`` deduplicated (keep='first') & sorted."""
    if arr.unique_sorted:
        return arr.open_sec, np.maximum(arr.close, 1e-9), np.maximum(arr.vol, 1e-9), arr.taker_buy
    perm = _dedup_sort_indices_first(arr.open_sec)
    if perm is None:
        return arr.open_sec, np.maximum(arr.close, 1e-9), np.maximum(arr.vol, 1e-9), arr.taker_buy
    return (
        arr.open_sec[perm],
        np.maximum(arr.close[perm], 1e-9),
        np.maximum(arr.vol[perm], 1e-9),
        arr.taker_buy[perm],
    )


def _target_sorted_arrays(arr: _PerpBarArrays) -> _PerpBarArrays:
    """Match ``d = bars_by_symbol[symbol].sort_values('open_sec').reset_index(drop=True)`` (preserving duplicates)."""
    if arr.unique_sorted or _is_nondecreasing_i64(arr.open_sec):
        return arr
    order = np.argsort(arr.open_sec, kind="mergesort")
    return _PerpBarArrays(
        open_sec=arr.open_sec[order],
        open=arr.open[order],
        high=arr.high[order],
        low=arr.low[order],
        close=arr.close[order],
        vol=arr.vol[order],
        qvol=arr.qvol[order],
        n_trades=arr.n_trades[order],
        taker_buy=arr.taker_buy[order],
        funding_obs=arr.funding_obs[order] if arr.funding_obs is not None else None,
        spot_close=arr.spot_close[order] if arr.spot_close is not None else None,
        unique_sorted=False,
    )


def _build_perp_intraday_features_latest_arrays(
    arrays_by_symbol: dict[str, _PerpBarArrays],
    target_symbols: Sequence[str],
    *,
    bar_seconds: int = 3600,
) -> dict[str, np.ndarray]:
    """Compute the final-row 56-feature vector for each target symbol, sharing peer & cross-sectional work once."""
    for sym in target_symbols:
        if sym not in arrays_by_symbol:
            raise KeyError(f"Symbol {sym!r} not in bars_by_symbol")
    if not target_symbols:
        return {}

    sorted_syms = sorted(arrays_by_symbol.keys())
    sym_to_peer_idx = {s: i for i, s in enumerate(sorted_syms)}
    n_peers = len(sorted_syms)
    bars_per_8h = max(1, int(round(28_800 / max(60, int(bar_seconds)))))
    f_span = 3 * bars_per_8h
    f_win = 9 * bars_per_8h
    f_mp = max(6, bars_per_8h)

    # Deduplicate & sort peer arrays ONCE across all targets
    peer_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        _peer_dedup_sorted(arrays_by_symbol[psym]) for psym in sorted_syms
    ]

    # Lazily cached BTC / ETH return series (computed at most once)
    btc_peer_idx = sym_to_peer_idx.get("BTCUSDT")
    eth_peer_idx = sym_to_peer_idx.get("ETHUSDT")
    btc_r1_full: np.ndarray | None = None
    eth_r1_full: np.ndarray | None = None

    def _get_peer_r1_full(pidx: int) -> np.ndarray:
        _, pc, _, _ = peer_data[pidx]
        r1p = np.full(pc.size, np.nan, dtype=np.float64)
        if pc.size > 1:
            r1p[1:] = np.log(pc[1:] / pc[:-1])
        return r1p

    # Cache cross-sectional panel per unique target last timestamp (in live serving, just 1 timestamp!)
    cs_cache: dict[
        int,
        tuple[np.ndarray, np.ndarray, float, float, float, float, float, float, float, float],
    ] = {}

    def _get_cs_snapshot(
        t_last: int,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float, float, float, float]:
        cached = cs_cache.get(t_last)
        if cached is not None:
            return cached
        r_row = np.zeros(n_peers, dtype=np.float64)
        t_row = np.zeros(n_peers, dtype=np.float64)
        btc_zr1 = 0.0
        btc_zr4 = 0.0
        btc_ti1 = 0.0
        eth_zr1 = 0.0
        eth_ti1 = 0.0

        for j, psym in enumerate(sorted_syms):
            p_osec, pc, pvol, ptb = peer_data[j]
            pos = _lookup_sorted_i64(p_osec, t_last)
            if pos < 0:
                continue
            pr1_val = float(np.log(pc[pos] / pc[pos - 1])) if pos >= 1 else np.nan
            if np.isnan(pr1_val):
                pr1_val = 0.0
            r_row[j] = pr1_val

            pti_val = float((2.0 * ptb[pos] - pvol[pos]) / pvol[pos])
            if np.isnan(pti_val):
                pti_val = 0.0
            else:
                pti_val = float(min(1.0, max(-1.0, pti_val)))
            t_row[j] = pti_val

            if psym == "BTCUSDT" or psym == "ETHUSDT":
                # Only BTC and ETH need rv24 at pos
                if pos >= 1:
                    a = max(1, pos - 23)
                    r1_win = np.log(pc[a : pos + 1] / pc[a - 1 : pos])
                    prv24 = _window_std_scalar(r1_win, 6)
                else:
                    prv24 = np.nan
                if np.isnan(prv24):
                    pzr1 = 0.0
                    pzr4 = 0.0
                else:
                    prv24_safe = max(prv24, 1e-4)
                    raw_r1 = float(np.log(pc[pos] / pc[pos - 1])) if pos >= 1 else np.nan
                    pzr1 = 0.0 if np.isnan(raw_r1) else float(min(6.0, max(-6.0, raw_r1 / prv24_safe)))
                    if psym == "BTCUSDT":
                        raw_r4 = float(np.log(pc[pos] / pc[pos - 4])) if pos >= 4 else np.nan
                        pzr4 = 0.0 if np.isnan(raw_r4) else float(min(6.0, max(-6.0, raw_r4 / (2.0 * prv24_safe))))
                    else:
                        pzr4 = 0.0
                if psym == "BTCUSDT":
                    btc_zr1, btc_zr4, btc_ti1 = pzr1, pzr4, pti_val
                else:
                    eth_zr1, eth_ti1 = pzr1, pti_val

        mkt_mean = float(np.mean(r_row))
        disp = float(np.std(r_row))
        mkt_ti = float(np.mean(t_row))
        snap = (r_row, t_row, mkt_mean, disp, mkt_ti, btc_zr1, btc_zr4, btc_ti1, eth_zr1, eth_ti1)
        cs_cache[t_last] = snap
        return snap

    results: dict[str, np.ndarray] = {}
    sqrt2 = float(np.sqrt(2.0))
    sqrt6 = float(np.sqrt(6.0))
    sqrt12 = float(np.sqrt(12.0))
    sqrt24 = float(np.sqrt(24.0))

    # Prepare sorted target arrays and batch pandas rolling(20) for bb_z20 once across equal-length targets
    # (preserves exact pandas Welford parity on high-magnitude prices like BTC in a single DataFrame call).
    target_sorted: dict[str, _PerpBarArrays] = {
        sym: _target_sorted_arrays(arrays_by_symbol[sym]) for sym in target_symbols
    }
    target_c: dict[str, np.ndarray] = {
        sym: np.maximum(target_sorted[sym].close, 1e-9) for sym in target_symbols
    }
    bb_stats: dict[str, tuple[float, float]] = {}
    non_empty_targets = [sym for sym in target_symbols if target_c[sym].size > 0]
    if non_empty_targets:
        by_len: dict[int, list[str]] = {}
        for sym in non_empty_targets:
            by_len.setdefault(target_c[sym].size, []).append(sym)
        for length, group in by_len.items():
            c_mat = np.column_stack([target_c[s] for s in group]) if len(group) > 1 else target_c[group[0]].reshape(-1, 1)
            roll20 = pd.DataFrame(c_mat, copy=False).rolling(20, min_periods=5)
            means = roll20.mean().to_numpy(dtype=np.float64, copy=False)[length - 1]
            stds = roll20.std().to_numpy(dtype=np.float64, copy=False)[length - 1]
            for j_g, sym in enumerate(group):
                bb_stats[sym] = (float(means[j_g]), float(stds[j_g]))

    for sym in target_symbols:
        arr = target_sorted[sym]
        n = arr.open_sec.size
        if n == 0:
            results[sym] = np.empty(0, dtype=np.float64)
            continue

        last = n - 1
        t_last = int(arr.open_sec[last])
        o = np.maximum(arr.open, 1e-9)
        h = np.maximum(arr.high, 1e-9)
        lo = np.maximum(arr.low, 1e-9)
        c = target_c[sym]
        vol = np.maximum(arr.vol, 1e-9)
        qvol = np.maximum(arr.qvol, 1.0)
        ntrades = np.maximum(arr.n_trades, 1.0)
        tb = np.maximum(arr.taker_buy, 0.0)

        out = np.zeros(_N_PERP_FEATURES, dtype=np.float64)

        # Returns
        c_last = float(c[last])
        ret_1 = float(np.log(c_last / c[last - 1])) if last >= 1 else np.nan
        ret_2 = float(np.log(c_last / c[last - 2])) if last >= 2 else np.nan
        ret_3 = float(np.log(c_last / c[last - 3])) if last >= 3 else np.nan
        ret_4 = float(np.log(c_last / c[last - 4])) if last >= 4 else np.nan
        ret_6 = float(np.log(c_last / c[last - 6])) if last >= 6 else np.nan
        ret_12 = float(np.log(c_last / c[last - 12])) if last >= 12 else np.nan
        ret_24 = float(np.log(c_last / c[last - 24])) if last >= 24 else np.nan
        ret_48 = float(np.log(c_last / c[last - 48])) if last >= 48 else np.nan

        out[0] = ret_1
        out[1] = ret_2
        out[2] = ret_3
        out[3] = ret_6
        out[4] = ret_12
        out[5] = ret_24
        out[6] = ret_48

        # r1 tail (up to last 73 elements covers rv_72, rv_48, rv_24, rv_24_lag1, resid cov/var 48+6=54)
        r1 = np.full(n, np.nan, dtype=np.float64)
        if n > 1:
            r1[1:] = np.log(c[1:] / c[:-1])

        rv_6 = _window_std_scalar(r1[max(0, n - 6) : n], 2)
        rv_24 = _window_std_scalar(r1[max(0, n - 24) : n], 6)
        rv_48 = _window_std_scalar(r1[max(0, n - 48) : n], 12)
        rv_72 = _window_std_scalar(r1[max(0, n - 72) : n], 18)
        rv24_safe = np.nan if np.isnan(rv_24) else max(rv_24, 1e-4)
        rv48_safe = np.nan if np.isnan(rv_48) else max(rv_48, 1e-5)

        out[13] = rv_6
        out[14] = rv_24
        out[15] = rv_72
        out[16] = np.clip(rv_6 / rv48_safe, 0.0, 5.0)

        zret_1 = np.clip(ret_1 / rv24_safe, -6.0, 6.0)
        if last >= 1:
            rv24_prev = _window_std_scalar(r1[max(0, last - 24) : last], 6)
            if np.isnan(rv24_prev) or np.isnan(r1[last - 1]):
                zret_lag1 = 0.0
            else:
                zret_lag1 = float(min(6.0, max(-6.0, float(r1[last - 1]) / max(rv24_prev, 1e-4))))
        else:
            zret_lag1 = 0.0

        zret_4 = np.clip(ret_4 / (rv24_safe * 2.0), -6.0, 6.0)
        out[7] = zret_1
        out[8] = zret_lag1
        out[9] = np.clip(ret_2 / (rv24_safe * sqrt2), -6.0, 6.0)
        out[10] = zret_4
        out[11] = np.clip(ret_12 / (rv24_safe * sqrt12), -6.0, 6.0)
        out[12] = np.clip(ret_24 / (rv24_safe * sqrt24), -6.0, 6.0)

        # Bollinger z20 (precomputed in batched DataFrame rolling above)
        ma20, sd20 = bb_stats[sym]
        sd20_safe = np.nan if np.isnan(sd20) else max(sd20, 1e-9)
        out[17] = np.clip((c_last - ma20) / sd20_safe, -5.0, 5.0)

        # RSI 14
        if n > 1:
            d_start = max(1, n - 14)
            delta_w = c[d_start:n] - c[d_start - 1 : n - 1]
            gain = _window_mean_scalar(np.maximum(delta_w, 0.0), 4)
            loss = _window_mean_scalar(-np.minimum(delta_w, 0.0), 4)
            loss_safe = np.nan if np.isnan(loss) else max(loss, 1e-9)
            out[18] = (100.0 - 100.0 / (1.0 + gain / loss_safe)) / 100.0 - 0.5
        else:
            out[18] = np.nan

        # EMAs
        e8_last = float(_ewm_mean_np(c, 8)[-1])
        e24_last = float(_ewm_mean_np(c, 24)[-1])
        e72_last = float(_ewm_mean_np(c, 72)[-1])
        out[19] = np.clip((e8_last / e24_last - 1.0) / rv24_safe, -6.0, 6.0)
        out[20] = np.clip((e24_last / e72_last - 1.0) / rv24_safe, -6.0, 6.0)

        # Candle geometry
        o_last = float(o[last])
        h_last = float(h[last])
        lo_last = float(lo[last])
        hl_diff = h_last - lo_last
        span_floor = c_last * 1e-6
        bar_span = hl_diff if np.isnan(span_floor) else max(hl_diff, span_floor)
        out[21] = (hl_diff / c_last) / rv24_safe
        out[22] = ((c_last - lo_last) / bar_span) * 2.0 - 1.0
        out[23] = (h_last - float(np.maximum(o_last, c_last))) / bar_span
        out[24] = (float(np.minimum(o_last, c_last)) - lo_last) / bar_span

        # Taker order flow & volume
        ti1 = np.clip((2.0 * tb - vol) / vol, -1.0, 1.0)
        ti1_last = float(ti1[last])
        ti_ema4_last = float(_ewm_mean_np(ti1, 4)[-1])
        ti_ema12_last = float(_ewm_mean_np(ti1, 12)[-1])
        out[25] = ti1_last
        out[26] = ti_ema4_last
        out[27] = ti_ema12_last
        out[28] = ti_ema4_last - ti_ema12_last

        qv_ma = _window_mean_scalar(qvol[max(0, n - 24) : n], 6)
        qv_ma_safe = np.nan if np.isnan(qv_ma) else max(qv_ma, 1.0)
        qvol_rel = np.clip(float(qvol[last]) / qv_ma_safe, 0.05, 15.0)
        out[29] = np.clip(ti1_last * np.sqrt(qvol_rel), -4.0, 4.0)
        out[31] = np.clip(np.log(qvol_rel), -4.0, 4.0)

        tr_ma = _window_mean_scalar(ntrades[max(0, n - 24) : n], 6)
        tr_ma_safe = np.nan if np.isnan(tr_ma) else max(tr_ma, 1.0)
        out[32] = np.clip(np.log(np.clip(float(ntrades[last]) / tr_ma_safe, 0.05, 15.0)), -4.0, 4.0)

        ti4_mean = _window_mean_scalar(ti1[max(0, n - 4) : n], 2)
        ti24_std = _window_std_scalar(ti1[max(0, n - 24) : n], 6)
        ti24_std_safe = np.nan if np.isnan(ti24_std) else max(ti24_std, 1e-3)
        ti4_z = np.clip(ti4_mean / ti24_std_safe, -4.0, 4.0)
        out[30] = np.clip(zret_4 - ti4_z, -6.0, 6.0)

        # Funding
        if arr.funding_obs is not None:
            fnd = np.where(np.isnan(arr.funding_obs), 0.0, arr.funding_obs) * 1e4
        else:
            fnd = np.zeros(n, dtype=np.float64)
        f_ema24 = _ewm_mean_np(fnd, f_span)
        f_ema_last = float(f_ema24[last])
        out[33] = np.clip(float(fnd[last]), -50.0, 50.0)
        out[34] = np.clip(f_ema_last, -50.0, 50.0)
        f_mn, f_sd = _window_mean_std_scalar(f_ema24[max(0, n - f_win) : n], f_mp)
        f_sd_safe = np.nan if np.isnan(f_sd) else max(f_sd, 0.05)
        out[35] = np.clip((f_ema_last - f_mn) / f_sd_safe, -5.0, 5.0)

        # Basis (use pandas rolling when spot_close is present for exact Welford parity on near-constant basis)
        if arr.spot_close is not None:
            sc = arr.spot_close
            valid_s = np.isfinite(sc) & (sc > 0.0)
            basis = np.where(valid_s, (c / np.where(valid_s, sc, 1.0) - 1.0) * 1e4, np.nan)
            b_last = float(basis[last])
            b_lag4 = float(basis[last - 4]) if last >= 4 else np.nan
            b_roll24 = pd.Series(basis, copy=False).rolling(24, min_periods=6)
            b_mn = float(b_roll24.mean().to_numpy(dtype=np.float64, copy=False)[last])
            b_sd = float(b_roll24.std().to_numpy(dtype=np.float64, copy=False)[last])
            b_sd_safe = np.nan if np.isnan(b_sd) else max(b_sd, 0.2)
            out[36] = np.clip(b_last, -150.0, 150.0)
            out[37] = np.clip(b_last - b_lag4, -80.0, 80.0)
            out[38] = np.clip((b_last - b_mn) / b_sd_safe, -5.0, 5.0)
        else:
            out[36] = 0.0
            out[37] = 0.0
            out[38] = 0.0

        # Shared cross-sectional snapshot at t_last
        r_row, t_row, mkt_mean, disp, mkt_ti, btc_zr1, btc_zr4, btc_ti1, eth_zr1, eth_ti1 = _get_cs_snapshot(t_last)
        out[39] = btc_zr1
        out[40] = btc_zr4
        out[41] = eth_zr1
        out[43] = btc_ti1
        out[44] = eth_ti1

        # Residual returns (only last 6 bars of res1, needing last 54 bars of btc_r1 for non-BTC)
        res_start = max(0, n - 6)
        if sym == "BTCUSDT":
            if eth_peer_idx is not None:
                if eth_r1_full is None:
                    eth_r1_full = _get_peer_r1_full(eth_peer_idx)
                eth_tail = _reindex_int64_fill0(peer_data[eth_peer_idx][0], eth_r1_full, arr.open_sec[res_start:n])
            else:
                eth_tail = np.zeros(n - res_start, dtype=np.float64)
            res_tail = r1[res_start:n] - eth_tail * 0.7
        else:
            win_start = max(0, res_start - 48)
            if btc_peer_idx is not None:
                if btc_r1_full is None:
                    btc_r1_full = _get_peer_r1_full(btc_peer_idx)
                btc_win = _reindex_int64_fill0(peer_data[btc_peer_idx][0], btc_r1_full, arr.open_sec[win_start:n])
            else:
                btc_win = np.zeros(n - win_start, dtype=np.float64)
            r1_win = r1[win_start:n]
            m_res = n - res_start
            res_tail = np.empty(m_res, dtype=np.float64)
            for k_i in range(m_res):
                j_abs = res_start + k_i
                if j_abs == 0:
                    beta = 1.0
                else:
                    j_rel = j_abs - win_start
                    a_rel = max(0, j_rel - 48)
                    cov_v, var_v = _window_cov_var_scalar(r1_win[a_rel:j_rel], btc_win[a_rel:j_rel], 12)
                    if np.isnan(cov_v) or np.isnan(var_v):
                        beta = 1.0
                    else:
                        beta = float(min(3.0, max(0.1, cov_v / max(var_v, 1e-8))))
                res_tail[k_i] = r1[j_abs] - beta * btc_win[j_abs - win_start]

        out[46] = np.clip(float(res_tail[-1]) / rv24_safe, -6.0, 6.0)
        valid_res = res_tail[~np.isnan(res_tail)]
        if valid_res.size >= 2:
            out[47] = np.clip(float(valid_res.sum()) / (rv24_safe * sqrt6), -6.0, 6.0)
        else:
            out[47] = np.nan

        # Cross-sectional features
        if n_peers >= 2:
            sym_j = sym_to_peer_idx[sym]
            out[42] = np.clip(mkt_mean / rv24_safe, -6.0, 6.0)
            out[45] = mkt_ti
            out[48] = disp
            out[49] = float(min(5.0, max(-5.0, (float(r_row[sym_j]) - mkt_mean) / max(disp, 1e-4))))
            if n_peers >= 3:
                denom_p = max(1.0, float(n_peers - 1))
                out[50] = (float(np.sum(r_row <= r_row[sym_j])) - 1.0) / denom_p - 0.5
                out[51] = (float(np.sum(t_row <= t_row[sym_j])) - 1.0) / denom_p - 0.5
            else:
                out[50] = 0.0
                out[51] = 0.0
        else:
            out[42] = zret_1
            out[45] = ti1_last
            out[48] = 0.0
            out[49] = 0.0
            out[50] = 0.0
            out[51] = 0.0

        # Cyclical UTC time features (1970-01-01 was Thursday -> dow=3)
        sec_of_day = t_last % 86_400
        hr = float(sec_of_day // 3600) + float((sec_of_day % 3600) // 60) / 60.0
        dow = float((t_last // 86_400 + 3) % 7)
        out[52] = float(np.sin(2.0 * np.pi * hr / 24.0))
        out[53] = float(np.cos(2.0 * np.pi * hr / 24.0))
        out[54] = float(np.sin(2.0 * np.pi * dow / 7.0))
        out[55] = float(np.cos(2.0 * np.pi * dow / 7.0))

        # Match .replace([np.inf, -np.inf], np.nan).fillna(0.0)
        results[sym] = np.where(np.isfinite(out), out, 0.0)

    return results


def build_perp_intraday_features_latest(
    bars_by_symbol: dict[str, pd.DataFrame],
    target_symbols: Sequence[str],
    *,
    bar_seconds: int = 3600,
) -> dict[str, np.ndarray]:
    """Fast batched panel entry point returning the latest feature vector per target symbol.

    Computes shared cross-sectional & market panels across ``bars_by_symbol`` once
    instead of repeating them per target symbol, matching
    ``build_perp_intraday_features(bars_by_symbol, sym, bar_seconds=bar_seconds).iloc[-1]``
    aligned to ``PERP_INTRADAY_FEATURES`` to ``< 1e-12``.
    """
    target_set = set(target_symbols)
    for sym in target_symbols:
        if sym not in bars_by_symbol:
            raise KeyError(f"Symbol {sym!r} not in bars_by_symbol")
    arrays_by_symbol = {
        sym: _extract_bar_arrays_from_df(df, peer_only=(sym not in target_set))
        for sym, df in bars_by_symbol.items()
    }
    return _build_perp_intraday_features_latest_arrays(
        arrays_by_symbol,
        target_symbols,
        bar_seconds=bar_seconds,
    )


def build_perp_intraday_features(
    bars_by_symbol: dict[str, pd.DataFrame],
    symbol: str,
    *,
    bar_seconds: int = 3600,
) -> pd.DataFrame:
    """Compute strictly causal 52-feature perpetual microstructure & cross-asset frame.

    Input DataFrame for each symbol is sorted by ``open_sec`` (UTC epoch
    seconds of bar open) with columns: ``open, high, low, close, vol, qvol,
    n_trades, taker_buy`` and optional ``funding_obs, spot_close``.
    """
    if symbol not in bars_by_symbol:
        raise KeyError(f"Symbol {symbol!r} not in bars_by_symbol")

    raw_df = bars_by_symbol[symbol]
    if raw_df.empty:
        return pd.DataFrame(columns=PERP_INTRADAY_FEATURES)

    arr = _target_sorted_arrays(_extract_bar_arrays_from_df(raw_df, peer_only=False))
    osec = arr.open_sec
    n = osec.size
    bars_per_8h = max(1, int(round(28_800 / max(60, int(bar_seconds)))))

    o = np.maximum(arr.open, 1e-9)
    h = np.maximum(arr.high, 1e-9)
    lo = np.maximum(arr.low, 1e-9)
    c = np.maximum(arr.close, 1e-9)
    vol = np.maximum(arr.vol, 1e-9)
    qvol = np.maximum(arr.qvol, 1.0)
    ntrades = np.maximum(arr.n_trades, 1.0)
    tb = np.maximum(arr.taker_buy, 0.0)

    mat = np.empty((n, _N_PERP_FEATURES), dtype=np.float64)

    r1 = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        r1[1:] = np.log(c[1:] / c[:-1])
    mat[:, 0] = r1
    for col_i, k in ((1, 2), (2, 3), (3, 6), (4, 12), (5, 24), (6, 48)):
        rk = np.full(n, np.nan, dtype=np.float64)
        if n > k:
            rk[k:] = np.log(c[k:] / c[:-k])
        mat[:, col_i] = rk
    ret_4 = np.full(n, np.nan, dtype=np.float64)
    if n > 4:
        ret_4[4:] = np.log(c[4:] / c[:-4])

    rv_6 = _rolling_mean_std_np(r1, 6, 2)
    rv_24 = _rolling_mean_std_np(r1, 24, 6)
    rv_48 = _rolling_mean_std_np(r1, 48, 12)
    rv_72 = _rolling_mean_std_np(r1, 72, 18)
    rv24_safe = np.maximum(rv_24, 1e-4)
    rv48_safe = np.maximum(rv_48, 1e-5)

    mat[:, 13] = rv_6
    mat[:, 14] = rv_24
    mat[:, 15] = rv_72
    mat[:, 16] = np.clip(rv_6 / rv48_safe, 0.0, 5.0)

    # Volatility-standardized returns for cross-sectional scale invariance
    zret_1 = np.clip(r1 / rv24_safe, -6.0, 6.0)
    zret_lag1 = _shift1d(zret_1, 1, fill=0.0)
    zret_lag1 = np.where(np.isnan(zret_lag1), 0.0, zret_lag1)
    zret_4 = np.clip(ret_4 / (rv24_safe * 2.0), -6.0, 6.0)

    mat[:, 7] = zret_1
    mat[:, 8] = zret_lag1
    mat[:, 9] = np.clip(mat[:, 1] / (rv24_safe * np.sqrt(2.0)), -6.0, 6.0)
    mat[:, 10] = zret_4
    mat[:, 11] = np.clip(mat[:, 4] / (rv24_safe * np.sqrt(12.0)), -6.0, 6.0)
    mat[:, 12] = np.clip(mat[:, 5] / (rv24_safe * np.sqrt(24.0)), -6.0, 6.0)

    c_roll20 = pd.Series(c, copy=False).rolling(20, min_periods=5)
    ma20 = c_roll20.mean().to_numpy(dtype=np.float64, copy=False)
    sd20 = c_roll20.std().to_numpy(dtype=np.float64, copy=False)
    sd20_safe = np.maximum(sd20, 1e-9)
    mat[:, 17] = np.clip((c - ma20) / sd20_safe, -5.0, 5.0)

    delta = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        delta[1:] = c[1:] - c[:-1]
    gain = _rolling_mean_np(np.maximum(delta, 0.0), 14, 4)
    loss = np.maximum(_rolling_mean_np(-np.minimum(delta, 0.0), 14, 4), 1e-9)
    mat[:, 18] = (100.0 - 100.0 / (1.0 + gain / loss)) / 100.0 - 0.5

    e8 = _ewm_mean_np(c, 8)
    e24 = _ewm_mean_np(c, 24)
    e72 = _ewm_mean_np(c, 72)
    mat[:, 19] = np.clip((e8 / e24 - 1.0) / rv24_safe, -6.0, 6.0)
    mat[:, 20] = np.clip((e24 / e72 - 1.0) / rv24_safe, -6.0, 6.0)

    hl_diff = h - lo
    span_floor = c * 1e-6
    bar_span = np.where(np.isnan(span_floor), hl_diff, np.maximum(hl_diff, span_floor))
    mat[:, 21] = (hl_diff / c) / rv24_safe
    mat[:, 22] = ((c - lo) / bar_span) * 2.0 - 1.0
    mat[:, 23] = (h - np.maximum(o, c)) / bar_span
    mat[:, 24] = (np.minimum(o, c) - lo) / bar_span

    # Perpetual Taker Order-Flow, Signed Volume & Exhaustion Divergence
    ti1 = np.clip((2.0 * tb - vol) / vol, -1.0, 1.0)
    ti_ema4 = _ewm_mean_np(ti1, 4)
    ti_ema12 = _ewm_mean_np(ti1, 12)
    mat[:, 25] = ti1
    mat[:, 26] = ti_ema4
    mat[:, 27] = ti_ema12
    mat[:, 28] = ti_ema4 - ti_ema12

    qv_ma = np.maximum(_rolling_mean_np(qvol, 24, 6), 1.0)
    qvol_rel = np.clip(qvol / qv_ma, 0.05, 15.0)
    mat[:, 29] = np.clip(ti1 * np.sqrt(qvol_rel), -4.0, 4.0)
    mat[:, 31] = np.clip(np.log(qvol_rel), -4.0, 4.0)

    tr_ma = np.maximum(_rolling_mean_np(ntrades, 24, 6), 1.0)
    mat[:, 32] = np.clip(np.log(np.clip(ntrades / tr_ma, 0.05, 15.0)), -4.0, 4.0)

    ti4_z = np.clip(_rolling_mean_np(ti1, 4, 2) / np.maximum(_rolling_mean_std_np(ti1, 24, 6), 1e-3), -4.0, 4.0)
    mat[:, 30] = np.clip(zret_4 - ti4_z, -6.0, 6.0)

    # Funding & Spot-Perp Basis (strictly causal <= bar close)
    if arr.funding_obs is not None:
        fnd = np.where(np.isnan(arr.funding_obs), 0.0, arr.funding_obs) * 1e4
    else:
        fnd = np.zeros(n, dtype=np.float64)
    mat[:, 33] = np.clip(fnd, -50.0, 50.0)
    f_ema24 = _ewm_mean_np(fnd, 3 * bars_per_8h)
    mat[:, 34] = np.clip(f_ema24, -50.0, 50.0)
    f_win = 9 * bars_per_8h
    f_mp = max(6, bars_per_8h)
    f_mn, f_sd = _rolling_mean_std_np(f_ema24, f_win, f_mp, return_mean=True)
    mat[:, 35] = np.clip((f_ema24 - f_mn) / np.maximum(f_sd, 0.05), -5.0, 5.0)

    if arr.spot_close is not None:
        sc = arr.spot_close
        valid_s = np.isfinite(sc) & (sc > 0.0)
        # Preserve gaps through lag and rolling features. A fabricated zero
        # basis would create false changes both now and four bars later.
        basis = np.where(valid_s, (c / np.where(valid_s, sc, 1.0) - 1.0) * 1e4, np.nan)
        mat[:, 36] = np.clip(basis, -150.0, 150.0)
        mat[:, 37] = np.clip(basis - _shift1d(basis, 4), -80.0, 80.0)
        b_roll24 = pd.Series(basis, copy=False).rolling(24, min_periods=6)
        b_mn = b_roll24.mean().to_numpy(dtype=np.float64, copy=False)
        b_sd = b_roll24.std().to_numpy(dtype=np.float64, copy=False)
        mat[:, 38] = np.clip((basis - b_mn) / np.maximum(b_sd, 0.2), -5.0, 5.0)
    else:
        mat[:, 36] = 0.0
        mat[:, 37] = 0.0
        mat[:, 38] = 0.0

    # Cross-Asset Peer Alignment strictly on matching open_sec timestamps (zero lookahead!)
    sorted_syms = sorted(bars_by_symbol.keys())
    n_peers = len(sorted_syms)
    r_mat = np.empty((n, n_peers), dtype=np.float64)
    t_mat = np.empty((n, n_peers), dtype=np.float64)
    btc_zr1 = np.zeros(n, dtype=np.float64)
    btc_zr4 = np.zeros(n, dtype=np.float64)
    btc_r1 = np.zeros(n, dtype=np.float64)
    btc_ti1 = np.zeros(n, dtype=np.float64)
    eth_zr1 = np.zeros(n, dtype=np.float64)
    eth_r1 = np.zeros(n, dtype=np.float64)
    eth_ti1 = np.zeros(n, dtype=np.float64)

    for j, psym in enumerate(sorted_syms):
        p_arr = _extract_bar_arrays_from_df(bars_by_symbol[psym], peer_only=True)
        p_osec, pc, pvol, ptb = _peer_dedup_sorted(p_arr)
        pn = p_osec.size
        pr1_raw = np.full(pn, np.nan, dtype=np.float64)
        if pn > 1:
            pr1_raw[1:] = np.log(pc[1:] / pc[:-1])
        pr1 = _reindex_int64_fill0(p_osec, pr1_raw, osec)
        r_mat[:, j] = pr1

        pti_raw = np.clip((2.0 * ptb - pvol) / pvol, -1.0, 1.0)
        pti = _reindex_int64_fill0(p_osec, pti_raw, osec)
        t_mat[:, j] = pti

        if psym == "BTCUSDT" or psym == "ETHUSDT":
            prv24 = np.maximum(_rolling_mean_std_np(pr1_raw, 24, 6), 1e-4)
            pzr1 = _reindex_int64_fill0(p_osec, np.clip(pr1_raw / prv24, -6.0, 6.0), osec)
            if psym == "BTCUSDT":
                btc_r1 = pr1
                btc_zr1 = pzr1
                pr4_raw = np.full(pn, np.nan, dtype=np.float64)
                if pn > 4:
                    pr4_raw[4:] = np.log(pc[4:] / pc[:-4])
                btc_zr4 = _reindex_int64_fill0(p_osec, np.clip(pr4_raw / (2.0 * prv24), -6.0, 6.0), osec)
                btc_ti1 = pti
            else:
                eth_r1 = pr1
                eth_zr1 = pzr1
                eth_ti1 = pti

    mat[:, 39] = btc_zr1
    mat[:, 40] = btc_zr4
    mat[:, 41] = eth_zr1
    mat[:, 43] = btc_ti1
    mat[:, 44] = eth_ti1

    if symbol == "BTCUSDT":
        res1 = r1 - eth_r1 * 0.7
    else:
        cov_b, var_b = _rolling_cov_var_np(r1, btc_r1, 48, 12)
        ratio = cov_b / np.maximum(var_b, 1e-8)
        beta_lag = _shift1d(ratio, 1, fill=1.0)
        beta_lag = np.clip(np.where(np.isnan(beta_lag), 1.0, beta_lag), 0.1, 3.0)
        res1 = r1 - beta_lag * btc_r1

    mat[:, 46] = np.clip(res1 / rv24_safe, -6.0, 6.0)
    mat[:, 47] = np.clip(_rolling_sum_np(res1, 6, 2) / (rv24_safe * np.sqrt(6.0)), -6.0, 6.0)

    if n_peers >= 2:
        sym_j = sorted_syms.index(symbol)
        mkt_mean = np.mean(r_mat, axis=1)
        disp = np.std(r_mat, axis=1)
        mat[:, 42] = np.clip(mkt_mean / rv24_safe, -6.0, 6.0)
        mat[:, 45] = np.mean(t_mat, axis=1)
        mat[:, 48] = disp
        mat[:, 49] = np.clip((r_mat[:, sym_j] - mkt_mean) / np.maximum(disp, 1e-4), -5.0, 5.0)
        if n_peers >= 3:
            denom_p = max(1.0, float(n_peers - 1))
            mat[:, 50] = (np.sum(r_mat <= r_mat[:, [sym_j]], axis=1) - 1.0) / denom_p - 0.5
            mat[:, 51] = (np.sum(t_mat <= t_mat[:, [sym_j]], axis=1) - 1.0) / denom_p - 0.5
        else:
            mat[:, 50] = 0.0
            mat[:, 51] = 0.0
    else:
        mat[:, 42] = zret_1
        mat[:, 45] = ti1
        mat[:, 48] = 0.0
        mat[:, 49] = 0.0
        mat[:, 50] = 0.0
        mat[:, 51] = 0.0

    sec_of_day = osec % 86_400
    hr = (sec_of_day // 3600).astype(np.float64) + ((sec_of_day % 3600) // 60).astype(np.float64) / 60.0
    dow = ((osec // 86_400 + 3) % 7).astype(np.float64)
    mat[:, 52] = np.sin(2.0 * np.pi * hr / 24.0)
    mat[:, 53] = np.cos(2.0 * np.pi * hr / 24.0)
    mat[:, 54] = np.sin(2.0 * np.pi * dow / 7.0)
    mat[:, 55] = np.cos(2.0 * np.pi * dow / 7.0)

    mat = np.where(np.isfinite(mat), mat, 0.0)
    return pd.DataFrame(mat, columns=PERP_INTRADAY_FEATURES)


@dataclass
class PortablePerpMLBundle:
    """Pickle-free 15m / 1h Perpetual Futures Classifier + Calibrated Expected Return."""

    bundle_dir: Path
    manifest: dict[str, Any]
    spec: dict[str, Any]
    cb_model: CatBoostClassifier

    @classmethod
    def load(cls, bundle_dir: str | Path) -> PortablePerpMLBundle:
        bdir = Path(bundle_dir)
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        cbm_bytes = (bdir / "model.cbm").read_bytes()
        spec_bytes = (bdir / "bundle.json").read_bytes()
        if _sha256_bytes(cbm_bytes) != manifest["files"]["model_cbm_sha256"]:
            raise ValueError(f"SHA-256 mismatch on {bdir / 'model.cbm'}")
        if _sha256_bytes(spec_bytes) != manifest["files"]["bundle_json_sha256"]:
            raise ValueError(f"SHA-256 mismatch on {bdir / 'bundle.json'}")
        cb = CatBoostClassifier()
        cb.load_model(str(bdir / "model.cbm"))
        return cls(
            bundle_dir=bdir,
            manifest=manifest,
            spec=json.loads(spec_bytes.decode("utf-8")),
            cb_model=cb,
        )

    @property
    def feature_columns(self) -> list[str]:
        return list(self.spec["feature_columns"])

    def predict_proba_and_expected_pct(self, X_df: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(prob_up, expected_return_pct)`` from a DataFrame or aligned NumPy array."""
        cols = self.spec["feature_columns"]
        if isinstance(X_df, np.ndarray):
            X = np.asarray(X_df, dtype=np.float64)
            if X.ndim == 1:
                X = X.reshape(1, -1)
            if X.ndim != 2 or X.shape[1] != len(cols):
                raise ValueError(f"Expected shape (n, {len(cols)}), got {X.shape}")
            if not np.isfinite(X).all():
                X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            X = np.ascontiguousarray(X, dtype=np.float64)
        else:
            X = np.ascontiguousarray(
                np.nan_to_num(X_df[list(cols)].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0),
                dtype=np.float64,
            )

        mean = np.asarray(self.spec["scaler_mean"], dtype=np.float64)
        std = np.asarray(self.spec["scaler_std"], dtype=np.float64)
        Xz = np.clip((X - mean) / np.maximum(std, 1e-9), -8.0, 8.0)

        logits = np.clip(
            Xz @ np.asarray(self.spec["logreg_coef"], dtype=np.float64) + float(self.spec["logreg_intercept"]),
            -30.0,
            30.0,
        )
        p_lr = 1.0 / (1.0 + np.exp(-logits))
        p_cb = np.asarray(
            self.cb_model.predict_proba(X, thread_count=1 if X.shape[0] <= 16 else -1)[:, 1],
            dtype=np.float64,
        )
        w_cb = float(self.spec["blend_w_cb"])
        p_raw = w_cb * p_cb + (1.0 - w_cb) * p_lr

        p_cal = np.clip(
            np.interp(
                p_raw,
                np.asarray(self.spec["isotonic_x"], dtype=np.float64),
                np.asarray(self.spec["isotonic_y"], dtype=np.float64),
            ),
            0.02,
            0.98,
        )
        mean_abs_pct = float(self.spec["mean_abs_move_pct"])
        exp_pct = (2.0 * p_cal - 1.0) * mean_abs_pct
        return p_cal, exp_pct


def train_portable_perp_bundle(
    bars_by_symbol: dict[str, pd.DataFrame],
    *,
    horizon_label: str,
    bar_seconds: int,
    target_symbols: list[str],
    output_root: Path,
    slot_name: str,
    bundle_version: str = "20261227_perp_v1",
    deadband_bps: float = 1.5,
    aux_train_symbols: list[str] | None = None,
) -> dict[str, Any]:
    """Train a cross-sectionally pooled (or single-symbol) Perpetual ML bundle on MacBook.

    All model selection (tree depth, LogReg C, CatBoost/LogReg blend weight,
    optional auxiliary peer-pooling on Train, isotonic calibration, and
    hysteresis threshold) occurs strictly on the chronological Validation split;
    the final 20% Holdout split is untouched.
    """
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from app.highfreq.econometric_tests import pesaran_timmermann_test

    X_tr_list, y_tr_list, r_tr_list, w_sym_list = [], [], [], []
    X_aux_list, y_aux_list, r_aux_list = [], [], []
    X_val_list, y_val_list, r_val_list = [], [], []
    X_ho_list, y_ho_list, r_ho_list = [], [], []
    ho_per_sym: dict[str, dict[str, Any]] = {}

    all_build_syms = list(dict.fromkeys(list(target_symbols) + list(aux_train_symbols or [])))
    target_set = set(target_symbols)

    for sym in all_build_syms:
        if sym not in bars_by_symbol:
            continue
        d = bars_by_symbol[sym].sort_values("open_sec").reset_index(drop=True)
        X_sym = build_perp_intraday_features(bars_by_symbol, sym, bar_seconds=bar_seconds)

        osec = d["open_sec"].to_numpy(dtype="int64")
        closes = d["close"].astype(float).to_numpy()
        px_map = pd.Series(closes, index=pd.Index(osec))
        nxt_px = px_map.reindex(pd.Index(osec + int(bar_seconds))).to_numpy(dtype=float)

        valid_px = np.isfinite(closes) & (closes > 0) & np.isfinite(nxt_px) & (nxt_px > 0)
        ret_bps = np.where(valid_px, ((nxt_px / np.maximum(closes, 1e-12)) - 1.0) * 1e4, np.nan)

        # Drop 80-bar warmup and neutral deadband rows AFTER computing causal rolling features
        sup_mask = (np.arange(len(d)) >= 80) & valid_px & (np.abs(ret_bps) > deadband_bps)
        sup_idx = np.flatnonzero(sup_mask)
        if len(sup_idx) < 400:
            continue

        n_s = len(sup_idx)
        i_tr = int(n_s * 0.65)
        i_val = int(n_s * 0.80)
        emb = 4

        tr_i = sup_idx[: max(50, i_tr - emb)]
        val_i = sup_idx[i_tr : max(i_tr + 30, i_val - emb)]
        ho_i = sup_idx[i_val:]

        X_np = X_sym[PERP_INTRADAY_FEATURES].to_numpy(dtype=float)
        y_np = (ret_bps > 0.0).astype(int)

        if sym in target_set:
            X_tr_list.append(X_np[tr_i])
            y_tr_list.append(y_np[tr_i])
            r_tr_list.append(ret_bps[tr_i])
            w_sym_list.append(np.ones(len(tr_i), dtype=float))

            X_val_list.append(X_np[val_i])
            y_val_list.append(y_np[val_i])
            r_val_list.append(ret_bps[val_i])

            X_ho_list.append(X_np[ho_i])
            y_ho_list.append(y_np[ho_i])
            r_ho_list.append(ret_bps[ho_i])
            ho_per_sym[sym] = {"X": X_np[ho_i], "y": y_np[ho_i], "r_bps": ret_bps[ho_i]}
        else:
            # Auxiliary peer symbols contribute ONLY their strictly historical Train window (<= 65%)
            X_aux_list.append(X_np[tr_i])
            y_aux_list.append(y_np[tr_i])
            r_aux_list.append(ret_bps[tr_i])

    if not X_tr_list:
        raise ValueError(f"Insufficient training data for {slot_name}")

    X_tr_base = np.vstack(X_tr_list)
    y_tr_base = np.concatenate(y_tr_list)
    r_tr_base = np.concatenate(r_tr_list)
    X_val = np.vstack(X_val_list)
    y_val = np.concatenate(y_val_list)
    r_val = np.concatenate(r_val_list)
    X_ho = np.vstack(X_ho_list)
    y_ho = np.concatenate(y_ho_list)
    r_ho = np.concatenate(r_ho_list)

    if X_aux_list:
        X_tr_pool = np.vstack([X_tr_base] + X_aux_list)
        y_tr_pool = np.concatenate([y_tr_base] + y_aux_list)
        r_tr_pool = np.concatenate([r_tr_base] + r_aux_list)
        mult_pool = np.concatenate([
            np.full(len(X_tr_base), 1.8, dtype=float),
            np.full(len(X_tr_pool) - len(X_tr_base), 0.7, dtype=float),
        ])
        train_regimes = [
            ("single", X_tr_base, y_tr_base, r_tr_base, np.ones(len(X_tr_base), dtype=float)),
            ("pooled_peers", X_tr_pool, y_tr_pool, r_tr_pool, mult_pool),
        ]
    else:
        train_regimes = [
            ("single", X_tr_base, y_tr_base, r_tr_base, np.ones(len(X_tr_base), dtype=float)),
        ]

    best_regime_tuple = None
    best_regime_brier = 1e9
    for reg_name, xtr_c, ytr_c, rtr_c, smult in train_regimes:
        w_c = np.power(np.clip(np.abs(rtr_c), 1.0, 120.0), 0.35) * smult
        mn_c = np.mean(xtr_c, axis=0)
        sd_c = np.maximum(np.std(xtr_c, axis=0), 1e-6)
        xtr_zc = np.clip((xtr_c - mn_c) / sd_c, -8.0, 8.0)
        xval_zc = np.clip((X_val - mn_c) / sd_c, -8.0, 8.0)

        b_lr, b_lr_l = None, 1e9
        for c_reg in (0.03, 0.15, 0.50):
            cand_lr = LogisticRegression(C=c_reg, max_iter=500, random_state=42)
            cand_lr.fit(xtr_zc, ytr_c, sample_weight=w_c)
            pv_lr = cand_lr.predict_proba(xval_zc)[:, 1]
            bl = float(np.mean((y_val - pv_lr) ** 2))
            if bl < b_lr_l:
                b_lr_l, b_lr = bl, cand_lr
        assert b_lr is not None
        plr_v = b_lr.predict_proba(xval_zc)[:, 1]

        b_cb, b_cb_l = None, 1e9
        for depth, l2_reg in ((4, 25.0), (5, 20.0)):
            cand_cb = CatBoostClassifier(
                iterations=700,
                depth=depth,
                learning_rate=0.03,
                l2_leaf_reg=l2_reg,
                random_seed=42,
                verbose=0,
            )
            cand_cb.fit(xtr_c, ytr_c, sample_weight=w_c, eval_set=(X_val, y_val), early_stopping_rounds=90, verbose=False)
            pv_cb = cand_cb.predict_proba(X_val)[:, 1]
            bc = float(np.mean((y_val - pv_cb) ** 2))
            if bc < b_cb_l:
                b_cb_l, b_cb = bc, cand_cb
        assert b_cb is not None
        pcb_v = b_cb.predict_proba(X_val)[:, 1]

        bw, bb = 0.5, 1e9
        for wc in (0.0, 0.25, 0.50, 0.75, 1.0):
            br = float(np.mean((y_val - (wc * pcb_v + (1.0 - wc) * plr_v)) ** 2))
            if br < bb:
                bb, bw = br, wc
        if bb < best_regime_brier:
            best_regime_brier = bb
            best_regime_tuple = (reg_name, xtr_c, r_tr_base, mn_c, sd_c, b_lr, b_cb, bw, plr_v, pcb_v)

    assert best_regime_tuple is not None
    selected_regime, X_tr, r_tr_for_mag, mean, std, lr, cb, best_w, p_lr_val, p_cb_val = best_regime_tuple
    r_tr = r_tr_for_mag
    X_ho_z = np.clip((X_ho - mean) / std, -8.0, 8.0)
    p_lr_ho = lr.predict_proba(X_ho_z)[:, 1]
    p_cb_ho = cb.predict_proba(X_ho)[:, 1]

    p_raw_val = best_w * p_cb_val + (1.0 - best_w) * p_lr_val
    p_raw_ho = best_w * p_cb_ho + (1.0 - best_w) * p_lr_ho

    iso = IsotonicRegression(y_min=0.03, y_max=0.97, out_of_bounds="clip")
    iso.fit(p_raw_val, y_val.astype(float))
    iso_x = [float(x) for x in iso.X_thresholds_]
    iso_y = [float(y) for y in iso.y_thresholds_]
    if len(iso_x) < 2:
        iso_x, iso_y = [0.0, 1.0], [0.45, 0.55]

    p_cal_val = np.clip(np.interp(p_raw_val, iso_x, iso_y), 0.02, 0.98)
    p_cal_ho = np.clip(np.interp(p_raw_ho, iso_x, iso_y), 0.02, 0.98)

    # Choose probability hysteresis threshold on validation fold
    best_ent = 0.53
    best_val_edge = -1e9
    for ent in (0.525, 0.535, 0.545, 0.56):
        act = np.where(p_cal_val >= ent, 1.0, np.where(p_cal_val <= 1.0 - ent, -1.0, 0.0))
        n_act = int(np.sum(act != 0.0))
        if n_act >= max(30, len(r_val) // 25):
            edge = float(np.mean((act * r_val)[act != 0.0]))
            if edge > best_val_edge:
                best_val_edge = edge
                best_ent = ent

    acc_ho = float(np.mean((p_cal_ho >= 0.5).astype(int) == y_ho) * 100.0)
    auc_ho = float(roc_auc_score(y_ho, p_cal_ho)) if len(np.unique(y_ho)) > 1 else 0.5
    ece_ho = _expected_calibration_error(y_ho.astype(float), p_cal_ho)

    conf = np.abs(p_cal_ho - 0.5)
    top20_m = conf >= float(np.quantile(conf, 0.80))
    acc_top20 = float(np.mean((p_cal_ho[top20_m] >= 0.5).astype(int) == y_ho[top20_m]) * 100.0) if np.any(top20_m) else acc_ho

    # Big-move accuracy (|r| >= median |r_ho|)
    big_m = np.abs(r_ho) >= float(np.median(np.abs(r_ho)))
    acc_big = float(np.mean((p_cal_ho[big_m] >= 0.5).astype(int) == y_ho[big_m]) * 100.0) if np.any(big_m) else acc_ho

    mean_abs_pct = float(np.mean(np.abs(r_tr)) / 100.0)
    exp_ho_pct = (2.0 * p_cal_ho - 1.0) * mean_abs_pct
    pt = pesaran_timmermann_test(r_ho, exp_ho_pct)

    per_sym_acc: dict[str, float] = {}
    for sym, sh in ho_per_sym.items():
        xz_s = np.clip((sh["X"] - mean) / std, -8.0, 8.0)
        plr_s = 1.0 / (1.0 + np.exp(-np.clip(xz_s @ lr.coef_[0] + float(lr.intercept_[0]), -30.0, 30.0)))
        pcb_s = cb.predict_proba(sh["X"])[:, 1]
        p_s = np.clip(np.interp(best_w * pcb_s + (1.0 - best_w) * plr_s, iso_x, iso_y), 0.02, 0.98)
        per_sym_acc[sym] = round(float(np.mean((p_s >= 0.5).astype(int) == sh["y"]) * 100.0), 2)

    bdir = output_root / slot_name / bundle_version
    bdir.mkdir(parents=True, exist_ok=True)
    cbm_fp = bdir / "model.cbm"
    cb.save_model(str(cbm_fp))

    spec = {
        "schema": "neucast.portable_perp_intraday_bundle.v1",
        "slot": slot_name,
        "horizon_label": horizon_label,
        "bar_seconds": int(bar_seconds),
        "symbols": list(target_symbols),
        "bundle_version": bundle_version,
        "feature_columns": list(PERP_INTRADAY_FEATURES),
        "scaler_mean": [float(v) for v in mean],
        "scaler_std": [float(v) for v in std],
        "logreg_coef": [float(v) for v in lr.coef_[0]],
        "logreg_intercept": float(lr.intercept_[0]),
        "blend_w_cb": float(best_w),
        "isotonic_x": iso_x,
        "isotonic_y": iso_y,
        "mean_abs_move_pct": mean_abs_pct,
        "hysteresis_enter": float(best_ent),
        "hysteresis_exit": round(max(0.50, float(best_ent) - 0.025), 3),
    }
    spec_fp = bdir / "bundle.json"
    spec_fp.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    metrics = {
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_val)),
        "n_holdout": int(len(X_ho)),
        "selected_train_regime": selected_regime,
        "blend_w_cb": float(best_w),
        "holdout_dir_acc_pct": round(acc_ho, 2),
        "holdout_top20_conf_acc_pct": round(acc_top20, 2),
        "holdout_big_move_acc_pct": round(acc_big, 2),
        "holdout_roc_auc": round(auc_ho, 4),
        "holdout_ece": round(ece_ho, 4),
        "pesaran_timmermann_z": pt["pt_stat"],
        "pesaran_timmermann_pvalue": pt["p_value_one_sided"],
        "per_symbol_holdout_dir_acc_pct": per_sym_acc,
    }
    manifest = {
        "schema": "neucast.portable_perp_intraday_manifest.v1",
        "trained_on": "MacBook-AppleSilicon-Local",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "slot": slot_name,
        "horizon_label": horizon_label,
        "bundle_version": bundle_version,
        "files": {
            "model_cbm_sha256": _sha256_bytes(cbm_fp.read_bytes()),
            "bundle_json_sha256": _sha256_bytes(spec_fp.read_bytes()),
        },
        "metrics": metrics,
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    ptr = {
        "slot": slot_name,
        "horizon_label": horizon_label,
        "active_version": bundle_version,
        "bundle_relpath": f"{slot_name}/{bundle_version}",
        "updated_at_utc": manifest["trained_at_utc"],
        "metrics": metrics,
    }
    (output_root / slot_name / ".active.json").write_text(json.dumps(ptr, indent=2) + "\n", encoding="utf-8")
    return ptr
