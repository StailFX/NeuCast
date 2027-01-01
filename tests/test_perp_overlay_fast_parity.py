"""Comprehensive <1e-12 parity, edge-case, keep-alive pool & benchmark tests for fast 15m/1h perp overlay."""
from __future__ import annotations

import http.server
import json
import socketserver
import ssl
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from app.highfreq import multi_horizon_arena as arena
from app.highfreq.high_leverage_futures import _compute_trailing_atr_pct
from app.highfreq.portable_perp_bundle import (
    PERP_INTRADAY_FEATURES,
    attach_funding_and_spot_to_perp_bars,
    build_perp_intraday_features,
    build_perp_intraday_features_latest,
)
from app.highfreq.stream import perp_overlay
from app.highfreq.stream.bundle_cache import MAJORS, BundleCache
from app.highfreq.stream.perp_overlay import (
    _KLINE_COLS,
    _evaluate_1h,
    _evaluate_15m,
    _pooled_http_get_json,
)
from tests import test_stream_bundle_cache as bundle_fixtures
from tests.test_stream_bundle_cache import _write_perp_bundle
from tests.test_stream_perp_overlay import _build_full_series, _spot_bars_from_klines


# ---------------------------------------------------------------------------
# Reference legacy pandas implementations (exact pre-optimization behavior)
# ---------------------------------------------------------------------------


def _legacy_attach_funding_and_spot(
    perp_df: pd.DataFrame,
    *,
    bar_seconds: int,
    funding_rows: list[tuple[int, float]] | list[list[Any]] | None = None,
    spot_rows: list[tuple[int, float]] | list[list[Any]] | None = None,
) -> pd.DataFrame:
    df = perp_df.drop_duplicates("open_sec").sort_values("open_sec").reset_index(drop=True).copy()
    if df.empty:
        df["funding_obs"] = pd.Series(dtype=float)
        df["spot_close"] = pd.Series(dtype=float)
        return df

    close_sec = df["open_sec"].astype("int64") + int(bar_seconds)
    if funding_rows:
        fdf = pd.DataFrame(funding_rows, columns=["f_ms", "rate"])
        fdf["f_ms"] = fdf["f_ms"].astype("int64")
        fdf = fdf.drop_duplicates("f_ms").sort_values("f_ms")
        merged = pd.merge_asof(
            pd.DataFrame({"close_ms": close_sec * 1000}),
            fdf,
            left_on="close_ms",
            right_on="f_ms",
            direction="backward",
        )
        df["funding_obs"] = merged["rate"].astype(float).fillna(0.0).to_numpy(dtype=float)
    elif "funding_obs" not in df.columns:
        df["funding_obs"] = 0.0

    if spot_rows:
        sdf = pd.DataFrame(spot_rows, columns=["s_open_sec", "spot_close"])
        sdf["s_close_sec"] = sdf["s_open_sec"].astype("int64") + int(bar_seconds)
        sdf = sdf.drop_duplicates("s_close_sec").sort_values("s_close_sec").reset_index(drop=True)
        left_s = pd.DataFrame({"close_sec": close_sec})
        merged_s = pd.merge_asof(
            left_s,
            sdf[["s_close_sec", "spot_close"]],
            left_on="close_sec",
            right_on="s_close_sec",
            direction="backward",
            tolerance=int(bar_seconds),
        )
        df["spot_close"] = merged_s["spot_close"].astype(float).to_numpy(dtype=float)
    return df


def _legacy_build_perp_intraday_features(
    bars_by_symbol: dict[str, pd.DataFrame],
    symbol: str,
    *,
    bar_seconds: int = 3600,
) -> pd.DataFrame:
    if symbol not in bars_by_symbol:
        raise KeyError(f"Symbol {symbol!r} not in bars_by_symbol")

    d = bars_by_symbol[symbol].sort_values("open_sec").reset_index(drop=True)
    if d.empty:
        return pd.DataFrame(columns=PERP_INTRADAY_FEATURES)

    osec = d["open_sec"].to_numpy(dtype="int64")
    idx_sec = pd.Index(osec)
    bars_per_8h = max(1, int(round(28_800 / max(60, int(bar_seconds)))))

    o = d["open"].astype(float).clip(lower=1e-9)
    h = d["high"].astype(float).clip(lower=1e-9)
    lo = d["low"].astype(float).clip(lower=1e-9)
    c = d["close"].astype(float).clip(lower=1e-9)
    vol = d["vol"].astype(float).clip(lower=1e-9)
    qvol = (d["qvol"].astype(float) if "qvol" in d.columns else (vol * c)).clip(lower=1.0)
    ntrades = (d["n_trades"].astype(float) if "n_trades" in d.columns else pd.Series(100.0, index=d.index)).clip(lower=1.0)
    tb = (d["taker_buy"].astype(float) if "taker_buy" in d.columns else 0.5 * vol).clip(lower=0.0)

    f = pd.DataFrame(index=d.index)
    r1 = np.log(c / c.shift(1))
    for k in (1, 2, 3, 6, 12, 24, 48):
        f[f"ret_{k}"] = np.log(c / c.shift(k))

    f["rv_6"] = r1.rolling(6, min_periods=2).std()
    f["rv_24"] = r1.rolling(24, min_periods=6).std()
    f["rv_72"] = r1.rolling(72, min_periods=18).std()
    rv24_safe = f["rv_24"].clip(lower=1e-4)
    f["vol_ratio_6_48"] = (f["rv_6"] / r1.rolling(48, min_periods=12).std().clip(lower=1e-5)).clip(0.0, 5.0)

    f["zret_1"] = (r1 / rv24_safe).clip(-6.0, 6.0)
    f["zret_lag1"] = f["zret_1"].shift(1).fillna(0.0)
    f["zret_2"] = (f["ret_2"] / (rv24_safe * np.sqrt(2.0))).clip(-6.0, 6.0)
    f["zret_4"] = (np.log(c / c.shift(4)) / (rv24_safe * 2.0)).clip(-6.0, 6.0)
    f["zret_12"] = (f["ret_12"] / (rv24_safe * np.sqrt(12.0))).clip(-6.0, 6.0)
    f["zret_24"] = (f["ret_24"] / (rv24_safe * np.sqrt(24.0))).clip(-6.0, 6.0)

    ma20 = c.rolling(20, min_periods=5).mean()
    sd20 = c.rolling(20, min_periods=5).std().clip(lower=1e-9)
    f["bb_z20"] = ((c - ma20) / sd20).clip(-5.0, 5.0)

    delta = c.diff()
    gain = delta.clip(lower=0.0).rolling(14, min_periods=4).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=4).mean().clip(lower=1e-9)
    f["rsi_14"] = (100.0 - 100.0 / (1.0 + gain / loss)) / 100.0 - 0.5

    e8 = c.ewm(span=8, adjust=False).mean()
    e24 = c.ewm(span=24, adjust=False).mean()
    e72 = c.ewm(span=72, adjust=False).mean()
    f["ema8_24_diff"] = ((e8 / e24 - 1.0) / rv24_safe).clip(-6.0, 6.0)
    f["ema24_72_diff"] = ((e24 / e72 - 1.0) / rv24_safe).clip(-6.0, 6.0)

    bar_span = (h - lo).clip(lower=c * 1e-6)
    f["hl_range"] = ((h - lo) / c) / rv24_safe
    f["close_loc_in_bar"] = ((c - lo) / bar_span) * 2.0 - 1.0
    f["upper_wick_frac"] = (h - np.maximum(o, c)) / bar_span
    f["lower_wick_frac"] = (np.minimum(o, c) - lo) / bar_span

    ti1 = ((2.0 * tb - vol) / vol).clip(-1.0, 1.0)
    f["taker_imb_1"] = ti1
    f["taker_imb_ema4"] = ti1.ewm(span=4, adjust=False).mean()
    f["taker_imb_ema12"] = ti1.ewm(span=12, adjust=False).mean()
    f["taker_accel"] = f["taker_imb_ema4"] - f["taker_imb_ema12"]

    qv_ma = qvol.rolling(24, min_periods=6).mean().clip(lower=1.0)
    qvol_rel = (qvol / qv_ma).clip(0.05, 15.0)
    f["qvol_z24"] = np.log(qvol_rel).clip(-4.0, 4.0)
    f["signed_qvol_z24"] = (ti1 * np.sqrt(qvol_rel)).clip(-4.0, 4.0)

    tr_ma = ntrades.rolling(24, min_periods=6).mean().clip(lower=1.0)
    f["trades_z24"] = np.log((ntrades / tr_ma).clip(0.05, 15.0)).clip(-4.0, 4.0)

    ti4_z = (ti1.rolling(4, min_periods=2).mean() / ti1.rolling(24, min_periods=6).std().clip(lower=1e-3)).clip(-4.0, 4.0)
    f["px_vs_taker_div4"] = (f["zret_4"] - ti4_z).clip(-6.0, 6.0)

    if "funding_obs" in d.columns:
        fnd = d["funding_obs"].astype(float).fillna(0.0) * 1e4
    else:
        fnd = pd.Series(0.0, index=d.index)
    f["funding_last"] = fnd.clip(-50.0, 50.0)
    f_ema24 = fnd.ewm(span=3 * bars_per_8h, adjust=False).mean()
    f["funding_ema24h"] = f_ema24.clip(-50.0, 50.0)
    f_win = 9 * bars_per_8h
    f_sd = f_ema24.rolling(f_win, min_periods=max(6, bars_per_8h)).std().clip(lower=0.05)
    f["funding_z3d"] = ((f_ema24 - f_ema24.rolling(f_win, min_periods=max(6, bars_per_8h)).mean()) / f_sd).clip(-5.0, 5.0)

    if "spot_close" in d.columns:
        sc = d["spot_close"].astype(float)
        valid_s = np.isfinite(sc) & (sc > 0.0)
        basis = ((c / sc.where(valid_s)) - 1.0) * 1e4
    else:
        basis = pd.Series(0.0, index=d.index)
    f["basis_bps"] = basis.clip(-150.0, 150.0)
    f["basis_chg4"] = (basis - basis.shift(4)).clip(-80.0, 80.0)
    b_sd = basis.rolling(24, min_periods=6).std().clip(lower=0.2)
    f["basis_z24"] = ((basis - basis.rolling(24, min_periods=6).mean()) / b_sd).clip(-5.0, 5.0)

    peer_r1_cols = []
    peer_ti1_cols = []
    btc_zr1 = pd.Series(0.0, index=idx_sec)
    btc_zr4 = pd.Series(0.0, index=idx_sec)
    btc_r1 = pd.Series(0.0, index=idx_sec)
    btc_ti1 = pd.Series(0.0, index=idx_sec)
    eth_zr1 = pd.Series(0.0, index=idx_sec)
    eth_r1 = pd.Series(0.0, index=idx_sec)
    eth_ti1 = pd.Series(0.0, index=idx_sec)

    sorted_syms = sorted(bars_by_symbol.keys())
    for psym in sorted_syms:
        pdf = bars_by_symbol[psym]
        p_sorted = pdf.drop_duplicates("open_sec").sort_values("open_sec").set_index("open_sec")
        pc = p_sorted["close"].astype(float).clip(lower=1e-9)
        pr1_raw = np.log(pc / pc.shift(1))
        prv24 = pr1_raw.rolling(24, min_periods=6).std().clip(lower=1e-4)
        pr1 = pr1_raw.reindex(idx_sec).fillna(0.0)
        pzr1 = (pr1_raw / prv24).clip(-6.0, 6.0).reindex(idx_sec).fillna(0.0)
        peer_r1_cols.append(pr1.to_numpy(dtype=float))

        pvol = p_sorted["vol"].astype(float).clip(lower=1e-9)
        ptb = p_sorted["taker_buy"].astype(float) if "taker_buy" in p_sorted.columns else 0.5 * pvol
        pti = ((2.0 * ptb - pvol) / pvol).clip(-1.0, 1.0).reindex(idx_sec).fillna(0.0)
        peer_ti1_cols.append(pti.to_numpy(dtype=float))
        if psym == "BTCUSDT":
            btc_r1 = pr1
            btc_zr1 = pzr1
            btc_zr4 = (np.log(pc / pc.shift(4)) / (2.0 * prv24)).clip(-6.0, 6.0).reindex(idx_sec).fillna(0.0)
            btc_ti1 = pti
        elif psym == "ETHUSDT":
            eth_r1 = pr1
            eth_zr1 = pzr1
            eth_ti1 = pti

    f["btc_zret_1"] = btc_zr1.to_numpy(dtype=float)
    f["btc_zret_4"] = btc_zr4.to_numpy(dtype=float)
    f["eth_zret_1"] = eth_zr1.to_numpy(dtype=float)
    f["btc_taker_imb_1"] = btc_ti1.to_numpy(dtype=float)
    f["eth_taker_imb_1"] = eth_ti1.to_numpy(dtype=float)

    btc_s = pd.Series(btc_r1.to_numpy(dtype=float), index=d.index)
    cov_b = r1.rolling(48, min_periods=12).cov(btc_s)
    var_b = btc_s.rolling(48, min_periods=12).var().clip(lower=1e-8)
    beta_lag = (cov_b / var_b).shift(1).fillna(1.0).clip(0.1, 3.0)
    if symbol == "BTCUSDT":
        res1 = r1 - eth_r1.to_numpy(dtype=float) * 0.7
    else:
        res1 = r1 - beta_lag * btc_s
    f["resid_ret_1"] = (res1 / rv24_safe).clip(-6.0, 6.0)
    f["resid_ret_6"] = (res1.rolling(6, min_periods=2).sum() / (rv24_safe * np.sqrt(6.0))).clip(-6.0, 6.0)

    if len(peer_r1_cols) >= 2:
        r_mat = np.column_stack(peer_r1_cols)
        t_mat = np.column_stack(peer_ti1_cols)
        sym_j = sorted_syms.index(symbol)
        mkt_mean = np.mean(r_mat, axis=1)
        disp = np.std(r_mat, axis=1)
        f["mkt_ret_1"] = (mkt_mean / rv24_safe.to_numpy(dtype=float)).clip(-6.0, 6.0)
        f["mkt_taker_imb_1"] = np.mean(t_mat, axis=1)
        f["cs_disp_1"] = disp
        f["cs_zret_1"] = np.clip((r_mat[:, sym_j] - mkt_mean) / np.maximum(disp, 1e-4), -5.0, 5.0)
        n_p = r_mat.shape[1]
        if n_p >= 3:
            f["cs_rank_ret_1"] = (np.sum(r_mat <= r_mat[:, [sym_j]], axis=1) - 1.0) / max(1.0, float(n_p - 1)) - 0.5
            f["cs_rank_taker_1"] = (np.sum(t_mat <= t_mat[:, [sym_j]], axis=1) - 1.0) / max(1.0, float(n_p - 1)) - 0.5
        else:
            f["cs_rank_ret_1"] = 0.0
            f["cs_rank_taker_1"] = 0.0
    else:
        f["mkt_ret_1"] = f["zret_1"]
        f["mkt_taker_imb_1"] = f["taker_imb_1"]
        f["cs_disp_1"] = 0.0
        f["cs_zret_1"] = 0.0
        f["cs_rank_ret_1"] = 0.0
        f["cs_rank_taker_1"] = 0.0

    dt = pd.to_datetime(osec, unit="s", utc=True)
    hr = dt.hour.to_numpy(dtype=float) + dt.minute.to_numpy(dtype=float) / 60.0
    dow = dt.dayofweek.to_numpy(dtype=float)
    f["hr_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    f["hr_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    f["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    f["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    return f[PERP_INTRADAY_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _legacy_evaluate_15m(bundles, bars_15m, raw, last_open_sec):
    perp_frames = {
        sym: _legacy_attach_funding_and_spot(
            pd.DataFrame(raw[sym][0], columns=_KLINE_COLS),
            bar_seconds=900,
            funding_rows=raw[sym][1],
            spot_rows=[[int(b["bucket_sec"]), float(b["microprice_close"])] for b in bars_15m[sym]],
        )
        for sym in MAJORS
    }
    if any(not arena._valid_forward_frame(perp_frames[sym], 900, last_open_sec) for sym in MAJORS):
        return None
    overlay, atr_pct = {}, {}
    for sym in MAJORS:
        p_bundle = bundles[sym]
        p_up, exp_pct = p_bundle.predict_proba_and_expected_pct(
            _legacy_build_perp_intraday_features(perp_frames, sym, bar_seconds=900).iloc[[-1]]
        )
        overlay[sym] = (float(p_up[-1]), float(exp_pct[-1] * 100.0))
        atr_pct[sym] = float(_compute_trailing_atr_pct(perp_frames[sym][perp_frames[sym].open_sec <= last_open_sec])[-1])
    return {"overlay": overlay, "atr_pct": atr_pct}


def _legacy_evaluate_1h(bundle, symbols, raw, close_sec, last_open_sec):
    if any(len(raw[sym][0]) < 80 for sym in symbols):
        return []
    perp_frames = {
        sym: _legacy_attach_funding_and_spot(
            pd.DataFrame(raw[sym][0], columns=_KLINE_COLS),
            bar_seconds=3600,
            funding_rows=raw[sym][1],
        )
        for sym in symbols
    }
    secs = sorted(set.intersection(*(set(d["open_sec"].astype("int64").tolist()) for d in perp_frames.values())))
    if len(secs) < 80 or secs[-1] != last_open_sec or any(not arena._valid_forward_frame(d, 3600, last_open_sec) for d in perp_frames.values()):
        return []
    aligned = {s: perp_frames[s][perp_frames[s]["open_sec"].isin(secs)].reset_index(drop=True) for s in sorted(perp_frames)}
    signals: list[dict[str, Any]] = []
    for sym in (s for s in aligned if s in MAJORS):
        p_arr, e_arr = bundle.predict_proba_and_expected_pct(
            _legacy_build_perp_intraday_features(aligned, sym, bar_seconds=3600).iloc[[-1]]
        )
        signals.append(
            dict(
                horizon="1h",
                symbol=sym,
                close_sec=int(close_sec),
                prob_up=float(p_arr[-1]),
                pred_bps=float(e_arr[-1]) * 100.0,
                weight=0.0,
                atr_pct=float(_compute_trailing_atr_pct(aligned[sym])[-1]),
            )
        )
    return signals


def _raw_from_klines_and_funding(
    symbols: tuple[str, ...],
    klines: dict[str, list[list[Any]]],
    funding: dict[str, list[dict[str, Any]]],
    *,
    close_sec: int,
    f_limit: int,
) -> dict[str, tuple[list[list[float]], list[tuple[int, float]]]]:
    cutoff_ms = close_sec * 1000
    raw: dict[str, tuple[list[list[float]], list[tuple[int, float]]]] = {}
    for sym in symbols:
        rows = [
            [
                int(x[0]) // 1000,
                float(x[1]),
                float(x[2]),
                float(x[3]),
                float(x[4]),
                float(x[5]),
                float(x[7]),
                int(x[8]),
                float(x[9]),
            ]
            for x in klines[sym]
            if int(x[6]) <= cutoff_ms
        ]
        frows = [
            (int(r["fundingTime"]), float(r["fundingRate"]))
            for r in funding[sym]
            if int(r["fundingTime"]) <= cutoff_ms
        ][-f_limit:]
        raw[sym] = (rows, frows)
    return raw


# ---------------------------------------------------------------------------
# 1. attach_funding_and_spot_to_perp_bars parity tests
# ---------------------------------------------------------------------------


def test_attach_funding_and_spot_exact_parity_all_edge_cases() -> None:
    # Empty DataFrame
    empty_df = pd.DataFrame(columns=_KLINE_COLS)
    got_empty = attach_funding_and_spot_to_perp_bars(empty_df, bar_seconds=900, funding_rows=[(1_000, 0.001)], spot_rows=[(100, 50.0)])
    ref_empty = _legacy_attach_funding_and_spot(empty_df, bar_seconds=900, funding_rows=[(1_000, 0.001)], spot_rows=[(100, 50.0)])
    pd.testing.assert_frame_equal(got_empty, ref_empty, check_exact=True)

    # Out-of-order + duplicate perp rows, out-of-order + duplicate funding/spot rows,
    # exact boundary tolerance == bar_seconds vs bar_seconds + 1, NaN funding rate
    bar_sec = 900
    base = 1_700_006_400
    raw_df = pd.DataFrame(
        {
            "open_sec": [base + 3 * bar_sec, base, base + bar_sec, base + bar_sec, base + 2 * bar_sec, base + 5 * bar_sec],
            "open": [103.0, 100.0, 101.0, 999.0, 102.0, 105.0],
            "high": [104.0, 101.0, 102.0, 999.0, 103.0, 106.0],
            "low": [102.0, 99.0, 100.0, 999.0, 101.0, 104.0],
            "close": [103.5, 100.5, 101.5, 999.0, 102.5, 105.5],
            "vol": [10.0] * 6,
            "qvol": [1000.0] * 6,
            "n_trades": [50] * 6,
            "taker_buy": [5.0] * 6,
        }
    )
    raw_copy = raw_df.copy(deep=True)

    c0_ms = (base + bar_sec) * 1000
    c1_ms = (base + 2 * bar_sec) * 1000
    c2_ms = (base + 3 * bar_sec) * 1000
    funding_rows = [
        (c1_ms, 0.0002),
        (c0_ms + 1, 0.00015),  # strictly after bar 0 close -> must NOT apply to bar 0
        (c1_ms, 0.9999),       # duplicate key -> keep='first' keeps 0.0002!
        (c2_ms, float("nan")), # NaN funding rate -> filled to 0.0
        (c0_ms, 0.0001),       # exact inclusive ms cutoff for bar 0
    ]
    # Spot rows:
    # - base: matches bar 0 (diff 0) AND bar 1 (diff == bar_sec -> exact inclusive tolerance!)
    # - base - 1: for bar 2 (close = base + 3*bar_sec) -> diff = 2*bar_sec + 1 > bar_sec -> NaN!
    # - base + 4*bar_sec - 1: for bar 5 (close = base + 6*bar_sec) -> diff = bar_sec + 1 -> NaN!
    # - duplicate s_open_sec=base must keep FIRST (99.8, not 777.0)
    spot_rows = [
        (base + 4 * bar_sec - 1, 104.9),
        (base, 99.8),
        (base, 777.0),
    ]

    got = attach_funding_and_spot_to_perp_bars(raw_df, bar_seconds=bar_sec, funding_rows=funding_rows, spot_rows=spot_rows)
    ref = _legacy_attach_funding_and_spot(raw_df, bar_seconds=bar_sec, funding_rows=funding_rows, spot_rows=spot_rows)
    pd.testing.assert_frame_equal(got, ref, check_exact=False, atol=0.0, rtol=0.0)
    # Caller DataFrame must not be mutated
    pd.testing.assert_frame_equal(raw_df, raw_copy, check_exact=True)

    # Verify exact boundary semantics explicitly:
    # Bar 1 (open=base+bar_sec) matched spot from open=base (age == bar_sec <= tol)
    assert got.loc[1, "spot_close"] == pytest.approx(99.8, abs=0.0)
    # Bar 2 (open=base+2*bar_sec) has age 2*bar_sec > tol -> NaN
    assert np.isnan(got.loc[2, "spot_close"])
    # Bar 4 (open=base+5*bar_sec, close=base+6*bar_sec) vs spot close=base+5*bar_sec-1 -> diff=bar_sec+1 -> NaN!
    assert np.isnan(got.loc[4, "spot_close"])

    # Empty funding_rows & spot_rows preserve existing funding_obs if present, else set 0.0
    got_none = attach_funding_and_spot_to_perp_bars(raw_df, bar_seconds=bar_sec, funding_rows=[], spot_rows=[])
    ref_none = _legacy_attach_funding_and_spot(raw_df, bar_seconds=bar_sec, funding_rows=[], spot_rows=[])
    pd.testing.assert_frame_equal(got_none, ref_none, check_exact=True)
    assert "spot_close" not in got_none.columns

    raw_with_f = raw_df.copy()
    raw_with_f["funding_obs"] = 0.00042
    got_keep_f = attach_funding_and_spot_to_perp_bars(raw_with_f, bar_seconds=bar_sec, funding_rows=None, spot_rows=None)
    ref_keep_f = _legacy_attach_funding_and_spot(raw_with_f, bar_seconds=bar_sec, funding_rows=None, spot_rows=None)
    pd.testing.assert_frame_equal(got_keep_f, ref_keep_f, check_exact=True)


# ---------------------------------------------------------------------------
# 2. All 56 features < 1e-12 parity on 3-sym 15m & 15-sym 1h stress universes
# ---------------------------------------------------------------------------


def _make_15m_stress_universe(seed: int = 314) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base_sec = 1_700_006_400
    n = 120
    bars: dict[str, pd.DataFrame] = {}
    for j, sym in enumerate(MAJORS):
        px = 1200.0 / (j + 1)
        rows, spot = [], []
        for i in range(n):
            osec = base_sec + i * 900
            # Exact tied returns and taker imbalance on last bar between BTC & ETH
            ret = 0.003 if (i == n - 1 and j in (0, 1)) else float(rng.normal(0.0, 0.006))
            op = px
            cl = max(0.5, op * float(np.exp(ret)))
            hi = max(op, cl) * (1.0 + abs(float(rng.normal(0.0, 0.002))))
            lo = min(op, cl) * (1.0 - abs(float(rng.normal(0.0, 0.002))))
            vol = float(rng.uniform(25.0, 1800.0))
            tb = vol * (0.6 if (i == n - 1 and j in (0, 1)) else float(rng.uniform(0.1, 0.9)))
            rows.append([osec, op, hi, lo, cl, vol, vol * cl, int(rng.integers(50, 2000)), tb])
            # Inject multi-bar spot gaps near the tail
            if i not in (88, 89, 90, 113, 114):
                spot.append([osec, cl * (1.0 - 0.0004)])
            px = cl
        df = pd.DataFrame(rows, columns=_KLINE_COLS)
        fnd = [((base_sec + k * 28_800) * 1000, float(rng.normal(0.0001, 0.0003))) for k in range(-4, 12)]
        bars[sym] = attach_funding_and_spot_to_perp_bars(df, bar_seconds=900, funding_rows=fnd, spot_rows=spot)
    return bars


def test_15m_3sym_all_features_exact_parity_including_nans_ties_dups_warmups() -> None:
    bars = _make_15m_stress_universe(seed=314)

    # Variant A: clean with spot gaps + tied returns/taker on last bar
    # Variant B: interior NaNs in close, vol, high, taker_buy, spot_close
    bars_nan = {k: v.copy() for k, v in bars.items()}
    bars_nan["ETHUSDT"].loc[95, "close"] = np.nan
    bars_nan["ETHUSDT"].loc[110, "vol"] = np.nan
    bars_nan["ETHUSDT"].loc[117, "taker_buy"] = np.nan
    bars_nan["BNBUSDT"].loc[118, "high"] = np.nan
    bars_nan["BTCUSDT"].loc[119, "spot_close"] = np.nan

    # Variant C: unsorted rows + duplicate timestamps on a peer
    bars_dup = {k: v.iloc[::-1].reset_index(drop=True) for k, v in bars.items()}
    bars_dup["BNBUSDT"] = pd.concat([bars_dup["BNBUSDT"], bars_dup["BNBUSDT"].iloc[[5, 10]]], ignore_index=True)

    # Variant D: missing optional columns (qvol, n_trades, taker_buy, funding_obs, spot_close)
    bars_min = {k: v[["open_sec", "open", "high", "low", "close", "vol"]].copy() for k, v in bars.items()}

    # Variants E: short warmups (n=1, 2, 5, 14, 25)
    cases: list[tuple[str, dict[str, pd.DataFrame]]] = [
        ("clean_ties_spotgaps", bars),
        ("interior_nans", bars_nan),
        ("unsorted_with_dups", bars_dup),
        ("minimal_columns", bars_min),
        ("warmup_n1", {k: v.iloc[:1].copy() for k, v in bars.items()}),
        ("warmup_n2", {k: v.iloc[:2].copy() for k, v in bars.items()}),
        ("warmup_n5", {k: v.iloc[:5].copy() for k, v in bars.items()}),
        ("warmup_n14", {k: v.iloc[:14].copy() for k, v in bars.items()}),
        ("warmup_n25", {k: v.iloc[:25].copy() for k, v in bars.items()}),
    ]

    for label, bset in cases:
        latest_map = build_perp_intraday_features_latest(bset, MAJORS, bar_seconds=900)
        assert set(latest_map.keys()) == set(MAJORS)
        for sym in MAJORS:
            ref_full = _legacy_build_perp_intraday_features(bset, sym, bar_seconds=900)
            fast_full = build_perp_intraday_features(bset, sym, bar_seconds=900)
            assert list(fast_full.columns) == PERP_INTRADAY_FEATURES
            full_diff = float(np.max(np.abs(ref_full.to_numpy() - fast_full.to_numpy())))
            assert full_diff < 1e-12, f"{label}/{sym} full max diff={full_diff:.3e}"

            lat_vs_fast = float(np.max(np.abs(fast_full.iloc[-1].to_numpy() - latest_map[sym])))
            lat_vs_ref = float(np.max(np.abs(ref_full.iloc[-1].to_numpy() - latest_map[sym])))
            assert lat_vs_fast < 1e-12, f"{label}/{sym} latest vs fast diff={lat_vs_fast:.3e}"
            assert lat_vs_ref < 1e-12, f"{label}/{sym} latest vs legacy diff={lat_vs_ref:.3e}"


@pytest.mark.parametrize("case", [
    "flat_btc", "flat_high", "near_flat", "quiet",
    "inf_in_funding_ewm", "inf_in_peer_last_close", "infs_all_cols", "positive_infs", "early_floor",
])
def test_price_and_infinity_parity(case: str) -> None:
    bars = _make_15m_stress_universe()
    btc = bars["BTCUSDT"]
    rng = np.random.default_rng(17)
    if case == "inf_in_funding_ewm":
        btc.loc[[10, 20], "funding_obs"] = [np.inf, -np.inf]
    elif case == "inf_in_peer_last_close":
        bars["SOLUSDT"] = btc.copy()
        bars["SOLUSDT"].loc[len(btc) - 1, "close"] = np.inf
    elif case == "early_floor":
        # A clipped price can affect pandas' running variance after leaving every window.
        btc.loc[20, "close"] = -np.inf
    elif case in ("infs_all_cols", "positive_infs"):
        btc["n_trades"] = btc["n_trades"].astype(float)
        for offset, col in enumerate([*_KLINE_COLS[1:], "funding_obs", "spot_close"]):
            btc.loc[len(btc) - 1 - offset, col] = np.inf
            if case == "infs_all_cols":
                btc.loc[len(btc) - 11 - offset, col] = -np.inf
    else:
        if case == "quiet":
            close = 1e5 * np.exp(rng.normal(0.0, 5e-5, len(btc)).cumsum())
        elif case == "near_flat":
            close = 1e5 + 1e-7 * rng.normal(size=len(btc))
        else:
            close = 95123.45 if case == "flat_btc" else 333333.33
        for col in ("open", "high", "low", "close", "spot_close"):
            btc[col] = close

    with np.errstate(invalid="ignore", divide="ignore"):
        latest = build_perp_intraday_features_latest(bars, list(bars), bar_seconds=900)
        for sym in bars:
            ref = _legacy_build_perp_intraday_features(bars, sym, bar_seconds=900)
            full = build_perp_intraday_features(bars, sym, bar_seconds=900)
            if sym == "BTCUSDT" and case in ("flat_btc", "flat_high", "near_flat", "quiet"):
                ema = ["ema8_24_diff", "ema24_72_diff"]
                np.testing.assert_array_equal(full[ema], ref[ema])
                np.testing.assert_array_equal(latest[sym][ref.columns.get_indexer(ema)], ref[ema].iloc[-1])
            for actual, expected in ((full.to_numpy(), ref.to_numpy()), (latest[sym], ref.iloc[-1].to_numpy())):
                errors = np.abs(actual - expected).reshape(-1, len(PERP_INTRADAY_FEATURES))
                row, col = np.unravel_index(errors.argmax(), errors.shape)
                assert errors.max() < 1e-12, (sym, row, PERP_INTRADAY_FEATURES[col], errors.max())


def test_1h_15sym_all_features_exact_parity_misaligned_zerovol_ties_extremes() -> None:
    rng = np.random.default_rng(2026)
    syms = arena.DEFAULT_UNIVERSE_15
    base_sec = 1_700_006_400
    bars: dict[str, pd.DataFrame] = {}

    for j, sym in enumerate(syms):
        n = 168
        px = 2500.0 / (j + 1)
        rows = []
        for i in range(n):
            osec = base_sec + i * 3600
            if i == n - 1 and j in (0, 3, 4, 5):
                ret = 0.004  # exact tie across 4 symbols
            elif i == 100 and j == 1:
                ret = 0.35   # extreme jump -> hits clip bounds
            elif i == 101 and j == 1:
                ret = -0.35
            else:
                ret = float(rng.normal(0.0, 0.015))
            op = px
            cl = max(0.01, op * float(np.exp(ret)))
            hi = max(op, cl) * (1.0 + abs(float(rng.normal(0.0, 0.005))))
            lo = min(op, cl) * (1.0 - abs(float(rng.normal(0.0, 0.005))))
            vol = 0.0 if (i in (40, n - 1) and j == 6) else float(rng.uniform(5.0, 4000.0))
            tb = vol * (0.5 if (i == n - 1 and j in (0, 3, 4)) else float(rng.uniform(0.0, 1.0)))
            rows.append([osec, op, hi, lo, cl, vol, vol * cl, int(rng.integers(0, 8000)), tb])
            px = cl
        df = pd.DataFrame(rows, columns=_KLINE_COLS)
        # Funding ties + extreme funding rate
        fnd = [((base_sec + k * 28_800) * 1000, 0.0001 if k % 3 == 0 else float(rng.normal(0.0001, 0.004))) for k in range(-4, 24)]
        bars[sym] = attach_funding_and_spot_to_perp_bars(df, bar_seconds=3600, funding_rows=fnd)

    # Misalign several peers (missing tail bar, shorter prefix, interior gaps)
    bars["DOGEUSDT"] = bars["DOGEUSDT"].drop(index=[12, 13, 167]).reset_index(drop=True)
    bars["ADAUSDT"] = bars["ADAUSDT"].iloc[25:].reset_index(drop=True)
    tail_peer = syms[-1]
    bars[tail_peer] = bars[tail_peer].iloc[:-5].reset_index(drop=True)

    # Test all 3 majors + misaligned peers as targets
    targets = (*MAJORS, "SOLUSDT", "DOGEUSDT")
    latest_map = build_perp_intraday_features_latest(bars, targets, bar_seconds=3600)
    for sym in targets:
        ref_full = _legacy_build_perp_intraday_features(bars, sym, bar_seconds=3600)
        fast_full = build_perp_intraday_features(bars, sym, bar_seconds=3600)
        full_diff = float(np.max(np.abs(ref_full.to_numpy() - fast_full.to_numpy())))
        lat_diff = float(np.max(np.abs(ref_full.iloc[-1].to_numpy() - latest_map[sym])))
        assert full_diff < 1e-12, f"1h/{sym} full max diff={full_diff:.3e}"
        assert lat_diff < 1e-12, f"1h/{sym} latest max diff={lat_diff:.3e}"

    # Edge cases: 1-symbol universe, 2-symbol universe (without BTC/ETH), empty DF, missing symbol
    single = {"SOLUSDT": bars["SOLUSDT"]}
    s_ref = _legacy_build_perp_intraday_features(single, "SOLUSDT", bar_seconds=3600)
    s_lat = build_perp_intraday_features_latest(single, ("SOLUSDT",), bar_seconds=3600)["SOLUSDT"]
    assert float(np.max(np.abs(s_ref.iloc[-1].to_numpy() - s_lat))) < 1e-12

    pair = {"SOLUSDT": bars["SOLUSDT"], "XRPUSDT": bars["XRPUSDT"]}
    p_lat = build_perp_intraday_features_latest(pair, ("SOLUSDT", "XRPUSDT"), bar_seconds=3600)
    for sym in ("SOLUSDT", "XRPUSDT"):
        p_ref = _legacy_build_perp_intraday_features(pair, sym, bar_seconds=3600)
        assert float(np.max(np.abs(p_ref.iloc[-1].to_numpy() - p_lat[sym]))) < 1e-12

    empty_map = build_perp_intraday_features_latest({"BTCUSDT": pd.DataFrame(columns=_KLINE_COLS)}, ("BTCUSDT",))
    assert empty_map["BTCUSDT"].size == 0

    with pytest.raises(KeyError):
        build_perp_intraday_features_latest(single, ("MISSINGUSDT",))


# ---------------------------------------------------------------------------
# 3. PortablePerpMLBundle DataFrame vs NumPy batch parity
# ---------------------------------------------------------------------------


def test_portable_perp_bundle_ndarray_and_dataframe_exact_parity(tmp_path: Path) -> None:
    perp_root = tmp_path / "perp"
    _write_perp_bundle(perp_root, "PERP_15P_1h", bar_seconds=3600, symbols=list(MAJORS), seed=77, bias=0.12)
    cache = BundleCache(tmp_path / "hft", perp_root)
    assert cache.preload() == {"hft": 0, "perp": 1}
    bundle = cache.get_perp_bundle("PERP_15P_1h")
    assert bundle is not None

    rng = np.random.default_rng(99)
    X_np = rng.normal(0.0, 1.0, size=(5, len(PERP_INTRADAY_FEATURES))).astype(np.float64)
    X_np[2, 7] = np.nan
    X_np[3, 12] = np.inf
    X_df = pd.DataFrame(X_np, columns=PERP_INTRADAY_FEATURES)

    p_df, e_df = bundle.predict_proba_and_expected_pct(X_df)
    p_np, e_np = bundle.predict_proba_and_expected_pct(X_np)
    assert float(np.max(np.abs(p_df - p_np))) == 0.0
    assert float(np.max(np.abs(e_df - e_np))) == 0.0

    # 1D vector input matches single-row DataFrame
    p_1d, e_1d = bundle.predict_proba_and_expected_pct(X_np[0])
    assert float(abs(p_1d[0] - p_df[0])) == 0.0
    assert float(abs(e_1d[0] - e_df[0])) == 0.0

    with pytest.raises(ValueError, match="Expected shape"):
        bundle.predict_proba_and_expected_pct(X_np[:, :-1])


# ---------------------------------------------------------------------------
# 4. _evaluate_15m and _evaluate_1h end-to-end < 1e-12 parity vs legacy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("columns", [
    PERP_INTRADAY_FEATURES, PERP_INTRADAY_FEATURES[::-1], PERP_INTRADAY_FEATURES[::-1][:20],
], ids=["canonical", "reordered", "reordered_subset"])
def test_evaluate_15m_and_1h_exact_parity_vs_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, columns: list[str]
) -> None:
    # Train the fixture models and their scalers with the requested input order and width.
    monkeypatch.setattr(bundle_fixtures, "PERP_INTRADAY_FEATURES", columns)
    # Setup 15m bundles
    p15 = tmp_path / "perp_15m"
    for idx, sym in enumerate(MAJORS):
        _write_perp_bundle(p15, f"{sym}_PERP_15m", bar_seconds=900, symbols=[sym], seed=30 + idx, bias=0.1 * (idx - 1))
    c15 = BundleCache(tmp_path / "hft15", p15)
    assert c15.preload() == {"hft": 0, "perp": 3}
    b15 = {s: c15.get_perp_bundle(f"{s}_PERP_15m") for s in MAJORS}

    # Setup 1h bundle
    p1h = tmp_path / "perp_1h"
    _write_perp_bundle(p1h, "PERP_15P_1h", bar_seconds=3600, symbols=list(MAJORS), seed=91, bias=0.18)
    c1h = BundleCache(tmp_path / "hft1h", p1h)
    assert c1h.preload() == {"hft": 0, "perp": 1}
    b1h = c1h.get_perp_bundle("PERP_15P_1h")
    assert b1h is not None

    start = 1_700_006_400

    # 15m parity across multiple seeds
    for seed in (11, 22, 33):
        k15, f15 = _build_full_series(MAJORS, start_open_sec=start, bar_seconds=900, n_bars=120, seed=seed)
        close_15 = start + 120 * 900
        raw_15 = _raw_from_klines_and_funding(MAJORS, k15, f15, close_sec=close_15, f_limit=16)
        spot_15 = _spot_bars_from_klines(k15, close_15, n_bars=96)
        got_15 = _evaluate_15m(b15, spot_15, raw_15, close_15 - 900)
        ref_15 = _legacy_evaluate_15m(b15, spot_15, raw_15, close_15 - 900)
        assert got_15 is not None and ref_15 is not None
        for sym in MAJORS:
            assert abs(got_15["overlay"][sym][0] - ref_15["overlay"][sym][0]) < 1e-12
            assert abs(got_15["overlay"][sym][1] - ref_15["overlay"][sym][1]) < 1e-12
            assert abs(got_15["atr_pct"][sym] - ref_15["atr_pct"][sym]) < 1e-12

    # 15m invalid frame rejection parity (gap in open_sec)
    bad_raw_15 = {s: (list(v[0]), list(v[1])) for s, v in raw_15.items()}
    bad_raw_15["BTCUSDT"][0].pop(50)
    assert _evaluate_15m(b15, spot_15, bad_raw_15, close_15 - 900) is None
    assert _legacy_evaluate_15m(b15, spot_15, bad_raw_15, close_15 - 900) is None

    # 1h 15-symbol parity (including unequal history lengths trimmed to common intersection)
    syms_1h = arena.DEFAULT_UNIVERSE_15
    for seed in (101, 202, 303):
        k1h, f1h = _build_full_series(syms_1h, start_open_sec=start, bar_seconds=3600, n_bars=168, seed=seed)
        close_1h = start + 168 * 3600
        raw_1h = _raw_from_klines_and_funding(syms_1h, k1h, f1h, close_sec=close_1h, f_limit=24)
        # Trim one non-major symbol to 120 bars to exercise common-timestamp alignment
        raw_1h["SOLUSDT"] = (raw_1h["SOLUSDT"][0][-120:], raw_1h["SOLUSDT"][1])
        got_1h = _evaluate_1h(b1h, syms_1h, raw_1h, close_1h, close_1h - 3600)
        ref_1h = _legacy_evaluate_1h(b1h, syms_1h, raw_1h, close_1h, close_1h - 3600)
        assert [r["symbol"] for r in got_1h] == [r["symbol"] for r in ref_1h] == sorted(MAJORS)
        for g, r in zip(got_1h, ref_1h):
            assert g["horizon"] == r["horizon"] == "1h"
            assert g["close_sec"] == r["close_sec"] == close_1h
            assert abs(g["prob_up"] - r["prob_up"]) < 1e-12
            assert abs(g["pred_bps"] - r["pred_bps"]) < 1e-12
            assert abs(g["atr_pct"] - r["atr_pct"]) < 1e-12

    # 1h invalid frame rejection parity (too few bars after trimming)
    short_raw_1h = dict(raw_1h)
    short_raw_1h["SOLUSDT"] = (raw_1h["SOLUSDT"][0][-70:], raw_1h["SOLUSDT"][1])
    assert _evaluate_1h(b1h, syms_1h, short_raw_1h, close_1h, close_1h - 3600) == []
    assert _legacy_evaluate_1h(b1h, syms_1h, short_raw_1h, close_1h, close_1h - 3600) == []


# ---------------------------------------------------------------------------
# 5. Thread-safe HTTP keep-alive connection pool test
# ---------------------------------------------------------------------------


def test_pooled_http_get_json_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    fallback = Mock(return_value={"ok": True})
    monkeypatch.setattr(perp_overlay, "_HTTP_POOL", None)
    monkeypatch.setattr(perp_overlay, "urllib3", None)
    monkeypatch.setattr(perp_overlay, "_ARENA_DEFAULT_HTTP_GET_JSON", fallback)
    url = "https://example.invalid/"
    assert _pooled_http_get_json(url, timeout=1.5) == {"ok": True}
    fallback.assert_called_once_with(url, timeout=1.5)


@pytest.mark.parametrize("status", [302, 429])
def test_pooled_http_get_json_rejects_non_2xx(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    pool = Mock()
    pool.request.return_value = Mock(status=status, data=b"not JSON")
    monkeypatch.setattr(perp_overlay, "_HTTP_POOL", pool)
    with pytest.raises(RuntimeError, match=f"HTTP {status}"):
        _pooled_http_get_json("https://example.invalid/")
    pool.request.assert_called_once()


def test_pooled_http_get_json_verified_tls_and_stale_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    urllib3 = pytest.importorskip("urllib3")
    factory = Mock()
    monkeypatch.setattr(perp_overlay, "_HTTP_POOL", None)
    monkeypatch.setattr(urllib3, "PoolManager", factory)
    request = factory.return_value.request
    request.side_effect = [urllib3.exceptions.ProtocolError("EOF"), Mock(status=200, data=b"{}")]
    assert _pooled_http_get_json("https://example.invalid/") == {}
    assert request.call_count == 2
    context = factory.call_args.kwargs["ssl_context"]
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname


def test_pooled_http_get_json_reuses_keepalive_connections() -> None:
    if perp_overlay.urllib3 is None:
        pytest.skip("urllib3 unavailable")

    seen_client_ports: list[int] = []

    class _KeepAliveHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            seen_client_ports.append(self.client_address[1])
            if self.path == "/error":
                body = b'{"error": true}'
                self.send_response(500)
            else:
                body = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    server = _ThreadedServer(("127.0.0.1", 0), _KeepAliveHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for i in range(5):
            data = _pooled_http_get_json(f"http://127.0.0.1:{port}/ping?i={i}", timeout=2.0)
            assert data == {"ok": True, "path": f"/ping?i={i}"}
        # Sequential keep-alive requests must reuse the same TCP connection (same client port)
        assert len(set(seen_client_ports)) == 1

        with pytest.raises(RuntimeError, match="HTTP 500"):
            _pooled_http_get_json(f"http://127.0.0.1:{port}/error", timeout=2.0)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 6. Performance benchmark: fast path vs legacy baseline (< 30 ms for 1h 15-sym)
# ---------------------------------------------------------------------------


def test_benchmark_15m_and_1h_fast_path_beats_legacy_and_sub30ms(tmp_path: Path) -> None:
    p15 = tmp_path / "p15"
    for idx, sym in enumerate(MAJORS):
        _write_perp_bundle(p15, f"{sym}_PERP_15m", bar_seconds=900, symbols=[sym], seed=20 + idx)
    c15 = BundleCache(tmp_path / "hft15", p15)
    c15.preload()
    b15 = {s: c15.get_perp_bundle(f"{s}_PERP_15m") for s in MAJORS}

    p1h = tmp_path / "p1h"
    _write_perp_bundle(p1h, "PERP_15P_1h", bar_seconds=3600, symbols=list(MAJORS), seed=91)
    c1h = BundleCache(tmp_path / "hft1h", p1h)
    c1h.preload()
    b1h = c1h.get_perp_bundle("PERP_15P_1h")
    assert b1h is not None

    start = 1_700_006_400
    k15, f15 = _build_full_series(MAJORS, start_open_sec=start, bar_seconds=900, n_bars=120, seed=11)
    close_15 = start + 120 * 900
    raw_15 = _raw_from_klines_and_funding(MAJORS, k15, f15, close_sec=close_15, f_limit=16)
    spot_15 = _spot_bars_from_klines(k15, close_15, n_bars=96)

    syms_1h = arena.DEFAULT_UNIVERSE_15
    k1h, f1h = _build_full_series(syms_1h, start_open_sec=start, bar_seconds=3600, n_bars=168, seed=22)
    close_1h = start + 168 * 3600
    raw_1h = _raw_from_klines_and_funding(syms_1h, k1h, f1h, close_sec=close_1h, f_limit=24)

    # Warmup
    _legacy_evaluate_15m(b15, spot_15, raw_15, close_15 - 900)
    _evaluate_15m(b15, spot_15, raw_15, close_15 - 900)
    _legacy_evaluate_1h(b1h, syms_1h, raw_1h, close_1h, close_1h - 3600)
    _evaluate_1h(b1h, syms_1h, raw_1h, close_1h, close_1h - 3600)

    def _median_ms(fn, reps: int) -> float:
        samples = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(samples))

    leg_15_ms = _median_ms(lambda: _legacy_evaluate_15m(b15, spot_15, raw_15, close_15 - 900), 5)
    fast_15_ms = _median_ms(lambda: _evaluate_15m(b15, spot_15, raw_15, close_15 - 900), 25)
    leg_1h_ms = _median_ms(lambda: _legacy_evaluate_1h(b1h, syms_1h, raw_1h, close_1h, close_1h - 3600), 5)
    fast_1h_ms = _median_ms(lambda: _evaluate_1h(b1h, syms_1h, raw_1h, close_1h, close_1h - 3600), 25)

    speedup_15 = leg_15_ms / max(fast_15_ms, 1e-6)
    speedup_1h = leg_1h_ms / max(fast_1h_ms, 1e-6)
    print(
        f"\n[BENCH] 15m (3 syms): legacy={leg_15_ms:.2f} ms -> fast={fast_15_ms:.3f} ms ({speedup_15:.1f}x)"
        f"\n[BENCH] 1h (15 syms): legacy={leg_1h_ms:.2f} ms -> fast={fast_1h_ms:.3f} ms ({speedup_1h:.1f}x)"
    )

    assert fast_15_ms < 20.0
    assert fast_1h_ms < 30.0
    assert speedup_15 >= 5.0
    assert speedup_1h >= 5.0
