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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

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


def attach_funding_and_spot_to_perp_bars(
    perp_df: pd.DataFrame,
    *,
    bar_seconds: int,
    funding_rows: list[tuple[int, float]] | list[list[Any]] | None = None,
    spot_rows: list[tuple[int, float]] | list[list[Any]] | None = None,
) -> pd.DataFrame:
    """Causally align funding prints (settled ``<= bar_close``) and Spot closes."""
    df = perp_df.drop_duplicates("open_sec").sort_values("open_sec").reset_index(drop=True).copy()
    if df.empty:
        df["funding_obs"] = pd.Series(dtype=float)
        df["spot_close"] = pd.Series(dtype=float)
        return df

    close_sec = df["open_sec"].astype("int64") + int(bar_seconds)
    if funding_rows:
        fdf = pd.DataFrame(funding_rows, columns=["f_ms", "rate"])
        # Allow minor millisecond jitter (+5s) around exact funding settlement boundary
        fdf["f_sec"] = (fdf["f_ms"].astype("int64") + 5_000) // 1000
        fdf = fdf.drop_duplicates("f_sec").sort_values("f_sec").reset_index(drop=True)
        left = pd.DataFrame({"close_sec": close_sec})
        merged = pd.merge_asof(
            left,
            fdf[["f_sec", "rate"]],
            left_on="close_sec",
            right_on="f_sec",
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
        )
        df["spot_close"] = merged_s["spot_close"].astype(float).to_numpy(dtype=float)
    return df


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

    # Volatility-standardized returns for cross-sectional scale invariance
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

    # Perpetual Taker Order-Flow, Signed Volume & Exhaustion Divergence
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

    # Funding & Spot-Perp Basis (strictly causal <= bar close)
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
        basis = pd.Series(np.where(valid_s, ((c / sc.clip(lower=1e-9)) - 1.0) * 1e4, 0.0), index=d.index)
    else:
        basis = pd.Series(0.0, index=d.index)
    f["basis_bps"] = basis.clip(-150.0, 150.0)
    f["basis_chg4"] = (basis - basis.shift(4)).clip(-80.0, 80.0)
    b_sd = basis.rolling(24, min_periods=6).std().clip(lower=0.2)
    f["basis_z24"] = ((basis - basis.rolling(24, min_periods=6).mean()) / b_sd).clip(-5.0, 5.0)

    # Cross-Asset Peer Alignment strictly on matching open_sec timestamps (zero lookahead!)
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
        f["resid_ret_1"] = (res1 / rv24_safe).clip(-6.0, 6.0)
        f["resid_ret_6"] = (res1.rolling(6, min_periods=2).sum() / (rv24_safe * np.sqrt(6.0))).clip(-6.0, 6.0)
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

    def predict_proba_and_expected_pct(self, X_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(prob_up, expected_return_pct)``."""
        cols = list(self.spec["feature_columns"])
        X = np.nan_to_num(X_df[cols].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        mean = np.asarray(self.spec["scaler_mean"], dtype=float)
        std = np.asarray(self.spec["scaler_std"], dtype=float)
        Xz = np.clip((X - mean) / np.maximum(std, 1e-9), -8.0, 8.0)

        logits = np.clip(
            Xz @ np.asarray(self.spec["logreg_coef"], dtype=float) + float(self.spec["logreg_intercept"]),
            -30.0,
            30.0,
        )
        p_lr = 1.0 / (1.0 + np.exp(-logits))
        p_cb = np.asarray(self.cb_model.predict_proba(X)[:, 1], dtype=float)
        w_cb = float(self.spec["blend_w_cb"])
        p_raw = w_cb * p_cb + (1.0 - w_cb) * p_lr

        p_cal = np.clip(
            np.interp(p_raw, np.asarray(self.spec["isotonic_x"], dtype=float), np.asarray(self.spec["isotonic_y"], dtype=float)),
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
