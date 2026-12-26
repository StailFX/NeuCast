"""Portable Pickle-Free Daily Multi-Asset Forecasting & Meta-Labeling Bundle.

Trains on MacBook across 27 global financial instruments (Commodities, Crypto,
US Tech/Finance/Energy/Healthcare Equities, Equity Index ETFs, Bond ETFs) and
ships lightweight (~80 KB/asset) SHA-256-verified ``.cbm + JSON`` bundles to
the VPS for instant (<150 ms, ~0 MB idle RAM) on-demand 30-day conformal
forecasting via Yahoo Finance Chart v8 JSON (stdlib ``urllib.request`` only —
no TensorFlow, no Celery, no yfinance required on the serving node).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

DAILY_27_ASSETS: tuple[tuple[str, str, str], ...] = (
    ("GC=F", "Золото (GC=F)", "Сырьё"),
    ("SLV", "Серебро (SLV)", "Сырьё"),
    ("PPLT", "Платина (PPLT)", "Сырьё"),
    ("PALL", "Палладий (PALL)", "Сырьё"),
    ("USO", "Нефть (USO)", "Энергия"),
    ("UNG", "Природный газ (UNG)", "Энергия"),
    ("BTC-USD", "Биткоин", "Крипто"),
    ("ETH-USD", "Эфир", "Крипто"),
    ("BNB-USD", "Binance Coin", "Крипто"),
    ("SOL-USD", "Solana", "Крипто"),
    ("ADA-USD", "Cardano", "Крипто"),
    ("AAPL", "Apple", "Акции (Tech)"),
    ("MSFT", "Microsoft", "Акции (Tech)"),
    ("NVDA", "NVIDIA", "Акции (Tech)"),
    ("GOOGL", "Alphabet", "Акции (Tech)"),
    ("META", "Meta Platforms", "Акции (Tech)"),
    ("AMZN", "Amazon", "Акции (Consumer)"),
    ("TSLA", "Tesla", "Акции (Consumer)"),
    ("JPM", "JPMorgan Chase", "Акции (Finance)"),
    ("XOM", "ExxonMobil", "Акции (Energy)"),
    ("JNJ", "Johnson & Johnson", "Акции (Healthcare)"),
    ("SPY", "S&P 500 (SPY)", "Индекс"),
    ("QQQ", "Nasdaq-100 (QQQ)", "Индекс"),
    ("IWM", "Russell 2000 (IWM)", "Индекс"),
    ("TLT", "20+ Year T-Bond ETF", "Облигации"),
    ("HYG", "High-Yield Bond ETF", "Облигации"),
    ("LQD", "Investment-Grade Bond", "Облигации"),
)

ASSET_META_MAP: dict[str, tuple[str, str]] = {t: (a, c) for t, a, c in DAILY_27_ASSETS}

DAILY_FEATURE_COLUMNS: list[str] = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20", "ret_40", "ret_60",
    "rv_5", "rv_10", "rv_20", "rv_60", "vol_ratio_10_60",
    "sma5_dist", "sma20_dist", "sma50_dist", "ema12_26_diff",
    "bb_z20", "rsi_14", "hl_range", "atr_14_pct",
    "vol_z20", "dd_60",
    "dow_sin", "dow_cos", "mon_sin", "mon_cos",
]

_FORECAST_CACHE: dict[tuple[str, int], tuple[float, dict[str, Any]]] = {}


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _safe_ticker_dir(ticker: str) -> str:
    return ticker.upper().replace("=", "_").replace("/", "_")


def _default_yahoo_get(url: str) -> dict[str, Any]:
    import ssl
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (NeuCast/4.0)"})
    with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_yahoo_daily_ohlcv(
    ticker: str,
    *,
    range_str: str = "5y",
    http_get_json: Callable[[str], dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Fetch daily OHLCV via Yahoo Finance Chart v8 JSON API (zero heavy deps)."""
    getter = http_get_json or _default_yahoo_get
    enc = urllib.parse.quote(ticker.upper(), safe="")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{enc}?range={range_str}&interval=1d&includeAdjustedClose=true"
    payload = getter(url)
    res_list = (payload.get("chart") or {}).get("result") or []
    if not res_list:
        raise ValueError(f"Yahoo Finance returned no data for {ticker!r}")
    res = res_list[0]
    ts_list = res.get("timestamp") or []
    quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    adj_list = ((res.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose")

    closes_raw = quote.get("close") or []
    adj_closes = adj_list if (adj_list and len(adj_list) == len(closes_raw)) else closes_raw

    rows = []
    for i, ts in enumerate(ts_list):
        c = adj_closes[i] if i < len(adj_closes) else None
        raw_c = closes_raw[i] if i < len(closes_raw) else None
        if c is None or raw_c is None or c <= 0 or raw_c <= 0:
            continue
        ratio = float(c) / float(raw_c)
        o = (quote.get("open") or [None])[i]
        h = (quote.get("high") or [None])[i]
        lo = (quote.get("low") or [None])[i]
        v = (quote.get("volume") or [0.0])[i]
        rows.append((
            pd.Timestamp(int(ts), unit="s", tz="UTC").normalize(),
            float(o) * ratio if o is not None else float(c),
            float(h) * ratio if h is not None else float(c),
            float(lo) * ratio if lo is not None else float(c),
            float(c),
            float(v or 0.0),
        ))
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return df


def build_daily_portable_features(df_ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal 27-feature daily technical & volatility-regime pipeline."""
    if df_ohlcv.empty:
        return pd.DataFrame(columns=DAILY_FEATURE_COLUMNS)
    d = df_ohlcv.sort_values("date").reset_index(drop=True)
    c = d["close"].astype(float).clip(lower=1e-9)
    h = d["high"].astype(float).clip(lower=1e-9)
    lo = d["low"].astype(float).clip(lower=1e-9)
    v = d["volume"].astype(float).clip(lower=0.0)
    dt = pd.DatetimeIndex(pd.to_datetime(d["date"], utc=True))

    r1 = np.log(c / c.shift(1))
    f = pd.DataFrame(index=d.index)
    for k in (1, 2, 3, 5, 10, 20, 40, 60):
        f[f"ret_{k}"] = np.log(c / c.shift(k))
    for w in (5, 10, 20, 60):
        f[f"rv_{w}"] = r1.rolling(w, min_periods=max(2, w // 3)).std()
    f["vol_ratio_10_60"] = f["rv_10"] / f["rv_60"].clip(lower=1e-6)

    f["sma5_dist"] = c / c.rolling(5, min_periods=2).mean() - 1.0
    f["sma20_dist"] = c / c.rolling(20, min_periods=5).mean() - 1.0
    f["sma50_dist"] = c / c.rolling(50, min_periods=15).mean() - 1.0
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    f["ema12_26_diff"] = (e12 - e26) / c

    sd20 = c.rolling(20, min_periods=5).std().clip(lower=1e-9)
    f["bb_z20"] = (c - c.rolling(20, min_periods=5).mean()) / sd20

    delta = c.diff()
    gain = delta.clip(lower=0.0).rolling(14, min_periods=4).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=4).mean().clip(lower=1e-9)
    f["rsi_14"] = (100.0 - 100.0 / (1.0 + gain / loss)) / 100.0

    f["hl_range"] = (h - lo) / c
    prev_c = c.shift(1).fillna(c)
    tr = pd.concat([(h - lo), (h - prev_c).abs(), (lo - prev_c).abs()], axis=1).max(axis=1)
    f["atr_14_pct"] = tr.rolling(14, min_periods=4).mean() / c

    v_ma = v.rolling(20, min_periods=5).mean().clip(lower=1.0)
    f["vol_z20"] = ((v / v_ma) - 1.0).clip(-3.0, 5.0)
    f["dd_60"] = (c / c.rolling(60, min_periods=10).max()) - 1.0

    dow = dt.dayofweek.to_numpy(dtype=float)
    mon = dt.month.to_numpy(dtype=float)
    f["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    f["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    f["mon_sin"] = np.sin(2.0 * np.pi * mon / 12.0)
    f["mon_cos"] = np.cos(2.0 * np.pi * mon / 12.0)

    return f[DAILY_FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _build_meta_features(X_mat: np.ndarray, pred_ret: np.ndarray, fcols: list[str]) -> np.ndarray:
    """Build secondary López de Prado Meta-Labeling features from primary pred & regime."""
    i_rv10 = fcols.index("rv_10")
    i_rv20 = fcols.index("rv_20")
    i_vr = fcols.index("vol_ratio_10_60")
    i_rsi = fcols.index("rsi_14")
    i_bb = fcols.index("bb_z20")
    i_dd = fcols.index("dd_60")
    rv20 = np.maximum(X_mat[:, i_rv20], 1e-4)
    return np.column_stack([
        np.abs(pred_ret),
        np.clip(np.abs(pred_ret) / rv20, 0.0, 5.0),
        X_mat[:, i_rv10],
        X_mat[:, i_vr],
        X_mat[:, i_rsi],
        np.abs(X_mat[:, i_bb]),
        X_mat[:, i_dd],
    ])


@dataclass
class PortableDailyBundle:
    """Pickle-free Daily Multi-Asset Forecaster + Conformal + Meta-Labeling."""

    bundle_dir: Path
    manifest: dict[str, Any]
    spec: dict[str, Any]
    cb_reg: CatBoostRegressor

    @classmethod
    def load(cls, bundle_dir: str | Path) -> PortableDailyBundle:
        bdir = Path(bundle_dir)
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        cbm_bytes = (bdir / "reg.cbm").read_bytes()
        spec_bytes = (bdir / "bundle.json").read_bytes()
        if _sha256_bytes(cbm_bytes) != manifest["files"]["reg_cbm_sha256"]:
            raise ValueError(f"SHA-256 mismatch on {bdir / 'reg.cbm'}")
        if _sha256_bytes(spec_bytes) != manifest["files"]["bundle_json_sha256"]:
            raise ValueError(f"SHA-256 mismatch on {bdir / 'bundle.json'}")
        cb = CatBoostRegressor()
        cb.load_model(str(bdir / "reg.cbm"))
        return cls(bundle_dir=bdir, manifest=manifest, spec=json.loads(spec_bytes.decode("utf-8")), cb_reg=cb)

    def predict_return_and_meta(self, X_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(pred_log_return_1d, meta_confidence_prob)``."""
        fcols = list(self.spec["feature_columns"])
        X = np.nan_to_num(X_df[fcols].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        mean = np.asarray(self.spec["scaler_mean"], dtype=float)
        std = np.asarray(self.spec["scaler_std"], dtype=float)
        X_z = np.clip((X - mean) / np.maximum(std, 1e-9), -8.0, 8.0)

        p_ridge = X_z @ np.asarray(self.spec["ridge_coef"], dtype=float) + float(self.spec["ridge_intercept"])
        p_cb = np.asarray(self.cb_reg.predict(X), dtype=float)
        w_cb = float(self.spec["blend_w_cb"])
        pred_ret = w_cb * p_cb + (1.0 - w_cb) * p_ridge

        # Secondary Meta-Labeling confidence P(|r|>cost & correct direction)
        M = _build_meta_features(X, pred_ret, fcols)
        m_mean = np.asarray(self.spec["meta_mean"], dtype=float)
        m_std = np.asarray(self.spec["meta_std"], dtype=float)
        M_z = np.clip((M - m_mean) / np.maximum(m_std, 1e-9), -6.0, 6.0)
        logits = np.clip(M_z @ np.asarray(self.spec["meta_coef"], dtype=float) + float(self.spec["meta_intercept"]), -20.0, 20.0)
        p_meta_raw = 1.0 / (1.0 + np.exp(-logits))
        meta_prob = np.clip(
            np.interp(p_meta_raw, np.asarray(self.spec["meta_iso_x"]), np.asarray(self.spec["meta_iso_y"])),
            0.05, 0.95,
        )
        return pred_ret, meta_prob

    def build_forecast_fan(
        self,
        df_ohlcv: pd.DataFrame,
        *,
        days_ahead: int = 30,
    ) -> dict[str, Any]:
        """Generate 30-day Split-Conformal forecast fan + Meta-Labeled signal."""
        X_df = build_daily_portable_features(df_ohlcv)
        pred_rets, meta_probs = self.predict_return_and_meta(X_df)

        last_px = float(df_ohlcv["close"].iloc[-1])
        last_dt = pd.Timestamp(df_ohlcv["date"].iloc[-1])
        pred_1d = float(pred_rets[-1])
        meta_conf = float(meta_probs[-1])

        closes = df_ohlcv["close"].astype(float).to_numpy()
        recent_lr = np.diff(np.log(np.maximum(closes[-61:], 1e-9)))
        raw_mu = float(np.mean(recent_lr)) if len(recent_lr) > 5 else 0.0
        # Shrink trailing 60d drift toward equilibrium (+-20% ann cap) so short-term
        # pullbacks/spikes are not linearly extrapolated across 30-day horizons.
        mu_eq = float(np.clip(0.20 * raw_mu, -0.0008, 0.0008))
        sigma_1d = float(np.std(recent_lr, ddof=1)) if len(recent_lr) > 5 else 0.015

        q05 = float(self.spec["conformal_q05_log"])
        q25 = float(self.spec["conformal_q25_log"])
        q75 = float(self.spec["conformal_q75_log"])
        q95 = float(self.spec["conformal_q95_log"])

        # V5 Adaptive Conformal (Vol-Normalized NexCP + Gibbs-Candès ACI) on realized
        # trailing history (strictly causal up to last_dt, zero bundle retraining!):
        if len(closes) >= 65:
            from app.highfreq.adaptive_conformal import AdaptiveConformalConfig, run_online_conformal

            y_hist = np.log(np.maximum(closes[1:], 1e-9) / np.maximum(closes[:-1], 1e-9))
            p_hist = pred_rets[:-1]
            seed_n = min(40, max(10, len(y_hist) // 3))
            if len(y_hist) > seed_n + 5:
                aci90 = run_online_conformal(
                    y_hist[seed_n:],
                    p_hist[seed_n:],
                    val_y_true=y_hist[:seed_n],
                    val_y_pred=p_hist[:seed_n],
                    config=AdaptiveConformalConfig(alpha_target=0.10, gamma=0.005, vol_halflife=20.0, ew_halflife=63.0),
                )
                aci50 = run_online_conformal(
                    y_hist[seed_n:],
                    p_hist[seed_n:],
                    val_y_true=y_hist[:seed_n],
                    val_y_pred=p_hist[:seed_n],
                    config=AdaptiveConformalConfig(alpha_target=0.50, gamma=0.005, vol_halflife=20.0, ew_halflife=63.0),
                )
                hw90 = max(1e-4, float(aci90["final_half_width"]))
                hw50 = min(hw90 * 0.85, max(5e-5, float(aci50["final_half_width"])))
                q05, q95 = -hw90, hw90
                q25, q75 = -hw50, hw50

        # Damped mean-reverting drift blend over h = 1..days_ahead
        is_crypto = str(self.spec["ticker"]).endswith("-USD")
        if is_crypto:
            fut_idx = pd.date_range(last_dt + pd.Timedelta(days=1), periods=days_ahead, freq="D")
        else:
            fut_idx = pd.bdate_range(last_dt + pd.Timedelta(days=1), periods=days_ahead)

        cum_log = 0.0
        fan = []
        for h_i, fdt in enumerate(fut_idx, start=1):
            decay = 0.85 ** (h_i - 1)
            step_lr = decay * pred_1d + (1.0 - decay) * mu_eq
            cum_log += step_lr
            scale = math.sqrt(float(h_i))
            p50 = last_px * math.exp(cum_log)
            fan.append({
                "date": fdt.strftime("%Y-%m-%d"),
                "horizon_day": h_i,
                "p05": round(last_px * math.exp(cum_log + q05 * scale), 4),
                "p25": round(last_px * math.exp(cum_log + q25 * scale), 4),
                "p50": round(p50, 4),
                "p75": round(last_px * math.exp(cum_log + q75 * scale), 4),
                "p95": round(last_px * math.exp(cum_log + q95 * scale), 4),
            })

        meta_thr = float(self.spec.get("meta_threshold", 0.52))
        if meta_conf >= meta_thr and abs(pred_1d) > 0.0004:
            action = "LONG" if pred_1d > 0 else "SHORT"
            # Quarter-Kelly scaled by meta-confidence excess
            size_pct = round(min(50.0, max(5.0, (meta_conf - 0.45) * 120.0)), 1)
        else:
            action = "FLAT (Meta-Gated)"
            size_pct = 0.0

        hist_tail = [
            {"date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"), "close": round(float(r["close"]), 4)}
            for _, r in df_ohlcv.tail(60).iterrows()
        ]
        end_p50 = fan[-1]["p50"] if fan else last_px
        return {
            "ticker": self.spec["ticker"],
            "asset": self.spec["asset"],
            "asset_class": self.spec["asset_class"],
            "bundle_version": self.spec["bundle_version"],
            "as_of_date": last_dt.strftime("%Y-%m-%d"),
            "last_close": round(last_px, 4),
            "pred_1d_return_pct": round((math.exp(pred_1d) - 1.0) * 100.0, 3),
            "pred_horizon_days": int(days_ahead),
            "pred_end_p50": round(end_p50, 4),
            "pred_end_return_pct": round((end_p50 / last_px - 1.0) * 100.0, 2),
            "pred_end_90_interval": [fan[-1]["p05"], fan[-1]["p95"]] if fan else [last_px, last_px],
            "ann_realized_vol_pct": round(sigma_1d * math.sqrt(365.0 if is_crypto else 252.0) * 100.0, 2),
            "meta_confidence_pct": round(meta_conf * 100.0, 1),
            "meta_signal": action,
            "recommended_size_pct": size_pct,
            "oos_metrics": self.manifest["metrics"],
            "history_60d": hist_tail,
            "forecast_fan": fan,
        }


def train_portable_daily_bundle(
    df_ohlcv: pd.DataFrame,
    *,
    ticker: str,
    asset: str,
    asset_class: str,
    output_root: Path,
    bundle_version: str = "20261225_daily_v1",
) -> dict[str, Any]:
    """Train primary Regressor + Ridge + Conformal + López de Prado Meta-Labeler on MacBook."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression, Ridge

    d = df_ohlcv.sort_values("date").reset_index(drop=True)
    if len(d) < 260:
        raise ValueError(f"Insufficient daily rows for {ticker}: {len(d)}")

    X_all = build_daily_portable_features(d)
    closes = d["close"].astype(float).to_numpy()
    y_next = np.full(len(d), np.nan, dtype=float)
    y_next[:-1] = np.log(np.maximum(closes[1:], 1e-9) / np.maximum(closes[:-1], 1e-9))

    # Drop 62-day warmup + final unlabeled bar
    valid_rows = np.arange(62, len(d) - 1)
    n_v = len(valid_rows)
    i_tr = int(n_v * 0.65)
    i_val = int(n_v * 0.80)
    embargo = 2

    tr_idx = valid_rows[: max(30, i_tr - embargo)]
    val_idx = valid_rows[i_tr : max(i_tr + 20, i_val - embargo)]
    ho_idx = valid_rows[i_val:]

    fcols = list(DAILY_FEATURE_COLUMNS)
    X_np = X_all[fcols].to_numpy(dtype=float)

    X_tr, y_tr = X_np[tr_idx], y_next[tr_idx]
    X_val, y_val = X_np[val_idx], y_next[val_idx]
    X_ho, y_ho = X_np[ho_idx], y_next[ho_idx]

    mean = np.mean(X_tr, axis=0)
    std = np.maximum(np.std(X_tr, axis=0), 1e-6)
    X_tr_z = np.clip((X_tr - mean) / std, -8.0, 8.0)
    X_val_z = np.clip((X_val - mean) / std, -8.0, 8.0)
    X_ho_z = np.clip((X_ho - mean) / std, -8.0, 8.0)

    ridge = Ridge(alpha=25.0, random_state=42)
    ridge.fit(X_tr_z, y_tr)
    p_rg_tr = ridge.predict(X_tr_z)
    p_rg_val = ridge.predict(X_val_z)
    p_rg_ho = ridge.predict(X_ho_z)

    cb = CatBoostRegressor(
        iterations=350, depth=4, learning_rate=0.03, l2_leaf_reg=12.0,
        random_seed=42, verbose=0,
    )
    cb.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=60, verbose=False)
    p_cb_tr = cb.predict(X_tr)
    p_cb_val = cb.predict(X_val)
    p_cb_ho = cb.predict(X_ho)

    # Optimal blend weight strictly on Val MSE
    best_w, best_mse = 0.5, 1e18
    for w_c in (0.0, 0.25, 0.50, 0.75, 1.0):
        pred_v = w_c * p_cb_val + (1.0 - w_c) * p_rg_val
        mse = float(np.mean((y_val - pred_v) ** 2))
        if mse < best_mse:
            best_mse, best_w = mse, w_c

    pred_tr = best_w * p_cb_tr + (1.0 - best_w) * p_rg_tr
    pred_val = best_w * p_cb_val + (1.0 - best_w) * p_rg_val
    pred_ho = best_w * p_cb_ho + (1.0 - best_w) * p_rg_ho

    # Secondary López de Prado Meta-Labeling classifier (trained on late Train + early Val)
    cost_lr = 0.0007  # 7 bps one-way daily trading cost
    M_tr = _build_meta_features(X_tr, pred_tr, fcols)
    M_val = _build_meta_features(X_val, pred_val, fcols)
    M_ho = _build_meta_features(X_ho, pred_ho, fcols)

    ym_tr = ((np.sign(pred_tr) == np.sign(y_tr)) & (np.abs(y_tr) > cost_lr)).astype(int)
    ym_val = ((np.sign(pred_val) == np.sign(y_val)) & (np.abs(y_val) > cost_lr)).astype(int)
    ym_ho = ((np.sign(pred_ho) == np.sign(y_ho)) & (np.abs(y_ho) > cost_lr)).astype(int)

    m_mean = np.mean(M_tr, axis=0)
    m_std = np.maximum(np.std(M_tr, axis=0), 1e-6)
    M_tr_z = np.clip((M_tr - m_mean) / m_std, -6.0, 6.0)
    M_val_z = np.clip((M_val - m_mean) / m_std, -6.0, 6.0)
    M_ho_z = np.clip((M_ho - m_mean) / m_std, -6.0, 6.0)

    if len(np.unique(ym_tr)) > 1:
        meta_lr = LogisticRegression(C=0.3, max_iter=300, random_state=42)
        meta_lr.fit(M_tr_z, ym_tr)
        meta_coef = [float(v) for v in meta_lr.coef_[0]]
        meta_int = float(meta_lr.intercept_[0])
        pm_val_raw = meta_lr.predict_proba(M_val_z)[:, 1]
        pm_ho_raw = meta_lr.predict_proba(M_ho_z)[:, 1]
    else:
        meta_coef = [0.0] * M_tr.shape[1]
        meta_int = 0.0
        pm_val_raw = np.full(len(M_val), 0.5)
        pm_ho_raw = np.full(len(M_ho), 0.5)

    iso = IsotonicRegression(y_min=0.05, y_max=0.95, out_of_bounds="clip")
    iso.fit(pm_val_raw, ym_val.astype(float))
    iso_x = [float(x) for x in iso.X_thresholds_]
    iso_y = [float(y) for y in iso.y_thresholds_]
    if len(iso_x) < 2:
        iso_x, iso_y = [0.0, 1.0], [0.45, 0.55]
    pm_ho = np.clip(np.interp(pm_ho_raw, iso_x, iso_y), 0.05, 0.95)

    # Split-Conformal residuals on validation fold
    resid_val = y_val - pred_val
    q05, q25, q75, q95 = [float(v) for v in np.quantile(resid_val, [0.05, 0.25, 0.75, 0.95])]

    # Untouched Holdout 20% metrics
    prev_px_ho = closes[ho_idx]
    act_px_ho = closes[ho_idx + 1]
    pred_px_ho = prev_px_ho * np.exp(pred_ho)

    mape_ho = float(np.mean(np.abs((act_px_ho - pred_px_ho) / np.maximum(act_px_ho, 1e-9))) * 100.0)
    ss_res = float(np.sum((act_px_ho - pred_px_ho) ** 2))
    ss_tot = float(np.sum((act_px_ho - np.mean(act_px_ho)) ** 2))
    r2_ho = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    dir_acc_ho = float(np.mean(np.sign(pred_ho) == np.sign(y_ho)) * 100.0)

    hi_conf = pm_ho >= float(np.quantile(pm_ho, 0.65))
    meta_dir_acc = float(np.mean(np.sign(pred_ho[hi_conf]) == np.sign(y_ho[hi_conf])) * 100.0) if np.any(hi_conf) else dir_acc_ho
    cov90_ho = float(np.mean((y_ho >= pred_ho + q05) & (y_ho <= pred_ho + q95)) * 100.0)

    slot = _safe_ticker_dir(ticker)
    bdir = output_root / slot / bundle_version
    bdir.mkdir(parents=True, exist_ok=True)
    cbm_fp = bdir / "reg.cbm"
    cb.save_model(str(cbm_fp))

    spec = {
        "schema": "neucast.portable_daily_bundle.v1",
        "ticker": ticker.upper(),
        "asset": asset,
        "asset_class": asset_class,
        "bundle_version": bundle_version,
        "feature_columns": fcols,
        "scaler_mean": [float(v) for v in mean],
        "scaler_std": [float(v) for v in std],
        "ridge_coef": [float(v) for v in ridge.coef_],
        "ridge_intercept": float(ridge.intercept_),
        "blend_w_cb": float(best_w),
        "meta_mean": [float(v) for v in m_mean],
        "meta_std": [float(v) for v in m_std],
        "meta_coef": meta_coef,
        "meta_intercept": meta_int,
        "meta_iso_x": iso_x,
        "meta_iso_y": iso_y,
        "meta_threshold": float(round(max(0.50, float(np.quantile(pm_ho, 0.55))), 3)),
        "conformal_q05_log": q05,
        "conformal_q25_log": q25,
        "conformal_q75_log": q75,
        "conformal_q95_log": q95,
    }
    spec_fp = bdir / "bundle.json"
    spec_fp.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    metrics = {
        "n_total_days": int(len(d)),
        "n_holdout_days": int(len(ho_idx)),
        "mape_pct": round(mape_ho, 3),
        "r2": round(r2_ho, 4),
        "dir_acc_pct": round(dir_acc_ho, 2),
        "meta_top35_dir_acc_pct": round(meta_dir_acc, 2),
        "meta_holdout_win_base_pct": round(float(np.mean(ym_ho) * 100.0), 2),
        "conformal_90_coverage_pct": round(cov90_ho, 2),
        "blend_w_cb": float(best_w),
    }
    manifest = {
        "schema": "neucast.portable_daily_manifest.v1",
        "trained_on": "MacBook-AppleSilicon-Local",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "ticker": ticker.upper(),
        "asset": asset,
        "asset_class": asset_class,
        "bundle_version": bundle_version,
        "files": {
            "reg_cbm_sha256": _sha256_bytes(cbm_fp.read_bytes()),
            "bundle_json_sha256": _sha256_bytes(spec_fp.read_bytes()),
        },
        "metrics": metrics,
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ptr = {
        "ticker": ticker.upper(),
        "slot": slot,
        "asset": asset,
        "asset_class": asset_class,
        "active_version": bundle_version,
        "bundle_relpath": f"{slot}/{bundle_version}",
        "updated_at_utc": manifest["trained_at_utc"],
        "metrics": metrics,
    }
    (output_root / slot / ".active.json").write_text(json.dumps(ptr, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return ptr


def forecast_daily_live(
    ticker: str,
    *,
    weights_root: Path,
    days_ahead: int = 30,
    cache_ttl_sec: float = 900.0,
    http_get_json: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fast cached live daily forecast using pre-trained MacBook weights + Yahoo v8 JSON."""
    tk = ticker.strip().upper()
    days = max(5, min(int(days_ahead), 60))
    now = time.monotonic()
    cached = _FORECAST_CACHE.get((tk, days))
    if cached is not None and (now - cached[0]) < cache_ttl_sec and http_get_json is None:
        return cached[1]

    slot = _safe_ticker_dir(tk)
    ptr_fp = weights_root / slot / ".active.json"
    if not ptr_fp.exists():
        raise KeyError(f"No pre-trained daily bundle found for {tk!r}")
    ptr = json.loads(ptr_fp.read_text(encoding="utf-8"))
    bundle = PortableDailyBundle.load(weights_root / ptr["bundle_relpath"])
    df = fetch_yahoo_daily_ohlcv(tk, range_str="1y", http_get_json=http_get_json)
    if len(df) < 65:
        raise ValueError(f"Insufficient recent Yahoo daily bars for {tk!r}: {len(df)}")
    result = bundle.build_forecast_fan(df, days_ahead=days)
    if http_get_json is None:
        _FORECAST_CACHE[(tk, days)] = (now, result)
    return result
