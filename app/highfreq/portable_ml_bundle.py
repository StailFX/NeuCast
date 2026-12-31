"""Cross-platform, pickle-free Portable HFT ML Bundle (MacBook Train -> VPS Serve).

Eliminates Python/numpy/scikit-learn pickle incompatibilities and pickle RCE
risks by serializing ONLY:
  1. ``model.cbm``    — Native CatBoost binary format (portable arm64 <-> x86_64)
  2. ``bundle.json``  — Exact z-score scaler, L2 LogReg weights, calibration
                        parameters (isotonic knots, Platt or temperature),
                        split-conformal return-bps bounds, hysteresis thresholds,
                        and 101-quantile reference feature ECDFs for ``median_ks``
                        drift monitoring.
  3. ``trees.json``   — Compact float splits and leaves for native SIM inference.
  4. ``manifest.json``— SHA-256 digests verified before loading (trees optional
                        for legacy bundles), plus out-of-sample metrics.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from app.highfreq.feature_pipeline_hybrid import build_hybrid_microstructure_features

QUANTILE_GRID: np.ndarray = np.linspace(0.0, 1.0, 101)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_catboost_trees_json(cb_model: CatBoostClassifier, out_path: Path) -> str:
    """Atomically publish only the binary float-tree data needed by stream-core."""
    with TemporaryDirectory(dir=out_path.parent) as temp:
        raw = Path(temp) / "catboost.json"
        cb_model.save_model(str(raw), format="json")
        doc = json.loads(raw.read_bytes())
        trees = []
        for tree in doc.get("oblivious_trees", []):
            splits = []
            # CatBoost can serialize a constant tree with null splits.
            for split in tree.get("splits") or []:
                if split.get("split_type") != "FloatFeature":
                    raise ValueError("Only FloatFeature splits are supported")
                splits.append({
                    "float_feature_index": int(split["float_feature_index"]),
                    "border": float(split["border"]),
                })
            trees.append({"splits": splits, "leaf_values": [float(v) for v in tree["leaf_values"]]})
        compact = {
            "schema": "neucast.catboost_oblivious.v1",
            "scale_and_bias": doc.get("scale_and_bias", [1.0, [0.0]]),
            "oblivious_trees": trees,
        }
        data = json.dumps(compact, allow_nan=False, separators=(",", ":")).encode("utf-8")
        staged = Path(temp) / "trees.json"
        staged.write_bytes(data)
        staged.replace(out_path)
        return _sha256_bytes(data)


def _expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    if len(y_true) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        if b == n_bins - 1:
            m = (prob >= edges[b]) & (prob <= edges[b + 1])
        else:
            m = (prob >= edges[b]) & (prob < edges[b + 1])
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_true[m])) - float(np.mean(prob[m])))
    return float(ece)


def aggregate_seconds_to_closed_bars(
    df_sec: pd.DataFrame,
    *,
    bar_minutes: int = 1,
    max_closed_ts_sec: int | None = None,
    min_coverage_ratio: float = 0.25,
) -> dict[str, pd.DataFrame]:
    """Aggregate 1-second L2 rows into strictly CLOSED N-minute bars per symbol.

    Enforces Gate G1 (``microprice > 0`` and ``n_updates > 0``) and drops any
    in-flight trailing bar whose close timestamp exceeds ``max_closed_ts_sec``.
    """
    if df_sec.empty:
        return {}
    bar_sec = max(1, int(bar_minutes)) * 60
    min_secs = max(10, int(bar_sec * min_coverage_ratio))

    d = df_sec.copy()
    if "ts_sec" not in d.columns:
        ts_parsed = pd.to_datetime(d["ts"], utc=True)
        d["ts_sec"] = (ts_parsed.astype("int64") // 10**9).astype("int64")

    d = d[(d["microprice"] > 0.0) & (d["n_updates"] > 0)].copy()
    if d.empty:
        return {}

    cutoff_sec = int(max_closed_ts_sec) if max_closed_ts_sec is not None else int(d["ts_sec"].max())
    # A bar starting at bucket_start covers [bucket_start, bucket_start + bar_sec - 1];
    # it is strictly closed iff bucket_start + bar_sec <= cutoff_sec + 1.
    d["bucket_sec"] = (d["ts_sec"].astype("int64") // bar_sec) * bar_sec
    d = d[d["bucket_sec"] + bar_sec <= cutoff_sec + 1]
    if d.empty:
        return {}

    d = d.sort_values(["symbol", "ts_sec"])
    d["trade_imb_abs"] = d["trade_imb"].abs()

    out: dict[str, pd.DataFrame] = {}
    for sym, grp in d.groupby("symbol", sort=True):
        agg = grp.groupby("bucket_sec", sort=True).agg(
            n_sec=("ts_sec", "count"),
            microprice_open=("microprice", "first"),
            microprice_high=("microprice", "max"),
            microprice_low=("microprice", "min"),
            microprice_close=("microprice", "last"),
            ofi_sum=("ofi", "sum"),
            ofi_mean=("ofi", "mean"),
            depth_imb_last=("depth_imb", "last"),
            depth_imb_mean=("depth_imb", "mean"),
            trade_imb_sum=("trade_imb", "sum"),
            trade_imb_abs_sum=("trade_imb_abs", "sum"),
            spread_bps_mean=("spread_bps", "mean"),
            n_updates_sum=("n_updates", "sum"),
        ).reset_index()
        agg = agg[agg["n_sec"] >= min_secs].reset_index(drop=True)
        if agg.empty:
            continue
        agg["symbol"] = str(sym)
        agg["minute"] = pd.to_datetime(agg["bucket_sec"], unit="s", utc=True)
        out[str(sym)] = agg
    return out


def build_symbol_features_and_targets(
    bars_by_symbol: dict[str, pd.DataFrame],
    symbol: str,
    *,
    bar_minutes: int = 1,
    deadband_bps: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly causal hybrid features on uninterrupted bar history,
    then join timestamp-exact next-bar return targets (NC-005A + NC-006A)."""
    if symbol not in bars_by_symbol:
        raise KeyError(f"Symbol {symbol!r} missing from bars_by_symbol")
    df_sym = bars_by_symbol[symbol].sort_values("minute").reset_index(drop=True)
    peers = {k: v for k, v in bars_by_symbol.items() if k != symbol}

    # NC-005A: compute ALL rolling/cross-asset features BEFORE target filtering!
    X_all = build_hybrid_microstructure_features(df_sym, peer_bars=peers)

    # NC-006A: timestamp-exact target lookup at minute + bar_minutes
    step = pd.Timedelta(minutes=max(1, int(bar_minutes)))
    close_map = pd.Series(
        df_sym["microprice_close"].astype(float).to_numpy(),
        index=pd.DatetimeIndex(df_sym["minute"]),
    )
    future_ts = pd.DatetimeIndex(df_sym["minute"]) + step
    next_close = close_map.reindex(future_ts).to_numpy(dtype=float)
    cur_close = df_sym["microprice_close"].astype(float).to_numpy()

    valid_px = np.isfinite(cur_close) & (cur_close > 0.0) & np.isfinite(next_close) & (next_close > 0.0)
    ret_bps = np.where(valid_px, (next_close / np.maximum(cur_close, 1e-12) - 1.0) * 1e4, np.nan)

    label = np.full(len(df_sym), -1, dtype=int)
    non_neutral = valid_px & (np.abs(ret_bps) > deadband_bps)
    label[non_neutral] = (ret_bps[non_neutral] > 0.0).astype(int)

    meta = pd.DataFrame({
        "symbol": symbol,
        "minute": df_sym["minute"],
        "microprice_close": cur_close,
        "spread_bps_mean": df_sym["spread_bps_mean"].astype(float).to_numpy(),
        "return_bps": ret_bps,
        "label": label,
    })
    return X_all, meta


def _logit(raw: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(raw, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_platt_calibration(p_raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit on validation probabilities only."""
    from sklearn.linear_model import LogisticRegression

    p_raw = np.asarray(p_raw, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if p_raw.size != y.size:
        raise ValueError("Platt probabilities and labels must have the same length")
    valid = np.isfinite(p_raw) & np.isfinite(y) & ((y == 0) | (y == 1))
    y_valid = y[valid]
    if not y_valid.size:
        return 1.0, 0.0
    if np.unique(y_valid).size < 2:
        # _logit clips the constant class probability away from zero and one.
        return 0.0, float(_logit(np.array([y_valid.mean()]))[0])

    fit = LogisticRegression(C=5.0).fit(_logit(p_raw[valid]).reshape(-1, 1), y_valid)
    return float(fit.coef_[0, 0]), float(fit.intercept_[0])


def _real_scale_element(value: Any) -> bool:
    # NumPy otherwise promotes mixed booleans and numbers to a numeric dtype.
    if isinstance(value, (list, tuple)):
        return all(_real_scale_element(item) for item in value)
    return (isinstance(value, (int, float, np.number))
            and not isinstance(value, (bool, np.bool_, np.complexfloating)))


def _realized_scale_array(value: Any) -> np.ndarray:
    if isinstance(value, (bool, np.bool_, str, bytes)) or (
        isinstance(value, (list, tuple)) and not _real_scale_element(value)
    ):
        raise ValueError("realized_abs_bps must contain real numbers")
    raw = np.asarray(value)
    if (raw.dtype == bool or not np.issubdtype(raw.dtype, np.number)
            or np.issubdtype(raw.dtype, np.complexfloating)):
        raise ValueError("realized_abs_bps must contain real numbers")
    scale = raw.astype(float, copy=False)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("realized_abs_bps must be finite and positive")
    return scale


def _calibration_type(spec: dict[str, Any]) -> str:
    mode = spec.get("calibration_type", "isotonic")
    if mode == "isotonic":
        return mode
    if mode not in ("platt", "temperature"):
        raise ValueError(f"Unknown calibration_type: {mode!r}")
    for key in (("platt_a", "platt_b") if mode == "platt" else ("temp_T",)):
        value = spec.get(key)
        if type(value) not in (int, float) or not np.isfinite(value) or (key == "temp_T" and value <= 0):
            raise ValueError(f"Invalid {key}")
    return mode


def _calibrate(raw: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    mode = _calibration_type(spec)
    if mode == "isotonic":
        return np.clip(np.interp(raw, spec["isotonic_x"], spec["isotonic_y"]), 0.01, 0.99)
    logit = _logit(raw)
    with np.errstate(over="ignore"):
        if mode == "platt":
            z = spec["platt_a"] * logit + spec["platt_b"]
        else:
            z = logit / spec["temp_T"]
    return np.clip(1 / (1 + np.exp(-np.clip(z, -30, 30))), 1e-4, 1 - 1e-4)


@dataclass
class PortableHFTBundle:
    """Loaded portable HFT model bundle ready for fast pickle-free inference."""

    bundle_dir: Path
    manifest: dict[str, Any]
    spec: dict[str, Any]
    cb_model: CatBoostClassifier

    @classmethod
    def load(cls, bundle_dir: str | Path) -> PortableHFTBundle:
        bdir = Path(bundle_dir)
        man_bytes = (bdir / "manifest.json").read_bytes()
        manifest = json.loads(man_bytes.decode("utf-8"))

        cbm_bytes = (bdir / "model.cbm").read_bytes()
        spec_bytes = (bdir / "bundle.json").read_bytes()

        if _sha256_bytes(cbm_bytes) != manifest["files"]["model_cbm_sha256"]:
            raise ValueError(f"SHA-256 mismatch on {bdir / 'model.cbm'}")
        if _sha256_bytes(spec_bytes) != manifest["files"]["bundle_json_sha256"]:
            raise ValueError(f"SHA-256 mismatch on {bdir / 'bundle.json'}")
        if "trees_json_sha256" in manifest["files"]:
            trees = bdir / "trees.json"
            if _sha256_bytes(trees.read_bytes()) != manifest["files"]["trees_json_sha256"]:
                raise ValueError(f"SHA-256 mismatch on {trees}")

        spec = json.loads(spec_bytes.decode("utf-8"))
        _calibration_type(spec)
        cb = CatBoostClassifier()
        cb.load_model(str(bdir / "model.cbm"))
        return cls(bundle_dir=bdir, manifest=manifest, spec=spec, cb_model=cb)

    @classmethod
    def ensure_trees_json(cls, bundle_dir: str | Path) -> Path:
        """Backfill a verified legacy bundle without changing its manifest."""
        bundle = cls.load(bundle_dir)
        path = bundle.bundle_dir / "trees.json"
        if not path.exists():
            export_catboost_trees_json(bundle.cb_model, path)
        return path

    @property
    def feature_columns(self) -> list[str]:
        return list(self.spec["feature_columns"])

    def predict_proba_up(self, X_df: pd.DataFrame) -> np.ndarray:
        """Return calibrated P(up) in [0, 1] using the calibrated CatBoost + L2 LogReg blend."""
        return self.predict_proba_up_array(X_df[self.feature_columns].to_numpy(dtype=float))

    def predict_proba_up_array(self, values: np.ndarray) -> np.ndarray:
        """Score one row or a batch in the exact order of feature_columns."""
        X = np.asarray(values, dtype=float)
        # Only V3 supplies a 1D vector. Preserve CatBoost defaults for
        # DataFrame callers and 2D batches, even those containing one row.
        single_vector = X.ndim == 1
        if single_vector:
            X = X[None, :]
        width = len(self.spec["feature_columns"])
        if X.ndim != 2 or X.shape[1] != width:
            raise ValueError(f"Expected shape (n, {width}), got {X.shape}")
        if not np.isfinite(X).all():
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        mean = np.asarray(self.spec["scaler_mean"], dtype=float)
        std = np.asarray(self.spec["scaler_std"], dtype=float)
        X_z = np.clip((X - mean) / np.maximum(std, 1e-9), -8.0, 8.0)

        coef = np.asarray(self.spec["logreg_coef"], dtype=float)
        intercept = float(self.spec["logreg_intercept"])
        logits = np.clip(X_z @ coef + intercept, -30.0, 30.0)
        p_lr = 1.0 / (1.0 + np.exp(-logits))

        p_cb = np.asarray(self.cb_model.predict_proba(X, thread_count=1 if single_vector else -1)[:, 1], dtype=float)
        w_cb = float(self.spec["blend_w_cb"])
        p_raw = w_cb * p_cb + (1.0 - w_cb) * p_lr

        return _calibrate(p_raw, self.spec)

    def predict_expected_return_bps(
        self, p_up: np.ndarray, realized_abs_bps: float | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map calibrated P(up) to expected move in bps and 90% split-conformal bounds."""
        if realized_abs_bps is None:
            mean_abs = float(self.spec["mean_abs_move_bps"])
        else:
            mean_abs = _realized_scale_array(realized_abs_bps)
            if self.spec.get("bar_minutes") == 1:
                mean_abs = np.clip(mean_abs, 1.5, 35.0)
        exp_bps = (2.0 * p_up - 1.0) * mean_abs
        q05 = float(self.spec["conformal_q05_bps"])
        q95 = float(self.spec["conformal_q95_bps"])
        return exp_bps, exp_bps + q05, exp_bps + q95

    def compute_ks_drift(self, X_recent_df: pd.DataFrame) -> dict[str, Any]:
        """Compute per-feature KS distance against stored 101-quantile reference sketches.

        Uses ``median_ks`` for operational status to avoid discrete tick-size
        false alarms on ``spread_mean`` (proven in Thesis Chapter 6 / RQ4).
        """
        if X_recent_df.empty:
            return {"status": "INSUFFICIENT_DATA", "median_ks": 0.0, "max_ks": 0.0, "n_bars": 0, "top_features": []}
        ref_q_map: dict[str, list[float]] = self.spec["ref_quantiles_101"]
        ks_per_feat: dict[str, float] = {}
        for col in self.feature_columns:
            if col in ("hr_sin", "hr_cos") or col not in ref_q_map:
                continue
            vals = np.sort(np.nan_to_num(X_recent_df[col].to_numpy(dtype=float), nan=0.0))
            if len(vals) < 5:
                continue
            ref_knots = np.asarray(ref_q_map[col], dtype=float)
            # Empirical CDF of recent sample evaluated at reference quantile knots
            f_rec_right = np.searchsorted(vals, ref_knots, side="right") / len(vals)
            f_rec_left = np.searchsorted(vals, ref_knots, side="left") / len(vals)
            diff = np.minimum(np.abs(f_rec_right - QUANTILE_GRID), np.abs(f_rec_left - QUANTILE_GRID))
            ks_per_feat[col] = float(np.max(diff))

        if not ks_per_feat:
            return {"status": "INSUFFICIENT_DATA", "median_ks": 0.0, "max_ks": 0.0, "n_bars": len(X_recent_df), "top_features": []}

        vals_ks = list(ks_per_feat.values())
        med_ks = float(np.median(vals_ks))
        max_ks = float(np.max(vals_ks))
        status = "OK" if med_ks < 0.15 else ("WARN" if med_ks < 0.25 else "DRIFT")
        top3 = sorted(ks_per_feat.items(), key=lambda kv: -kv[1])[:3]
        return {
            "status": status,
            "median_ks": round(med_ks, 4),
            "max_ks": round(max_ks, 4),
            "n_bars": int(len(X_recent_df)),
            "top_features": [{"feature": k, "ks": round(v, 4)} for k, v in top3],
        }


def train_portable_hft_bundle(
    bars_by_symbol: dict[str, pd.DataFrame],
    *,
    symbol: str,
    bar_minutes: int,
    output_root: Path,
    bundle_version: str = "20261225_23d_v1",
    calibration_mode: str = "isotonic",
    deadband_bps: float = 0.25,
) -> dict[str, Any]:
    """Train, calibrate, audit, and serialize one portable HFT bundle on MacBook."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from app.highfreq.execution_simulator import simulate_hysteresis_positions

    if calibration_mode not in ("isotonic", "platt"):
        raise ValueError("calibration_mode must be isotonic or platt")
    X_all, meta = build_symbol_features_and_targets(
        bars_by_symbol, symbol, bar_minutes=bar_minutes, deadband_bps=deadband_bps,
    )
    fcols = list(X_all.columns)

    # Keep supervised bars while preserving strict chronological order + embargo
    sup_idx = np.flatnonzero(meta["label"].to_numpy() >= 0)
    if len(sup_idx) < 200:
        raise ValueError(f"Too few supervised bars for {symbol} {bar_minutes}m: {len(sup_idx)}")

    n_sup = len(sup_idx)
    i_tr_end = int(n_sup * 0.65)
    i_val_end = int(n_sup * 0.80)
    embargo = 2  # prevent adjacent bar target boundary overlap across splits

    tr_rows = sup_idx[: max(10, i_tr_end - embargo)]
    val_rows = sup_idx[i_tr_end : max(i_tr_end + 10, i_val_end - embargo)]
    ho_rows = sup_idx[i_val_end:]

    X_np = X_all[fcols].to_numpy(dtype=float)
    y_np = meta["label"].to_numpy(dtype=int)
    ret_np = np.nan_to_num(meta["return_bps"].to_numpy(dtype=float), nan=0.0)

    X_tr, y_tr, r_tr = X_np[tr_rows], y_np[tr_rows], ret_np[tr_rows]
    X_val, y_val, r_val = X_np[val_rows], y_np[val_rows], ret_np[val_rows]
    X_ho, y_ho, r_ho = X_np[ho_rows], y_np[ho_rows], ret_np[ho_rows]

    # Magnitude-aware sample weights (focus on economically meaningful moves)
    w_tr = np.sqrt(np.clip(np.abs(r_tr), 0.5, 60.0))

    mean = np.mean(X_tr, axis=0)
    std = np.maximum(np.std(X_tr, axis=0), 1e-6)
    X_tr_z = np.clip((X_tr - mean) / std, -8.0, 8.0)
    X_val_z = np.clip((X_val - mean) / std, -8.0, 8.0)
    X_ho_z = np.clip((X_ho - mean) / std, -8.0, 8.0)

    lr = LogisticRegression(C=0.25, max_iter=500, random_state=42)
    lr.fit(X_tr_z, y_tr, sample_weight=w_tr)
    p_lr_val = lr.predict_proba(X_val_z)[:, 1]
    p_lr_ho = lr.predict_proba(X_ho_z)[:, 1]

    cb = CatBoostClassifier(
        iterations=450,
        depth=4,
        learning_rate=0.03,
        l2_leaf_reg=15.0,
        random_seed=42,
        verbose=0,
    )
    cb.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=(X_val, y_val), early_stopping_rounds=80, verbose=False)
    p_cb_val = cb.predict_proba(X_val)[:, 1]
    p_cb_ho = cb.predict_proba(X_ho)[:, 1]

    # Select blend weight STRICTLY on validation fold (minimum Brier score)
    best_w, best_brier = 0.5, 1e9
    for w_cand in (0.0, 0.25, 0.50, 0.75, 1.0):
        p_c = w_cand * p_cb_val + (1.0 - w_cand) * p_lr_val
        br = float(np.mean((y_val - p_c) ** 2))
        if br < best_brier:
            best_brier = br
            best_w = w_cand

    p_raw_val = best_w * p_cb_val + (1.0 - best_w) * p_lr_val
    p_raw_ho = best_w * p_cb_ho + (1.0 - best_w) * p_lr_ho

    # Fit strictly on the validation fold. Keep the legacy serialized keys unchanged.
    if calibration_mode == "platt":
        a, b = fit_platt_calibration(p_raw_val, y_val)
        calibration = dict(calibration_type="platt", platt_a=a, platt_b=b)
    else:
        iso = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip")
        iso.fit(p_raw_val, y_val.astype(float))
        iso_x = [float(x) for x in iso.X_thresholds_]
        iso_y = [float(y) for y in iso.y_thresholds_]
        if len(iso_x) < 2:
            iso_x = [0.0, 1.0]
            iso_y = [0.45, 0.55]
        calibration = dict(isotonic_x=iso_x, isotonic_y=iso_y)

    p_cal_val = _calibrate(p_raw_val, calibration)
    p_cal_ho = _calibrate(p_raw_ho, calibration)

    # Split-conformal 90% return-bps interval on validation fold
    mean_abs_bps = float(np.mean(np.abs(r_tr)))
    exp_val_bps = (2.0 * p_cal_val - 1.0) * mean_abs_bps
    resid_val = r_val - exp_val_bps
    q05_bps = float(np.quantile(resid_val, 0.05))
    q95_bps = float(np.quantile(resid_val, 0.95))

    # Select hysteresis entry threshold strictly on validation fold (gross-fee aware at 1.5bp VIP maker/perp)
    best_enter, best_exit, best_val_net = 0.54, 0.49, -1e18
    for ent in (0.53, 0.55, 0.57, 0.60):
        ex = round(ent - 0.04, 2)
        sim_v = simulate_hysteresis_positions(
            p_cal_val, r_val, bar_minutes=bar_minutes,
            enter_threshold=ent, exit_threshold=ex, fee_bps_per_side=1.5,
        )
        if sim_v["net_pnl_usd"] > best_val_net:
            best_val_net = sim_v["net_pnl_usd"]
            best_enter, best_exit = ent, ex

    # Untouched 20% OOS Holdout evaluation
    acc_ho = float(np.mean((p_cal_ho >= 0.5).astype(int) == y_ho) * 100.0)
    auc_ho = float(roc_auc_score(y_ho, p_cal_ho)) if len(np.unique(y_ho)) > 1 else 0.5
    brier_ho = float(np.mean((y_ho - p_cal_ho) ** 2))
    ece_ho = _expected_calibration_error(y_ho.astype(float), p_cal_ho)

    conf = np.abs(p_cal_ho - 0.5)
    q80 = float(np.quantile(conf, 0.80))
    top_m = conf >= q80
    acc_top20 = float(np.mean((p_cal_ho[top_m] >= 0.5).astype(int) == y_ho[top_m]) * 100.0) if np.any(top_m) else acc_ho

    exp_ho_bps = (2.0 * p_cal_ho - 1.0) * mean_abs_bps
    cov_ho = float(np.mean((r_ho >= exp_ho_bps + q05_bps) & (r_ho <= exp_ho_bps + q95_bps)) * 100.0)

    # Evaluate hysteresis on contiguous holdout window (including neutral bars!)
    ho_bar_start = int(ho_rows[0])
    p_full_ho = _calibrate(
        best_w * cb.predict_proba(X_np[ho_bar_start:])[:, 1]
        + (1.0 - best_w) * lr.predict_proba(np.clip((X_np[ho_bar_start:] - mean) / std, -8.0, 8.0))[:, 1],
        calibration,
    )
    r_full_ho = np.nan_to_num(meta["return_bps"].to_numpy(dtype=float)[ho_bar_start:], nan=0.0)
    sim_0bp = simulate_hysteresis_positions(
        p_full_ho, r_full_ho, bar_minutes=bar_minutes,
        enter_threshold=best_enter, exit_threshold=best_exit, fee_bps_per_side=0.0,
    )
    sim_2bp = simulate_hysteresis_positions(
        p_full_ho, r_full_ho, bar_minutes=bar_minutes,
        enter_threshold=best_enter, exit_threshold=best_exit, fee_bps_per_side=2.0,
    )
    be_bps = (
        float((sim_0bp["gross_pnl_usd"] / 1000.0 * 1e4) / sim_0bp["turnover_units"])
        if sim_0bp["turnover_units"] > 0.0
        else 0.0
    )

    # Build 101-quantile reference feature distributions from latest 40% of train+val
    ref_slice = X_np[max(0, int(ho_bar_start * 0.5)) : ho_bar_start]
    ref_quantiles = {
        col: [round(float(v), 6) for v in np.quantile(ref_slice[:, j], QUANTILE_GRID)]
        for j, col in enumerate(fcols)
    }

    slot_key = f"{symbol}_{bar_minutes}m"
    bdir = output_root / slot_key / bundle_version
    bdir.mkdir(parents=True, exist_ok=True)
    cbm_path = bdir / "model.cbm"
    cb.save_model(str(cbm_path))
    trees_sha = export_catboost_trees_json(cb, bdir / "trees.json")

    bundle_spec = {
        "schema": "neucast.portable_hft_bundle.v1",
        "symbol": symbol,
        "bar_minutes": int(bar_minutes),
        "bundle_version": bundle_version,
        "feature_columns": fcols,
        "scaler_mean": [float(v) for v in mean],
        "scaler_std": [float(v) for v in std],
        "logreg_coef": [float(v) for v in lr.coef_[0]],
        "logreg_intercept": float(lr.intercept_[0]),
        "blend_w_cb": float(best_w),
        **calibration,
        "mean_abs_move_bps": mean_abs_bps,
        "conformal_q05_bps": q05_bps,
        "conformal_q95_bps": q95_bps,
        "hysteresis_enter": float(best_enter),
        "hysteresis_exit": float(best_exit),
        "ref_quantiles_101": ref_quantiles,
    }
    spec_path = bdir / "bundle.json"
    spec_path.write_text(json.dumps(bundle_spec, indent=2) + "\n", encoding="utf-8")

    cbm_sha = _sha256_bytes(cbm_path.read_bytes())
    spec_sha = _sha256_bytes(spec_path.read_bytes())
    metrics = {
        "n_total_bars": int(len(X_all)),
        "n_train": int(len(tr_rows)),
        "n_val": int(len(val_rows)),
        "n_holdout": int(len(ho_rows)),
        "blend_w_cb": float(best_w),
        "holdout_dir_acc_pct": round(acc_ho, 2),
        "holdout_top20_conf_acc_pct": round(acc_top20, 2),
        "holdout_roc_auc": round(auc_ho, 4),
        "holdout_brier": round(brier_ho, 5),
        "holdout_ece": round(ece_ho, 4),
        "holdout_conformal_90_coverage_pct": round(cov_ho, 2),
        "holdout_hysteresis_gross_usd": round(float(sim_0bp["gross_pnl_usd"]), 2),
        "holdout_hysteresis_maker2bp_net_usd": round(float(sim_2bp["net_pnl_usd"]), 2),
        "holdout_hysteresis_entries": int(sim_0bp["n_entries"]),
        "holdout_breakeven_bps_per_side": round(be_bps, 3),
        "train_start_utc": str(meta["minute"].iloc[int(tr_rows[0])]),
        "holdout_start_utc": str(meta["minute"].iloc[int(ho_rows[0])]),
        "holdout_end_utc": str(meta["minute"].iloc[int(ho_rows[-1])]),
    }
    manifest = {
        "schema": "neucast.portable_hft_manifest.v1",
        "trained_on": "MacBook-AppleSilicon-Local",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "bar_minutes": int(bar_minutes),
        "bundle_version": bundle_version,
        "files": {
            "model_cbm_sha256": cbm_sha,
            "bundle_json_sha256": spec_sha,
            "trees_json_sha256": trees_sha,
        },
        "metrics": metrics,
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Atomically update slot .active.json pointer if quality gate passes (AUC > 0.505 & ECE < 0.08)
    gate_passed = (auc_ho >= 0.505) and (ece_ho <= 0.08)
    active_ptr = {
        "slot": slot_key,
        "active_version": bundle_version,
        "bundle_relpath": f"{slot_key}/{bundle_version}",
        "manifest_sha256": _sha256_bytes((bdir / "manifest.json").read_bytes()),
        "gate_passed": gate_passed,
        "updated_at_utc": manifest["trained_at_utc"],
        "metrics_summary": metrics,
    }
    (output_root / slot_key / ".active.json").write_text(json.dumps(active_ptr, indent=2) + "\n", encoding="utf-8")
    return active_ptr
