"""Warm in-RAM HFT & Perp ML bundle cache with .active.json mtime/relpath hot-reload."""
from __future__ import annotations

import json
import logging
from operator import itemgetter
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import pandas as pd

from app.highfreq import multi_horizon_arena as arena
from app.highfreq.feature_pipeline_hybrid import HYBRID_BASE_COLUMNS, _peer_columns, build_hybrid_microstructure_features
from app.highfreq.portable_ml_bundle import PortableHFTBundle
from app.highfreq.portable_perp_bundle import PortablePerpMLBundle

LOG = logging.getLogger(__name__)
MAJORS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
T = TypeVar("T")
_WIRE_COLUMNS = {
    sym: HYBRID_BASE_COLUMNS + [col for peer in sorted(MAJORS) if peer != sym for col in _peer_columns(peer)]
    for sym in MAJORS
}
_TOX_INPUTS = itemgetter("ofi_sum", "spread_bps_mean", "microprice_high", "microprice_low", "microprice_close")


def _live_toxicity(rows: list[dict[str, Any]], last: int, step: int) -> bool | None:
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

    # Match the 60-bar sample z-scores from bar 10 onward. Centering each
    # window at its last value keeps constant inputs exactly zero.
    padded = np.zeros((3, len(rows) + 59))
    padded[:, 59:] = values
    windows = np.lib.stride_tricks.sliding_window_view(padded, 60, axis=1)[:, 9:]
    delta = windows[..., -1:] - windows
    count = np.minimum(np.arange(10, len(rows) + 1), 60)
    delta[:, :50, :] *= np.arange(60) >= (60 - count[:50, None])
    mean = delta.sum(axis=-1) / count
    variance = (np.square(delta).sum(axis=-1) - count * mean**2) / (count - 1)
    tox = (mean / np.sqrt(np.maximum(variance, 1e-12))).sum(axis=0)
    # The validated 61-bar tail always provides >=15 prior observations.
    return bool(tox[-1] > np.quantile(tox[:-1], 0.82))


def _model_input(symbol: str, vector: Any, columns: list[str]) -> np.ndarray | None:
    wire = _WIRE_COLUMNS[symbol]
    if (not isinstance(vector, list) or len(vector) != len(wire)
            or any(type(v) not in (int, float) for v in vector)):
        return None
    if columns != wire:
        if len(columns) != len(wire) or set(columns) != set(wire):
            return None
        by_name = dict(zip(wire, vector))
        vector = [by_name[col] for col in columns]
    try:
        values = np.asarray(vector, dtype=float)
    except OverflowError:
        return None
    return values if np.isfinite(values).all() else None


def _z_roll(s: pd.Series) -> np.ndarray:
    m, sd = s.rolling(60, min_periods=10).mean(), s.rolling(60, min_periods=10).std().clip(lower=1e-6)
    return ((s - m) / sd).fillna(0.0).to_numpy()


class BundleCache:
    """Keeps active PortableHFTBundle and PortablePerpMLBundle models warm in RAM."""

    def __init__(self, hft_weights_root: Path = arena.DEFAULT_HFT_WEIGHTS, perp_weights_root: Path = arena.DEFAULT_PERP_WEIGHTS) -> None:
        self.hft_weights_root, self.perp_weights_root = Path(hft_weights_root), Path(perp_weights_root)
        self._hft_cache: dict[str, tuple[int, str, PortableHFTBundle]] = {}
        self._perp_cache: dict[str, tuple[int, str, PortablePerpMLBundle]] = {}

    @staticmethod
    def _get_or_reload(cache: dict[str, tuple[int, str, T]], root: Path, slot: str, loader: Callable[[Path], T]) -> T | None:
        ptr_fp = root / slot / ".active.json"
        try:
            st, rel = ptr_fp.stat(), str(json.loads(ptr_fp.read_text(encoding="utf-8"))["bundle_relpath"])
            if (c := cache.get(slot)) is not None and c[0] == st.st_mtime_ns and c[1] == rel:
                return c[2]
            bundle = loader(root / rel)
        except Exception as exc:
            LOG.warning("Bundle slot %s unavailable: %s", slot, exc)
            if c := cache.get(slot):
                return c[2]
            return None
        cache[slot] = (st.st_mtime_ns, rel, bundle)
        return bundle

    def get_hft_bundle(self, symbol: str, bar_minutes: int) -> PortableHFTBundle | None:
        return self._get_or_reload(self._hft_cache, self.hft_weights_root, f"{symbol}_{int(bar_minutes)}m", PortableHFTBundle.load)

    def get_perp_bundle(self, slot: str) -> PortablePerpMLBundle | None:
        return self._get_or_reload(self._perp_cache, self.perp_weights_root, slot, PortablePerpMLBundle.load)

    def preload(self) -> dict[str, int]:
        n_hft = sum(1 for s in MAJORS for bm in (1, 5, 15)
                    if (self.hft_weights_root / f"{s}_{bm}m/.active.json").exists() and self.get_hft_bundle(s, bm) is not None)
        n_perp = sum(1 for slot in (*(f"{s}_PERP_15m" for s in MAJORS), "PERP_15P_1h")
                     if (self.perp_weights_root / f"{slot}/.active.json").exists() and self.get_perp_bundle(slot) is not None)
        return {"hft": n_hft, "perp": n_perp}

    def evaluate_hft_bar_close(
        self, event: dict[str, Any], hft_state: dict[str, Any],
        oi_radar: list[dict[str, Any]] | None = None, *, perp_15m_data: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        bm, bars_raw = int(event.get("bar_minutes", 0)), event.get("bars")
        if bm not in (1, 5, 15) or not isinstance(bars_raw, dict) or set(bars_raw) != set(MAJORS) or "bucket_sec" not in event:
            return []
        h_key, step_sec, last = f"{bm}m", bm * 60, int(event["bucket_sec"])
        close_sec, overlay, atr_map = last + step_sec, (perp_15m_data or {}).get("overlay", {}), (perp_15m_data or {}).get("atr_pct", {})
        if (event.get("horizon", h_key) != h_key or int(event.get("close_sec", close_sec)) != close_sec
                or (bm == 15 and any(s not in overlay or s not in atr_map for s in MAJORS))):
            return []
        live = any(key in event for key in ("features", "feature_schema", "feature_ns"))
        if live:
            schema, elapsed, features = event.get("feature_schema"), event.get("feature_ns"), event.get("features")
            if (type(schema) is not int or schema != 1 or type(elapsed) is not int or elapsed < 0
                    or not isinstance(features, dict) or set(features) != set(MAJORS)):
                return []
        bars_map: dict[str, pd.DataFrame] = {}
        toxicity: dict[str, bool] = {}
        for sym in MAJORS:
            if live:
                toxic = _live_toxicity(bars_raw[sym], last, step_sec)
                if toxic is None:
                    return []
                toxicity[sym] = toxic
                continue
            if not isinstance(rows := bars_raw[sym], list) or len(rows) < 61:
                return []
            d = pd.DataFrame(rows).sort_values("bucket_sec").reset_index(drop=True)
            if (int(d["bucket_sec"].iloc[-1]) != last or float(d["n_sec"].tail(61).min()) < step_sec * 0.8
                    or not bool(d["bucket_sec"].tail(61).diff().dropna().eq(step_sec).all())):
                return []
            bars_map[sym] = d.assign(symbol=sym, minute=pd.to_datetime(d["bucket_sec"], unit="s", utc=True))
        bundles = {sym: self.get_hft_bundle(sym, bm) for sym in MAJORS}
        if any(bundle is None for bundle in bundles.values()):
            return []
        oi_map = {str(r["symbol"]): r.get("squeeze_status") for r in (oi_radar or [])
                  if "symbol" in r and "ts_sec" in r and 0 <= close_sec - float(r["ts_sec"]) <= 1800}
        signals: list[dict[str, Any]] = []
        for sym in MAJORS:
            bundle = bundles[sym]
            assert bundle is not None
            if live:
                values = _model_input(sym, features[sym], bundle.feature_columns)
                if values is None:
                    return []
                prob = float(bundle.predict_proba_up_array(values)[0])
                toxic = toxicity[sym]
            else:
                d_sym = bars_map[sym]
                x_last = build_hybrid_microstructure_features(d_sym, peer_bars={k: v for k, v in bars_map.items() if k != sym}).iloc[[-1]]
                prob = float(bundle.predict_proba_up(x_last)[0])
                rng_b = ((d_sym["microprice_high"].astype(float) - d_sym["microprice_low"].astype(float))
                         / d_sym["microprice_close"].astype(float).clip(lower=1e-8)) * 1e4
                tox = _z_roll(d_sym["ofi_sum"].astype(float).abs()) + _z_roll(d_sym["spread_bps_mean"].astype(float).clip(lower=0.1)) + _z_roll(rng_b)
                tox[:9] = np.nan
                toxic = bool(arena._tox_flags(tox)[-1])
            exp_bps, atr = float(bundle.predict_expected_return_bps(np.array([prob]))[0][0]), None
            if bm == 15:
                p_perp, e_perp = overlay[sym]
                prob, exp_bps, atr = 0.55 * float(p_perp) + 0.45 * prob, 0.55 * float(e_perp) + 0.45 * exp_bps, float(atr_map[sym])
            enter, exit_thr = float(bundle.spec["hysteresis_enter"]), float(bundle.spec["hysteresis_exit"])
            weights = [arena._step_hft_hysteresis_weight(float(hft_state.get(v, {}).get(h_key, {}).get("positions", {}).get(sym, 0.0)),
                                                         prob, enter, exit_thr, toxic, max_slot_w=0.3) for v in ("books", "gated")]
            if bm == 15 and (sq := oi_map.get(sym)) in ("LONG_SQUEEZE_RISK", "SHORT_SQUEEZE_RISK"):
                weights = [w * 0.5 if (sq == "LONG_SQUEEZE_RISK" and w > 0) or (sq == "SHORT_SQUEEZE_RISK" and w < 0) else w for w in weights]
            signals.append(dict(horizon=h_key, symbol=sym, close_sec=close_sec, prob_up=prob, pred_bps=exp_bps,
                                weight=weights[0], gated_weight=weights[1], tox=toxic, atr_pct=atr))
        return signals
