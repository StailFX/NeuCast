"""Warm in-RAM HFT & Perp ML bundle cache with .active.json mtime/relpath hot-reload."""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import pandas as pd

from app.highfreq import multi_horizon_arena as arena
from app.highfreq.feature_pipeline_hybrid import HYBRID_BASE_COLUMNS, _peer_columns, build_hybrid_microstructure_features
from app.highfreq.portable_ml_bundle import PortableHFTBundle
from app.highfreq.portable_perp_bundle import PortablePerpMLBundle
from app.highfreq.stream.toxicity import live_toxicity

LOG = logging.getLogger(__name__)
MAJORS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
T = TypeVar("T")
_WIRE_COLUMNS = {
    sym: HYBRID_BASE_COLUMNS + [col for peer in sorted(MAJORS) if peer != sym for col in _peer_columns(peer)]
    for sym in MAJORS
}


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


def _valid_rust_predictions(event: dict[str, Any]) -> dict[str, tuple[float, float]] | None:
    """Validate optional native Rust CatBoost predictions + model_ns strictly (fail-closed)."""
    model_ns, raw = event.get("model_ns"), event.get("predictions")
    if type(model_ns) is not int or model_ns < 0 or not isinstance(raw, dict) or set(raw) != set(MAJORS):
        return None
    out: dict[str, tuple[float, float]] = {}
    for sym in MAJORS:
        entry = raw.get(sym)
        if not isinstance(entry, dict):
            return None
        prob, pred_bps = entry.get("prob_up"), entry.get("pred_bps")
        if (
            type(prob) not in (int, float)
            or type(pred_bps) not in (int, float)
            or not (math.isfinite(prob) and math.isfinite(pred_bps))
            or not (0.01 <= float(prob) <= 0.99)
        ):
            return None
        out[sym] = (float(prob), float(pred_bps))
    return out


def _resolve_active_pointer(root: Path, slot: str) -> tuple[int, str, Path] | None:
    """Resolve .active.json / active.json identically to Rust ModelRegistry with traversal guards."""
    base = root / slot
    ptr_fp = base / ".active.json"
    if not ptr_fp.exists():
        ptr_fp = base / "active.json"
        if not ptr_fp.exists():
            return None
    st = ptr_fp.stat()
    raw_rel = json.loads(ptr_fp.read_text(encoding="utf-8")).get("bundle_relpath")
    if not isinstance(raw_rel, str) or not raw_rel.strip():
        raise ValueError(f"Empty bundle_relpath in {ptr_fp}")
    rel = Path(raw_rel)
    if rel.is_absolute() or not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError(f"Invalid bundle_relpath: {raw_rel!r}")
    bdir = (root if rel.parts[0] == slot else base) / rel
    resolved_root = root.resolve()
    resolved_dir = bdir.resolve()
    if resolved_dir != resolved_root and resolved_root not in resolved_dir.parents:
        raise ValueError(f"bundle_relpath escapes root: {raw_rel!r}")
    return st.st_mtime_ns, raw_rel, bdir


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
        try:
            resolved = _resolve_active_pointer(root, slot)
            if resolved is None:
                return None
            mtime_ns, rel, bdir = resolved
            if (c := cache.get(slot)) is not None and c[0] == mtime_ns and c[1] == rel:
                return c[2]
            bundle = loader(bdir)
        except Exception as exc:
            LOG.warning("Bundle slot %s unavailable: %s", slot, exc)
            if c := cache.get(slot):
                return c[2]
            return None
        cache[slot] = (mtime_ns, rel, bundle)
        return bundle

    def get_hft_bundle(self, symbol: str, bar_minutes: int, *, prefer_cached: bool = False) -> PortableHFTBundle | None:
        slot = f"{symbol}_{int(bar_minutes)}m"
        if prefer_cached and (c := self._hft_cache.get(slot)) is not None:
            return c[2]
        return self._get_or_reload(self._hft_cache, self.hft_weights_root, slot, PortableHFTBundle.load)

    def get_perp_bundle(self, slot: str) -> PortablePerpMLBundle | None:
        return self._get_or_reload(self._perp_cache, self.perp_weights_root, slot, PortablePerpMLBundle.load)

    def preload(self) -> dict[str, int]:
        n_hft = sum(1 for s in MAJORS for bm in (1, 5, 15)
                    if self.get_hft_bundle(s, bm) is not None)
        n_perp = sum(1 for slot in (*(f"{s}_PERP_15m" for s in MAJORS), "PERP_15P_1h")
                     if self.get_perp_bundle(slot) is not None)
        return {"hft": n_hft, "perp": n_perp}

    def hft_active_signature(self) -> tuple[tuple[str, int, str], ...]:
        """Snapshot of active HFT bundle pointers for Rust hot-reload detection."""
        sig: list[tuple[str, int, str]] = []
        for bm in (1, 5, 15):
            for sym in MAJORS:
                slot = f"{sym}_{bm}m"
                try:
                    resolved = _resolve_active_pointer(self.hft_weights_root, slot)
                except Exception:  # noqa: BLE001
                    continue
                if resolved is not None:
                    sig.append((slot, resolved[0], resolved[1]))
        return tuple(sig)

    def ensure_trees_json(self) -> int:
        """Ensure every active HFT bundle has a verified trees.json for native Rust scoring."""
        ready = 0
        for bm in (1, 5, 15):
            for sym in MAJORS:
                slot = f"{sym}_{bm}m"
                try:
                    resolved = _resolve_active_pointer(self.hft_weights_root, slot)
                    if resolved is None:
                        continue
                    PortableHFTBundle.ensure_trees_json(resolved[2])
                    ready += 1
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("Failed to prepare trees.json for %s: %s", slot, exc)
        return ready

    def stage_hft_bundles(self) -> dict[str, tuple[int, str, PortableHFTBundle]]:
        """Load active HFT bundles off-loop without mutating the live cache until commit."""
        staged: dict[str, tuple[int, str, PortableHFTBundle]] = {}
        for bm in (1, 5, 15):
            for sym in MAJORS:
                slot = f"{sym}_{bm}m"
                try:
                    resolved = _resolve_active_pointer(self.hft_weights_root, slot)
                    if resolved is None:
                        continue
                    mtime_ns, rel, bdir = resolved
                    if (c := self._hft_cache.get(slot)) is not None and c[0] == mtime_ns and c[1] == rel:
                        staged[slot] = c
                    else:
                        PortableHFTBundle.ensure_trees_json(bdir)
                        staged[slot] = (mtime_ns, rel, PortableHFTBundle.load(bdir))
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("Failed to stage HFT bundle %s: %s", slot, exc)
                    if c := self._hft_cache.get(slot):
                        staged[slot] = c
        return staged

    def commit_staged_hft_bundles(self, staged: dict[str, tuple[int, str, PortableHFTBundle]]) -> None:
        """Atomically swap staged HFT bundles after Rust confirms models_ready."""
        self._hft_cache.update(staged)

    def evaluate_hft_bar_close(
        self, event: dict[str, Any], hft_state: dict[str, Any],
        oi_radar: list[dict[str, Any]] | None = None, *, perp_15m_data: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        bm, bars_raw = int(event.get("bar_minutes", 0)), event.get("bars")
        if bm not in (1, 5, 15) or "bucket_sec" not in event:
            return []
        compact = bars_raw is None and bm in (1, 5) and "toxicity" in event
        if not compact and (not isinstance(bars_raw, dict) or set(bars_raw) != set(MAJORS)):
            return []
        h_key, step_sec, last = f"{bm}m", bm * 60, int(event["bucket_sec"])
        close_sec, overlay, atr_map = last + step_sec, (perp_15m_data or {}).get("overlay", {}), (perp_15m_data or {}).get("atr_pct", {})
        if (event.get("horizon", h_key) != h_key or int(event.get("close_sec", close_sec)) != close_sec
                or (bm == 15 and any(s not in overlay or s not in atr_map for s in MAJORS))):
            return []
        live = any(key in event for key in ("features", "feature_schema", "feature_ns", "toxicity", "predictions", "model_ns"))
        bars_map: dict[str, pd.DataFrame] = {}
        toxicity: dict[str, bool] = {}
        rust_preds: dict[str, tuple[float, float]] | None = None
        if live:
            schema, elapsed, features = event.get("feature_schema"), event.get("feature_ns"), event.get("features")
            if (type(schema) is not int or schema != 1 or type(elapsed) is not int or elapsed < 0
                    or not isinstance(features, dict) or set(features) != set(MAJORS)):
                return []
            if "predictions" in event or "model_ns" in event:
                rust_preds = _valid_rust_predictions(event)
                if rust_preds is None:
                    return []
            if "toxicity" in event:
                toxicity = event["toxicity"]
                if (not isinstance(toxicity, dict) or set(toxicity) != set(MAJORS)
                        or any(type(v) is not bool for v in toxicity.values())):
                    return []
            else:
                for sym in MAJORS:
                    toxic = live_toxicity(bars_raw[sym], last, step_sec)
                    if toxic is None:
                        return []
                    toxicity[sym] = toxic
        else:
            for sym in MAJORS:
                if not isinstance(rows := bars_raw[sym], list) or len(rows) < 61:
                    return []
                d = pd.DataFrame(rows).sort_values("bucket_sec").reset_index(drop=True)
                if (int(d["bucket_sec"].iloc[-1]) != last or float(d["n_sec"].tail(61).min()) < step_sec * 0.8
                        or not bool(d["bucket_sec"].tail(61).diff().dropna().eq(step_sec).all())):
                    return []
                bars_map[sym] = d.assign(symbol=sym, minute=pd.to_datetime(d["bucket_sec"], unit="s", utc=True))
        bundles = {sym: self.get_hft_bundle(sym, bm, prefer_cached=(rust_preds is not None)) for sym in MAJORS}
        if any(bundle is None for bundle in bundles.values()):
            return []
        oi_map = {str(r["symbol"]): r.get("squeeze_status") for r in (oi_radar or [])
                  if "symbol" in r and "ts_sec" in r and 0 <= close_sec - float(r["ts_sec"]) <= 1800}
        signals: list[dict[str, Any]] = []
        for sym in MAJORS:
            bundle = bundles[sym]
            assert bundle is not None
            if rust_preds is not None:
                prob, exp_bps = rust_preds[sym]
                toxic = toxicity[sym]
            elif live:
                values = _model_input(sym, features[sym], bundle.feature_columns)
                if values is None:
                    return []
                prob = float(bundle.predict_proba_up_array(values)[0])
                exp_bps = float(bundle.predict_expected_return_bps(np.array([prob]))[0][0])
                toxic = toxicity[sym]
            else:
                d_sym = bars_map[sym]
                x_last = build_hybrid_microstructure_features(d_sym, peer_bars={k: v for k, v in bars_map.items() if k != sym}).iloc[[-1]]
                prob = float(bundle.predict_proba_up(x_last)[0])
                exp_bps = float(bundle.predict_expected_return_bps(np.array([prob]))[0][0])
                rng_b = ((d_sym["microprice_high"].astype(float) - d_sym["microprice_low"].astype(float))
                         / d_sym["microprice_close"].astype(float).clip(lower=1e-8)) * 1e4
                tox = _z_roll(d_sym["ofi_sum"].astype(float).abs()) + _z_roll(d_sym["spread_bps_mean"].astype(float).clip(lower=0.1)) + _z_roll(rng_b)
                tox[:9] = np.nan
                toxic = bool(arena._tox_flags(tox)[-1])
            atr = None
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
