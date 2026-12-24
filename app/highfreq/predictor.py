"""Live 1-minute directional predictor (Phase B).

Owns the in-memory CatBoost model loaded from
``weights/highfreq/<symbol>_1m.cbm`` and exposes :meth:`LivePredictor.predict`
to return :math:`P(\\text{up})` for a single feature row.

Why this lives outside the trainer
----------------------------------
The trainer is a one-shot Celery / systemd job that may run for minutes;
the predictor must score in milliseconds inside FastAPI request handlers.
Keeping them separate lets us:

* boot FastAPI without importing CatBoost cold (lazy ``import catboost``
  inside ``_load_model`` — saves ~200 ms cold-start);
* run unit tests without CatBoost at all (parsers + I/O paths only);
* hot-reload a freshly trained ``.cbm`` without restarting the web app.

Graceful degradation contract
-----------------------------
**Never crash on missing model.** During Phase A.* data accumulation the
trainer correctly exits with code 1 (no folds yet) and never writes a
``.cbm``. The web layer must keep serving — the predictor handles this
by returning :class:`PredictorStatus` with ``has_model=False`` and
``predict()`` returning ``None``. Callers (forecast endpoint, future
paper-trader) decide whether to surface a 503 / hide the UI block / etc.

Hot-reload
----------
On every :meth:`predict` call we ``stat()`` the weights file (cheap,
microseconds) and reload only if mtime advanced. The trainer's atomic
write (CatBoost ``save_model`` writes to a temp file then ``os.rename``
on POSIX, which is atomic) guarantees we never observe a torn file.

Calibration gate
----------------
The metrics report sits next to the weights (``..._metrics.json``).
We expose :meth:`is_calibrated` — ``True`` only when the lower bound of
the bootstrap CI on ``dir_acc`` exceeds 0.5. Forecast UI uses this to
surface a "model is not statistically reliable yet" badge so users
don't trade on noise. ADR-007.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.highfreq.feature_pipeline import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────────────
# Defaults
# ────────────────────────────────────────────────────────────────────────────

#: Lower bound of the 95% bootstrap CI on directional accuracy required
#: for the model to be considered "statistically calibrated". Anything
#: at or below 0.5 means the model has not statistically beaten random;
#: serving forecasts in that regime would be UX malpractice.
CALIBRATED_DIR_ACC_THRESHOLD: float = 0.50


def _default_weights_path() -> Path:
    """Resolve the default ``.cbm`` path (env-overridable).

    Used by the legacy single-predictor ``get_predictor()`` call. New
    multi-symbol callers should use :func:`weights_path_for_symbol`
    which derives the path purely from the symbol (no env lookup) so
    different symbols don't collide on the same env override.
    """
    return Path(os.getenv(
        "HIGHFREQ_WEIGHTS_PATH",
        "weights/highfreq/btcusdt_1m.cbm",
    ))


def weights_path_for_symbol(
    symbol: str, *, horizon_minutes: int = 1,
) -> Path:
    """Trainer-convention weights path for ``symbol`` × ``horizon_minutes``.

    e.g. ``("BTCUSDT", horizon_minutes=1)`` →
    ``weights/highfreq/btcusdt_1m.cbm``;
    ``("BTCUSDT", horizon_minutes=15)`` →
    ``weights/highfreq/btcusdt_15m.cbm``.

    The base directory is overridable via ``HIGHFREQ_WEIGHTS_DIR`` env
    (default ``weights/highfreq``) so dev / prod / test can split.

    ``horizon_minutes`` defaults to 1 to preserve the original
    single-horizon contract — existing call sites continue to read
    ``btcusdt_1m.cbm`` without changes (release R, 2026-04-29).
    """
    # Code-review H-3sec (2026-05-04): defence-in-depth — symbol coming
    # from the predictor singleton key has already been validated at the
    # FastAPI boundary, but if a future caller invokes this function with
    # an unvetted string we still need to refuse path-traversal attempts
    # before constructing a Path object.
    import re as _re
    sym_clean = (symbol or "").strip().upper()
    if not _re.match(r"^[A-Z]{2,12}USDT$", sym_clean):
        raise ValueError(
            f"weights_path_for_symbol: invalid symbol {symbol!r}; "
            f"expected uppercase ALPHA{{2,12}}USDT"
        )
    base = Path(os.getenv("HIGHFREQ_WEIGHTS_DIR", "weights/highfreq"))
    return base / f"{sym_clean.lower()}_{int(horizon_minutes)}m.cbm"


def _metrics_path_for(weights_path: Path) -> Path:
    """``btcusdt_1m.cbm`` → ``btcusdt_1m_metrics.json`` (trainer convention)."""
    return weights_path.with_suffix("").with_name(weights_path.stem + "_metrics.json")


# ────────────────────────────────────────────────────────────────────────────
# Status payload (JSON-friendly)
# ────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PredictorStatus:
    """Snapshot of the predictor's loadable state.

    Returned by :meth:`LivePredictor.status` for the forecast UI / API.
    All fields are JSON-friendly (no ``Path``, no ``datetime``) so the
    caller can embed it directly in a JSONResponse.
    """

    has_model: bool                   # ``.cbm`` is loaded right now
    model_path: str                   # absolute path the predictor watches
    model_age_seconds: float | None   # since file mtime; None when no model
    is_calibrated: bool               # dir_acc_ci_low > threshold
    dir_acc_mean: float | None        # last training run's bootstrap point
    dir_acc_ci_low: float | None      # bootstrap 95% lower bound
    #: One-sided binomial p-value testing H₀ "no skill" vs H_a "p > 0.5".
    #: Complementary to ``dir_acc_ci_low``: even when the CI lower bound
    #: brushes 0.5, a small p-value (< 0.05) is the canonical academic
    #: way to claim significance. ``None`` until the trainer produces
    #: at least one fold's worth of pooled predictions.
    dir_acc_p_value: float | None
    metrics_age_seconds: float | None # since metrics-file mtime
    n_features_expected: int          # len(FEATURE_COLUMNS) for sanity
    model_id: str | None = None       # stable content-addressed release id (F12)
    #: Explicit probability-calibration flag (True iff Platt/isotonic calibrator
    #: is actively loaded) — distinct from legacy ``is_calibrated`` which reflects
    #: the statistical CI eligibility gate (NC-013).
    probability_calibrated: bool = False
    #: Explicit alias for the statistical CI eligibility gate (``dir_acc_ci_low > threshold``).
    statistically_eligible: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ────────────────────────────────────────────────────────────────────────────
# LivePredictor
# ────────────────────────────────────────────────────────────────────────────


class LivePredictor:
    """In-memory model holder with hot-reload + graceful no-model fallback.

    Lifecycle::

        predictor = LivePredictor()                      # no I/O yet
        prob = predictor.predict(features_row)           # loads on first call
        # ...trainer writes a new .cbm overnight...
        prob = predictor.predict(features_row)           # auto-reloads

    Thread safety
    -------------
    A single ``threading.Lock`` guards the reload-and-swap path. Scoring
    itself is read-only on ``self._model`` — CatBoost's ``predict_proba``
    is thread-safe — and we accept that two concurrent requests in the
    middle of a reload may briefly score against the previous model.
    Both models are valid; the staleness window is the duration of one
    ``CatBoostClassifier.load_model`` call (~10ms).
    """

    def __init__(
        self,
        weights_path: str | os.PathLike[str] | None = None,
        metrics_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self.weights_path: Path = (
            Path(weights_path) if weights_path is not None else _default_weights_path()
        )
        self.metrics_path: Path = (
            Path(metrics_path) if metrics_path is not None
            else _metrics_path_for(self.weights_path)
        )
        # In-memory state.
        self._model: Any | None = None
        self._weights_mtime: float | None = None
        self._weights_stat_sig: tuple[int, int, int] | None = None
        self._metrics: dict[str, Any] | None = None
        self._metrics_mtime: float | None = None
        self._metrics_stat_sig: tuple[int, int, int] | None = None
        # Immutable bundle tracking (NC-007 / F12).
        self._bundle_mode: bool = False
        self._pointer_stat_sig: tuple[int, int, int] | None = None
        self._failed_pointer_sig: tuple[int, int, int] | None = None
        self._active_model_id: str | None = None
        self._active_manifest_sha256: str | None = None
        self._active_feature_columns: list[str] | None = None
        self._legacy_model_id: str | None = None
        # Probability calibrator (Platt/isotonic) co-loaded with the .cbm.
        self._calibrator: Any | None = None
        self._reload_lock = threading.Lock()

    # ──────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────

    def predict(self, features_row: pd.Series | dict[str, float] | np.ndarray) -> float | None:
        """Return :math:`P(\\text{up}) \\in [0, 1]`, or ``None`` if no model.

        ``features_row`` may be:
          * a :class:`pd.Series` indexed by :data:`FEATURE_COLUMNS`,
          * a ``dict[str, float]`` keyed by the same names,
          * a 1-D :class:`numpy.ndarray` already in :data:`FEATURE_COLUMNS` order.

        We always reorder by :data:`FEATURE_COLUMNS` to match the trainer's
        fitted column order — passing a Series with shuffled index would
        otherwise silently produce garbage forecasts.
        """
        self._maybe_reload_model()
        if self._model is None:
            return None

        x = self._prepare_features(features_row)
        # CatBoost predict_proba returns shape (1, 2): [[P(0), P(1)]].
        proba = self._model.predict_proba(x.reshape(1, -1))
        # Defensive: unusual classifiers may return shape (1,) instead of (1, 2).
        if proba.ndim == 2 and proba.shape[1] >= 2:
            raw_p = float(proba[0, 1])
        else:
            raw_p = float(np.asarray(proba).ravel()[-1])

        # Apply Platt calibrator if available. No-op fallback when
        # absent — the trainer may have shipped a model without a
        # calibrator (legacy or fit failure), in which case the
        # predictor returns raw probability and the trader's
        # threshold operates on those.
        if self._calibrator is not None:
            from app.highfreq.calibration import apply_calibrator
            cal_arr = apply_calibrator(self._calibrator, raw_p)
            return float(cal_arr[0])
        return raw_p

    def feature_importance(self) -> list[dict[str, Any]] | None:
        """Per-feature importance from the loaded CatBoost model.

        Returns a list of ``{"feature": str, "importance": float}`` sorted
        by importance descending, or ``None`` when no model is loaded.

        Uses CatBoost's default ``PredictionValuesChange`` method —
        average change in prediction when the feature is shuffled,
        normalised to sum to 100.

        Code-review H-6perf (2026-05-04): the result is constant for a
        given ``.cbm`` mtime, but the dashboard polls this endpoint every
        5 min × 3 cards = 36 calls/h, each one re-iterating the CatBoost
        tree ensemble (5-15 ms). Now memoised on (weights_path, mtime);
        invalidated automatically when ``_maybe_reload_model`` swaps in a
        fresh model.

        Stub-friendly: if the model object exposes ``get_feature_importance``
        (CatBoost convention), we use it. Otherwise return ``None`` —
        keeps this method usable in tests with a minimal model stub.
        """
        self._maybe_reload_model()
        if self._model is None:
            return None

        # Cache-key tracks bundle model_id + stat signature so rollbacks to
        # older mtimes always invalidate stale importances.
        cache_key = (
            str(self.weights_path),
            self._active_model_id or self._legacy_model_id,
            self._pointer_stat_sig or self._weights_stat_sig,
            self._weights_mtime,
        )
        cached = getattr(self, "_fi_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]

        if not hasattr(self._model, "get_feature_importance"):
            return None
        try:
            raw = self._model.get_feature_importance()
        except Exception as exc:
            logger.warning("get_feature_importance() failed: %s", exc)
            return None

        # Use the model's actual feature_set to label importances —
        # H-6perf: previously hard-coded to the base 18 microstructure
        # cols, which mislabeled v3 (23 cols) and cross_asset (22/27).
        try:
            cols = self._expected_feature_columns()
        except Exception:
            from app.highfreq.feature_pipeline import FEATURE_COLUMNS as _FC
            cols = _FC

        if len(raw) != len(cols):
            logger.warning(
                "feature_importance length mismatch: model=%d expected=%d "
                "(feature_set=%s)",
                len(raw), len(cols), self.feature_set(),
            )
            return None
        pairs = [
            {"feature": name, "importance": float(value)}
            for name, value in zip(cols, raw)
        ]
        pairs.sort(key=lambda p: p["importance"], reverse=True)
        # Memoise.
        self._fi_cache = (cache_key, pairs)
        return pairs

    def is_calibrated(self) -> bool:
        """Backward-compatible statistical directional-skill gate.

        Note (Audit F15): this checks the statistical skill CI lower bound
        (``dir_acc_ci_low > 0.5``), NOT probability calibration quality.
        Prefer :meth:`has_statistical_skill` for the skill gate and
        :meth:`calibration_quality` for Brier/ECE/calibrator diagnostics.
        """
        return self.has_statistical_skill()

    def has_statistical_skill(self) -> bool:
        """True iff the model's OOS directional accuracy CI lower bound clears 0.5."""
        self._maybe_reload_metrics()
        if self._metrics is None:
            return False
        ci_low = self._metrics.get("dir_acc_ci_low")
        if ci_low is None or isinstance(ci_low, (bool, np.bool_)):
            return False
        try:
            v = float(ci_low)
            return math.isfinite(v) and v > CALIBRATED_DIR_ACC_THRESHOLD
        except (TypeError, ValueError):
            return False

    def calibration_quality(self) -> dict[str, Any]:
        """Return probability calibration diagnostics strictly separated from
        the statistical directional-skill CI gate (Audit F15)."""
        self._maybe_reload_model()
        self._maybe_reload_metrics()
        m = self._metrics or {}
        return {
            "has_calibrator": self._calibrator is not None,
            "calibrator_brier": m.get("calibrator_brier"),
            "calibrator_ece": m.get("calibrator_ece"),
            "calibrator_brier_post": m.get("calibrator_brier_post"),
            "calibrator_ece_post": m.get("calibrator_ece_post"),
            "conformal_probability_scale": m.get("conformal_probability_scale"),
            "statistical_skill_gate_passed": self.has_statistical_skill(),
            "dir_acc_ci_method": m.get("dir_acc_ci_method"),
            "dir_acc_bootstrap_block_length": m.get("dir_acc_bootstrap_block_length"),
        }

    def feature_set(self) -> str:
        """Feature pipeline the model was trained with.

        Reads from metrics.json (``feature_set`` field, written by the
        trainer in release R). Falls back to ``"microstructure"`` for
        legacy models that don't carry the field — preserves the
        original 1m / microstructure contract.

        Used by the live-inference path to dispatch to the matching
        ``build_latest_inference_bar*`` helper so the live feature
        vector matches the 18- or 24-column shape the model expects.
        """
        self._maybe_reload_metrics()
        if self._metrics is None:
            return "microstructure"
        return str(self._metrics.get("feature_set", "microstructure"))

    def bar_minutes(self) -> int:
        """Bar size (in minutes) the model was trained with.

        Reads from metrics.json (``bar_minutes`` field, written by the
        trainer in release R). Falls back to 1 for legacy models —
        preserves the original 1m contract.
        """
        self._maybe_reload_metrics()
        if self._metrics is None:
            return 1
        try:
            return int(self._metrics.get("bar_minutes", 1))
        except (TypeError, ValueError):
            return 1

    def model_age_seconds(self, now: float | None = None) -> float | None:
        """Seconds since the active weights file was last written, or ``None``."""
        self._maybe_reload_model()
        if self._weights_mtime is None:
            return None
        ts = time.time() if now is None else now
        return max(0.0, ts - self._weights_mtime)

    def model_id(self) -> str | None:
        """Stable content-addressed identifier of the currently loaded model."""
        self._maybe_reload_model()
        self._maybe_reload_metrics()
        if self._model is None:
            return None
        if self._active_model_id is not None:
            return self._active_model_id
        if self._metrics is not None:
            raw_id = self._metrics.get("model_id")
            if isinstance(raw_id, str) and raw_id.strip():
                return raw_id.strip()
        return self._legacy_model_id

    def _conformal_scale_for(
        self, metrics: dict[str, Any] | None, calibrator: Any | None,
    ) -> str | None:
        if metrics is None:
            return None
        declared = metrics.get("conformal_probability_scale")
        is_cal = calibrator is not None
        if declared is None:
            return None if is_cal else "raw"
        if declared == "calibrated":
            return "calibrated" if is_cal else None
        if declared == "raw":
            return "raw" if not is_cal else None
        return None

    @staticmethod
    def _extract_conformal_quantile(
        metrics: dict[str, Any] | None,
        scale: str | None,
        *,
        alpha: float,
    ) -> float | None:
        if scale is None or metrics is None or isinstance(alpha, bool):
            return None
        if alpha == 0.10:
            key = "conformal_q_alpha_0_10"
        elif alpha == 0.05:
            key = "conformal_q_alpha_0_05"
        else:
            return None
        v = metrics.get(key)
        if v is None or isinstance(v, (bool, np.bool_)):
            return None
        try:
            q = float(v)
        except (TypeError, ValueError, OverflowError):
            return None
        if not np.isfinite(q) or q < 0.0 or q > 1.0:
            return None
        return q

    def predict_with_snapshot(
        self,
        features_row: pd.Series | dict[str, float] | np.ndarray,
        *,
        now: float | None = None,
    ) -> tuple[float | None, PredictorStatus, str | None, float | None, float | None]:
        """Run inference and capture ``(prob_up, status, conformal_scale, q_10, q_05)``
        from one lock-consistent model/calibrator/metrics snapshot (NC-013).

        Eliminates torn reads if a hot-reload swaps bundles concurrently between
        ``predict()``, ``status()``, and ``conformal_quantile()``.
        """
        self._maybe_reload_model()
        self._maybe_reload_metrics()
        with self._reload_lock:
            model = self._model
            calibrator = self._calibrator
            metrics = dict(self._metrics) if self._metrics is not None else None
            active_id = self._active_model_id
            legacy_id = self._legacy_model_id
            active_cols = (
                list(self._active_feature_columns)
                if self._active_feature_columns is not None
                else None
            )
            w_mtime = self._weights_mtime
            m_mtime = self._metrics_mtime

        ts = time.time() if now is None else now
        weights_age = max(0.0, ts - w_mtime) if w_mtime is not None else None
        metrics_age = max(0.0, ts - m_mtime) if m_mtime is not None else None
        dir_acc_mean = _maybe_float(metrics.get("dir_acc_mean")) if metrics else None
        dir_acc_ci_low = _maybe_float(metrics.get("dir_acc_ci_low")) if metrics else None
        dir_acc_p_value = _maybe_float(metrics.get("dir_acc_p_value")) if metrics else None
        stat_eligible = bool(
            dir_acc_ci_low is not None
            and math.isfinite(dir_acc_ci_low)
            and dir_acc_ci_low > CALIBRATED_DIR_ACC_THRESHOLD
        )

        if active_cols is not None:
            cols = active_cols
        else:
            cols = self._expected_feature_columns()

        if model is None:
            model_id = None
        elif active_id is not None:
            model_id = active_id
        elif metrics is not None and isinstance(metrics.get("model_id"), str) and metrics["model_id"].strip():
            model_id = metrics["model_id"].strip()
        else:
            model_id = legacy_id

        status = PredictorStatus(
            has_model=model is not None,
            model_path=str(self.weights_path),
            model_age_seconds=weights_age,
            is_calibrated=stat_eligible,
            dir_acc_mean=dir_acc_mean,
            dir_acc_ci_low=dir_acc_ci_low,
            dir_acc_p_value=dir_acc_p_value,
            metrics_age_seconds=metrics_age,
            n_features_expected=len(cols),
            model_id=model_id,
            probability_calibrated=calibrator is not None,
            statistically_eligible=stat_eligible,
        )
        conf_scale = self._conformal_scale_for(metrics, calibrator)
        q_10 = self._extract_conformal_quantile(metrics, conf_scale, alpha=0.10)
        q_05 = self._extract_conformal_quantile(metrics, conf_scale, alpha=0.05)

        if model is None:
            return None, status, conf_scale, q_10, q_05

        x = self._prepare_features_with_cols(features_row, cols)
        proba = model.predict_proba(x.reshape(1, -1))
        if proba.ndim == 2 and proba.shape[1] >= 2:
            raw_p = float(proba[0, 1])
        else:
            raw_p = float(np.asarray(proba).ravel()[-1])

        if calibrator is not None:
            from app.highfreq.calibration import apply_calibrator
            cal_arr = apply_calibrator(calibrator, raw_p)
            prob_up = float(cal_arr[0])
        else:
            prob_up = raw_p

        return prob_up, status, conf_scale, q_10, q_05

    def conformal_probability_scale(self) -> str | None:
        """Return the active conformal probability scale (``"calibrated"`` or
        ``"raw"``) if metrics and currently loaded calibrator agree, else ``None``.

        Triggers model/calibrator reload before reading metrics so both bundle
        mode and legacy flat-file mode compare metrics against the synced
        on-disk calibrator (avoiding cold-start and hot-reload scale leaks).
        """
        self._maybe_reload_model()
        self._maybe_reload_metrics()
        with self._reload_lock:
            metrics = self._metrics
            calibrator = self._calibrator
        return self._conformal_scale_for(metrics, calibrator)

    def conformal_quantile(self, alpha: float = 0.10) -> float | None:
        """Read the split-conformal nonconformity quantile from
        ``metrics.json`` for the requested coverage level.

        ``alpha`` ∈ {0.05, 0.10}. Returns ``None`` when the model was
        trained before T.17.b landed (metrics.json missing the field),
        when no folds were available at training time, when the stored
        conformal probability scale disagrees with whether a calibrator
        is loaded, or when the quantile is invalid.
        """
        self._maybe_reload_model()
        self._maybe_reload_metrics()
        with self._reload_lock:
            metrics = self._metrics
            calibrator = self._calibrator
        scale = self._conformal_scale_for(metrics, calibrator)
        return self._extract_conformal_quantile(metrics, scale, alpha=alpha)

    def conformal_interval(
        self, prob_up: float, *, alpha: float = 0.10,
    ) -> tuple[float, float] | None:
        """Wrap ``prob_up`` with a 1-α-coverage prediction interval
        ``[max(0, prob - q), min(1, prob + q)]`` using the model's
        stored conformal quantile. Returns ``None`` if no scale-consistent
        quantile was recorded or ``prob_up`` is non-finite or outside ``[0, 1]``.
        """
        if isinstance(prob_up, (bool, np.bool_)):
            return None
        try:
            p = float(prob_up)
        except (TypeError, ValueError, OverflowError):
            return None
        if not np.isfinite(p) or p < 0.0 or p > 1.0:
            return None
        q = self.conformal_quantile(alpha=alpha)
        if q is None:
            return None
        return (max(0.0, p - q), min(1.0, p + q))

    def status(self, now: float | None = None) -> PredictorStatus:
        """JSON-friendly snapshot for the forecast endpoint / UI."""
        # Trigger reload pass once so the snapshot is consistent.
        self._maybe_reload_model()
        self._maybe_reload_metrics()
        ts = time.time() if now is None else now

        metrics_age: float | None = None
        if self._metrics_mtime is not None:
            metrics_age = max(0.0, ts - self._metrics_mtime)

        weights_age: float | None = None
        if self._weights_mtime is not None:
            weights_age = max(0.0, ts - self._weights_mtime)

        dir_acc_mean: float | None = None
        dir_acc_ci_low: float | None = None
        dir_acc_p_value: float | None = None
        if self._metrics is not None:
            dir_acc_mean = _maybe_float(self._metrics.get("dir_acc_mean"))
            dir_acc_ci_low = _maybe_float(self._metrics.get("dir_acc_ci_low"))
            # ``.get`` so older metrics.json files written before
            # the p-value field was added still load cleanly (returns
            # None → UI shows "—").
            dir_acc_p_value = _maybe_float(self._metrics.get("dir_acc_p_value"))

        stat_eligible = self.is_calibrated()
        return PredictorStatus(
            has_model=self._model is not None,
            model_path=str(self.weights_path),
            model_age_seconds=weights_age,
            is_calibrated=stat_eligible,
            dir_acc_mean=dir_acc_mean,
            dir_acc_ci_low=dir_acc_ci_low,
            dir_acc_p_value=dir_acc_p_value,
            metrics_age_seconds=metrics_age,
            # Read from the actual expected-cols list so cross_asset
            # (22 / 27) and long_horizon (24) report the right number,
            # not the legacy microstructure 18.
            n_features_expected=len(self._expected_feature_columns()),
            model_id=self.model_id(),
            probability_calibrated=self._calibrator is not None,
            statistically_eligible=stat_eligible,
        )

    # ──────────────────────────────────────────────────────────────────
    # Internals
    # ──────────────────────────────────────────────────────────────────

    def _expected_feature_columns(self) -> list[str]:
        """Resolve the column list this model was trained with.

        When loaded from a verified immutable bundle, uses the exact
        cryptographically signed ``feature_columns`` from ``manifest.json``.
        """
        self._maybe_reload_metrics()
        if self._active_feature_columns is not None:
            return list(self._active_feature_columns)
        fs = self.feature_set()
        if self._active_feature_columns is not None:
            return list(self._active_feature_columns)
        if fs == "long_horizon":
            from app.highfreq.feature_pipeline_long_horizon import (
                LONG_HORIZON_FEATURE_COLUMNS,
            )
            return LONG_HORIZON_FEATURE_COLUMNS
        if fs == "cross_asset":
            from app.highfreq.feature_pipeline_cross_asset import (
                feature_columns_for,
            )
            # BTC's own model has no reference (would be identity);
            # ETH/BNB point at BTC. We can't know the symbol from the
            # predictor, so infer it from the weights filename.
            sym = self.weights_path.stem.split("_")[0].upper()
            ref = None if sym == "BTCUSDT" else "BTCUSDT"
            return feature_columns_for(ref)
        if fs == "microstructure_v2":
            from app.highfreq.feature_pipeline_microstructure_v2 import (
                MICROSTRUCTURE_V2_FEATURE_COLUMNS,
            )
            return MICROSTRUCTURE_V2_FEATURE_COLUMNS
        if fs == "microstructure_v3":
            # T.23.b (2026-05-04): live serving for the futures-basis
            # feature_set. The 23-col contract = 18 base + 5 futures.
            # Train-serve invariant: ``build_latest_inference_bar_v3``
            # in web.py produces a row in EXACTLY this order, so the
            # predictor reindexes to the same columns the trainer fit on.
            from app.highfreq.feature_pipeline_microstructure_v3 import (
                microstructure_v3_feature_columns,
            )
            return microstructure_v3_feature_columns()
        return FEATURE_COLUMNS

    def _prepare_features(
        self, features_row: pd.Series | dict[str, float] | np.ndarray
    ) -> np.ndarray:
        """Coerce input to a 1-D float array matching the expected columns.

        The "expected columns" are dictated by the model's
        ``feature_set`` recorded in metrics.json — either the 18-column
        microstructure list (1m models) or the 24-column long-horizon
        list (5m+ models). Re-resolved on every call so a hot-reloaded
        model can swap pipelines without process restart.
        """
        cols = self._expected_feature_columns()
        return self._prepare_features_with_cols(features_row, cols)

    def _prepare_features_with_cols(
        self,
        features_row: pd.Series | dict[str, float] | np.ndarray,
        cols: list[str],
    ) -> np.ndarray:
        def _coerce_value(val: Any) -> float:
            if val is None or val is pd.NA or val is pd.NaT:
                return float("nan")
            if isinstance(val, (bool, np.bool_)):
                return float(val)
            try:
                return float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"non-numeric feature value {val!r} ({self.feature_set()})"
                ) from exc

        if isinstance(features_row, pd.Series):
            if features_row.index.has_duplicates:
                raise ValueError(
                    f"duplicate feature labels in input Series ({self.feature_set()})"
                )
            missing = [c for c in cols if c not in features_row.index]
            if missing:
                raise ValueError(
                    f"missing expected feature columns ({self.feature_set()}): {missing}"
                )
            ordered = features_row.reindex(cols)
            arr = np.asarray(
                [_coerce_value(v) for v in ordered.tolist()],
                dtype=float,
            )
        elif isinstance(features_row, dict):
            missing = [c for c in cols if c not in features_row]
            if missing:
                raise ValueError(
                    f"missing expected feature columns ({self.feature_set()}): {missing}"
                )
            arr = np.asarray(
                [_coerce_value(features_row[c]) for c in cols],
                dtype=float,
            )
        else:
            arr = np.asarray(features_row, dtype=float).ravel()
            if arr.shape[0] != len(cols):
                raise ValueError(
                    f"feature vector has {arr.shape[0]} elements, "
                    f"expected {len(cols)} ({self.feature_set()})"
                )

        # Scrub NaN / inf in present columns — same contract as `aggregator._safe`.
        arr = np.where(np.isfinite(arr), arr, 0.0)
        return arr

    @staticmethod
    def _stat_sig(stat: os.stat_result) -> tuple[int, int, int]:
        return (int(stat.st_mtime_ns), int(stat.st_ino), int(stat.st_size))

    def _clear_cold_metrics_if_no_model(self) -> None:
        """Prevent stale legacy metrics from leaking when bundle mode fails closed on cold start."""
        if self._model is None:
            self._metrics = None
            self._metrics_mtime = None
            self._metrics_stat_sig = None
            self._active_feature_columns = None

    def _maybe_reload_bundle(self) -> bool:
        """If an atomic ``<stem>.active.json`` pointer exists, validate and load
        the entire ``(model, calibrator, metrics)`` bundle atomically.

        Returns ``True`` when bundle mode handled the reload (including fail-closed
        rejection of a corrupt bundle), or ``False`` when no active pointer exists
        so legacy flat-file loading should proceed.
        """
        from app.highfreq.model_manifest import (
            BundleValidationError,
            active_pointer_path_for,
            resolve_active_bundle,
        )

        ptr_path = active_pointer_path_for(self.weights_path)
        if not ptr_path.exists() and not ptr_path.is_symlink():
            if self._bundle_mode:
                with self._reload_lock:
                    if self._bundle_mode and not ptr_path.exists() and not ptr_path.is_symlink():
                        logger.warning(
                            "LivePredictor: active pointer vanished from %s, clearing bundle state",
                            ptr_path,
                        )
                        self._bundle_mode = False
                        self._pointer_stat_sig = None
                        self._failed_pointer_sig = None
                        self._active_model_id = None
                        self._active_manifest_sha256 = None
                        self._active_feature_columns = None
                        self._model = None
                        self._calibrator = None
                        self._metrics = None
                        self._weights_mtime = None
                        self._weights_stat_sig = None
                        self._metrics_mtime = None
                        self._metrics_stat_sig = None
                        self._legacy_model_id = None
                        self._fi_cache = None
            return False

        self._bundle_mode = True
        try:
            ptr_stat = ptr_path.stat()
        except OSError as exc:
            logger.error("LivePredictor: cannot stat active pointer %s: %s", ptr_path, exc)
            with self._reload_lock:
                self._clear_cold_metrics_if_no_model()
            return True

        ptr_sig = self._stat_sig(ptr_stat)
        if self._pointer_stat_sig == ptr_sig and self._model is not None:
            return True
        if self._failed_pointer_sig == ptr_sig:
            return True

        with self._reload_lock:
            try:
                ptr_stat = ptr_path.stat()
            except OSError as exc:
                logger.error("LivePredictor: cannot stat active pointer %s: %s", ptr_path, exc)
                self._clear_cold_metrics_if_no_model()
                return True
            ptr_sig = self._stat_sig(ptr_stat)
            if self._pointer_stat_sig == ptr_sig and self._model is not None:
                return True
            if self._failed_pointer_sig == ptr_sig:
                return True

            try:
                bundle = resolve_active_bundle(self.weights_path)
            except (BundleValidationError, OSError, ValueError) as exc:
                logger.error(
                    "LivePredictor: rejected invalid active bundle at %s (fail-closed): %s",
                    ptr_path,
                    exc,
                )
                self._failed_pointer_sig = ptr_sig
                self._clear_cold_metrics_if_no_model()
                return True

            if bundle is None:
                return False

            if (
                self._model is not None
                and self._active_model_id == bundle.manifest.model_id
                and self._active_manifest_sha256 == bundle.manifest_sha256
            ):
                self._pointer_stat_sig = ptr_sig
                self._failed_pointer_sig = None
                return True

            try:
                model = self._load_model(bundle.weights_path)
            except Exception:  # noqa: BLE001
                logger.exception(
                    "LivePredictor: failed to load model from bundle %s — keeping previous",
                    bundle.manifest.model_id,
                )
                self._failed_pointer_sig = ptr_sig
                self._clear_cold_metrics_if_no_model()
                return True

            calibrator: Any | None = None
            if bundle.calibrator_path is not None:
                try:
                    from app.highfreq.calibration import load_calibrator
                    calibrator = load_calibrator(bundle.calibrator_path)
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "LivePredictor: failed to load declared calibrator for bundle %s — "
                        "rejecting bundle (fail-closed)",
                        bundle.manifest.model_id,
                    )
                    self._failed_pointer_sig = ptr_sig
                    self._clear_cold_metrics_if_no_model()
                    return True
                if calibrator is None:
                    logger.error(
                        "LivePredictor: declared calibrator returned None for bundle %s — "
                        "rejecting bundle (fail-closed)",
                        bundle.manifest.model_id,
                    )
                    self._failed_pointer_sig = ptr_sig
                    self._clear_cold_metrics_if_no_model()
                    return True

            try:
                w_mtime = bundle.weights_path.stat().st_mtime
                m_mtime = bundle.metrics_path.stat().st_mtime
            except OSError as exc:
                logger.error(
                    "LivePredictor: failed to stat bundle artifacts for %s (fail-closed): %s",
                    bundle.manifest.model_id,
                    exc,
                )
                self._failed_pointer_sig = ptr_sig
                self._clear_cold_metrics_if_no_model()
                return True

            self._model = model
            self._calibrator = calibrator
            self._metrics = dict(bundle.metrics)
            self._active_model_id = bundle.manifest.model_id
            self._active_manifest_sha256 = bundle.manifest_sha256
            self._active_feature_columns = list(bundle.manifest.feature_columns)
            self._pointer_stat_sig = ptr_sig
            self._failed_pointer_sig = None
            self._weights_mtime = w_mtime
            self._metrics_mtime = m_mtime
            self._fi_cache = None
            logger.info(
                "LivePredictor: atomically loaded verified bundle model_id=%s (calibrator=%s)",
                bundle.manifest.model_id,
                calibrator is not None,
            )
            return True

    def _maybe_reload_model(self) -> None:
        """Reload the model atomically from active bundle or changed flat weights."""
        if self._maybe_reload_bundle():
            return

        try:
            stat = self.weights_path.stat()
        except FileNotFoundError:
            # No model on disk yet — clear cached state if we ever loaded.
            if self._model is not None:
                logger.warning(
                    "LivePredictor: weights vanished from %s, dropping cached model",
                    self.weights_path,
                )
            self._model = None
            self._weights_mtime = None
            self._weights_stat_sig = None
            self._legacy_model_id = None
            self._calibrator = None
            self._fi_cache = None
            return
        except OSError as e:
            logger.warning("LivePredictor: stat() failed on %s: %s", self.weights_path, e)
            return

        stat_sig = self._stat_sig(stat)
        if self._weights_stat_sig == stat_sig and self._model is not None:
            return  # unchanged file (fast path, ~microseconds)

        # Slow path: load (or reload) under lock. Detects both upgrades AND
        # rollbacks to older mtimes because we compare exact stat signatures.
        with self._reload_lock:
            try:
                stat = self.weights_path.stat()
            except OSError:
                return
            stat_sig = self._stat_sig(stat)
            if self._weights_stat_sig == stat_sig and self._model is not None:
                return
            try:
                model = self._load_model(self.weights_path)
            except Exception:  # noqa: BLE001
                logger.exception(
                    "LivePredictor: failed to load model from %s — keeping previous",
                    self.weights_path,
                )
                return  # keep serving on the old model rather than degrading
            try:
                from app.highfreq.model_manifest import compute_file_sha256
                legacy_id = f"legacy_{compute_file_sha256(self.weights_path)[:16]}"
            except OSError:
                legacy_id = None
            self._model = model
            self._weights_mtime = stat.st_mtime
            self._weights_stat_sig = stat_sig
            self._legacy_model_id = legacy_id
            self._fi_cache = None
            logger.info(
                "LivePredictor: loaded model from %s (mtime=%s, age=%.1fs)",
                self.weights_path,
                stat.st_mtime,
                max(0.0, time.time() - stat.st_mtime),
            )

            # Co-load the Platt calibrator if it sits next to the .cbm.
            # Fail-soft on legacy path: missing or unloadable calibrator → raw output.
            try:
                from app.highfreq.calibration import (
                    calibrator_path_for, load_calibrator,
                )
                cal_path = calibrator_path_for(self.weights_path)
                self._calibrator = load_calibrator(cal_path)
                if self._calibrator is not None:
                    logger.info(
                        "LivePredictor: loaded calibrator from %s", cal_path,
                    )
                else:
                    logger.info(
                        "LivePredictor: no calibrator at %s — using raw proba",
                        cal_path,
                    )
            except Exception:
                logger.exception(
                    "LivePredictor: calibrator load failed — using raw proba"
                )
                self._calibrator = None

    def _maybe_reload_metrics(self) -> None:
        """Reload metrics JSON from active bundle or changed legacy flat metrics."""
        if self._maybe_reload_bundle():
            return

        try:
            stat = self.metrics_path.stat()
        except FileNotFoundError:
            self._metrics = None
            self._metrics_mtime = None
            self._metrics_stat_sig = None
            return
        except OSError:
            return

        stat_sig = self._stat_sig(stat)
        if self._metrics_stat_sig == stat_sig:
            return
        try:
            with open(self.metrics_path) as f:
                loaded = json.load(f)
            if not isinstance(loaded, dict):
                logger.warning(
                    "LivePredictor: metrics %s is not a JSON object (got %s)",
                    self.metrics_path,
                    type(loaded).__name__,
                )
                self._metrics = None
            else:
                self._metrics = loaded
            self._metrics_mtime = stat.st_mtime
            self._metrics_stat_sig = stat_sig
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("LivePredictor: cannot read metrics %s: %s", self.metrics_path, e)
            self._metrics = None

    @staticmethod
    def _load_model(path: Path) -> Any:
        """Lazy CatBoost import — keeps the predictor module importable
        in test contexts that don't have catboost installed."""
        from catboost import CatBoostClassifier  # noqa: WPS433

        model = CatBoostClassifier()
        model.load_model(str(path))
        return model


# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────


def _maybe_float(x: Any) -> float | None:
    """``None`` if ``x`` is ``None`` or not coercible; otherwise ``float(x)``."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return v


# ────────────────────────────────────────────────────────────────────────────
# Process-wide singleton (FastAPI worker)
# ────────────────────────────────────────────────────────────────────────────

_predictor: LivePredictor | None = None
_predictors_by_symbol: dict[str, LivePredictor] = {}
_predictor_lock = threading.Lock()


def get_predictor(
    symbol: str | None = None,
    *,
    horizon_minutes: int = 1,
) -> LivePredictor:
    """Return a :class:`LivePredictor` instance.

    * ``symbol=None`` (legacy / default) → process-wide singleton tied
      to the env-overridable ``HIGHFREQ_WEIGHTS_PATH``. Kept for
      backward compatibility with the single-symbol code path.
      ``horizon_minutes`` is ignored on this path.
    * ``symbol="BTCUSDT"`` (multi-symbol mode) → per-(symbol × horizon)
      cached instance whose weights/metrics paths derive from
      :func:`weights_path_for_symbol`. Each FastAPI worker process
      holds at most one predictor per (symbol, horizon) pair.

    ``horizon_minutes`` (default 1) selects the bar size — 1 keeps the
    original ``btcusdt_1m.cbm`` contract; 15 / 60 read the long-horizon
    weights produced by ``--bar-minutes 15`` etc. trainer runs
    (release R, 2026-04-29).

    The two caches are independent — calling ``get_predictor()`` then
    ``get_predictor("BTCUSDT")`` yields two different instances (they
    happen to share the same weights file in default config, but the
    objects are distinct).
    """
    global _predictor
    if symbol is None:
        if _predictor is not None:
            return _predictor
        with _predictor_lock:
            if _predictor is None:
                _predictor = LivePredictor()
        return _predictor

    sym = symbol.upper()
    cache_key = f"{sym}_{int(horizon_minutes)}m"
    cached = _predictors_by_symbol.get(cache_key)
    if cached is not None:
        return cached
    with _predictor_lock:
        cached = _predictors_by_symbol.get(cache_key)
        if cached is None:
            wp = weights_path_for_symbol(sym, horizon_minutes=horizon_minutes)
            cached = LivePredictor(weights_path=wp)
            _predictors_by_symbol[cache_key] = cached
    return cached


def reset_predictor() -> None:
    """Drop ALL cached predictors — used by tests to force a clean state."""
    global _predictor
    with _predictor_lock:
        _predictor = None
        _predictors_by_symbol.clear()
