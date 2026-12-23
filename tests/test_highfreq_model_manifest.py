"""TDD regression suite for NC-007 / Audit F12:
- Immutable versioned model bundles (model.cbm + metrics.json + optional
  calibrator.pkl + manifest.json) with deterministic content-addressed model_id
- SHA-256 verification of weights, calibrator, metrics, feature schema,
  config, and dataset fingerprints; strict fail-closed rejection of partial,
  tampered, mismatched, or path-traversal bundles
- Atomic active-pointer promotion & rollback regardless of older mtimes
- LivePredictor atomic triplet reload (preserving last-known-good on bad
  promotion; failing closed on cold start) + legacy rollback reload fix
- End-to-end trainer.run_training bundle publication
- Stable model_id (never model_age_seconds) in paper_trader_runner.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from app.highfreq.calibration import _PassthroughCalibrator, save_calibrator
from app.highfreq.feature_pipeline import FEATURE_COLUMNS
from app.highfreq.model_archive import archive_existing, rollback_to
from app.highfreq.paper_trader import PaperTrader, PaperTraderConfig
from app.highfreq.paper_trader_runner import process_one_tick
from app.highfreq.predictor import LivePredictor
from app.highfreq.trainer import WalkForwardConfig, run_training


class _ConstModel:
    """Minimal pickle-free stub classifier controlled by payload file content."""

    def __init__(self, p_up: float) -> None:
        self._p = float(p_up)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        return np.column_stack([np.full(n, 1.0 - self._p), np.full(n, self._p)])


def _stub_loader(path: Path) -> _ConstModel:
    payload = json.loads(path.read_text())
    return _ConstModel(payload["p_up"])


def _write_stub_weights(path: Path, p_up: float) -> Path:
    path.write_text(json.dumps({"p_up": p_up}))
    return path


def _make_metrics(
    *,
    symbol: str = "BTCUSDT",
    bar_minutes: int = 1,
    feature_set: str = "microstructure",
    dir_acc_ci_low: float = 0.53,
    conformal_scale: str = "calibrated",
) -> dict:
    return {
        "symbol": symbol,
        "bar_minutes": bar_minutes,
        "feature_set": feature_set,
        "dir_acc_mean": dir_acc_ci_low + 0.04,
        "dir_acc_ci_low": dir_acc_ci_low,
        "dir_acc_ci_high": dir_acc_ci_low + 0.08,
        "calibrator_brier": 0.245,
        "calibrator_ece": 0.030,
        "calibrator_brier_post": 0.239 if conformal_scale == "calibrated" else None,
        "calibrator_ece_post": 0.012 if conformal_scale == "calibrated" else None,
        "conformal_probability_scale": conformal_scale,
        "statistical_skill_gate_passed": dir_acc_ci_low > 0.5,
    }


# ────────────────────────────────────────────────────────────────────────────
# 1. Deterministic model_id & hash sensitivity
# ────────────────────────────────────────────────────────────────────────────


def test_f12_deterministic_model_id_and_hash_sensitivity():
    from app.highfreq.model_manifest import (
        compute_config_sha256,
        compute_feature_schema_sha256,
        compute_model_id,
    )

    fs1 = compute_feature_schema_sha256("microstructure", 1, list(FEATURE_COLUMNS))
    fs2 = compute_feature_schema_sha256("microstructure", 1, list(FEATURE_COLUMNS))
    fs_reordered = compute_feature_schema_sha256("microstructure", 1, list(reversed(FEATURE_COLUMNS)))
    assert fs1 == fs2
    assert fs1 != fs_reordered

    cfg_h1 = compute_config_sha256({"depth": 5, "iterations": 400})
    cfg_h2 = compute_config_sha256({"iterations": 400, "depth": 5})
    cfg_h3 = compute_config_sha256({"iterations": 500, "depth": 5})
    assert cfg_h1 == cfg_h2
    assert cfg_h1 != cfg_h3

    base_kwargs = dict(
        symbol="BTCUSDT",
        bar_minutes=1,
        feature_set="microstructure",
        weights_sha256="a" * 64,
        feature_schema_sha256=fs1,
        calibrator_sha256="b" * 64,
        config_sha256=cfg_h1,
        dataset_sha256="c" * 64,
    )
    mid1 = compute_model_id(**base_kwargs)
    mid2 = compute_model_id(**base_kwargs)
    assert mid1 == mid2
    assert mid1.startswith("btcusdt_1m_")

    # Sensitivity to every component hash
    assert compute_model_id(**{**base_kwargs, "weights_sha256": "d" * 64}) != mid1
    assert compute_model_id(**{**base_kwargs, "calibrator_sha256": None}) != mid1
    assert compute_model_id(**{**base_kwargs, "feature_schema_sha256": fs_reordered}) != mid1
    assert compute_model_id(**{**base_kwargs, "config_sha256": cfg_h3}) != mid1
    assert compute_model_id(**{**base_kwargs, "dataset_sha256": "e" * 64}) != mid1


# ────────────────────────────────────────────────────────────────────────────
# 2. Stage, promote, list, rollback & active-preserving pruning
# ────────────────────────────────────────────────────────────────────────────


def test_f12_stage_promote_list_and_prune_preserves_active(tmp_path):
    from app.highfreq.model_manifest import (
        list_bundles,
        promote_existing_bundle,
        resolve_active_bundle,
        stage_and_promote_bundle,
    )

    weights_path = tmp_path / "btcusdt_1m.cbm"
    src1 = _write_stub_weights(tmp_path / "stage_v1.cbm", 0.72)
    cal1 = tmp_path / "stage_v1.pkl"
    save_calibrator(_PassthroughCalibrator(), cal1)

    p1 = stage_and_promote_bundle(
        weights_path,
        weights_src=src1,
        metrics_dict=_make_metrics(dir_acc_ci_low=0.54, conformal_scale="calibrated"),
        calibrator_src=cal1,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"iterations": 200},
        dataset_sha256="1" * 64,
        keep_last_n=5,
    )
    assert p1.active_pointer_path.exists()
    active1 = resolve_active_bundle(weights_path)
    assert active1 is not None
    assert active1.manifest.model_id == p1.manifest.model_id
    assert active1.calibrator_path is not None and active1.calibrator_path.exists()

    # Promote v2 (no calibrator)
    src2 = _write_stub_weights(tmp_path / "stage_v2.cbm", 0.61)
    p2 = stage_and_promote_bundle(
        weights_path,
        weights_src=src2,
        metrics_dict=_make_metrics(dir_acc_ci_low=0.52, conformal_scale="raw"),
        calibrator_src=None,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"iterations": 250},
        dataset_sha256="2" * 64,
        keep_last_n=5,
    )
    assert p2.manifest.model_id != p1.manifest.model_id
    active2 = resolve_active_bundle(weights_path)
    assert active2 is not None
    assert active2.manifest.model_id == p2.manifest.model_id
    assert active2.calibrator_path is None

    # Rollback to v1 and verify list_bundles marks v1 active
    promote_existing_bundle(weights_path, p1.manifest.model_id)
    bundles = list_bundles(weights_path)
    assert len(bundles) == 2
    by_id = {b["model_id"]: b for b in bundles}
    assert by_id[p1.manifest.model_id]["is_active"] is True
    assert by_id[p2.manifest.model_id]["is_active"] is False

    # Promote v3 with keep_last_n=1 -> active v3 MUST remain intact
    src3 = _write_stub_weights(tmp_path / "stage_v3.cbm", 0.66)
    p3 = stage_and_promote_bundle(
        weights_path,
        weights_src=src3,
        metrics_dict=_make_metrics(dir_acc_ci_low=0.55, conformal_scale="raw"),
        calibrator_src=None,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"iterations": 300},
        dataset_sha256="3" * 64,
        keep_last_n=1,
    )
    active3 = resolve_active_bundle(weights_path)
    assert active3 is not None
    assert active3.manifest.model_id == p3.manifest.model_id
    assert len(list_bundles(weights_path)) == 1


# ────────────────────────────────────────────────────────────────────────────
# 3. Fail-closed validation on corrupt, partial, mismatched & traversal bundles
# ────────────────────────────────────────────────────────────────────────────


def test_f12_validate_bundle_rejects_corrupt_partial_mismatched_and_traversal(tmp_path):
    from app.highfreq.model_manifest import (
        BundleValidationError,
        promote_existing_bundle,
        resolve_active_bundle,
        stage_and_promote_bundle,
        validate_bundle,
    )

    weights_path = tmp_path / "btcusdt_1m.cbm"
    src1 = _write_stub_weights(tmp_path / "v1.cbm", 0.70)
    cal1 = tmp_path / "v1.pkl"
    save_calibrator(_PassthroughCalibrator(), cal1)

    p1 = stage_and_promote_bundle(
        weights_path,
        weights_src=src1,
        metrics_dict=_make_metrics(dir_acc_ci_low=0.54, conformal_scale="calibrated"),
        calibrator_src=cal1,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"iterations": 100},
        dataset_sha256="a" * 64,
    )
    # Create a separate second bundle to tamper with while keeping p1 active.
    src2 = _write_stub_weights(tmp_path / "v2.cbm", 0.60)
    p2 = stage_and_promote_bundle(
        weights_path,
        weights_src=src2,
        metrics_dict=_make_metrics(dir_acc_ci_low=0.52, conformal_scale="raw"),
        calibrator_src=None,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"iterations": 150},
        dataset_sha256="b" * 64,
    )
    # Make p1 active again so p2 is an inactive target we can tamper with safely.
    promote_existing_bundle(weights_path, p1.manifest.model_id)

    # 3a. Tampered weights bytes -> rejected + cannot promote!
    orig_w = (p2.bundle_dir / "model.cbm").read_bytes()
    (p2.bundle_dir / "model.cbm").write_bytes(b'{"p_up": 0.99}')
    with pytest.raises(BundleValidationError, match="weights_sha256|sha256|hash"):
        validate_bundle(p2.bundle_dir)
    with pytest.raises(BundleValidationError):
        promote_existing_bundle(weights_path, p2.manifest.model_id)
    # Active pointer MUST remain untouched at p1!
    assert resolve_active_bundle(weights_path).manifest.model_id == p1.manifest.model_id
    (p2.bundle_dir / "model.cbm").write_bytes(orig_w)

    # 3b. Stray undeclared calibrator.pkl when manifest says calibrator_file=None
    stray_cal = p2.bundle_dir / "calibrator.pkl"
    stray_cal.write_bytes(b"rogue calibrator")
    with pytest.raises(BundleValidationError, match="calibrator"):
        validate_bundle(p2.bundle_dir)
    stray_cal.unlink()

    # 3c. Missing declared calibrator.pkl on p1 copy
    orig_cal = (p1.bundle_dir / "calibrator.pkl").read_bytes()
    (p1.bundle_dir / "calibrator.pkl").unlink()
    with pytest.raises(BundleValidationError, match="calibrator"):
        validate_bundle(p1.bundle_dir)
    (p1.bundle_dir / "calibrator.pkl").write_bytes(orig_cal)

    # 3d. Path traversal in manifest.json
    orig_manifest = (p2.bundle_dir / "manifest.json").read_text()
    bad_m = json.loads(orig_manifest)
    bad_m["weights_file"] = "../escape.cbm"
    (p2.bundle_dir / "manifest.json").write_text(json.dumps(bad_m))
    with pytest.raises(BundleValidationError, match="traversal|path|relative"):
        validate_bundle(p2.bundle_dir)

    # 3e. Schema hash mismatch in manifest.json
    bad_m2 = json.loads(orig_manifest)
    bad_m2["feature_columns"] = list(reversed(FEATURE_COLUMNS))
    (p2.bundle_dir / "manifest.json").write_text(json.dumps(bad_m2))
    with pytest.raises(BundleValidationError, match="feature_schema_sha256|schema"):
        validate_bundle(p2.bundle_dir)

    # 3f. metrics.json disagrees with manifest on symbol
    (p2.bundle_dir / "manifest.json").write_text(orig_manifest)
    orig_metrics = (p2.bundle_dir / "metrics.json").read_text()
    bad_met = json.loads(orig_metrics)
    bad_met["symbol"] = "ETHUSDT"
    (p2.bundle_dir / "metrics.json").write_text(json.dumps(bad_met))
    with pytest.raises(BundleValidationError, match="metrics_sha256|symbol|hash"):
        validate_bundle(p2.bundle_dir)
    (p2.bundle_dir / "metrics.json").write_text(orig_metrics)


# ────────────────────────────────────────────────────────────────────────────
# 4. LivePredictor atomic reload, older-mtime rollback, and fail-closed safety
# ────────────────────────────────────────────────────────────────────────────


def test_f12_predictor_bundle_reload_rollback_and_fail_closed(tmp_path, monkeypatch):
    from app.highfreq.model_archive import rollback_to_bundle
    from app.highfreq.model_manifest import stage_and_promote_bundle

    monkeypatch.setattr(LivePredictor, "_load_model", staticmethod(_stub_loader))

    weights_path = tmp_path / "btcusdt_1m.cbm"
    src1 = _write_stub_weights(tmp_path / "v1.cbm", 0.72)
    cal1 = tmp_path / "v1.pkl"
    save_calibrator(_PassthroughCalibrator(), cal1)
    p1 = stage_and_promote_bundle(
        weights_path,
        weights_src=src1,
        metrics_dict=_make_metrics(dir_acc_ci_low=0.54, conformal_scale="calibrated"),
        calibrator_src=cal1,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"v": 1},
        dataset_sha256="a" * 64,
    )

    # Promote v2 (different prob, no calibrator)
    src2 = _write_stub_weights(tmp_path / "v2.cbm", 0.61)
    p2 = stage_and_promote_bundle(
        weights_path,
        weights_src=src2,
        metrics_dict=_make_metrics(dir_acc_ci_low=0.52, conformal_scale="raw"),
        calibrator_src=None,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"v": 2},
        dataset_sha256="b" * 64,
    )

    feat = {c: 0.0 for c in FEATURE_COLUMNS}
    pred = LivePredictor(weights_path=weights_path)
    assert pred.predict(feat) == pytest.approx(0.61)
    assert pred.model_id() == p2.manifest.model_id
    assert pred.status().model_id == p2.manifest.model_id
    assert pred.calibration_quality()["has_calibrator"] is False

    # Backdate v1 files 10 days in the past, then roll back to v1!
    old_ts = time.time() - 10 * 86400
    for f in p1.bundle_dir.iterdir():
        os.utime(f, (old_ts, old_ts))
    rollback_to_bundle(weights_path, p1.manifest.model_id)

    # Predictor MUST reload older v1 atomically (never skipped by mtime <=)!
    assert pred.predict(feat) == pytest.approx(0.72, abs=1e-4)
    assert pred.model_id() == p1.manifest.model_id
    assert pred.status().dir_acc_ci_low == pytest.approx(0.54)
    assert pred.calibration_quality()["has_calibrator"] is True

    # Corrupt the active pointer -> existing predictor FAILS CLOSED (keeps v1),
    # while a fresh cold-start predictor serves None / has_model=False!
    p1.active_pointer_path.write_text('{"corrupt": true}')
    assert pred.predict(feat) == pytest.approx(0.72, abs=1e-4)
    assert pred.model_id() == p1.manifest.model_id

    cold = LivePredictor(weights_path=weights_path)
    assert cold.predict(feat) is None
    assert cold.status().has_model is False
    assert cold.model_id() is None


def test_f12_legacy_rollback_with_older_mtime_reloads_predictor(tmp_path, monkeypatch):
    """Even on legacy flat-file deployments without .active.json, rolling back
    to an archived snapshot with an OLDER mtime must trigger LivePredictor reload."""
    monkeypatch.setattr(LivePredictor, "_load_model", staticmethod(_stub_loader))

    weights_path = tmp_path / "btcusdt_1m.cbm"
    metrics_path = tmp_path / "btcusdt_1m_metrics.json"
    _write_stub_weights(weights_path, 0.77)
    metrics_path.write_text(json.dumps(_make_metrics(dir_acc_ci_low=0.55, conformal_scale="raw")))
    old_ts = time.time() - 5 * 86400
    os.utime(weights_path, (old_ts, old_ts))
    os.utime(metrics_path, (old_ts, old_ts))

    fixed_now = datetime(2026, 5, 3, 10, 0, 0, tzinfo=timezone.utc)
    archive_existing(weights_path, now=fixed_now)

    # Overwrite live with newer v2 + calibrator
    _write_stub_weights(weights_path, 0.58)
    metrics_path.write_text(json.dumps(_make_metrics(dir_acc_ci_low=0.51, conformal_scale="calibrated")))
    save_calibrator(_PassthroughCalibrator(), tmp_path / "btcusdt_1m_calibrator.pkl")

    feat = {c: 0.0 for c in FEATURE_COLUMNS}
    pred = LivePredictor(weights_path=weights_path, metrics_path=metrics_path)
    assert pred.predict(feat) == pytest.approx(0.58, abs=1e-4)
    assert pred.calibration_quality()["has_calibrator"] is True

    # Roll back to older v1 snapshot (which had older mtime AND no calibrator!)
    rollback_to(weights_path, "20260503T100000Z")
    assert pred.predict(feat) == pytest.approx(0.77, abs=1e-4)
    assert pred.status().dir_acc_ci_low == pytest.approx(0.55)
    assert pred.calibration_quality()["has_calibrator"] is False


# ────────────────────────────────────────────────────────────────────────────
# 5. End-to-end trainer.run_training publishes verified immutable bundle
# ────────────────────────────────────────────────────────────────────────────


def test_f12_run_training_publishes_verified_immutable_bundle(tmp_path):
    from app.highfreq.model_manifest import resolve_active_bundle

    rng = np.random.default_rng(31)
    n_min = 240
    ts = pd.date_range("2026-05-01T00:00:00Z", periods=n_min * 60, freq="1s", tz="UTC")
    ofi_min = rng.normal(0.0, 1.0, size=n_min)
    prices_min = 100.0 + np.cumsum(
        np.r_[0.0, ofi_min[:-1] * 0.05 + rng.normal(0.0, 0.02, size=n_min - 1)],
    )
    df_secs = pd.DataFrame({
        "ts": ts,
        "symbol": "BTCUSDT",
        "ofi": np.repeat(ofi_min, 60),
        "microprice": np.repeat(prices_min, 60) + rng.normal(0.0, 1e-4, size=n_min * 60),
        "depth_imb": rng.uniform(-0.2, 0.2, size=n_min * 60),
        "spread_bps": 1.0,
        "trade_imb": 0.0,
        "vpin": 0.0,
        "n_updates": 5,
        "local_recv_ms": 0,
    })

    cfg = WalkForwardConfig(
        initial_train_minutes=140,
        test_fold_minutes=40,
        step_minutes=40,
        min_train_samples=100,
        catboost_iterations=15,
        catboost_depth=3,
        frozen_holdout_days=0,
        embargo_bars=1,
        random_seed=42,
    )
    out_cbm = tmp_path / "btcusdt_1m.cbm"
    with patch("app.highfreq.trainer.load_seconds", return_value=df_secs):
        rep = run_training(
            "postgresql://unused",
            symbol="BTCUSDT",
            since_hours=6.0,
            out_path=out_cbm,
            config=cfg,
        )

    assert rep.model_id is not None and rep.model_id.startswith("btcusdt_1m_")
    assert rep.manifest_path is not None and Path(rep.manifest_path).exists()
    assert rep.weights_sha256 is not None and len(rep.weights_sha256) == 64
    assert rep.feature_schema_sha256 is not None and len(rep.feature_schema_sha256) == 64
    assert rep.config_sha256 is not None and len(rep.config_sha256) == 64
    assert rep.dataset_sha256 is not None and len(rep.dataset_sha256) == 64

    active = resolve_active_bundle(out_cbm)
    assert active is not None
    assert active.manifest.model_id == rep.model_id
    assert active.manifest.weights_sha256 == rep.weights_sha256
    assert active.manifest.dataset_sha256 == rep.dataset_sha256

    # LivePredictor loads the published immutable bundle seamlessly.
    pred = LivePredictor(weights_path=out_cbm)
    assert pred.model_id() == rep.model_id
    p_val = pred.predict({c: 0.0 for c in FEATURE_COLUMNS})
    assert p_val is not None and 0.0 <= p_val <= 1.0


# ────────────────────────────────────────────────────────────────────────────
# 6. Paper trader runner emits stable model_id, never model_age_seconds
# ────────────────────────────────────────────────────────────────────────────


def test_f12_paper_trader_runner_uses_stable_model_id_not_age():
    # Build 2 full minutes of 1-second rows so latest closed bar is at 12:00:00Z
    start = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
    rows = []
    for sec in range(120):
        rows.append({
            "ts": pd.Timestamp(start) + pd.Timedelta(seconds=sec),
            "symbol": "BTCUSDT",
            "ofi": 0.5,
            "microprice": 77_000.0 + sec * 0.1,
            "depth_imb": 0.1,
            "spread_bps": 1.0,
            "trade_imb": 0.01,
            "n_updates": 10,
        })
    conn = MagicMock()
    conn.fetch = AsyncMock(return_value=rows)
    conn.fetchval = AsyncMock(return_value=1)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=conn)
    cm.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire = MagicMock(return_value=cm)

    stable_id = "btcusdt_1m_0123456789abcdef"

    class _BundleStubPredictor:
        def status(self):
            s = MagicMock()
            s.has_model = True
            s.is_calibrated = True
            s.dir_acc_ci_low = 0.55
            s.model_age_seconds = 987.65
            s.model_id = stable_id
            return s

        def model_id(self):
            return stable_id

        def feature_set(self):
            return "microstructure"

        def bar_minutes(self):
            return 1

        def predict(self, _feat):
            return 0.75

    trader = PaperTrader("BTCUSDT", config=PaperTraderConfig(require_calibrated=True))
    logged_versions: list[str] = []

    async def _capture_log(_pool, **kwargs):
        logged_versions.append(kwargs["model_version"])

    now_ts = datetime(2026, 5, 1, 12, 1, 2, tzinfo=timezone.utc)
    with patch("app.highfreq.predictions_log.log_prediction_async", side_effect=_capture_log), \
         patch("app.highfreq.predictions_backfill.backfill_inline_async", new=AsyncMock()):
        asyncio.run(
            process_one_tick(
                pool=pool,
                symbol="BTCUSDT",
                predictor=_BundleStubPredictor(),
                trader=trader,
                now=now_ts,
            )
        )

    assert logged_versions == [stable_id]
    assert trader.state.open_position is not None
    assert trader.state.open_position.model_version == stable_id
    assert "987.65" not in trader.state.open_position.model_version


# ────────────────────────────────────────────────────────────────────────────
# 7. Adversarial regression tests for review findings #1–#8
# ────────────────────────────────────────────────────────────────────────────


def test_f12_review_symlinks_nested_relpath_nul_and_enametoolong(tmp_path):
    """Findings #1 & #2: reject symlinked bundle_dir / bundles_root, nested
    bundle_relpath, embedded NUL bytes, and ENAMETOOLONG (fail-closed)."""
    from app.highfreq.model_manifest import (
        BundleValidationError,
        resolve_active_bundle,
        stage_and_promote_bundle,
    )

    weights_dir = tmp_path / "live"
    weights_dir.mkdir()
    wp = weights_dir / "btcusdt_1m.cbm"
    src = _write_stub_weights(tmp_path / "src.cbm", 0.65)

    p = stage_and_promote_bundle(
        wp,
        weights_src=src,
        metrics_dict=_make_metrics(conformal_scale="raw"),
        calibrator_src=None,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"v": 1},
        dataset_sha256="a" * 64,
    )
    orig_ptr_text = p.active_pointer_path.read_text()

    # #1a: symlinked bundle_dir inside bundles/<stem>/ must be rejected
    moved = p.bundle_dir.parent / "hidden" / p.bundle_dir.name
    moved.parent.mkdir()
    os.replace(p.bundle_dir, moved)
    os.symlink(moved, p.bundle_dir)
    with pytest.raises(BundleValidationError, match="symlink"):
        resolve_active_bundle(wp)
    p.bundle_dir.unlink()
    os.replace(moved, p.bundle_dir)
    moved.parent.rmdir()

    # #1b: symlinked bundles/ escaping weights_dir must be rejected
    outside = tmp_path / "outside"
    outside.mkdir()
    wp_out = outside / "btcusdt_1m.cbm"
    p_out = stage_and_promote_bundle(
        wp_out,
        weights_src=src,
        metrics_dict=_make_metrics(conformal_scale="raw"),
        calibrator_src=None,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"v": 1},
        dataset_sha256="a" * 64,
    )
    escape_dir = tmp_path / "escape_live"
    escape_dir.mkdir()
    os.symlink(outside / "bundles", escape_dir / "bundles")
    (escape_dir / "btcusdt_1m.active.json").write_text(p_out.active_pointer_path.read_text())
    with pytest.raises(BundleValidationError, match="symlink|escape"):
        resolve_active_bundle(escape_dir / "btcusdt_1m.cbm")

    # #1c: arbitrary nested bundle_relpath must be rejected
    nested_ptr = json.loads(orig_ptr_text)
    nested_dir = p.bundle_dir.parent / "arbitrary" / "nested" / p.manifest.model_id
    nested_dir.parent.mkdir(parents=True)
    os.replace(p.bundle_dir, nested_dir)
    nested_ptr["bundle_relpath"] = f"bundles/btcusdt_1m/arbitrary/nested/{p.manifest.model_id}"
    p.active_pointer_path.write_text(json.dumps(nested_ptr))
    with pytest.raises(BundleValidationError, match="bundle_relpath"):
        resolve_active_bundle(wp)
    os.replace(nested_dir, p.bundle_dir)
    p.active_pointer_path.write_text(orig_ptr_text)

    # #2a: embedded NUL byte in pointer fails closed in LivePredictor (never raw ValueError)
    nul_ptr = json.loads(orig_ptr_text)
    nul_ptr["bundle_relpath"] = "bundles/btcusdt_1m/foo\x00bar"
    p.active_pointer_path.write_text(json.dumps(nul_ptr))
    with pytest.raises(BundleValidationError):
        resolve_active_bundle(wp)
    cold = LivePredictor(weights_path=wp)
    assert cold.status().has_model is False

    # #2b: ENAMETOOLONG filename in manifest fails closed in LivePredictor (never raw OSError)
    orig_manifest_text = (p.bundle_dir / "manifest.json").read_text()
    long_m = json.loads(orig_manifest_text)
    long_m["weights_file"] = "x" * 300
    (p.bundle_dir / "manifest.json").write_text(json.dumps(long_m))
    from app.highfreq.model_manifest import compute_file_sha256
    long_ptr = json.loads(orig_ptr_text)
    long_ptr["manifest_sha256"] = compute_file_sha256(p.bundle_dir / "manifest.json")
    p.active_pointer_path.write_text(json.dumps(long_ptr))
    with pytest.raises(BundleValidationError):
        resolve_active_bundle(wp)
    assert LivePredictor(weights_path=wp).status().has_model is False


def test_f12_review_manifest_aliasing_bool_whitespace_provenance_and_nan_json(tmp_path):
    """Findings #3 & #4: filename aliasing, bar_minutes=True in metrics,
    feature_set whitespace drift, metrics provenance mismatch, NaN JSON,
    dangling symlink / file at target_dir, and bool keep_last_n."""
    from app.highfreq.model_manifest import (
        BundleValidationError,
        _prune_old_bundles,
        compute_file_sha256,
        compute_model_id,
        list_bundles,
        resolve_active_bundle,
        stage_and_promote_bundle,
        validate_bundle,
    )

    wp = tmp_path / "btcusdt_1m.cbm"
    src = _write_stub_weights(tmp_path / "src.cbm", 0.65)
    p = stage_and_promote_bundle(
        wp,
        weights_src=src,
        metrics_dict=_make_metrics(conformal_scale="raw"),
        calibrator_src=None,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"v": 1},
        dataset_sha256="a" * 64,
    )
    orig_manifest = json.loads((p.bundle_dir / "manifest.json").read_text())
    orig_metrics = json.loads((p.bundle_dir / "metrics.json").read_text())

    # #3a: filename aliasing (calibrator_file == weights_file == "model.cbm")
    alias_dir = tmp_path / "alias_bundle"
    alias_dir.mkdir()
    (alias_dir / "model.cbm").write_bytes((p.bundle_dir / "model.cbm").read_bytes())
    w_sha = compute_file_sha256(alias_dir / "model.cbm")
    alias_mid = compute_model_id(
        symbol="BTCUSDT", bar_minutes=1, feature_set="microstructure",
        weights_sha256=w_sha,
        feature_schema_sha256=orig_manifest["feature_schema_sha256"],
        calibrator_sha256=w_sha,
        config_sha256=orig_manifest["config_sha256"],
        dataset_sha256=orig_manifest["dataset_sha256"],
    )
    am = dict(orig_metrics, model_id=alias_mid, calibrator_sha256=w_sha)
    (alias_dir / "metrics.json").write_text(json.dumps(am))
    am_sha = compute_file_sha256(alias_dir / "metrics.json")
    aman = dict(
        orig_manifest,
        model_id=alias_mid,
        metrics_sha256=am_sha,
        calibrator_file="model.cbm",
        calibrator_sha256=w_sha,
    )
    (alias_dir / "manifest.json").write_text(json.dumps(aman))
    with pytest.raises(BundleValidationError, match="distinct|duplicate|alias"):
        validate_bundle(alias_dir)

    # #3b: metrics.json bar_minutes=True rejected
    bool_dir = tmp_path / "bool_bundle"
    bool_dir.mkdir()
    (bool_dir / "model.cbm").write_bytes((p.bundle_dir / "model.cbm").read_bytes())
    bm_met = dict(orig_metrics, bar_minutes=True)
    (bool_dir / "metrics.json").write_text(json.dumps(bm_met))
    bm_man = dict(orig_manifest, metrics_sha256=compute_file_sha256(bool_dir / "metrics.json"))
    (bool_dir / "manifest.json").write_text(json.dumps(bm_man))
    with pytest.raises(BundleValidationError, match="bar_minutes"):
        validate_bundle(bool_dir)

    # #3c: feature_set leading/trailing whitespace rejected
    ws_dir = tmp_path / "ws_bundle"
    ws_dir.mkdir()
    (ws_dir / "model.cbm").write_bytes((p.bundle_dir / "model.cbm").read_bytes())
    ws_met = dict(orig_metrics, feature_set=" microstructure ")
    (ws_dir / "metrics.json").write_text(json.dumps(ws_met))
    ws_man = dict(
        orig_manifest,
        feature_set=" microstructure ",
        metrics_sha256=compute_file_sha256(ws_dir / "metrics.json"),
    )
    (ws_dir / "manifest.json").write_text(json.dumps(ws_man))
    with pytest.raises(BundleValidationError, match="feature_set|whitespace"):
        validate_bundle(ws_dir)

    # #3d: metrics provenance contradiction (bogus weights_sha256 / horizon_min) rejected
    prov_dir = tmp_path / "prov_bundle"
    prov_dir.mkdir()
    (prov_dir / "model.cbm").write_bytes((p.bundle_dir / "model.cbm").read_bytes())
    prov_met = dict(orig_metrics, horizon_min=999, weights_sha256="0" * 64)
    (prov_dir / "metrics.json").write_text(json.dumps(prov_met))
    prov_man = dict(orig_manifest, metrics_sha256=compute_file_sha256(prov_dir / "metrics.json"))
    (prov_dir / "manifest.json").write_text(json.dumps(prov_man))
    with pytest.raises(BundleValidationError, match="horizon|weights_sha256|mismatch"):
        validate_bundle(prov_dir)

    # #3e: non-RFC-7159 NaN in .active.json rejected
    orig_ptr = p.active_pointer_path.read_text()
    p.active_pointer_path.write_text(orig_ptr.rstrip()[:-1] + ', "extra": NaN}')
    with pytest.raises(BundleValidationError, match="JSON|NaN|finite"):
        resolve_active_bundle(wp)
    p.active_pointer_path.write_text(orig_ptr)

    # #4a: dangling symlink at target_dir recovered cleanly (no NotADirectoryError)
    import shutil
    shutil.rmtree(p.bundle_dir)
    os.symlink(tmp_path / "does_not_exist", p.bundle_dir)
    p_rec = stage_and_promote_bundle(
        wp,
        weights_src=src,
        metrics_dict=_make_metrics(conformal_scale="raw"),
        calibrator_src=None,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"v": 1},
        dataset_sha256="a" * 64,
    )
    assert p_rec.bundle_dir.is_dir() and not p_rec.bundle_dir.is_symlink()

    # #4b: regular file at target_dir replaced cleanly with ZERO .corrupt-* leftovers
    shutil.rmtree(p_rec.bundle_dir)
    p_rec.bundle_dir.write_text("stray file")
    stage_and_promote_bundle(
        wp,
        weights_src=src,
        metrics_dict=_make_metrics(conformal_scale="raw"),
        calibrator_src=None,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"v": 1},
        dataset_sha256="a" * 64,
    )
    leftovers = [d for d in p_rec.bundle_dir.parent.iterdir() if d.name.startswith(".corrupt-")]
    assert leftovers == []
    assert len(list_bundles(wp)) == 1

    # #4c: bool keep_last_n rejected
    with pytest.raises(BundleValidationError, match="keep_last_n"):
        _prune_old_bundles(p_rec.bundle_dir.parent, keep_last_n=True, active_model_id=p_rec.manifest.model_id)  # type: ignore[arg-type]

    # Pass-2 #1: trailing newline in SHA-256 / token / ts_iso must be rejected (\Z not $)
    with pytest.raises(BundleValidationError, match="symbol|invalid"):
        compute_model_id(
            symbol="BTCUSDT\n", bar_minutes=1, feature_set="microstructure",
            weights_sha256="a" * 64, feature_schema_sha256="b" * 64,
            calibrator_sha256=None, config_sha256="c" * 64, dataset_sha256=None,
        )
    with pytest.raises(BundleValidationError, match="sha256"):
        compute_model_id(
            symbol="BTCUSDT", bar_minutes=1, feature_set="microstructure",
            weights_sha256="a" * 64, feature_schema_sha256="b" * 64,
            calibrator_sha256=None, config_sha256="c" * 64 + "\n", dataset_sha256=None,
        )
    with pytest.raises(ValueError, match="ts_iso|invalid"):
        rollback_to(wp, "20260503T100000Z\n")

    # Pass-2 #2: symlinked archive/ directory escaping weights_path.parent must be rejected
    outside_arch = tmp_path / "outside_archive"
    outside_arch.mkdir()
    _write_stub_weights(outside_arch / "btcusdt_1m_20260503T100000Z.cbm", 0.99)
    sym_live = tmp_path / "sym_arch_live"
    sym_live.mkdir()
    os.symlink(outside_arch, sym_live / "archive")
    with pytest.raises(ValueError, match="symlink|escape"):
        rollback_to(sym_live / "btcusdt_1m.cbm", "20260503T100000Z")


def test_f12_review_predictor_archive_runner_and_calibrator_fallback(tmp_path, monkeypatch):
    """Findings #5, #6, #7, #8: cold-start corrupt pointer clears stale legacy
    metrics, _expected_feature_columns uses manifest on first call, rollback_to
    clears stale metrics & rejects ts_iso traversal, runner refreshes model_id
    across hot-reload & survives model_id() error, and run_training falls back
    cleanly if save_calibrator fails."""
    from app.highfreq.model_manifest import stage_and_promote_bundle

    monkeypatch.setattr(LivePredictor, "_load_model", staticmethod(_stub_loader))

    # #5a: stale legacy metrics cleared when corrupt active pointer appears on cold start
    wp1 = tmp_path / "cold" / "btcusdt_1m.cbm"
    wp1.parent.mkdir()
    mp1 = wp1.with_name("btcusdt_1m_metrics.json")
    mp1.write_text(json.dumps({"dir_acc_ci_low": 0.58, "feature_set": "long_horizon"}))
    pred1 = LivePredictor(weights_path=wp1, metrics_path=mp1)
    assert pred1.is_calibrated() is True
    (wp1.parent / "btcusdt_1m.active.json").write_text('{"corrupt": true}')
    st1 = pred1.status()
    assert st1.has_model is False
    assert st1.is_calibrated is False
    assert st1.dir_acc_ci_low is None

    # #5b: _expected_feature_columns returns signed manifest columns on FIRST call
    wp2 = tmp_path / "custom" / "btcusdt_1m.cbm"
    wp2.parent.mkdir()
    src2 = _write_stub_weights(tmp_path / "s2.cbm", 0.66)
    custom_cols = list(FEATURE_COLUMNS[:5])
    stage_and_promote_bundle(
        wp2,
        weights_src=src2,
        metrics_dict=_make_metrics(conformal_scale="raw"),
        calibrator_src=None,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=custom_cols,
        config_dict={"v": 2},
        dataset_sha256="b" * 64,
    )
    pred2 = LivePredictor(weights_path=wp2)
    assert pred2._expected_feature_columns() == custom_cols

    # #6: rollback_to clears stale metrics_dst & rejects ts_iso path traversal
    wp3 = tmp_path / "arch" / "btcusdt_1m.cbm"
    wp3.parent.mkdir()
    mp3 = wp3.with_name("btcusdt_1m_metrics.json")
    _write_stub_weights(wp3, 0.77)
    archive_existing(wp3, now=datetime(2026, 5, 3, 10, 0, 0, tzinfo=timezone.utc))
    _write_stub_weights(wp3, 0.58)
    mp3.write_text(json.dumps({"model_id": "v2", "dir_acc_ci_low": 0.56}))
    res = rollback_to(wp3, "20260503T100000Z")
    assert not mp3.exists()
    assert res["metrics"] is None
    with pytest.raises(ValueError, match="ts_iso|traversal|invalid"):
        rollback_to(wp3, "sub/../../outside")

    # #7: runner refreshes model_id across hot-reload during DB await & survives error
    wp4 = tmp_path / "hot" / "btcusdt_1m.cbm"
    wp4.parent.mkdir()
    p_v1 = stage_and_promote_bundle(
        wp4,
        weights_src=_write_stub_weights(tmp_path / "hot_v1.cbm", 0.72),
        metrics_dict=_make_metrics(dir_acc_ci_low=0.54, conformal_scale="raw"),
        calibrator_src=None,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"v": 1},
        dataset_sha256="1" * 64,
    )
    pred4 = LivePredictor(weights_path=wp4)
    assert pred4.model_id() == p_v1.manifest.model_id

    start = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
    rows = [
        {
            "ts": pd.Timestamp(start) + pd.Timedelta(seconds=sec),
            "symbol": "BTCUSDT", "ofi": 0.5, "microprice": 77_000.0 + sec * 0.1,
            "depth_imb": 0.1, "spread_bps": 1.0, "trade_imb": 0.01, "n_updates": 10,
        }
        for sec in range(120)
    ]
    promoted_v2: list[str] = []

    async def _fetch_and_promote(query, *_a, **_kw):
        if not promoted_v2:
            p_v2 = stage_and_promote_bundle(
                wp4,
                weights_src=_write_stub_weights(tmp_path / "hot_v2.cbm", 0.88),
                metrics_dict=_make_metrics(dir_acc_ci_low=0.55, conformal_scale="raw"),
                calibrator_src=None,
                symbol="BTCUSDT",
                venue="spot",
                bar_minutes=1,
                horizon=1,
                feature_set="microstructure",
                feature_columns=list(FEATURE_COLUMNS),
                config_dict={"v": 2},
                dataset_sha256="2" * 64,
            )
            promoted_v2.append(p_v2.manifest.model_id)
            return rows
        return []

    conn = MagicMock()
    conn.fetch = AsyncMock(side_effect=_fetch_and_promote)
    conn.fetchval = AsyncMock(return_value=1)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=conn)
    cm.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire = MagicMock(return_value=cm)

    trader4 = PaperTrader("BTCUSDT", config=PaperTraderConfig(require_calibrated=True))
    logged4: list[tuple[float, str]] = []

    async def _cap4(_pool, **kw):
        logged4.append((kw["prob_up"], kw["model_version"]))

    with patch("app.highfreq.predictions_log.log_prediction_async", side_effect=_cap4), \
         patch("app.highfreq.predictions_backfill.backfill_inline_async", new=AsyncMock()):
        asyncio.run(
            process_one_tick(
                pool=pool, symbol="BTCUSDT", predictor=pred4, trader=trader4,
                now=datetime(2026, 5, 1, 12, 1, 2, tzinfo=timezone.utc),
            )
        )
    assert len(promoted_v2) == 1
    assert logged4 == [(pytest.approx(0.88), promoted_v2[0])]
    assert trader4.state.open_position is not None
    assert trader4.state.open_position.model_version == promoted_v2[0]

    # #7b: raising predictor.model_id() falls back cleanly to "unknown"
    class _RaisingModelIdStub:
        def status(self):
            s = MagicMock()
            s.has_model = True
            s.is_calibrated = True
            s.dir_acc_ci_low = 0.55
            s.model_age_seconds = 10.0
            s.model_id = None
            return s

        def model_id(self):
            raise RuntimeError("boom")

        def feature_set(self):
            return "microstructure"

        def bar_minutes(self):
            return 1

        def predict(self, _feat):
            return 0.75

    conn_err = MagicMock()
    conn_err.fetch = AsyncMock(return_value=rows)
    cm_err = MagicMock()
    cm_err.__aenter__ = AsyncMock(return_value=conn_err)
    cm_err.__aexit__ = AsyncMock(return_value=False)
    pool_err = MagicMock()
    pool_err.acquire = MagicMock(return_value=cm_err)
    logged_err: list[str] = []

    async def _cap_err(_pool, **kw):
        logged_err.append(kw["model_version"])

    with patch("app.highfreq.predictions_log.log_prediction_async", side_effect=_cap_err), \
         patch("app.highfreq.predictions_backfill.backfill_inline_async", new=AsyncMock()):
        asyncio.run(
            process_one_tick(
                pool=pool_err, symbol="BTCUSDT", predictor=_RaisingModelIdStub(),
                trader=PaperTrader("BTCUSDT", config=PaperTraderConfig(require_calibrated=True)),
                now=datetime(2026, 5, 1, 12, 1, 2, tzinfo=timezone.utc),
            )
        )
    assert logged_err == ["unknown"]

    # #8: trainer.run_training falls back cleanly to raw scale when save_calibrator fails
    rng = np.random.default_rng(33)
    n_min = 240
    ts = pd.date_range("2026-05-01T00:00:00Z", periods=n_min * 60, freq="1s", tz="UTC")
    ofi_min = rng.normal(0.0, 1.0, size=n_min)
    prices_min = 100.0 + np.cumsum(np.r_[0.0, ofi_min[:-1] * 0.05 + rng.normal(0.0, 0.02, size=n_min - 1)])
    df_secs = pd.DataFrame({
        "ts": ts, "symbol": "BTCUSDT", "ofi": np.repeat(ofi_min, 60),
        "microprice": np.repeat(prices_min, 60) + rng.normal(0.0, 1e-4, size=n_min * 60),
        "depth_imb": rng.uniform(-0.2, 0.2, size=n_min * 60),
        "spread_bps": 1.0, "trade_imb": 0.0, "vpin": 0.0, "n_updates": 5, "local_recv_ms": 0,
    })
    cfg = WalkForwardConfig(
        initial_train_minutes=140, test_fold_minutes=40, step_minutes=40,
        min_train_samples=100, catboost_iterations=15, catboost_depth=3,
        frozen_holdout_days=0, embargo_bars=1, random_seed=42,
    )
    out_cbm = tmp_path / "cal_fail" / "btcusdt_1m.cbm"
    with patch("app.highfreq.trainer.load_seconds", return_value=df_secs), \
         patch("app.highfreq.calibration.save_calibrator", side_effect=OSError("disk full")):
        rep = run_training(
            "postgresql://unused", symbol="BTCUSDT", since_hours=6.0,
            out_path=out_cbm, config=cfg,
        )
    assert rep.model_id is not None
    assert rep.calibrator_sha256 is None
    assert rep.conformal_probability_scale == "raw"
    assert rep.calibrator_brier_post is None
    assert rep.calibrator_ece_post is None
