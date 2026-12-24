"""TDD tests for NC-013: reproducible thesis evidence bundle, offline CLI,
conformal probability-scale parity, NC-007 bundle rollback CLI, and research
tooling causality/bundle consistency.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


# ─────────────────────── Synthetic fixture builders ───────────────────────


def _make_clean_seconds(
    *,
    n_minutes: int = 240,
    symbol: str = "BTCUSDT",
    seed: int = 42,
    signal_strength: float = 0.0,
    start_iso: str = "2026-12-10T00:00:00+00:00",
) -> pd.DataFrame:
    """Create dense 1-second rows with controllable predictive signal."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(start_iso)
    n_secs = n_minutes * 60
    ts = pd.date_range(start, periods=n_secs, freq="1s", tz="UTC")

    # Minute-level latent OFI driving next-minute price drift when signal_strength > 0
    minute_ofi = rng.normal(0.0, 1.0, size=n_minutes)
    sec_ofi = np.repeat(minute_ofi, 60) + rng.normal(0.0, 0.25, size=n_secs)

    minute_drift = np.zeros(n_minutes, dtype=float)
    minute_drift[1:] = signal_strength * minute_ofi[:-1] + rng.normal(0.0, 0.0005, size=n_minutes - 1)
    sec_ret = np.repeat(minute_drift / 60.0, 60) + rng.normal(0.0, 1e-5, size=n_secs)
    price = 100_000.0 * np.exp(np.cumsum(sec_ret))

    return pd.DataFrame({
        "ts": ts,
        "symbol": symbol,
        "ofi": sec_ofi.astype(float),
        "ofi_norm": np.tanh(sec_ofi).astype(float),
        "microprice": price.astype(float),
        "spread_bps": np.full(n_secs, 1.0, dtype=float),
        "depth_imb": np.tanh(sec_ofi * 0.5).astype(float),
        "trade_imb": np.tanh(sec_ofi * 0.4).astype(float),
        "trade_buy_vol": (np.abs(sec_ofi) + 1.0).astype(float),
        "trade_sell_vol": (np.abs(sec_ofi) * 0.8 + 1.0).astype(float),
        "trade_count": np.full(n_secs, 5, dtype=np.int64),
        "vpin": np.zeros(n_secs, dtype=float),
        "n_updates": np.full(n_secs, 10, dtype=np.int64),
        "local_recv_ms": np.full(n_secs, 12.0, dtype=float),
    })


def _make_dummy_cbm_and_metrics(
    tmp_path: Path,
    *,
    tag: str,
    feature_set: str = "microstructure",
    bar_minutes: int = 1,
    dir_acc_ci_low: float = 0.54,
    conformal_scale: str = "raw",
    holdout_cutoff_iso: str | None = "2026-12-20T00:00:00+00:00",
) -> tuple[Path, dict]:
    cbm = tmp_path / f"cand_{tag}.cbm"
    cbm.write_bytes(f"catboost-binary-payload-{tag}".encode("utf-8"))
    metrics = {
        "symbol": "BTCUSDT",
        "feature_set": feature_set,
        "bar_minutes": bar_minutes,
        "dir_acc_mean": dir_acc_ci_low + 0.02,
        "dir_acc_ci_low": dir_acc_ci_low,
        "dir_acc_ci_high": dir_acc_ci_low + 0.04,
        "conformal_q_alpha_0_10": 0.18,
        "conformal_q_alpha_0_05": 0.25,
        "conformal_probability_scale": conformal_scale,
        "holdout_cutoff_iso": holdout_cutoff_iso,
        "n_samples": 1200,
    }
    return cbm, metrics


# ───────────── 1. Thesis Report Renderer (app/highfreq/thesis_report.py) ─────────────


def test_render_thesis_bundle_positive_and_negative_end_to_end(tmp_path):
    from app.highfreq.experiment_manifest import validate_experiment_manifest
    from app.highfreq.thesis_protocol_runner import (
        ThesisProtocolConfig,
        run_thesis_protocol,
    )
    from app.highfreq.thesis_report import (
        THESIS_REPORT_SCHEMA_VERSION,
        render_thesis_bundle,
    )

    # Pure-noise dataset → honest negative/inconclusive outcome
    df_noise = _make_clean_seconds(n_minutes=260, seed=101, signal_strength=0.0)
    cfg = ThesisProtocolConfig(
        symbol="BTCUSDT",
        venue="spot",
        initial_train_minutes=100,
        test_fold_minutes=30,
        step_minutes=30,
        min_train_samples=40,
        holdout_fraction=0.2,
        n_bootstrap_resamples=60,
        random_seed=42,
    )
    res = run_thesis_protocol(
        df_noise,
        experiments_root=tmp_path / "experiments",
        config=cfg,
        now=datetime(2026, 12, 24, 6, 0, tzinfo=timezone.utc),
    )
    exp_dir = res.manifest_path.parent

    rendered_1 = render_thesis_bundle(exp_dir)
    rendered_2 = render_thesis_bundle(exp_dir)

    # Byte-for-byte deterministic output
    assert rendered_1.bundle_sha256 == rendered_2.bundle_sha256
    assert rendered_1.summary["schema_version"] == THESIS_REPORT_SCHEMA_VERSION
    assert rendered_1.summary["provenance"]["experiment_id"] == res.manifest.experiment_id
    assert rendered_1.summary["provenance"]["manifest_sha256"] == res.manifest.manifest_sha256
    assert rendered_1.summary["provenance"]["dataset_sha256"] == res.manifest.dataset_sha256
    assert rendered_1.summary["provenance"]["oos_predictions_sha256"] == res.manifest.oos_predictions_sha256

    # Rendering into default exp_dir/report must NEVER invalidate the immutable manifest
    validate_experiment_manifest(exp_dir)

    # Strict JSON file readable and valid
    summary_disk = json.loads(rendered_1.summary_json_path.read_text(encoding="utf-8"))
    assert summary_disk["outcome"]["outcome"] == res.manifest.outcome
    assert summary_disk["outcome"]["negative_results_retained"] is True
    assert len(summary_disk["predictive_table"]) >= 5
    full_row = next(r for r in summary_disk["predictive_table"] if r["variant"] == "full_microstructure")
    assert full_row["n_samples"] is not None and full_row["n_samples"] > 0
    assert full_row["balanced_acc"] is not None
    assert full_row["ess"] is not None and full_row["ess"] > 0
    assert full_row["paired_lift_mean"] is not None
    assert {row["scenario"] for row in summary_disk["economic_table"]} == {
        "frictionless_reference",
        "realistic_taker",
        "conservative_maker",
    }
    taker_row = next(r for r in summary_disk["economic_table"] if r["scenario"] == "realistic_taker")
    assert taker_row["total_fees_usd"] is not None
    assert taker_row["max_drawdown_pct"] is not None
    assert taker_row["turnover_usd"] is not None

    md = rendered_1.markdown_path.read_text(encoding="utf-8")
    assert res.manifest.experiment_id in md
    assert "Gate G1" in md or "| G1 |" in md
    assert "full_microstructure" in md
    assert "train_majority" in md
    assert "realistic_taker" in md
    assert "Limitations" in md
    # Must explicitly disclose non-profitability when outcome != positive
    if res.manifest.outcome != "positive":
        assert "not claim" in md.lower() or "no positive economic" in md.lower() or "negative" in md.lower()

    tex = rendered_1.latex_path.read_text(encoding="utf-8")
    assert r"\begin{table}" in tex
    assert r"\toprule" in tex
    assert r"\bottomrule" in tex
    # Underscores in variant/scenario names MUST be escaped in LaTeX
    assert r"full\_microstructure" in tex
    assert r"realistic\_taker" in tex


def test_render_thesis_bundle_fails_closed_on_tampered_artifacts_and_symlinks(tmp_path):
    from app.highfreq.experiment_manifest import ExperimentManifestError
    from app.highfreq.thesis_protocol_runner import (
        ThesisProtocolConfig,
        run_thesis_protocol,
    )
    from app.highfreq.thesis_report import ThesisReportError, render_thesis_bundle

    df = _make_clean_seconds(n_minutes=220, seed=7, signal_strength=0.002)
    cfg = ThesisProtocolConfig(
        symbol="BTCUSDT",
        initial_train_minutes=100,
        test_fold_minutes=30,
        step_minutes=30,
        min_train_samples=40,
        holdout_fraction=0.0,
        n_bootstrap_resamples=40,
    )
    res = run_thesis_protocol(
        df,
        experiments_root=tmp_path / "experiments",
        config=cfg,
        now=datetime(2026, 12, 24, 6, 1, tzinfo=timezone.utc),
    )
    exp_dir = res.manifest_path.parent

    # Symlinked output_dir rejected fail-closed
    real_out = tmp_path / "real_out"
    real_out.mkdir()
    sym_out = tmp_path / "sym_out"
    os.symlink(real_out, sym_out)
    with pytest.raises((ThesisReportError, ExperimentManifestError)):
        render_thesis_bundle(exp_dir, output_dir=sym_out)

    # Tampered oos_predictions.parquet rejected fail-closed
    oos_pq = exp_dir / "oos_predictions.parquet"
    tampered_df = pd.read_parquet(oos_pq)
    tampered_df.loc[0, "proba_up"] = 0.999999
    tampered_df.to_parquet(oos_pq, index=False)
    with pytest.raises(ExperimentManifestError):
        render_thesis_bundle(exp_dir)


def test_render_thesis_bundle_handles_failed_g1_experiment_honestly(tmp_path):
    from app.highfreq.thesis_protocol_runner import (
        ThesisProtocolConfig,
        run_thesis_protocol,
    )
    from app.highfreq.thesis_report import render_thesis_bundle

    # Bad data: non-positive microprice triggers Gate G1 rejection
    df_bad = _make_clean_seconds(n_minutes=30, seed=1)
    df_bad.loc[10:200, "microprice"] = 0.0
    cfg = ThesisProtocolConfig(symbol="BTCUSDT")
    res = run_thesis_protocol(
        df_bad,
        experiments_root=tmp_path / "experiments",
        config=cfg,
        now=datetime(2026, 12, 24, 6, 2, tzinfo=timezone.utc),
    )
    assert res.manifest.outcome == "failed"
    assert res.manifest.oos_predictions_sha256 is None

    rendered = render_thesis_bundle(res.manifest_path.parent)
    assert rendered.summary["outcome"]["outcome"] == "failed"
    assert rendered.summary["gates"]["G1"]["status"] == "FAIL"
    assert rendered.summary["gates"]["G2"]["status"] == "BLOCKED"
    assert rendered.summary["predictive_table"] == []
    assert rendered.summary["economic_table"] == []
    md = rendered.markdown_path.read_text(encoding="utf-8")
    assert "FAIL" in md
    assert "BLOCKED" in md


def test_render_thesis_latex_escapes_all_metacharacters():
    from app.highfreq.thesis_report import escape_latex

    raw = r"a_b & c% $100 #tag {x} ~y ^z \path"
    escaped = escape_latex(raw)
    assert r"\_" in escaped
    assert r"\&" in escaped
    assert r"\%" in escaped
    assert r"\$" in escaped
    assert r"\#" in escaped
    assert r"\{" in escaped and r"\}" in escaped
    assert r"\textasciitilde{}" in escaped
    assert r"\textasciicircum{}" in escaped
    assert r"\textbackslash{}" in escaped


# ───────────── 2. Offline Thesis Protocol CLI (tools/run_thesis_protocol.py) ─────────────


def test_cli_run_verify_and_render_only_end_to_end(tmp_path, capsys):
    from tools.run_thesis_protocol import main as cli_main

    pq_path = tmp_path / "btcusdt_1s.parquet"
    _make_clean_seconds(n_minutes=220, seed=21, signal_strength=0.002).to_parquet(
        pq_path, index=False,
    )
    exp_root = tmp_path / "experiments"

    rc = cli_main([
        "--input", str(pq_path),
        "--output-dir", str(exp_root),
        "--symbol", "BTCUSDT",
        "--initial-train-minutes", "100",
        "--test-fold-minutes", "30",
        "--step-minutes", "30",
        "--min-train-samples", "40",
        "--holdout-fraction", "0.2",
        "--n-bootstrap-resamples", "40",
        "--json",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    exp_dir = Path(out["experiment_dir"])
    assert exp_dir.is_dir()
    assert (exp_dir / "experiment_manifest.json").is_file()
    assert (exp_dir / "report" / "thesis_report.md").is_file()
    assert (exp_dir / "report" / "thesis_tables.tex").is_file()
    assert (exp_dir / "report" / "thesis_summary.json").is_file()

    # --verify-only passes on intact bundle
    rc_v = cli_main(["--verify-only", str(exp_dir), "--json"])
    assert rc_v == 0
    v_out = json.loads(capsys.readouterr().out)
    assert v_out["valid"] is True
    assert v_out["experiment_id"] == out["experiment_id"]

    # --render-only into custom directory works
    custom_rep = tmp_path / "custom_report"
    rc_r = cli_main([
        "--render-only", str(exp_dir),
        "--report-dir", str(custom_rep),
        "--json",
    ])
    assert rc_r == 0
    r_out = json.loads(capsys.readouterr().out)
    assert Path(r_out["markdown_path"]).parent == custom_rep
    assert (custom_rep / "thesis_tables.tex").is_file()

    # Tamper manifest → --verify-only fails with exit code 2
    m_file = exp_dir / "experiment_manifest.json"
    raw = json.loads(m_file.read_text(encoding="utf-8"))
    raw["outcome"] = "positive" if raw["outcome"] != "positive" else "negative"
    m_file.write_text(json.dumps(raw), encoding="utf-8")
    rc_bad = cli_main(["--verify-only", str(exp_dir), "--json"])
    assert rc_bad == 2
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["valid"] is False

    # Symlinked input file rejected cleanly
    sym_in = tmp_path / "sym_input.parquet"
    os.symlink(pq_path, sym_in)
    rc_sym = cli_main(["--input", str(sym_in), "--output-dir", str(exp_root)])
    assert rc_sym == 2


# ───────── 3. Conformal Probability-Scale Parity (predictor.py + web.py) ─────────


def test_predictor_conformal_enforces_probability_scale_parity(tmp_path):
    from app.highfreq.predictor import LivePredictor

    def _make_pred(metrics: dict, *, has_calibrator: bool) -> LivePredictor:
        w = tmp_path / f"m_{len(list(tmp_path.iterdir()))}.cbm"
        w.write_bytes(b"placeholder")
        m = w.with_name(f"{w.stem}_metrics.json")
        m.write_text(json.dumps(metrics), encoding="utf-8")
        p = LivePredictor(weights_path=w, metrics_path=m)
        p._maybe_reload_metrics()
        p._calibrator = object() if has_calibrator else None
        return p

    # 1) calibrated scale + loaded calibrator → ALLOWED
    p1 = _make_pred({
        "conformal_q_alpha_0_10": 0.18,
        "conformal_probability_scale": "calibrated",
    }, has_calibrator=True)
    assert p1.conformal_probability_scale() == "calibrated"
    assert p1.conformal_quantile(alpha=0.10) == pytest.approx(0.18)
    assert p1.conformal_interval(0.60, alpha=0.10) == pytest.approx((0.42, 0.78))

    # 2) calibrated scale + NO calibrator → MISMATCH → None (fail closed)
    p2 = _make_pred({
        "conformal_q_alpha_0_10": 0.18,
        "conformal_probability_scale": "calibrated",
    }, has_calibrator=False)
    assert p2.conformal_quantile(alpha=0.10) is None
    assert p2.conformal_interval(0.60, alpha=0.10) is None

    # 3) raw scale + loaded calibrator → MISMATCH → None (fail closed)
    p3 = _make_pred({
        "conformal_q_alpha_0_10": 0.18,
        "conformal_probability_scale": "raw",
    }, has_calibrator=True)
    assert p3.conformal_quantile(alpha=0.10) is None
    assert p3.conformal_interval(0.60, alpha=0.10) is None

    # 4) raw scale + NO calibrator → ALLOWED
    p4 = _make_pred({
        "conformal_q_alpha_0_10": 0.18,
        "conformal_probability_scale": "raw",
    }, has_calibrator=False)
    assert p4.conformal_probability_scale() == "raw"
    assert p4.conformal_quantile(alpha=0.10) == pytest.approx(0.18)

    # 5) legacy (no scale field) + loaded calibrator → MISMATCH (legacy q was raw!) → None
    p5 = _make_pred({"conformal_q_alpha_0_10": 0.18}, has_calibrator=True)
    assert p5.conformal_quantile(alpha=0.10) is None

    # 6) legacy (no scale field) + NO calibrator → backward-compatible ALLOWED
    p6 = _make_pred({"conformal_q_alpha_0_10": 0.18}, has_calibrator=False)
    assert p6.conformal_quantile(alpha=0.10) == pytest.approx(0.18)

    # 7) invalid scale / non-finite / out-of-range / bool values → None
    p7 = _make_pred({
        "conformal_q_alpha_0_10": 0.18,
        "conformal_probability_scale": "bogus",
    }, has_calibrator=False)
    assert p7.conformal_quantile(alpha=0.10) is None

    p8 = _make_pred({
        "conformal_q_alpha_0_10": True,
        "conformal_probability_scale": "raw",
    }, has_calibrator=False)
    assert p8.conformal_quantile(alpha=0.10) is None

    p9 = _make_pred({
        "conformal_q_alpha_0_10": 1.5,
        "conformal_probability_scale": "raw",
    }, has_calibrator=False)
    assert p9.conformal_quantile(alpha=0.10) is None
    assert p4.conformal_interval(float("nan"), alpha=0.10) is None
    assert p4.conformal_interval(True, alpha=0.10) is None


def test_web_forecast_refreshes_status_post_predict_and_exposes_conformal_scale(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.highfreq import web as hf_web
    from app.highfreq.feature_pipeline import FEATURE_COLUMNS
    from app.highfreq.predictor import PredictorStatus

    app = FastAPI()
    app.include_router(hf_web.router)
    app.dependency_overrides[hf_web._get_db] = lambda: MagicMock()

    # Predictor transitions from raw V1 to calibrated V2 INSIDE predict() (hot-reload!)
    class _HotReloadPredictor:
        def __init__(self):
            self.reloaded = False

        def status(self):
            return PredictorStatus(
                has_model=True,
                model_path="/tmp/btcusdt_1m.cbm",
                model_age_seconds=5.0,
                is_calibrated=self.reloaded,
                dir_acc_mean=0.56 if self.reloaded else 0.51,
                dir_acc_ci_low=0.53 if self.reloaded else 0.48,
                dir_acc_p_value=0.01 if self.reloaded else 0.30,
                metrics_age_seconds=5.0,
                n_features_expected=len(FEATURE_COLUMNS),
                model_id="mdl_v2" if self.reloaded else "mdl_v1",
                probability_calibrated=self.reloaded,
                statistically_eligible=self.reloaded,
            )

        def feature_set(self):
            return "microstructure"

        def bar_minutes(self):
            return 1

        def predict(self, row):
            self.reloaded = True
            return 0.62

        def conformal_quantile(self, alpha=0.10):
            return 0.15 if alpha == 0.10 else 0.22

        def conformal_interval(self, prob, *, alpha=0.10):
            q = self.conformal_quantile(alpha=alpha)
            return (max(0.0, prob - q), min(1.0, prob + q))

        def conformal_probability_scale(self):
            return "calibrated" if self.reloaded else "raw"

    pred = _HotReloadPredictor()
    app.dependency_overrides[hf_web._get_forecast_predictor] = lambda: pred
    monkeypatch.setattr(hf_web, "_fetch_recent_seconds", lambda *a, **kw: _make_clean_seconds(n_minutes=4))
    feat_row = pd.Series(0.0, index=FEATURE_COLUMNS)
    feat_row.attrs["bar_open_ts"] = pd.Timestamp("2026-12-24T05:59:00Z")
    feat_row.attrs["bar_close_ts"] = pd.Timestamp("2026-12-24T06:00:00Z")
    monkeypatch.setattr(hf_web, "build_latest_feature_row", lambda *a, **kw: feat_row)

    client = TestClient(app)
    resp = client.get("/api/highfreq/forecast?symbol=BTCUSDT&horizon=1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    # Post-predict status refresh guarantees V2 & probability_calibrated=True!
    assert body["calibrated"] is True
    assert body["statistically_eligible"] is True
    assert body["probability_calibrated"] is True
    assert body["model"]["model_id"] == "mdl_v2"
    assert body["conformal_90"]["probability_scale"] == "calibrated"
    assert body["conformal_95"]["probability_scale"] == "calibrated"


# ───────── 4. NC-007 Bundle-Aware Rollback CLI (tools/rollback_model.py) ─────────


def test_rollback_model_cli_lists_rolls_back_and_blocks_legacy_clobber(tmp_path, capsys):
    from app.highfreq.feature_pipeline import FEATURE_COLUMNS
    from app.highfreq.model_manifest import (
        resolve_active_bundle,
        stage_and_promote_bundle,
    )
    from tools.rollback_model import main as rollback_main

    weights_dir = tmp_path / "weights" / "highfreq"
    weights_dir.mkdir(parents=True)
    weights_path = weights_dir / "btcusdt_1m.cbm"

    cbm1, m1 = _make_dummy_cbm_and_metrics(tmp_path, tag="v1", dir_acc_ci_low=0.53)
    cbm2, m2 = _make_dummy_cbm_and_metrics(tmp_path, tag="v2", dir_acc_ci_low=0.56)

    p1 = stage_and_promote_bundle(
        weights_path,
        weights_src=cbm1,
        calibrator_src=None,
        metrics_dict=m1,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"seed": 1},
    )
    p2 = stage_and_promote_bundle(
        weights_path,
        weights_src=cbm2,
        calibrator_src=None,
        metrics_dict=m2,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"seed": 2},
    )
    assert resolve_active_bundle(weights_path).manifest.model_id == p2.manifest.model_id

    # --list displays both immutable bundles with active marker on p2
    rc_list = rollback_main([
        "--symbol", "BTCUSDT", "--root", str(tmp_path), "--list",
    ])
    assert rc_list == 0
    list_out = capsys.readouterr().out
    assert p1.manifest.model_id in list_out
    assert p2.manifest.model_id in list_out
    assert "*" in list_out

    # Legacy --ts MUST fail closed when .active.json pointer exists!
    rc_legacy_block = rollback_main([
        "--symbol", "BTCUSDT", "--root", str(tmp_path),
        "--ts", "20260503T100000Z", "--yes",
    ])
    assert rc_legacy_block == 2
    assert resolve_active_bundle(weights_path).manifest.model_id == p2.manifest.model_id

    # Atomic bundle rollback to p1 succeeds
    rc_rb = rollback_main([
        "--symbol", "BTCUSDT", "--root", str(tmp_path),
        "--model-id", p1.manifest.model_id, "--yes",
    ])
    assert rc_rb == 0
    assert resolve_active_bundle(weights_path).manifest.model_id == p1.manifest.model_id

    # Corrupt p2 bundle and verify rollback rejects it fail-closed (keeping p1 active)
    p2.validated.weights_path.write_bytes(b"corrupted-bytes")
    rc_corrupt = rollback_main([
        "--symbol", "BTCUSDT", "--root", str(tmp_path),
        "--model-id", p2.manifest.model_id, "--yes",
    ])
    assert rc_corrupt == 2
    assert resolve_active_bundle(weights_path).manifest.model_id == p1.manifest.model_id


# ─────── 5. Research & Ops Tooling (regression_eval, futures_basis_eval, drift_check) ───────


def test_regression_eval_uses_bar_minutes_causal_features_and_label_end_purging():
    from app.highfreq.feature_pipeline import aggregate_to_minute
    from tools.regression_eval import prepare_regression_dataset

    # Build 5-minute bars (50 bars = 250 minutes) with a neutral bar in the middle
    df_secs = _make_clean_seconds(n_minutes=250, seed=33, signal_strength=0.002)
    minute_df = aggregate_to_minute(df_secs, bar_minutes=5)
    assert len(minute_df) >= 45

    # Make bar 20 neutral by matching bar 21 microprice_close
    X_orig, y_orig, meta_orig = prepare_regression_dataset(
        df_secs, bar_minutes=5, neutral_band_bps=2.0,
    )
    # Must actually produce targets for 5-minute bars! (Old bug passed default bar_minutes=1 → 0 rows!)
    assert len(X_orig) >= 20
    assert "label_end" in meta_orig.columns
    expected_le = (
        pd.to_datetime(meta_orig["minute"], utc=True) + pd.Timedelta(minutes=10)
    )
    assert (pd.to_datetime(meta_orig["label_end"], utc=True) == expected_le).all()

    # Prefix invariance: perturbing tail seconds AFTER bar 30 must NOT alter earlier features!
    df_pert = df_secs.copy()
    cutoff_ts = pd.to_datetime(minute_df["minute"].iloc[30], utc=True)
    tail_mask = pd.to_datetime(df_pert["ts"], utc=True) >= cutoff_ts
    df_pert.loc[tail_mask, "microprice"] = df_pert.loc[tail_mask, "microprice"] * 1.25
    df_pert.loc[tail_mask, "ofi"] = df_pert.loc[tail_mask, "ofi"] * -3.0

    X_pert, _y_pert, meta_pert = prepare_regression_dataset(
        df_pert, bar_minutes=5, neutral_band_bps=2.0,
    )
    prefix_cut = pd.to_datetime(minute_df["minute"].iloc[25], utc=True)
    m_o = pd.to_datetime(meta_orig["minute"], utc=True) < prefix_cut
    m_p = pd.to_datetime(meta_pert["minute"], utc=True) < prefix_cut
    assert list(meta_orig.loc[m_o, "minute"]) == list(meta_pert.loc[m_p, "minute"])
    np.testing.assert_allclose(
        X_orig.loc[m_o].to_numpy(dtype=float),
        X_pert.loc[m_p].to_numpy(dtype=float),
        atol=1e-12,
        rtol=0.0,
    )


def test_futures_basis_eval_delegates_to_hardened_v3_semantics():
    from app.highfreq.feature_pipeline import aggregate_to_minute
    from app.highfreq.feature_pipeline_microstructure_v3 import (
        build_futures_basis_block,
    )
    from tools.futures_basis_eval import build_futures_basis_features

    # Multi-symbol unsorted spot + single-minute futures gap + bad zero mark_price second
    spot_btc = _make_clean_seconds(n_minutes=8, symbol="BTCUSDT", seed=5)
    spot_eth = _make_clean_seconds(n_minutes=8, symbol="ETHUSDT", seed=6)
    spot_secs = pd.concat([spot_btc, spot_eth], ignore_index=True)
    spot_min = aggregate_to_minute(spot_secs, bar_minutes=1)
    # Reverse order to verify unsorted spot handling
    spot_min_unsorted = spot_min.iloc[::-1].reset_index(drop=True)

    fut_secs = spot_secs.copy()
    fut_secs["microprice"] = fut_secs["microprice"] * 1.0005  # +5 bps basis
    fut_secs["mark_price"] = fut_secs["microprice"] * 1.0001
    fut_secs["funding_rate"] = 0.0001
    # Inject bad zero mark_price on some seconds and drop minute 3 for BTCUSDT (single futures gap)
    fut_secs.loc[0:5, "mark_price"] = 0.0
    m3_start = pd.Timestamp("2026-12-10T00:03:00+00:00")
    m3_end = pd.Timestamp("2026-12-10T00:04:00+00:00")
    drop_mask = (fut_secs["symbol"] == "BTCUSDT") & (fut_secs["ts"] >= m3_start) & (fut_secs["ts"] < m3_end)
    fut_secs = fut_secs.loc[~drop_mask].reset_index(drop=True)

    got = build_futures_basis_features(spot_min_unsorted, fut_secs, bar_minutes=1)
    ref = build_futures_basis_block(spot_min_unsorted, fut_secs, bar_minutes=1)
    pd.testing.assert_frame_equal(got, ref, check_exact=False, atol=1e-12, rtol=0.0)


def test_drift_check_fetch_metrics_resolves_active_nc007_bundle_first(tmp_path):
    from app.highfreq.feature_pipeline import FEATURE_COLUMNS
    from app.highfreq.model_manifest import stage_and_promote_bundle
    from tools.drift_check import _fetch_metrics_json

    weights_dir = tmp_path / "weights" / "highfreq"
    weights_dir.mkdir(parents=True)
    weights_path = weights_dir / "btcusdt_1m.cbm"

    # Legacy flat metrics file with STALE feature_set & cutoff
    legacy_metrics = weights_dir / "btcusdt_1m_metrics.json"
    legacy_metrics.write_text(json.dumps({
        "feature_set": "microstructure",
        "holdout_cutoff_iso": "2026-01-01T00:00:00+00:00",
    }), encoding="utf-8")

    # Without active pointer → falls back to legacy flat metrics
    m_legacy = _fetch_metrics_json(weights_dir, "BTCUSDT")
    assert m_legacy["holdout_cutoff_iso"] == "2026-01-01T00:00:00+00:00"

    # Promote NC-007 bundle with newer feature_set & cutoff
    cbm, m_new = _make_dummy_cbm_and_metrics(
        tmp_path,
        tag="bundle1",
        feature_set="microstructure_v2",
        holdout_cutoff_iso="2026-12-22T00:00:00+00:00",
    )
    stage_and_promote_bundle(
        weights_path,
        weights_src=cbm,
        calibrator_src=None,
        metrics_dict=m_new,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure_v2",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"seed": 9},
    )

    # With active pointer → MUST read verified bundle's metrics, ignoring stale flat file!
    m_active = _fetch_metrics_json(weights_dir, "BTCUSDT")
    assert m_active["feature_set"] == "microstructure_v2"
    assert m_active["holdout_cutoff_iso"] == "2026-12-22T00:00:00+00:00"


# ───────────── 6. Pass-2 Adversarial Hardening Regressions (NC-013) ─────────────


def test_conformal_out_of_range_prob_and_legacy_cold_start_sync(tmp_path):
    """Covers Pass-1 Blockers #1 and #2: out-of-range prob_up rejection and
    cold-start / hot-reload legacy flat-file calibrator synchronization."""
    from catboost import CatBoostClassifier
    from app.highfreq.calibration import fit_platt_calibrator, save_calibrator
    from app.highfreq.feature_pipeline import FEATURE_COLUMNS
    from app.highfreq.predictor import LivePredictor

    # Train tiny real CatBoost model + Platt calibrator
    rng = np.random.default_rng(11)
    X = rng.normal(size=(40, len(FEATURE_COLUMNS)))
    y = (X[:, 0] > 0).astype(int)
    clf = CatBoostClassifier(
        iterations=5, depth=2, verbose=False, allow_writing_files=False, random_seed=1,
    )
    clf.fit(X, y)

    w_path = tmp_path / "btcusdt_1m.cbm"
    clf.save_model(str(w_path))
    cal_path = tmp_path / "btcusdt_1m_calibrator.pkl"
    cal = fit_platt_calibrator(clf.predict_proba(X)[:, 1], y)
    save_calibrator(cal, cal_path)

    m_path = tmp_path / "btcusdt_1m_metrics.json"
    # Case A: legacy raw metrics + calibrator on disk → cold conformal_quantile MUST return None!
    m_path.write_text(json.dumps({
        "conformal_q_alpha_0_10": 0.15,
        "conformal_probability_scale": "raw",
    }), encoding="utf-8")
    p_cold_mismatch = LivePredictor(weights_path=w_path, metrics_path=m_path)
    assert p_cold_mismatch.conformal_probability_scale() is None
    assert p_cold_mismatch.conformal_quantile(alpha=0.10) is None

    # Case B: calibrated metrics + calibrator on disk → cold conformal_quantile MUST work immediately!
    m_path.write_text(json.dumps({
        "conformal_q_alpha_0_10": 0.15,
        "conformal_q_alpha_0_05": 0.22,
        "conformal_probability_scale": "calibrated",
        "dir_acc_ci_low": 0.55,
    }), encoding="utf-8")
    p_cold_ok = LivePredictor(weights_path=w_path, metrics_path=m_path)
    assert p_cold_ok.conformal_probability_scale() == "calibrated"
    assert p_cold_ok.conformal_quantile(alpha=0.10) == pytest.approx(0.15)
    # Out-of-range probabilities MUST return None (never inverted [low > high] intervals!)
    assert p_cold_ok.conformal_interval(-0.1, alpha=0.10) is None
    assert p_cold_ok.conformal_interval(1.5, alpha=0.10) is None
    assert p_cold_ok.conformal_interval(0.0, alpha=0.10) == pytest.approx((0.0, 0.15))
    assert p_cold_ok.conformal_interval(1.0, alpha=0.10) == pytest.approx((0.85, 1.0))

    # Atomic snapshot helper returns consistent prob_up, status, scale, q_10, q_05
    row = pd.Series(0.0, index=FEATURE_COLUMNS)
    prob, st, scale, q10, q05 = p_cold_ok.predict_with_snapshot(row)
    assert prob is not None and 0.0 <= prob <= 1.0
    assert st.has_model is True
    assert st.probability_calibrated is True
    assert scale == "calibrated"
    assert q10 == pytest.approx(0.15)
    assert q05 == pytest.approx(0.22)


def test_web_predict_for_horizon_refreshes_status_post_predict(monkeypatch):
    """Covers Pass-1 Blocker #3A: _predict_for_horizon refreshes status_dict after predict()."""
    from app.highfreq import web as hf_web
    from app.highfreq.feature_pipeline import FEATURE_COLUMNS
    from app.highfreq.predictor import PredictorStatus

    class _ReloadingPred:
        def __init__(self):
            self.v = 1

        def status(self):
            return PredictorStatus(
                has_model=True,
                model_path="/tmp/btcusdt_1m.cbm",
                model_age_seconds=1.0,
                is_calibrated=(self.v == 2),
                dir_acc_mean=0.55,
                dir_acc_ci_low=0.53,
                dir_acc_p_value=0.01,
                metrics_age_seconds=1.0,
                n_features_expected=len(FEATURE_COLUMNS),
                model_id=f"mdl_v{self.v}",
                probability_calibrated=(self.v == 2),
                statistically_eligible=(self.v == 2),
            )

        def feature_set(self):
            return "microstructure"

        def bar_minutes(self):
            return 1

        def predict(self, row):
            self.v = 2
            return 0.61

    pred = _ReloadingPred()
    monkeypatch.setattr("app.highfreq.predictor.get_predictor", lambda *a, **kw: pred)
    feat_row = pd.Series(0.0, index=FEATURE_COLUMNS)
    monkeypatch.setattr(hf_web, "build_latest_feature_row", lambda *a, **kw: feat_row)

    prob, st_dict = hf_web._predict_for_horizon(
        "BTCUSDT", 1, MagicMock(), df_seconds=_make_clean_seconds(n_minutes=3),
    )
    assert prob == pytest.approx(0.61)
    assert st_dict["model_id"] == "mdl_v2"
    assert st_dict["probability_calibrated"] is True


def test_thesis_report_hardening_file_input_prevalidate_injection_and_malformed_types(tmp_path):
    """Covers Pass-1 Blocker #4 (4a, 4b, 4c)."""
    from app.highfreq.thesis_protocol_runner import (
        ThesisProtocolConfig,
        run_thesis_protocol,
    )
    from app.highfreq.thesis_report import (
        ThesisReportError,
        _safe_float,
        _safe_int,
        escape_latex,
        render_thesis_bundle,
        render_thesis_latex,
        render_thesis_markdown,
    )

    # 4c: np.bool_ and OverflowError guards
    assert _safe_float(np.bool_(True)) is None
    assert _safe_int(np.bool_(True)) is None
    assert _safe_int(float("inf")) is None
    assert _safe_float(10**400) is None

    # 4b: LaTeX injection & control char sanitization
    mal_summary = {
        "provenance": {
            "experiment_id": "exp_1}\n\\write18{pwn}%",
            "manifest_sha256": None,
            "dataset_sha256": None,
            "oos_predictions_sha256": None,
            "git_commit": "abc123",
            "source_semantics": "live",
            "symbols": ["BTCUSDT"],
            "venue": "spot",
            "feature_set": "microstructure",
            "bar_minutes": 1,
        },
        "outcome": {"outcome": "negative", "honest_verdict": "No edge.\nLine2"},
        "gates": {
            "G1": {"status": "PASS|bad\n", "evidence": ["not_a_dict"], "limitations": "str_not_list"},
        },
        "predictive_table": [
            {"variant": "bad\n\\inject{1}|pipe", "ci_low": float("nan"), "ci_high": float("nan")},
        ],
        "economic_table": [],
        "limitations": ["Lim with\nnewline"],
    }
    tex = render_thesis_latex(mal_summary)
    assert r"\write18" not in tex
    assert r"\inject{1}" not in tex
    assert "bad\n" not in tex
    assert r"\label{tab:gates_exp_1_write18_pwn}" in tex
    assert "\n" not in escape_latex("line1\nline2\r\t\x00")

    md = render_thesis_markdown(mal_summary)
    assert r"PASS\|bad" in md
    assert r"bad \inject{1}\|pipe" in md

    # 4a: file-path manifest input cannot bypass immutable root guard & pre-validation avoids partial writes
    df = _make_clean_seconds(n_minutes=220, seed=55, signal_strength=0.002)
    cfg = ThesisProtocolConfig(
        symbol="BTCUSDT",
        initial_train_minutes=100,
        test_fold_minutes=30,
        step_minutes=30,
        min_train_samples=40,
        holdout_fraction=0.0,
        n_bootstrap_resamples=30,
    )
    res = run_thesis_protocol(
        df,
        experiments_root=tmp_path / "experiments",
        config=cfg,
        now=datetime(2026, 12, 24, 6, 5, tzinfo=timezone.utc),
    )
    exp_dir = res.manifest_path.parent

    # Passing experiment_manifest.json with output_dir=exp_dir MUST fail closed!
    with pytest.raises(ThesisReportError):
        render_thesis_bundle(res.manifest_path, output_dir=exp_dir)

    # Passing experiment_manifest.json with output_dir=None safely targets exp_dir/report
    ok_bundle = render_thesis_bundle(res.manifest_path)
    assert ok_bundle.output_dir == exp_dir / "report"

    # Pre-validation: symlink on file #3 (thesis_tables.tex) fails BEFORE writing files #1 or #2!
    out_partial = tmp_path / "out_preval"
    out_partial.mkdir()
    decoy = tmp_path / "decoy.tex"
    decoy.write_text("x", encoding="utf-8")
    os.symlink(decoy, out_partial / "thesis_tables.tex")
    with pytest.raises(ThesisReportError):
        render_thesis_bundle(exp_dir, output_dir=out_partial)
    assert not (out_partial / "thesis_summary.json").exists()
    assert not (out_partial / "thesis_report.md").exists()


def test_rollback_drift_regression_and_cli_adversarial_edge_cases(tmp_path, capsys, monkeypatch):
    """Covers Pass-1 Blocker #5 + Medium #6, #7, #8."""
    from app.highfreq.feature_pipeline import FEATURE_COLUMNS
    from app.highfreq.model_manifest import active_pointer_path_for, stage_and_promote_bundle
    from tools.drift_check import _fetch_metrics_json, main as drift_main
    from tools.regression_eval import evaluate_one_regression, prepare_regression_dataset
    from tools.rollback_model import main as rollback_main
    from tools.run_thesis_protocol import main as proto_cli_main

    # #5: rollback_model rejects path traversal, bar_minutes <= 0, contradictory flags, and prints real ci_low
    assert rollback_main(["--symbol", "../../etc/passwd", "--root", str(tmp_path), "--list"]) == 2
    assert rollback_main(["--symbol", "BTCUSDT", "--bar-minutes", "0", "--root", str(tmp_path), "--list"]) == 2
    assert rollback_main([
        "--symbol", "BTCUSDT", "--root", str(tmp_path), "--mode", "legacy", "--model-id", "mdl_abc",
    ]) == 2
    assert rollback_main([
        "--symbol", "BTCUSDT", "--root", str(tmp_path), "--mode", "bundle", "--ts", "20260503T100000Z",
    ]) == 2

    weights_dir = tmp_path / "weights" / "highfreq"
    weights_dir.mkdir(parents=True)
    weights_path = weights_dir / "btcusdt_1m.cbm"
    cbm, metrics = _make_dummy_cbm_and_metrics(tmp_path, tag="ci", dir_acc_ci_low=0.5678)
    stage_and_promote_bundle(
        weights_path,
        weights_src=cbm,
        calibrator_src=None,
        metrics_dict=metrics,
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        feature_set="microstructure",
        feature_columns=list(FEATURE_COLUMNS),
        config_dict={"seed": 77},
    )
    capsys.readouterr()
    assert rollback_main(["--symbol", "BTCUSDT", "--root", str(tmp_path), "--list"]) == 0
    assert "ci_low=0.5678" in capsys.readouterr().out

    # #6: drift_check fails closed on corrupt active pointer & ignores non-dict legacy JSON
    bad_dir = tmp_path / "bad_drift" / "weights" / "highfreq"
    bad_dir.mkdir(parents=True)
    (bad_dir / "ethusdt_1m_metrics.json").write_text("[1, 2, 3]", encoding="utf-8")
    assert _fetch_metrics_json(bad_dir, "ETHUSDT") is None

    ptr = active_pointer_path_for(weights_path)
    ptr.write_text("{corrupt json", encoding="utf-8")
    monkeypatch.setenv("DATABASE_URL", "postgresql://unused/test")
    assert drift_main(["--symbol", "BTCUSDT", "--root", str(tmp_path), "--no-telegram"]) == 2

    # #7: regression_eval validates positive params and isolates symbol
    df_btc = _make_clean_seconds(n_minutes=30, symbol="BTCUSDT", seed=3)
    df_eth = _make_clean_seconds(n_minutes=30, symbol="ETHUSDT", seed=4)
    with pytest.raises(ValueError):
        prepare_regression_dataset(df_btc, bar_minutes=0)
    with pytest.raises(ValueError):
        evaluate_one_regression(
            df_btc, symbol="BTCUSDT", bar_minutes=1,
            initial_train_bars=10, test_fold_bars=5, step_bars=0,
        )
    row_iso = evaluate_one_regression(
        pd.concat([df_btc, df_eth], ignore_index=True),
        symbol="BTCUSDT", bar_minutes=1,
        initial_train_bars=25, test_fold_bars=10, step_bars=10,
    )
    assert row_iso.n_seconds_loaded == len(df_btc)

    # #8: run_thesis_protocol returns exit code 2 + valid JSON on invalid --log-level & empty --block-lengths
    pq_dummy = tmp_path / "dummy.parquet"
    df_btc.to_parquet(pq_dummy, index=False)
    capsys.readouterr()
    rc_ll = proto_cli_main(["--input", str(pq_dummy), "--log-level", "INVALID", "--json"])
    assert rc_ll == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False

    rc_bl = proto_cli_main(["--input", str(pq_dummy), "--block-lengths", "1,,5", "--json"])
    assert rc_bl == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False
