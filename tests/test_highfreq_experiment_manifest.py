"""TDD regression suite for NC-012 — Immutable Thesis Experiment Manifest &
Offline G1–G5 Reproducible Protocol Runner.

Verifies:
1. Cryptographic integrity of `ExperimentManifest`:
   - Deterministic content-addressed `experiment_id` (`exp_<16hex>`) and
     `oos_predictions_sha256`
   - Strict RFC-7159 JSON (`allow_nan=False`, rejects `NaN`/`Infinity` and
     duplicate JSON keys)
   - Fail-closed validation (`ExperimentManifestError`) on tampering, trailing
     newline in SHA-256 (`\\A...\\Z`), symlinked files or ancestor directories,
     feature schema drift, `experiment_id` mismatch, missing/tampered
     `oos_predictions.parquet`, and conflicting overwrite attempts
   - `capture_git_provenance` accurately captures commit hash & clean/dirty diff
2. Anti-cherry-picking retention:
   - `list_experiment_manifests` preserves and surfaces ALL outcomes
     (`positive`, `negative`, `inconclusive`, `failed`) with zero filtering
3. End-to-end offline `run_thesis_protocol` (Gates G1–G5):
   - Clean predictive signal dataset -> G1–G5 execute deterministically,
     writing a verified immutable manifest + `oos_predictions.parquet`
   - Pure-noise dataset -> produces honest `negative` / `inconclusive`
     outcome retained on disk (`negative_results_retained=True`)
   - G1-corrupt dataset (75s outage + trade-only zero-book) -> G1 `FAIL`,
     `outcome="failed"`, still persisted & validated with exact rejection reasons
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.highfreq.feature_pipeline import FEATURE_COLUMNS


def _make_synthetic_seconds(
    n_minutes: int = 240,
    *,
    symbol: str = "BTCUSDT",
    seed: int = 42,
    signal_strength: float = 0.08,
) -> pd.DataFrame:
    """Deterministic 1-second synthetic order-flow dataset for G1–G5 tests."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2026-05-01T00:00:00Z")
    n_sec = n_minutes * 60
    ts = pd.date_range(t0, periods=n_sec, freq="1s", tz="UTC")
    ofi_min = rng.normal(0.0, 1.0, size=n_minutes)
    step = signal_strength * ofi_min[:-1] + rng.normal(0.0, 0.015, size=n_minutes - 1)
    prices_min = 100.0 + np.cumsum(np.r_[0.0, step])
    prices_min = np.maximum(prices_min, 10.0)
    micro = np.repeat(prices_min, 60) + rng.normal(0.0, 1e-4, size=n_sec)
    return pd.DataFrame({
        "ts": ts,
        "received_at": ts + pd.Timedelta(milliseconds=80),
        "symbol": symbol,
        "ofi": np.repeat(ofi_min, 60),
        "microprice": micro,
        "depth_imb": rng.uniform(-0.2, 0.2, size=n_sec),
        "spread_bps": np.full(n_sec, 1.0),
        "trade_imb": rng.normal(0.0, 0.01, size=n_sec),
        "n_updates": np.full(n_sec, 6, dtype=np.int64),
        "local_recv_ms": np.full(n_sec, 5.0),
    })


# ────────────────────────────────────────────────────────────────────────────
# 1. ExperimentManifest cryptographic integrity, symlinks & fail-closed validation
# ────────────────────────────────────────────────────────────────────────────


def test_experiment_manifest_roundtrip_idempotency_and_fail_closed_validation(tmp_path):
    from app.highfreq.experiment_manifest import (
        EXPERIMENT_MANIFEST_SCHEMA_VERSION,
        ExperimentManifestError,
        build_experiment_manifest,
        compute_oos_predictions_sha256,
        list_experiment_manifests,
        validate_experiment_manifest,
        write_experiment_manifest,
    )

    oos_df = pd.DataFrame({
        "minute": pd.date_range("2026-05-01T03:00:00Z", periods=10, freq="1min", tz="UTC"),
        "symbol": ["BTCUSDT"] * 10,
        "y_true": [1, 0, 1, 1, 0, 0, 1, 0, 1, 1],
        "proba_up": [0.7, 0.3, 0.65, 0.6, 0.4, 0.35, 0.72, 0.45, 0.68, 0.75],
    })
    oos_sha = compute_oos_predictions_sha256(oos_df)
    assert len(oos_sha) == 64
    assert compute_oos_predictions_sha256(oos_df.iloc[::-1].reset_index(drop=True)) == oos_sha

    fixed_now = datetime(2026, 5, 2, 0, 0, 0, tzinfo=timezone.utc)
    m = build_experiment_manifest(
        git_commit="a" * 40,
        dirty_diff_sha256=None,
        symbols=["BTCUSDT"],
        venue="spot",
        data_start_iso="2026-05-01T00:00:00+00:00",
        data_end_iso="2026-05-01T03:59:59+00:00",
        dataset_sha256="b" * 64,
        raw_segment_ids=["seg_001"],
        source_semantics="live_orderbook_ofi_1s.v1",
        quality_policy={"min_coverage_ratio": 0.99},
        quality_admitted=True,
        quality_rejection_reasons=[],
        feature_set="microstructure",
        bar_minutes=1,
        feature_columns=list(FEATURE_COLUMNS),
        label_spec={"bar_minutes": 1, "horizon": 1, "neutral_band_bps": 2.0},
        split_spec={"embargo_bars": 1, "holdout_cutoff_iso": "2026-05-01T03:00:00+00:00"},
        random_seed=42,
        hyperparams={"depth": 3, "iterations": 20},
        model_id="btcusdt_1m_0123456789abcdef",
        weights_sha256="c" * 64,
        calibrator_sha256=None,
        model_manifest_sha256="d" * 64,
        oos_predictions_sha256=oos_sha,
        simulator_config_sha256="e" * 64,
        fee_policy_id="binance_spot_standard_bnb",
        fee_policy_version="2026-12-23.v1",
        predictive_summary={"dir_acc": 0.62},
        economic_summary={"realistic_taker": {"net_pnl_usd": -1.25}},
        gate_statuses={"G1": {"status": "PASS"}},
        outcome="negative",
        created_at=fixed_now,
    )
    assert m.manifest_version == EXPERIMENT_MANIFEST_SCHEMA_VERSION
    assert m.experiment_id.startswith("exp_") and len(m.experiment_id) == 20
    assert m.negative_results_retained is True

    exp_root = tmp_path / "experiments"
    out_file = write_experiment_manifest(exp_root, m, oos_predictions_df=oos_df)
    assert out_file.is_file()

    # Idempotent identical write succeeds
    out_file2 = write_experiment_manifest(exp_root, m, oos_predictions_df=oos_df)
    assert out_file2 == out_file

    # Round-trip validation passes
    validated = validate_experiment_manifest(out_file.parent)
    assert validated.experiment_id == m.experiment_id
    assert validated.outcome == "negative"

    # Lister retains negative results (never drops them!)
    listed = list_experiment_manifests(exp_root)
    assert len(listed) == 1
    assert listed[0]["experiment_id"] == m.experiment_id
    assert listed[0]["outcome"] == "negative"
    assert listed[0]["valid"] is True

    # Adversarial checks on manifest integrity:
    orig_text = out_file.read_text(encoding="utf-8")

    # 1. Tampered outcome breaks manifest_sha256 / experiment_id check
    tampered = json.loads(orig_text)
    tampered["outcome"] = "positive"
    out_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ExperimentManifestError, match="experiment_id|mismatch|checksum"):
        validate_experiment_manifest(out_file)

    # 2. Trailing newline in sha256 rejected (\Z not $)
    nl_bad = json.loads(orig_text)
    nl_bad["dataset_sha256"] = "b" * 64 + "\n"
    out_file.write_text(json.dumps(nl_bad), encoding="utf-8")
    with pytest.raises(ExperimentManifestError, match="sha256"):
        validate_experiment_manifest(out_file)

    # 3. Non-RFC-7159 NaN rejected
    out_file.write_text(orig_text.rstrip()[:-1] + ', "bad": NaN}', encoding="utf-8")
    with pytest.raises(ExperimentManifestError, match="JSON|finite|NaN"):
        validate_experiment_manifest(out_file)

    # 4. Duplicate JSON key rejected
    out_file.write_text(
        '{"manifest_version": "2026-12-24.v1", "manifest_version": "2026-12-24.v1"}',
        encoding="utf-8",
    )
    with pytest.raises(ExperimentManifestError, match="duplicate"):
        validate_experiment_manifest(out_file)

    # Restore valid manifest, then tamper OOS predictions parquet!
    out_file.write_text(orig_text, encoding="utf-8")
    assert validate_experiment_manifest(out_file).experiment_id == m.experiment_id

    oos_pq = out_file.parent / "oos_predictions.parquet"
    assert oos_pq.is_file()
    tampered_oos = oos_df.copy()
    tampered_oos.loc[0, "proba_up"] = 0.9999
    tampered_oos.to_parquet(oos_pq, index=False)
    with pytest.raises(ExperimentManifestError, match="oos_predictions_sha256|mismatch"):
        validate_experiment_manifest(out_file)
    oos_df.to_parquet(oos_pq, index=False)

    # 5. Symlinked ancestor directory rejected on both read and write
    sym_root = tmp_path / "sym_exp"
    os.symlink(exp_root, sym_root)
    with pytest.raises(ExperimentManifestError, match="symlink"):
        validate_experiment_manifest(sym_root / m.experiment_id)
    with pytest.raises(ExperimentManifestError, match="symlink"):
        write_experiment_manifest(sym_root, m, oos_predictions_df=oos_df)


def test_capture_git_provenance_on_clean_worktree():
    from app.highfreq.experiment_manifest import capture_git_provenance

    repo_root = Path(__file__).resolve().parents[1]
    commit, dirty_sha = capture_git_provenance(repo_root)
    assert len(commit) == 40
    assert all(ch in "0123456789abcdef" for ch in commit)
    assert dirty_sha is None or len(dirty_sha) == 64


# ────────────────────────────────────────────────────────────────────────────
# 2. End-to-end offline G1–G5 Thesis Protocol Runner
# ────────────────────────────────────────────────────────────────────────────


def test_thesis_protocol_runner_clean_signal_executes_g1_to_g5_and_reproduces(tmp_path):
    from app.highfreq.experiment_manifest import validate_experiment_manifest
    from app.highfreq.thesis_protocol_runner import (
        ThesisProtocolConfig,
        run_thesis_protocol,
    )

    df_secs = _make_synthetic_seconds(n_minutes=200, seed=7, signal_strength=0.12)
    fixed_now = datetime(2026, 5, 2, 12, 0, 0, tzinfo=timezone.utc)
    cfg = ThesisProtocolConfig(
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        neutral_band_bps=0.5,
        initial_train_minutes=100,
        test_fold_minutes=30,
        step_minutes=30,
        min_train_samples=60,
        embargo_bars=1,
        holdout_fraction=0.2,
        n_bootstrap_resamples=100,
        block_lengths=(1, 5),
        random_seed=7,
    )
    exp_dir = tmp_path / "exp_clean"
    res1 = run_thesis_protocol(
        df_secs,
        experiments_root=exp_dir,
        config=cfg,
        git_commit="1" * 40,
        dirty_diff_sha256=None,
        now=fixed_now,
    )
    assert res1.manifest_path.is_file()
    m1 = validate_experiment_manifest(res1.manifest_path)
    assert m1.quality_admitted is True
    for gate in ("G1", "G2", "G3", "G4", "G5"):
        assert gate in m1.gate_statuses
    assert m1.gate_statuses["G1"]["status"] == "PASS"
    assert m1.gate_statuses["G2"]["status"] == "PASS"
    assert m1.gate_statuses["G5"]["status"] == "PASS"
    assert m1.oos_predictions_sha256 is not None and len(m1.oos_predictions_sha256) == 64
    assert set(m1.economic_summary["scenarios"].keys()) == {
        "frictionless_reference",
        "realistic_taker",
        "conservative_maker",
    }

    # Determinism check: second run on identical inputs produces identical experiment_id!
    res2 = run_thesis_protocol(
        df_secs,
        experiments_root=tmp_path / "exp_clean_2",
        config=cfg,
        git_commit="1" * 40,
        dirty_diff_sha256=None,
        now=fixed_now,
    )
    assert res2.manifest.experiment_id == m1.experiment_id
    assert res2.manifest.oos_predictions_sha256 == m1.oos_predictions_sha256


def test_thesis_protocol_runner_retains_negative_noise_and_failed_g1_runs(tmp_path):
    """Negative and failed experiments MUST be persisted and validated with
    negative_results_retained=True (never hidden or discarded)."""
    from app.highfreq.experiment_manifest import (
        list_experiment_manifests,
        validate_experiment_manifest,
    )
    from app.highfreq.thesis_protocol_runner import (
        ThesisProtocolConfig,
        run_thesis_protocol,
    )

    exp_dir = tmp_path / "exp_all"
    cfg = ThesisProtocolConfig(
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        neutral_band_bps=0.5,
        initial_train_minutes=100,
        test_fold_minutes=30,
        step_minutes=30,
        min_train_samples=60,
        embargo_bars=1,
        holdout_fraction=0.2,
        n_bootstrap_resamples=100,
        block_lengths=(1, 5),
        random_seed=99,
    )

    # 1. Pure noise dataset (signal_strength=0.0) -> honest negative/inconclusive retained!
    df_noise = _make_synthetic_seconds(n_minutes=280, seed=99, signal_strength=0.0)
    res_noise = run_thesis_protocol(
        df_noise,
        experiments_root=exp_dir,
        config=cfg,
        git_commit="2" * 40,
        dirty_diff_sha256=None,
        now=datetime(2026, 5, 2, 13, 0, 0, tzinfo=timezone.utc),
    )
    m_noise = validate_experiment_manifest(res_noise.manifest_path)
    assert m_noise.outcome in ("negative", "inconclusive")
    assert m_noise.negative_results_retained is True

    # 2. G1-corrupt dataset (75s gap + trade-only zero-book) -> G1 FAIL, outcome="failed" retained!
    df_bad = _make_synthetic_seconds(n_minutes=6, seed=11, signal_strength=0.05)
    df_bad = pd.concat([df_bad.iloc[:60], df_bad.iloc[135:]], ignore_index=True)
    df_bad.loc[5, "microprice"] = 0.0
    df_bad.loc[5, "n_updates"] = 0

    res_fail = run_thesis_protocol(
        df_bad,
        experiments_root=exp_dir,
        config=cfg,
        git_commit="3" * 40,
        dirty_diff_sha256=None,
        now=datetime(2026, 5, 2, 14, 0, 0, tzinfo=timezone.utc),
    )
    m_fail = validate_experiment_manifest(res_fail.manifest_path)
    assert m_fail.quality_admitted is False
    assert m_fail.gate_statuses["G1"]["status"] == "FAIL"
    assert m_fail.outcome == "failed"
    assert len(m_fail.quality_rejection_reasons) >= 1

    # Both runs appear in list_experiment_manifests!
    listed = list_experiment_manifests(exp_dir)
    ids = {r["experiment_id"] for r in listed}
    assert m_noise.experiment_id in ids
    assert m_fail.experiment_id in ids
    assert all(r["valid"] is True for r in listed)


# ────────────────────────────────────────────────────────────────────────────
# 3. Adversarial regression tests for Pass-1 review findings
# ────────────────────────────────────────────────────────────────────────────


def test_nc012_review_manifest_missing_parquet_types_files_git_untracked_and_oos_hash(tmp_path):
    """Covers CRITICAL-1, HIGH-1, HIGH-2, HIGH-3, MEDIUM-1, MEDIUM-2."""
    import subprocess
    from app.highfreq.experiment_manifest import (
        ExperimentManifestError,
        build_experiment_manifest,
        capture_git_provenance,
        compute_oos_predictions_sha256,
        list_experiment_manifests,
        validate_experiment_manifest,
        write_experiment_manifest,
    )

    oos_df = pd.DataFrame({
        "minute": pd.date_range("2026-05-01T03:00:00Z", periods=4, freq="1min", tz="UTC"),
        "symbol": ["BTCUSDT"] * 4,
        "y_true": [1, 0, 1, 0],
        "proba_up": [0.7, 0.3, 0.65, 0.4],
    })
    oos_sha = compute_oos_predictions_sha256(oos_df)

    def _base_kwargs(**overrides):
        kw = dict(
            git_commit="a" * 40,
            dirty_diff_sha256=None,
            symbols=["BTCUSDT"],
            venue="spot",
            data_start_iso="2026-05-01T00:00:00+00:00",
            data_end_iso="2026-05-01T03:59:59+00:00",
            dataset_sha256="b" * 64,
            raw_segment_ids=["seg_1"],
            source_semantics="live_orderbook_ofi_1s.v1",
            quality_policy={"min_coverage_ratio": 0.99},
            quality_admitted=True,
            quality_rejection_reasons=[],
            feature_set="microstructure",
            bar_minutes=1,
            feature_columns=list(FEATURE_COLUMNS),
            label_spec={"bar_minutes": 1, "horizon": 1},
            split_spec={"embargo_bars": 1},
            random_seed=42,
            hyperparams={"C": 1.0},
            model_id="btcusdt_1m_0123456789abcdef",
            weights_sha256="c" * 64,
            calibrator_sha256=None,
            model_manifest_sha256="d" * 64,
            oos_predictions_sha256=oos_sha,
            simulator_config_sha256="e" * 64,
            fee_policy_id="binance_spot_standard_bnb",
            fee_policy_version="2026-12-23.v1",
            predictive_summary={"dir_acc": 0.55},
            economic_summary={"net_pnl_usd": -1.0},
            gate_statuses={"G1": {"status": "PASS"}},
            outcome="negative",
            created_at=datetime(2026, 5, 2, 0, 0, 0, tzinfo=timezone.utc),
        )
        kw.update(overrides)
        return kw

    m = build_experiment_manifest(**_base_kwargs())

    # CRITICAL-1a: write_experiment_manifest refuses oos_predictions_sha256 != None with oos_predictions_df=None
    with pytest.raises(ExperimentManifestError, match="oos_predictions"):
        write_experiment_manifest(tmp_path / "nopq", m, oos_predictions_df=None)

    # CRITICAL-1b: deleting oos_predictions.parquet fails validate_experiment_manifest
    exp_root = tmp_path / "exps"
    m_path = write_experiment_manifest(exp_root, m, oos_predictions_df=oos_df)
    (m_path.parent / "oos_predictions.parquet").unlink()
    with pytest.raises(ExperimentManifestError, match="missing|oos_predictions"):
        validate_experiment_manifest(m_path.parent)
    oos_df.to_parquet(m_path.parent / "oos_predictions.parquet", index=False)

    # MEDIUM-2: renamed directory mismatching experiment_id rejected
    renamed_dir = exp_root / "exp_0000000000000000"
    os.replace(m_path.parent, renamed_dir)
    with pytest.raises(ExperimentManifestError, match="directory|experiment_id"):
        validate_experiment_manifest(renamed_dir)
    os.replace(renamed_dir, m_path.parent)

    # HIGH-1: malformed JSON fields raise ExperimentManifestError (never TypeError) & list survives
    bad_dir = exp_root / "exp_1111111111111111"
    bad_dir.mkdir()
    bad_raw = json.loads(m_path.read_text(encoding="utf-8"))
    bad_raw["hyperparams"] = None
    (bad_dir / "experiment_manifest.json").write_text(json.dumps(bad_raw), encoding="utf-8")
    with pytest.raises(ExperimentManifestError):
        validate_experiment_manifest(bad_dir)
    listed = list_experiment_manifests(exp_root)
    assert any(r["experiment_id"] == "exp_1111111111111111" and r["valid"] is False for r in listed)

    # HIGH-1b: string coercion / control-char / '..' traversal rejected in build_experiment_manifest
    with pytest.raises(ExperimentManifestError):
        build_experiment_manifest(**_base_kwargs(symbols=["BTCUSDT\n"]))
    with pytest.raises(ExperimentManifestError):
        build_experiment_manifest(**_base_kwargs(model_id="bad..id"))
    with pytest.raises(ExperimentManifestError):
        build_experiment_manifest(**_base_kwargs(raw_segment_ids="seg_1"))  # type: ignore[arg-type]
    with pytest.raises(ExperimentManifestError):
        build_experiment_manifest(**_base_kwargs(fee_policy_id="bad\x00policy"))
    with pytest.raises(ExperimentManifestError):
        build_experiment_manifest(**_base_kwargs(data_start_iso=12345))  # type: ignore[arg-type]

    # HIGH-2: regular file at exp_dir or experiments_root raises ExperimentManifestError
    file_root = tmp_path / "root_is_file"
    file_root.write_text("x", encoding="utf-8")
    with pytest.raises(ExperimentManifestError):
        write_experiment_manifest(file_root, m, oos_predictions_df=oos_df)
    with pytest.raises(ExperimentManifestError):
        list_experiment_manifests(file_root)

    file_slot_root = tmp_path / "slot_is_file"
    file_slot_root.mkdir()
    (file_slot_root / m.experiment_id).write_text(m.to_json(), encoding="utf-8")
    with pytest.raises(ExperimentManifestError):
        write_experiment_manifest(file_slot_root, m, oos_predictions_df=oos_df)

    # HIGH-3: capture_git_provenance detects untracked files in a temp git repo
    git_tmp = tmp_path / "temp_repo"
    git_tmp.mkdir()
    subprocess.run(["git", "-C", str(git_tmp), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(git_tmp), "config", "user.email", "t@t.local"], check=True)
    subprocess.run(["git", "-C", str(git_tmp), "config", "user.name", "T"], check=True)
    (git_tmp / "a.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(git_tmp), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(git_tmp), "commit", "-q", "-m", "init"], check=True)
    c_clean, d_clean = capture_git_provenance(git_tmp)
    assert len(c_clean) == 40 and d_clean is None
    (git_tmp / "untracked.py").write_text("x = 1\n", encoding="utf-8")
    c_dirty, d_dirty = capture_git_provenance(git_tmp)
    assert c_dirty == c_clean and d_dirty is not None and len(d_dirty) == 64

    # MEDIUM-1: compute_oos_predictions_sha256 rejects dup cols, separates bool vs str, handles dup rows
    dup_col_df = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(ExperimentManifestError, match="duplicate"):
        compute_oos_predictions_sha256(dup_col_df)
    df_b = pd.DataFrame({"x": pd.Series([True, "a"], dtype=object)})
    df_s = pd.DataFrame({"x": pd.Series(["True", "a"], dtype=object)})
    assert compute_oos_predictions_sha256(df_b) != compute_oos_predictions_sha256(df_s)
    df_tie1 = pd.DataFrame({
        "minute": [pd.Timestamp("2026-05-01T00:00:00Z")] * 2,
        "symbol": ["BTCUSDT"] * 2,
        "proba_up": [0.3, 0.7],
    })
    df_tie2 = df_tie1.iloc[::-1].reset_index(drop=True)
    assert compute_oos_predictions_sha256(df_tie1) == compute_oos_predictions_sha256(df_tie2)


def test_nc012_review_runner_neutral_band_single_class_quotes_holdout_drift_symbols_and_config(tmp_path):
    """Covers CRITICAL-2, CRITICAL-3, CRITICAL-4, CRITICAL-5, HIGH-4, HIGH-5, HIGH-6, MEDIUM-3, MEDIUM-4."""
    from app.highfreq.data_quality import DataQualityPolicy
    from app.highfreq.experiment_manifest import validate_experiment_manifest
    from app.highfreq.thesis_protocol_runner import (
        ThesisProtocolConfig,
        run_thesis_protocol,
    )

    # HIGH-6: ThesisProtocolConfig validation rejects unsupported feature_set,
    # venue/fee mismatch, bools, step < test_fold
    with pytest.raises(ValueError, match="feature_set"):
        ThesisProtocolConfig(feature_set="long_horizon")
    with pytest.raises(ValueError, match="venue|fee_policy_id"):
        ThesisProtocolConfig(venue="spot", fee_policy_id="binance_futures_standard")
    with pytest.raises(ValueError, match="step_minutes|test_fold"):
        ThesisProtocolConfig(test_fold_minutes=30, step_minutes=15)
    with pytest.raises(ValueError, match="bar_minutes"):
        ThesisProtocolConfig(bar_minutes=True)  # type: ignore[arg-type]

    base_cfg = ThesisProtocolConfig(
        symbol="BTCUSDT",
        venue="spot",
        bar_minutes=1,
        horizon=1,
        neutral_band_bps=0.5,
        initial_train_minutes=80,
        test_fold_minutes=20,
        step_minutes=20,
        min_train_samples=50,
        embargo_bars=1,
        holdout_fraction=0.2,
        n_bootstrap_resamples=50,
        block_lengths=(1, 5),
        random_seed=17,
    )

    # CRITICAL-2: huge neutral_band_bps=500.0 filters out all small-return bars (G2 fails cleanly, not 199 bars!)
    df_small = _make_synthetic_seconds(n_minutes=200, seed=17, signal_strength=0.001)
    cfg_wide = ThesisProtocolConfig(**{**base_cfg.__dict__, "neutral_band_bps": 500.0})
    res_wide = run_thesis_protocol(
        df_small, experiments_root=tmp_path / "wide_band", config=cfg_wide,
        git_commit="4" * 40, now=datetime(2026, 5, 2, 1, 0, tzinfo=timezone.utc),
    )
    assert res_wide.manifest.gate_statuses["G2"]["evidence"]["n_labelled_bars"] == 0
    assert res_wide.manifest.outcome == "failed"

    # CRITICAL-3: single-class monotonic drift does NOT crash G4 with KeyError
    rng = np.random.default_rng(5)
    t0 = pd.Timestamp("2026-05-01T00:00:00Z")
    n_sec = 200 * 60
    ts_mono = pd.date_range(t0, periods=n_sec, freq="1s", tz="UTC")
    px_mono = np.repeat(100.0 + np.arange(200) * 0.5, 60) + rng.normal(0.0, 1e-4, size=n_sec)
    df_mono = pd.DataFrame({
        "ts": ts_mono, "received_at": ts_mono + pd.Timedelta(milliseconds=50),
        "symbol": "BTCUSDT", "ofi": rng.normal(0.0, 1.0, size=n_sec),
        "microprice": px_mono, "depth_imb": 0.0, "spread_bps": 1.0,
        "trade_imb": 0.0, "n_updates": 5, "local_recv_ms": 1.0,
    })
    res_mono = run_thesis_protocol(
        df_mono, experiments_root=tmp_path / "mono", config=base_cfg,
        git_commit="5" * 40, now=datetime(2026, 5, 2, 2, 0, tzinfo=timezone.utc),
    )
    validate_experiment_manifest(res_mono.manifest_path)
    assert res_mono.manifest.outcome == "failed"
    assert res_mono.manifest.gate_statuses["G4"]["status"] == "BLOCKED"

    # CRITICAL-4: relaxed G1 admitting a single microprice=0/NaN tick + mixed ISO strings
    # must NEVER fabricate 1e-9 ($97T profit) or crash G4!
    df_qbad = _make_synthetic_seconds(n_minutes=200, seed=7, signal_strength=0.10)
    df_qbad["ts"] = [
        ts.isoformat() if i % 2 == 0 else (ts + pd.Timedelta(milliseconds=120)).isoformat()
        for i, ts in enumerate(df_qbad["ts"])
    ]
    df_qbad.loc[100 * 60, "microprice"] = 0.0
    df_qbad.loc[101 * 60, "microprice"] = float("nan")
    cfg_relaxed = ThesisProtocolConfig(**{
        **base_cfg.__dict__,
        "quality_policy": DataQualityPolicy(
            max_invalid_microprice_ratio=0.01, allow_trade_only_zero_book=True,
        ),
    })
    res_qbad = run_thesis_protocol(
        df_qbad, experiments_root=tmp_path / "qbad", config=cfg_relaxed,
        git_commit="6" * 40, now=datetime(2026, 5, 2, 3, 0, tzinfo=timezone.utc),
    )
    validate_experiment_manifest(res_qbad.manifest_path)
    taker_pnl = res_qbad.manifest.economic_summary["scenarios"]["realistic_taker"]["net_pnl_usd"]
    assert abs(taker_pnl) < 1e6  # NO $97T fake profit!

    # CRITICAL-5: holdout_fraction actually separates dev vs frozen holdout (0.0 != 0.25)
    df_ho = _make_synthetic_seconds(n_minutes=200, seed=7, signal_strength=0.10)
    cfg_ho0 = ThesisProtocolConfig(**{**base_cfg.__dict__, "holdout_fraction": 0.0})
    cfg_ho25 = ThesisProtocolConfig(**{**base_cfg.__dict__, "holdout_fraction": 0.25})
    r0 = run_thesis_protocol(
        df_ho, experiments_root=tmp_path / "ho0", config=cfg_ho0,
        git_commit="7" * 40, now=datetime(2026, 5, 2, 4, 0, tzinfo=timezone.utc),
    )
    r25 = run_thesis_protocol(
        df_ho, experiments_root=tmp_path / "ho25", config=cfg_ho25,
        git_commit="7" * 40, now=datetime(2026, 5, 2, 4, 0, tzinfo=timezone.utc),
    )
    assert r0.manifest.oos_predictions_sha256 != r25.manifest.oos_predictions_sha256
    assert r25.manifest.split_spec["n_holdout_bars"] > 0
    assert r0.manifest.split_spec["n_holdout_bars"] == 0

    # HIGH-4: pure upward drift with zero OFI signal MUST NOT certify G3=PASS / outcome='positive'
    rng_d = np.random.default_rng(123)
    steps_d = 0.25 + rng_d.normal(0.0, 0.15, size=199)
    px_d = np.repeat(100.0 + np.cumsum(np.r_[0.0, steps_d]), 60) + rng_d.normal(0.0, 1e-4, size=200 * 60)
    ts_d = pd.date_range(t0, periods=200 * 60, freq="1s", tz="UTC")
    df_drift = pd.DataFrame({
        "ts": ts_d, "received_at": ts_d + pd.Timedelta(milliseconds=50),
        "symbol": "BTCUSDT", "ofi": rng_d.normal(0.0, 1.0, size=200 * 60),
        "microprice": px_d, "depth_imb": 0.0, "spread_bps": 1.0,
        "trade_imb": 0.0, "n_updates": 5, "local_recv_ms": 1.0,
    })
    res_drift = run_thesis_protocol(
        df_drift, experiments_root=tmp_path / "drift", config=base_cfg,
        git_commit="8" * 40, now=datetime(2026, 5, 2, 5, 0, tzinfo=timezone.utc),
    )
    assert res_drift.manifest.gate_statuses["G3"]["status"] != "PASS"
    assert res_drift.manifest.outcome != "positive"

    # HIGH-5: missing target symbol fails G1 cleanly; mixed-case symbol runs cleanly
    df_eth_only = _make_synthetic_seconds(n_minutes=200, symbol="ETHUSDT", seed=7)
    res_missing = run_thesis_protocol(
        df_eth_only, experiments_root=tmp_path / "missing_sym", config=base_cfg,
        git_commit="9" * 40, now=datetime(2026, 5, 2, 6, 0, tzinfo=timezone.utc),
    )
    assert res_missing.manifest.gate_statuses["G1"]["status"] == "FAIL"
    assert res_missing.manifest.outcome == "failed"

    df_mixed_case = _make_synthetic_seconds(n_minutes=200, symbol="BTCUSDT", seed=7)
    df_mixed_case.loc[:1000, "symbol"] = "btcusdt"
    res_mc = run_thesis_protocol(
        df_mixed_case, experiments_root=tmp_path / "mixed_case", config=base_cfg,
        git_commit="a" * 40, now=datetime(2026, 5, 2, 7, 0, tzinfo=timezone.utc),
    )
    assert res_mc.manifest.gate_statuses["G1"]["status"] == "PASS"
    assert res_mc.manifest.gate_statuses["G2"]["status"] == "PASS"

    # Pass-2 regressions:
    # HIGH-P2-1: n_labelled == 1 with holdout_fraction > 0 fails G2 cleanly (no IndexError)
    t_one = pd.date_range("2026-05-01T00:00:00Z", periods=30 * 60, freq="1s", tz="UTC")
    px_one = np.where(np.arange(30 * 60) < 15 * 60, 100.0, 105.0)
    df_one = pd.DataFrame({
        "ts": t_one, "received_at": t_one + pd.Timedelta(milliseconds=50),
        "symbol": "BTCUSDT", "ofi": 0.1, "microprice": px_one,
        "depth_imb": 0.0, "spread_bps": 1.0, "trade_imb": 0.0, "n_updates": 5,
    })
    cfg_one = ThesisProtocolConfig(**{**base_cfg.__dict__, "neutral_band_bps": 10.0, "holdout_fraction": 0.2})
    res_one = run_thesis_protocol(
        df_one, experiments_root=tmp_path / "one_label", config=cfg_one,
        git_commit="b" * 40, now=datetime(2026, 5, 2, 8, 0, tzinfo=timezone.utc),
    )
    assert res_one.manifest.gate_statuses["G2"]["status"] == "FAIL"
    assert res_one.manifest.outcome == "failed"

    # HIGH-P2-2: canonical spot maker-rebate policy runs G1–G5 cleanly without crashing G5
    cfg_rebate = ThesisProtocolConfig(**{**base_cfg.__dict__, "fee_policy_id": "binance_spot_mm_rebate"})
    res_rebate = run_thesis_protocol(
        df_ho, experiments_root=tmp_path / "rebate_run", config=cfg_rebate,
        git_commit="c" * 40, now=datetime(2026, 5, 2, 9, 0, tzinfo=timezone.utc),
    )
    validate_experiment_manifest(res_rebate.manifest_path)
    assert res_rebate.manifest.gate_statuses["G5"]["status"] == "PASS"
    assert any("rebate" in lim for lim in res_rebate.manifest.gate_statuses["G5"]["limitations"])

    # LOW-P2-1 & LOW-P2-2: control chars in source_semantics & non-string cols in oos_df
    from app.highfreq.experiment_manifest import (
        ExperimentManifestError,
        compute_oos_predictions_sha256,
    )
    with pytest.raises(ValueError, match="source_semantics"):
        ThesisProtocolConfig(source_semantics="live_orderbook_ofi_1s.v1\n")
    with pytest.raises(ExperimentManifestError, match="column names"):
        compute_oos_predictions_sha256(pd.DataFrame([[1, 2]]))
