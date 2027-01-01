"""Exercise the native scorer with real CatBoost exports and streaming bars."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier

from app.highfreq.feature_pipeline_hybrid import HYBRID_BASE_COLUMNS, _peer_columns
from app.highfreq.portable_ml_bundle import (
    PortableHFTBundle,
    export_catboost_trees_json,
    train_portable_hft_bundle,
)

CORE = Path(__file__).resolve().parents[1] / "rust/stream_core"
SYMBOLS = ("BNBUSDT", "BTCUSDT", "ETHUSDT")


def _wire(sym):
    return HYBRID_BASE_COLUMNS + [c for s in SYMBOLS if s != sym for c in _peer_columns(s)]


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1300, 40))
    model = CatBoostClassifier(iterations=450, depth=4, random_seed=42, learning_rate=0.03,
                               verbose=False, allow_writing_files=False, thread_count=2)
    model.fit(x, x[:, 0] + x[:, 1] * x[:, 2] + rng.normal(size=len(x)) > 0)
    model.set_scale_and_bias(0.65, -0.07)
    root = tmp_path_factory.mktemp("models")
    order = rng.permutation(40)
    for symbol, minutes in [*((s, 1) for s in SYMBOLS), ("BTCUSDT", 5), ("BTCUSDT", 15)]:
        slot = f"{symbol}_{minutes}m"
        directory = root / slot / "v1"
        directory.mkdir(parents=True)
        spec = dict(
            schema="neucast.portable_hft_bundle.v1", symbol=symbol, bar_minutes=minutes,
            feature_columns=[_wire(symbol)[i] for i in order],
            scaler_mean=x.mean(axis=0).tolist(), scaler_std=[0.0, *x.std(axis=0)[1:].tolist()],
            logreg_coef=(rng.normal(size=40) / 8).tolist(), logreg_intercept=0.126,
            blend_w_cb=1.0 if minutes == 5 else 0.62,
            isotonic_x=[0.0, 1.0] if minutes == 5 else [0.1, 0.3, 0.3, 0.7, 0.9],
            isotonic_y=[0.0, 1.0] if minutes == 5 else [0.0, 0.2, 0.25, 0.75, 1.0],
            mean_abs_move_bps=14.75, conformal_q05_bps=-8, conformal_q95_bps=8,
        )
        if symbol != "BTCUSDT":
            del spec["isotonic_x"], spec["isotonic_y"]
            if symbol == "BNBUSDT":
                spec.update(calibration_type="platt", platt_a=1.75, platt_b=-.37)
            else:
                spec.update(calibration_type="temperature", temp_T=.65)
        if minutes == 15:
            # An exact duplicate-knot hit must choose the rightmost match.
            spec.update(blend_w_cb=0.0, logreg_coef=[0.0] * 40, logreg_intercept=0.0,
                        isotonic_x=[0.1, 0.5, 0.5, 0.9], isotonic_y=[0.1, 0.4, 0.65, 0.9])
        model.save_model(str(directory / "model.cbm"))
        (directory / "bundle.json").write_text(json.dumps(spec))
        sha = export_catboost_trees_json(model, directory / "trees.json")
        assert sha == _digest(directory / "trees.json")
        files = dict(model_cbm_sha256=_digest(directory / "model.cbm"),
                     bundle_json_sha256=_digest(directory / "bundle.json"), trees_json_sha256=sha)
        (directory / "manifest.json").write_text(json.dumps({"files": files}))
        (directory.parent / ".active.json").write_text(json.dumps(dict(
            bundle_relpath=f"{slot}/v1", manifest_sha256=_digest(directory / "manifest.json"),
            gate_passed=minutes == 1)))
    return root, order


def test_native_probability_and_bps(trained):
    root, order = trained
    bundle = PortableHFTBundle.load(root / "BTCUSDT_1m/v1")
    trees = json.loads((bundle.bundle_dir / "trees.json").read_bytes())["oblivious_trees"]
    assert len(trees) == 450 and max(len(t["splits"]) for t in trees) == 4
    rng = np.random.default_rng(91)
    rows = list(rng.normal(size=(500, 40)))
    for tree in trees[:20]:
        for split in tree["splits"]:
            i, b = split["float_feature_index"], np.float32(split["border"])
            row = rng.normal(size=40)
            for value in (float(b) - 1e-8, b, float(b) + 1e-8, np.nextafter(b, np.float32(np.inf))):
                row[i] = value
                rows.append(row.copy())
    rows.extend(np.full(40, v) for v in (np.nan, np.inf, -np.inf))
    x = np.array(rows)
    p = bundle.predict_proba_up_array(x)
    bps = bundle.predict_expected_return_bps(p)[0]
    cb = bundle.cb_model.predict_proba(np.where(np.isfinite(x), x, 0))[:, 1]
    assert np.all((0.01 < cb) & (cb < 0.99))
    expected = [p, bps, cb]
    for symbol in ("BNBUSDT", "ETHUSDT"):
        calibrated = PortableHFTBundle.load(root / f"{symbol}_1m/v1")
        prob = calibrated.predict_proba_up_array(x)
        expected.extend([prob, calibrated.predict_expected_return_bps(prob)[0]])
    np.savetxt(root / "vectors.txt", np.column_stack([x[:, np.argsort(order)], *expected]))
    output = subprocess.check_output(
        ["cargo", "test", "--locked", "--release", "--test", "model", "--",
         "--ignored", "--exact", "python_vectors", "--nocapture"],
        cwd=CORE, text=True, env=dict(os.environ, STREAM_MODEL_FIXTURE=str(root)),
    )
    assert f"{len(x)} vectors, max errors" in output
    print(output)


def test_load_reload_and_stream_predictions(trained, tmp_path):
    root, order = trained
    subprocess.run(["cargo", "build", "--release", "--locked"], cwd=CORE, check=True)
    load = {"op": "load_models", "root": str(root)}
    slot = "BTCUSDT_1m"
    partial = tmp_path / "partial"
    shutil.copytree(root / slot, partial / slot)
    directory = partial / slot / "v1"
    (directory.parent / ".active.json").unlink()
    (directory.parent / "active.json").write_text(json.dumps({"bundle_relpath": "v1"}))
    legacy = json.loads((directory / "manifest.json").read_bytes())
    del legacy["files"]["trees_json_sha256"]
    (directory / "manifest.json").write_text(json.dumps(legacy))
    bad = tmp_path / "bad"
    shutil.copytree(partial, bad)
    broken = bad / slot / "v1/bundle.json"
    spec = json.loads(broken.read_bytes())
    spec["feature_columns"][3] = spec["feature_columns"][0]
    broken.write_text(json.dumps(spec))
    legacy["files"]["bundle_json_sha256"] = _digest(broken)
    broken.with_name("manifest.json").write_text(json.dumps(legacy))

    # A valid, distinguishable first slot must not leak into the live registry
    # when the last slot fails verification.
    corrupt = tmp_path / "corrupt"
    shutil.copytree(root, corrupt)
    first = corrupt / slot / "v1"
    changed = json.loads((first / "bundle.json").read_bytes())
    changed["isotonic_y"] = [0.123] * len(changed["isotonic_x"])
    (first / "bundle.json").write_text(json.dumps(changed))
    manifest = json.loads((first / "manifest.json").read_bytes())
    manifest["files"]["bundle_json_sha256"] = _digest(first / "bundle.json")
    (first / "manifest.json").write_text(json.dumps(manifest))
    pointer = first.parent / ".active.json"
    pointer.write_text(json.dumps(dict(bundle_relpath=f"{slot}/v1", manifest_sha256=_digest(first / "manifest.json"))))
    last = corrupt / "BTCUSDT_15m/v1"
    (last / "model.cbm").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match=r"SHA-256.*model\.cbm"):
        PortableHFTBundle.load(last)
    corrupt_load = json.dumps(dict(load, root=str(corrupt)))
    lines = [json.dumps(op) for op in ({"op": "compact_bars"}, {"op": "go_live"})]
    lines.append(corrupt_load)
    for sec in range(100 * 60):
        if sec == 65 * 60:
            lines.append(json.dumps(dict(load, root=str(partial))))
        if sec == 70 * 60:
            lines.extend([json.dumps(load), json.dumps(dict(load, require_gate_passed=True)),
                          json.dumps(dict(load, root=str(bad))), corrupt_load])
        for sym in SYMBOLS:
            msg = {"s": sym, "bids": [[99, 1 + sec % 5]], "asks": [[101, 2]]}
            lines.append(json.dumps(dict(op="ws", venue="spot", recv_ms=sec * 1000, msg=msg)))
    lines.append(json.dumps(dict(op="watermark", now_ms=6_000_250)))
    proc = subprocess.run([CORE / "target/release/stream-core"], input="\n".join(lines) + "\n",
                          capture_output=True, text=True, check=True)
    events = [json.loads(line) for line in proc.stdout.splitlines()]
    acks = [e for e in events if e["type"].startswith("models_")]
    assert len(acks) == 6
    for ack in (acks[0], acks[5]):
        assert ack["type"] == "models_error", ack
        assert "SHA-256" in ack["error"] and str(last / "model.cbm") in ack["error"]
    assert acks[1:4] == [{"type": "models_ready", "loaded": n} for n in (1, 5, 3)]
    assert acks[4]["type"] == "models_error" and "duplicate column" in acks[4]["error"]
    early = [e for e in events[:events.index(acks[2])] if e["type"] == "bar_closed"]
    assert early and all("predictions" not in e and "model_ns" not in e for e in early)
    bars = [e for e in events[events.index(acks[2]):] if e["type"] == "bar_closed"]
    assert bars and all(e["model_ns"] > 0 and set(e["predictions"]) == set(SYMBOLS) for e in bars)
    print("Three-symbol model_ns median", np.median([e["model_ns"] for e in bars]))
    for sym in SYMBOLS:
        model = PortableHFTBundle.load(root / f"{sym}_1m/v1")
        p = model.predict_proba_up_array(np.array([e["features"][sym] for e in bars])[:, order])
        np.testing.assert_allclose([e["predictions"][sym]["prob_up"] for e in bars], p, atol=1e-12, rtol=0)


def test_training_publishes_manifest_digest(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(500, 40)), columns=_wire("BTCUSDT"))
    returns = x.ofi_mean + rng.normal(size=len(x))
    meta = pd.DataFrame(dict(label=(returns > 0).astype(int), return_bps=returns,
                             minute=pd.date_range("2026-01-01", periods=len(x), freq="min")))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("app.highfreq.portable_ml_bundle.build_symbol_features_and_targets",
                        lambda *args, **kwargs: (x, meta))
    ptr = train_portable_hft_bundle({}, symbol="BTCUSDT", bar_minutes=1, output_root=tmp_path)
    bundle = PortableHFTBundle.load(tmp_path / ptr["bundle_relpath"])
    assert bundle.manifest["files"]["trees_json_sha256"] == _digest(bundle.bundle_dir / "trees.json")


def test_legacy_export_and_checksum(trained, tmp_path):
    source = trained[0] / "BTCUSDT_1m/v1"
    for name in ("model.cbm", "bundle.json", "manifest.json"):
        (tmp_path / name).write_bytes((source / name).read_bytes())
    manifest = tmp_path / "manifest.json"
    old = json.loads(manifest.read_bytes())
    del old["files"]["trees_json_sha256"]
    manifest.write_text(json.dumps(old))
    before = manifest.read_bytes()
    path = PortableHFTBundle.ensure_trees_json(tmp_path)
    assert path.is_file() and manifest.read_bytes() == before
    manifest.write_bytes((source / "manifest.json").read_bytes())
    path.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256.*trees.json"):
        PortableHFTBundle.load(tmp_path)
    manifest.write_bytes(before)
    (tmp_path / "model.cbm").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256.*model.cbm"):
        PortableHFTBundle.ensure_trees_json(tmp_path)


def test_reject_categorical_split(tmp_path):
    class Categorical:
        def save_model(self, path, format):
            tree = {"splits": [{"split_type": "OneHotFeature"}], "leaf_values": [0, 1]}
            Path(path).write_text(json.dumps({"oblivious_trees": [tree]}))

    path = tmp_path / "trees.json"
    path.write_text("unchanged")
    with pytest.raises(ValueError, match="FloatFeature"):
        export_catboost_trees_json(Categorical(), path)
    assert path.read_text() == "unchanged"
