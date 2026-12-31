use std::{env, fs, path::PathBuf, process::Command, time::Instant};

use serde_json::{json, Value};
use stream_core::engine::StreamEngine;
use stream_core::model::{hysteresis_weight, ModelRegistry};
use stream_core::types::{OutputEvent, Symbol};

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

impl Fixture {
    fn digest(&self, name: &str) -> String {
        let output = Command::new("python3")
            .current_dir(self.0.join("BTCUSDT_1m/v1"))
            .args([
                "-c",
                "import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())",
                name,
            ])
            .output()
            .unwrap();
        assert!(output.status.success());
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    }

    fn new(name: &str) -> Self {
        let root = env::temp_dir().join(format!("stream-core-{name}-{}", std::process::id()));
        let dir = root.join("BTCUSDT_1m/v1");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("model.cbm"), "{}").unwrap();
        fs::write(
            dir.join("trees.json"),
            json!({
                "schema": "neucast.catboost_oblivious.v1", "scale_and_bias": [1, 0],
                "oblivious_trees": [{"splits": [], "leaf_values": [0]}]
            })
            .to_string(),
        )
        .unwrap();
        fs::write(root.join("BTCUSDT_1m/.active.json"), r#"{"bundle_relpath":"v1"}"#).unwrap();
        Self(root)
    }

    fn bundle(&self, calibration: &str) {
        let columns = "ofi_sum ofi_mean ofi_3bar ofi_10bar depth_last depth_mean depth_3bar \
            depth_diff trd_sum trd_ratio trd_ratio_3bar trd_accel spread_mean n_upd_z bar_ret bar_range \
            body_ratio close_pos ret_1 ret_3 ret_10 ret_30 ema5_dist ema20_dist rv_10 rv_60 vol_ratio \
            bb_z20 hr_sin hr_cos bnb_ret1 bnb_ret3 bnb_rel1 bnb_depth bnb_ofi eth_ret1 eth_ret3 eth_rel1 eth_depth eth_ofi";
        let mut spec = json!({
            "schema":"neucast.portable_hft_bundle.v1", "symbol":"BTCUSDT", "bar_minutes":1,
            "feature_columns":columns.split_whitespace().collect::<Vec<_>>(),
            "scaler_mean":vec![0;40], "scaler_std":vec![1;40], "logreg_coef":vec![0;40],
            "logreg_intercept":2, "blend_w_cb":0, "mean_abs_move_bps":10
        })
        .to_string();
        // Raw JSON also exercises the decoder on non-finite numeric literals.
        spec.pop();
        let dir = self.0.join("BTCUSDT_1m/v1");
        fs::write(dir.join("bundle.json"), format!("{spec},{calibration}}}")).unwrap();
        fs::write(
            dir.join("manifest.json"),
            json!({"files": {
                "model_cbm_sha256":"44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
                "bundle_json_sha256":self.digest("bundle.json")
            }})
            .to_string(),
        )
        .unwrap();
    }
}

#[test]
fn calibration_modes_and_invalid_parameters() {
    let fixture = Fixture::new("calibration");
    for (fields, expected) in [
        (r#""isotonic_x":[0,1],"isotonic_y":[0.6,0.6]"#, 0.6),
        (r#""calibration_type":"isotonic","isotonic_x":[0,1],"isotonic_y":[1,1]"#, 0.99),
        (r#""calibration_type":"platt","platt_a":0.5,"platt_b":-1"#, 0.5),
        (r#""calibration_type":"temperature","temp_T":2"#, 1.0 / (1.0 + (-1.0_f64).exp())),
        (r#""calibration_type":"temperature","temp_T":0.001"#, 0.9999),
        (r#""calibration_type":"platt","platt_a":-100,"platt_b":0"#, 0.0001),
    ] {
        fixture.bundle(fields);
        let models = ModelRegistry::load(&fixture.0).unwrap();
        let pred = models.score(Symbol::Btc, 1, &[0.0; 40]).unwrap();
        assert!((pred.prob_up - expected).abs() < 1e-12, "{fields}");
    }
    for fields in [
        r#""calibration_type":"other","isotonic_x":[0,1],"isotonic_y":[0,1]"#,
        r#""isotonic_x":[0],"isotonic_y":[0]"#,
        r#""isotonic_x":[1,0],"isotonic_y":[0,1]"#,
        r#""isotonic_x":[0,1],"isotonic_y":[0]"#,
        r#""isotonic_x":[0,1],"isotonic_y":[0,NaN]"#,
        r#""calibration_type":"platt","platt_a":1"#,
        r#""calibration_type":"platt","platt_b":0"#,
        r#""calibration_type":"platt","platt_a":NaN,"platt_b":0"#,
        r#""calibration_type":"platt","platt_a":1,"platt_b":1e999"#,
        r#""calibration_type":"temperature","temp_t":1"#,
        r#""calibration_type":"temperature","temp_T":0"#,
        r#""calibration_type":"temperature","temp_T":-1"#,
        r#""calibration_type":"temperature","temp_T":NaN"#,
    ] {
        fixture.bundle(fields);
        assert!(ModelRegistry::load(&fixture.0).is_err(), "{fields}");
    }
}

#[test]
fn strict_gate_requires_consistent_approval_and_identity() {
    let fixture = Fixture::new("gate");
    fixture.bundle(r#""calibration_type":"temperature","temp_T":2"#);
    let root = &fixture.0;
    let pointer = root.join("BTCUSDT_1m/.active.json");
    let index = root.join("bundles_index.json");
    let strict = || ModelRegistry::load_with_options(root, true);
    let digest = fixture.digest("manifest.json");
    let ptr = json!({"slot":"BTCUSDT_1m","bundle_relpath":"v1","active_version":"v1",
                     "manifest_sha256":digest,"gate_passed":true});
    let entry = json!({"slot":"BTCUSDT_1m","bundle_relpath":"BTCUSDT_1m/v1","gate_passed":true});
    assert!(strict().is_err());
    assert_eq!(ModelRegistry::load(root).unwrap().count(), 1);
    fs::write(&pointer, json!(["v1", digest, true]).to_string()).unwrap();
    assert!(strict().is_err());
    fs::write(&pointer, ptr.to_string()).unwrap();
    assert_eq!(strict().unwrap().count(), 1);
    fs::write(&index, "[[]]").unwrap();
    assert!(strict().is_err());
    fs::write(&index, "{").unwrap();
    assert!(strict().is_err());
    assert!(ModelRegistry::load(root).is_ok());
    for entries in [
        json!([entry]),
        json!([]),
        json!([{"slot":"other"}]),
        json!([{"slot":"BTCUSDT_1m","active_version":"v1","gate_passed":true}]),
        json!([{"slot":"BTCUSDT_1m","manifest_sha256":digest,"gate_passed":true}]),
    ] {
        fs::write(&index, json!({"bundles":entries}).to_string()).unwrap();
        assert_eq!(strict().unwrap().count(), 1);
    }
    for entries in [
        json!([entry, entry]),
        json!([null]),
        json!({}),
        json!([{"slot":"BTCUSDT_1m","gate_passed":true}]),
        json!([{"slot":"BTCUSDT_1m","manifest_sha256":"unknown","gate_passed":true}]),
        json!([{"slot":"BTCUSDT_1m","active_version":"v1"}]),
    ] {
        fs::write(&index, json!({"bundles":entries}).to_string()).unwrap();
        assert!(strict().is_err(), "{entries}");
    }
    for (field, value) in [
        ("gate_passed", json!(false)),
        ("gate_passed", json!(1)),
        ("active_version", json!("old")),
        ("manifest_sha256", Value::Null),
        ("manifest_sha256", json!("old")),
        ("bundle_relpath", json!("old")),
        ("bundle_relpath", json!("../v1")),
    ] {
        let mut bad = entry.clone();
        bad[field] = value;
        fs::write(&index, json!({"bundles":[bad]}).to_string()).unwrap();
        assert!(strict().is_err(), "{bad}");
    }
    fs::write(&index, json!({"bundles":[entry]}).to_string()).unwrap();
    fs::write(&pointer, r#"{"bundle_relpath":"v1"}"#).unwrap();
    assert!(strict().is_ok());
    for (field, value) in [
        ("slot", json!("other")),
        ("slot", Value::Null),
        ("gate_passed", json!(false)),
        ("gate_passed", Value::Null),
    ] {
        let mut bad = ptr.clone();
        bad[field] = value;
        fs::write(&pointer, bad.to_string()).unwrap();
        assert!(strict().is_err(), "{bad}");
        assert!(ModelRegistry::load(root).is_ok());
    }
    // A denied slot must be skipped before opening its missing payload.
    fs::write(&pointer, ptr.to_string()).unwrap();
    fs::create_dir(root.join("ETHUSDT_1m")).unwrap();
    fs::write(root.join("ETHUSDT_1m/.active.json"), r#"{"bundle_relpath":"v1","gate_passed":false}"#).unwrap();
    assert_eq!(strict().unwrap().count(), 1);
}

#[test]
fn command_requires_a_boolean_gate_option() {
    let fixture = Fixture::new("command");
    fixture.bundle(r#""isotonic_x":[0,1],"isotonic_y":[0,1]"#);
    let mut engine = StreamEngine::new();
    let mut cmd = json!({"op":"load_models", "root":fixture.0});
    for flag in
        [None, Some(json!(false)), Some(json!(true)), Some(json!("false")), Some(json!(1)), Some(Value::Null)]
    {
        if let Some(value) = &flag {
            cmd["require_gate_passed"] = value.clone();
        }
        let result = engine.command(cmd.as_object().unwrap());
        if matches!(flag, None | Some(Value::Bool(false))) {
            assert!(matches!(result.as_slice(), [OutputEvent::ModelsReady { loaded: 1 }]));
        } else {
            assert!(matches!(result.as_slice(), [OutputEvent::ModelsError { .. }]));
        }
    }
}

#[test]
fn rejects_changed_manifest_and_payload() {
    let root = env::temp_dir().join(format!("stream-core-model-{}", std::process::id()));
    let slot = root.join("BTCUSDT_1m");
    let dir = slot.join("v1");
    fs::create_dir_all(&dir).unwrap();
    let pointer = slot.join(".active.json");
    let manifest = dir.join("manifest.json");
    let digest = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"; // {}
    fs::write(&pointer, format!(r#"{{"bundle_relpath":"BTCUSDT_1m/v1","manifest_sha256":"{digest}"}}"#)).unwrap();
    fs::write(
        &manifest,
        serde_json::json!({"files": {
            "model_cbm_sha256": digest, "bundle_json_sha256": digest, "trees_json_sha256": digest
        }}).to_string(),
    )
    .unwrap();
    let mismatch = |name: &str| {
        let err = ModelRegistry::load(&root).unwrap_err().to_string();
        assert!(err.contains("SHA-256") && err.contains(name), "{err}");
    };
    mismatch("manifest.json");
    fs::write(pointer, r#"{"bundle_relpath":"BTCUSDT_1m/v1"}"#).unwrap();
    fs::write(dir.join("model.cbm"), "{}").unwrap();
    fs::write(dir.join("trees.json"), "{} ").unwrap();
    fs::write(dir.join("bundle.json"), "{} ").unwrap();
    mismatch("bundle.json");
    fs::write(dir.join("bundle.json"), "{}").unwrap();
    mismatch("trees.json");
    fs::write(dir.join("trees.json"), "{}").unwrap();
    fs::write(dir.join("model.cbm"), "corrupt").unwrap();
    mismatch("model.cbm");
    fs::remove_file(dir.join("model.cbm")).unwrap();
    assert_eq!(ModelRegistry::load(&root).unwrap_err().kind(), std::io::ErrorKind::NotFound);
    // Legacy manifests may omit the tree digest, but never the CBM digest.
    fs::write(dir.join("model.cbm"), "{}").unwrap();
    fs::write(&manifest, format!(r#"{{"files":{{"bundle_json_sha256":"{digest}"}}}}"#)).unwrap();
    let err = ModelRegistry::load(&root).unwrap_err().to_string();
    assert!(err.contains("model_cbm_sha256"), "{err}");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn hysteresis_holds_exits_and_blocks_toxic_entries() {
    let step = |w, p, tox| hysteresis_weight(w, p, 0.6, 0.56, tox);
    assert_eq!(step(0.0, 0.6, false), 0.3);
    assert_eq!(step(0.0, 0.4, false), -0.3);
    assert_eq!(step(1e-7, 0.9, true), 0.0);
    assert_eq!(step(0.3, 0.56, true), 0.3);
    assert_eq!(step(-0.3, 1.0 - 0.56, true), -0.3);
    assert_eq!(step(0.3, 0.5, false), 0.0);
    assert_eq!(step(-0.3, 0.6, true), 0.0);
    assert_eq!(step(-0.3, 0.6, false), 0.3);
    assert_eq!(step(0.3, 0.4, false), -0.3);
    assert_eq!(hysteresis_weight(0.3, 0.6, 0.6, 0.61, false), 0.0);
    assert_eq!(hysteresis_weight(-0.3, 0.4, 0.6, 0.61, false), 0.0);
}

// This bridge runs explicitly from pytest. Text floats retain NaN and +/-inf
// without exposing test-only scoring commands on the stream protocol.
#[test]
#[ignore = "requires live CatBoost fixtures generated by test_rust_native_model_parity.py"]
fn python_vectors() {
    let root = std::path::PathBuf::from(env::var_os("STREAM_MODEL_FIXTURE").unwrap());
    let models = ModelRegistry::load(&root).unwrap();
    assert_eq!(models.score(Symbol::Btc, 15, &[0.0; 40]).unwrap().prob_up, 0.65);
    let mut errors = [0.0_f64; 7];
    let mut timings = Vec::new();
    for line in fs::read_to_string(root.join("vectors.txt")).unwrap().lines() {
        let values: Vec<f64> = line.split_whitespace().map(|s| s.parse().unwrap()).collect();
        let row: &[f64; 40] = values[..40].try_into().unwrap();
        let start = Instant::now();
        let pred = models.score(Symbol::Btc, 1, row).unwrap();
        timings.push(start.elapsed().as_nanos());
        let cb = models.score(Symbol::Btc, 5, row).unwrap();
        let platt = models.score(Symbol::Bnb, 1, row).unwrap();
        let temp = models.score(Symbol::Eth, 1, row).unwrap();
        let scores = [pred.prob_up, pred.pred_bps, cb.prob_up, platt.prob_up, platt.pred_bps,
                      temp.prob_up, temp.pred_bps];
        for (i, actual) in scores.into_iter().enumerate() {
            let diff = (actual - values[40 + i]).abs();
            assert!(diff < 1e-12, "row {} field {i}: {diff:e}", timings.len());
            errors[i] = errors[i].max(diff);
        }
    }
    assert!(timings.len() > 500);
    timings.sort_unstable();
    println!("{} vectors, max errors {errors:?}, median {} ns", timings.len(), timings[timings.len() / 2]);
}
