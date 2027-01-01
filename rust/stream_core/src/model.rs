//! SIM-only binary CatBoost + standardized logistic regression and calibration.
use std::collections::BTreeMap;
use std::fs;
use std::io::{ErrorKind, Result};
use std::path::{Component, Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;

use crate::types::{decode_object, invalid_model, Bias, BundleSpec, CatBoost, Manifest, Pointer, Prediction, Symbol};

#[derive(Debug)]
enum Calibration {
    Isotonic,
    Platt { a: f64, b: f64 },
    Temperature(f64),
}

impl Calibration {
    fn new(s: &BundleSpec) -> Result<Self> {
        let finite =
            |value: Option<f64>, field| value.filter(|v| v.is_finite()).ok_or_else(|| invalid_model(field));
        match s.calibration_type.as_deref().unwrap_or("isotonic") {
            "isotonic" => {
                let (x, y) = (&s.isotonic_x, &s.isotonic_y);
                if x.len() < 2
                    || x.len() != y.len()
                    || !x.iter().chain(y).all(|v| v.is_finite())
                    || x.windows(2).any(|pair| pair[0] > pair[1])
                {
                    return Err(invalid_model("invalid isotonic knots"));
                }
                Ok(Self::Isotonic)
            }
            "platt" => Ok(Self::Platt {
                a: finite(s.platt_a, "invalid platt_a")?,
                b: finite(s.platt_b, "invalid platt_b")?,
            }),
            "temperature" => Ok(Self::Temperature(finite(s.temp_t.filter(|&t| t > 0.0), "invalid temp_T")?)),
            _ => Err(invalid_model("unknown calibration_type")),
        }
    }
}

#[derive(Debug)]
struct Model {
    spec: BundleSpec,
    cb: CatBoost,
    order: [usize; 40],
    calibration: Calibration,
}

impl Model {
    fn new(symbol: Symbol, minutes: i64, spec: BundleSpec, cb: CatBoost) -> Result<Self> {
        let order = spec.wire_order(symbol, minutes)?;
        let calibration = Calibration::new(&spec)?;
        cb.validate()?;
        Ok(Self { spec, cb, order, calibration })
    }

    fn score(&self, row: &[f64; 40]) -> Prediction {
        let s = &self.spec;
        let mut x = [0f32; 40];
        let mut dot = 0.0;
        for (i, &j) in self.order.iter().enumerate() {
            let v = if row[j].is_finite() { row[j] } else { 0.0 };
            x[i] = v as f32;
            let z = (v - s.scaler_mean[i]) / s.scaler_std[i].max(1e-9);
            dot += z.clamp(-8.0, 8.0) * s.logreg_coef[i];
        }
        let mut sum = 0.0;
        for tree in &self.cb.oblivious_trees {
            let mut leaf = 0;
            for (depth, split) in tree.splits.iter().enumerate() {
                leaf |= usize::from(x[split.float_feature_index] > split.border) << depth;
            }
            sum += tree.leaf_values[leaf];
        }
        let (scale, Bias::Scalar(bias) | Bias::Single([bias])) = self.cb.scale_and_bias;
        let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
        let lr = sigmoid((dot + s.logreg_intercept).clamp(-30.0, 30.0));
        let raw = s.blend_w_cb * sigmoid(scale * sum + bias) + (1.0 - s.blend_w_cb) * lr;
        let logit = || {
            let p = raw.clamp(1e-4, 1.0 - 1e-4);
            (p / (1.0 - p)).ln()
        };
        let calibrated = |z: f64| sigmoid(z.clamp(-30.0, 30.0)).clamp(1e-4, 1.0 - 1e-4);
        let prob_up = match self.calibration {
            Calibration::Isotonic => interp(raw, &s.isotonic_x, &s.isotonic_y).clamp(0.01, 0.99),
            Calibration::Platt { a, b } => calibrated(a * logit() + b),
            Calibration::Temperature(t) => calibrated(logit() / t),
        };
        Prediction { prob_up, pred_bps: (2.0 * prob_up - 1.0) * s.mean_abs_move_bps }
    }
}

fn interp(p: f64, x: &[f64], y: &[f64]) -> f64 {
    // np.interp picks the last matching knot on a plateau.
    let hi = x.partition_point(|&v| v <= p);
    if hi == 0 {
        return y[0];
    }
    let lo = hi - 1;
    if hi == x.len() || p == x[lo] {
        return y[lo];
    }
    y[lo] + (y[hi] - y[lo]) / (x[hi] - x[lo]) * (p - x[lo])
}

pub fn hysteresis_weight(prev: f64, p: f64, enter: f64, exit: f64, toxic: bool) -> f64 {
    let long = if !toxic && p >= enter { 0.3 } else { 0.0 };
    let short = if !toxic && p <= 1.0 - enter { -0.3 } else { 0.0 };
    match prev {
        w if w.abs() < 1e-6 && long > 0.0 => long,
        w if w.abs() < 1e-6 => short,
        w if w > 0.0 && p < exit => short,
        w if w > 0.0 => 0.3,
        _ if p > 1.0 - exit => long,
        _ => -0.3,
    }
}

fn checked(path: &Path, digest: Option<&String>) -> Result<Vec<u8>> {
    let data = fs::read(path)?;
    if digest.is_some_and(|expected| sha256(&data) != *expected) {
        return Err(invalid_model(format!("SHA-256 mismatch on {}", path.display())));
    }
    Ok(data)
}

fn bundle_dir(root: &Path, slot: &str, raw: &str) -> Option<PathBuf> {
    let rel = Path::new(raw);
    if raw.trim().is_empty() || rel.components().any(|c| !matches!(c, Component::Normal(_))) {
        return None;
    }
    Some(if rel.starts_with(slot) { root.join(rel) } else { root.join(slot).join(rel) })
}

#[derive(Default, Deserialize)]
struct BundleIndex {
    bundles: Vec<Value>,
}

impl BundleIndex {
    fn read(root: &Path) -> Result<Self> {
        let data = match fs::read(root.join("bundles_index.json")) {
            Ok(data) => data,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e),
        };
        let index: Self = decode_object(&data)?;
        if index.bundles.iter().any(|e| e["slot"].as_str().unwrap_or("").trim().is_empty()) {
            return Err(invalid_model("invalid bundles_index.json slot"));
        }
        Ok(index)
    }

    fn approves(&self, root: &Path, slot: &str, ptr: &Pointer, dir: &Path) -> bool {
        if ptr.slot.as_deref().is_some_and(|s| s != slot) || ptr.gate_passed == Some(false) {
            return false;
        }
        let mut matches = self.bundles.iter().filter(|e| e["slot"] == slot);
        let Some(entry) = matches.next() else {
            return ptr.gate_passed == Some(true);
        };
        if matches.next().is_some() || entry["gate_passed"] != true {
            return false;
        }
        // As in bundle_cache._index_passed, at least one shared identity must
        // match, and no other shared field may contradict it.
        let mut identified = false;
        for (key, expected) in [
            ("active_version", ptr.active_version.as_deref()),
            ("manifest_sha256", ptr.manifest_sha256.as_deref()),
        ] {
            if let Some(value) = entry.get(key) {
                let Some(actual) = value.as_str().filter(|s| !s.trim().is_empty()) else {
                    return false;
                };
                if let Some(expected) = expected {
                    if actual != expected {
                        return false;
                    }
                    identified = true;
                }
            }
        }
        if let Some(rel) = entry.get("bundle_relpath") {
            return rel.as_str().and_then(|s| bundle_dir(root, slot, s)).as_deref() == Some(dir);
        }
        identified
    }
}

#[derive(Debug, Default)]
pub struct ModelRegistry(BTreeMap<(i64, usize), Model>);

impl ModelRegistry {
    pub fn load(root: &Path) -> Result<Self> {
        Self::load_with_options(root, false)
    }

    pub fn load_with_options(root: &Path, require_gate_passed: bool) -> Result<Self> {
        let index = require_gate_passed.then(|| BundleIndex::read(root)).transpose()?;
        let mut models = Self::default();
        for minutes in [1, 5, 15] {
            for symbol in Symbol::ALL {
                let slot = format!("{}_{minutes}m", symbol.as_str());
                let base = root.join(&slot);
                let mut path = base.join(".active.json");
                if !path.try_exists()? {
                    path = base.join("active.json");
                    if !path.try_exists()? {
                        continue;
                    }
                }
                let Some(ptr) = Pointer::parse(&fs::read(path)?, require_gate_passed)? else {
                    continue;
                };
                let Some(dir) = bundle_dir(root, &slot, &ptr.bundle_relpath) else {
                    if require_gate_passed {
                        continue;
                    }
                    return Err(invalid_model("invalid bundle_relpath"));
                };
                if let Some(index) = &index {
                    if !index.approves(root, &slot, &ptr, &dir)
                        || !dir.canonicalize()?.starts_with(root.canonicalize()?)
                    {
                        continue;
                    }
                }
                let manifest: Manifest =
                    serde_json::from_slice(&checked(&dir.join("manifest.json"), ptr.manifest_sha256.as_ref())?)?;
                let cbm_digest = manifest
                    .files
                    .get("model_cbm_sha256")
                    .ok_or_else(|| invalid_model("missing model_cbm_sha256"))?;
                checked(&dir.join("model.cbm"), Some(cbm_digest))?;
                let digest = manifest
                    .files
                    .get("bundle_json_sha256")
                    .ok_or_else(|| invalid_model("missing bundle digest"))?;
                let spec = checked(&dir.join("bundle.json"), Some(digest))?;
                let trees = checked(&dir.join("trees.json"), manifest.files.get("trees_json_sha256"))?;
                let model =
                    Model::new(symbol, minutes, decode_object(&spec)?, serde_json::from_slice(&trees)?)?;
                models.0.insert((minutes, symbol.index()), model);
            }
        }
        if models.0.is_empty() {
            return Err(invalid_model("no active models"));
        }
        Ok(models)
    }

    pub fn count(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn complete(&self, minutes: i64) -> bool {
        Symbol::ALL.into_iter().all(|s| self.0.contains_key(&(minutes, s.index())))
    }

    pub fn score(&self, symbol: Symbol, minutes: i64, row: &[f64; 40]) -> Option<Prediction> {
        Some(self.0.get(&(minutes, symbol.index()))?.score(row))
    }
}

// FIPS 180-4 SHA-256 for manifests. Only runs at load time, with no new
// dependency in the offline stream-core build.
fn sha256(data: &[u8]) -> String {
    #[rustfmt::skip]
    const K: [u32; 64] = [
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
    ];
    let mut state: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut bytes = data.to_vec();
    bytes.push(128);
    while bytes.len() % 64 != 56 {
        bytes.push(0);
    }
    bytes.extend_from_slice(&(data.len() as u64 * 8).to_be_bytes());
    for block in bytes.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(word.try_into().unwrap());
        }
        for i in 16..64 {
            let (x, y) = (w[i - 15], w[i - 2]);
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut work = state;
        for (k, word) in K.into_iter().zip(w) {
            let [a, b, c, d, e, f, g, h] = work;
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t1 = h.wrapping_add(s1).wrapping_add((e & f) ^ (!e & g)).wrapping_add(k).wrapping_add(word);
            let t2 = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            work = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
        }
        for (v, add) in state.iter_mut().zip(work) {
            *v = v.wrapping_add(add);
        }
    }
    state.map(|word| format!("{word:08x}")).concat()
}
