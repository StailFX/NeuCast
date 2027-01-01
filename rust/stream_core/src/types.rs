use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const MAX_SPREAD_BPS: f64 = 10_000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Symbol {
    Btc = 0,
    Eth = 1,
    Bnb = 2,
}

impl Symbol {
    pub const ALL: [Symbol; 3] = [Symbol::Btc, Symbol::Eth, Symbol::Bnb];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Symbol::Btc => "BTCUSDT",
            Symbol::Eth => "ETHUSDT",
            Symbol::Bnb => "BNBUSDT",
        }
    }

    pub fn from_exact(s: &str) -> Option<Self> {
        match s {
            "BTCUSDT" => Some(Symbol::Btc),
            "ETHUSDT" => Some(Symbol::Eth),
            "BNBUSDT" => Some(Symbol::Bnb),
            _ => None,
        }
    }

    pub fn from_ci(s: &str) -> Option<Self> {
        let t = s.trim();
        Symbol::ALL.into_iter().find(|sym| t.eq_ignore_ascii_case(sym.as_str()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Venue {
    Spot,
    Usdm,
}

impl Venue {
    pub fn from_exact(s: &str) -> Option<Self> {
        match s {
            "spot" => Some(Venue::Spot),
            "usdm" => Some(Venue::Usdm),
            _ => None,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct CompSum {
    sum: f64,
    comp: f64,
}

impl CompSum {
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        self.comp += if self.sum.abs() >= x.abs() {
            (self.sum - t) + x
        } else {
            (x - t) + self.sum
        };
        self.sum = t;
    }

    pub fn value(self) -> f64 {
        self.sum + self.comp
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkInfo {
    pub mark_price: f64,
    pub funding_rate: f64,
    pub next_funding_ms: i64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SecondRow {
    pub symbol: Symbol,
    pub ts_sec: i64,
    pub ofi: f64,
    pub microprice: f64,
    pub depth_imb: f64,
    pub spread_bps: f64,
    pub trade_imb: f64,
    pub vpin: f64,
    pub n_updates: i64,
    pub mark: Option<MarkInfo>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ClosedBar {
    pub bucket_sec: i64,
    pub n_sec: i64,
    pub microprice_open: f64,
    pub microprice_high: f64,
    pub microprice_low: f64,
    pub microprice_close: f64,
    pub ofi_sum: f64,
    pub ofi_mean: f64,
    pub depth_imb_last: f64,
    pub depth_imb_mean: f64,
    pub trade_imb_sum: f64,
    pub trade_imb_abs_sum: f64,
    pub spread_bps_mean: f64,
    pub n_updates_sum: i64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SymbolBars {
    #[serde(rename = "BTCUSDT")]
    pub btcusdt: Vec<ClosedBar>,
    #[serde(rename = "ETHUSDT")]
    pub ethusdt: Vec<ClosedBar>,
    #[serde(rename = "BNBUSDT")]
    pub bnbusdt: Vec<ClosedBar>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "UPPERCASE")]
pub struct SymbolToxicity {
    pub btcusdt: bool,
    pub ethusdt: bool,
    pub bnbusdt: bool,
}

// Derived struct deserializers also accept positional arrays. Bundle metadata
// must use named fields, especially when an absent gate has fallback semantics.
pub(crate) fn decode_object<'a, T: Deserialize<'a>>(data: &'a [u8]) -> std::io::Result<T> {
    if data.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{') {
        return Err(invalid_model("expected JSON object"));
    }
    Ok(serde_json::from_slice(data)?)
}

// An omitted approval can be supplied by the index. Explicit null is invalid.
fn present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

#[derive(Deserialize)]
pub(crate) struct Pointer {
    pub bundle_relpath: String,
    #[serde(default, deserialize_with = "present")]
    pub manifest_sha256: Option<String>,
    #[serde(default, deserialize_with = "present")]
    pub gate_passed: Option<bool>,
    #[serde(default, deserialize_with = "present")]
    pub slot: Option<String>,
    #[serde(default, deserialize_with = "present")]
    pub active_version: Option<String>,
}

impl Pointer {
    pub fn parse(data: &[u8], strict: bool) -> std::io::Result<Option<Self>> {
        if strict {
            // Malformed approval metadata disqualifies this slot only.
            return Ok(decode_object(data).ok());
        }
        // Legacy loading only interpreted these two fields.
        #[derive(Deserialize)]
        struct Legacy {
            bundle_relpath: String,
            manifest_sha256: Option<String>,
        }
        let legacy: Legacy = serde_json::from_slice(data)?;
        Ok(Some(Self {
            bundle_relpath: legacy.bundle_relpath,
            manifest_sha256: legacy.manifest_sha256,
            slot: None,
            active_version: None,
            gate_passed: None,
        }))
    }
}

#[derive(Deserialize)]
pub(crate) struct Manifest {
    pub files: BTreeMap<String, String>,
}

pub(crate) fn invalid_model(msg: impl Into<String>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg.into())
}

fn wire_columns(symbol: Symbol) -> Vec<String> {
    let mut names: Vec<_> = "ofi_sum ofi_mean ofi_3bar ofi_10bar depth_last depth_mean depth_3bar \
        depth_diff trd_sum trd_ratio trd_ratio_3bar trd_accel spread_mean n_upd_z bar_ret bar_range \
        body_ratio close_pos ret_1 ret_3 ret_10 ret_30 ema5_dist ema20_dist rv_10 rv_60 vol_ratio \
        bb_z20 hr_sin hr_cos".split_whitespace().map(str::to_owned).collect();
    for peer in [Symbol::Bnb, Symbol::Btc, Symbol::Eth] {
        if peer != symbol {
            let prefix = peer.as_str()[..3].to_ascii_lowercase();
            names.extend(["ret1", "ret3", "rel1", "depth", "ofi"].map(|s| format!("{prefix}_{s}")));
        }
    }
    names
}

#[derive(Debug, Deserialize)]
pub(crate) struct BundleSpec {
    pub schema: String,
    pub symbol: String,
    pub bar_minutes: i64,
    pub feature_columns: Vec<String>,
    pub scaler_mean: Vec<f64>,
    pub scaler_std: Vec<f64>,
    pub logreg_coef: Vec<f64>,
    pub logreg_intercept: f64,
    pub blend_w_cb: f64,
    #[serde(default, deserialize_with = "present")]
    pub calibration_type: Option<String>,
    pub platt_a: Option<f64>,
    pub platt_b: Option<f64>,
    #[serde(rename = "temp_T")]
    pub temp_t: Option<f64>,
    #[serde(default)]
    pub isotonic_x: Vec<f64>,
    #[serde(default)]
    pub isotonic_y: Vec<f64>,
    pub mean_abs_move_bps: f64,
}

impl BundleSpec {
    pub fn wire_order(&self, symbol: Symbol, minutes: i64) -> std::io::Result<[usize; 40]> {
        if self.schema != "neucast.portable_hft_bundle.v1"
            || self.symbol != symbol.as_str()
            || self.bar_minutes != minutes
            || self.feature_columns.len() != 40
            || self.scaler_mean.len() != 40
            || self.scaler_std.len() != 40
            || self.logreg_coef.len() != 40
            || !(0.0..=1.0).contains(&self.blend_w_cb)
        {
            return Err(invalid_model("invalid portable bundle"));
        }
        let wire = wire_columns(symbol);
        let mut order = [0; 40];
        for (i, name) in self.feature_columns.iter().enumerate() {
            let j = wire
                .iter()
                .position(|v| v == name)
                .ok_or_else(|| invalid_model(format!("unknown column {name}")))?;
            if order[..i].contains(&j) {
                return Err(invalid_model(format!("duplicate column {name}")));
            }
            order[i] = j;
        }
        Ok(order)
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct Split {
    pub float_feature_index: usize,
    pub border: f32,
}

#[derive(Debug, Deserialize)]
pub(crate) struct Tree {
    pub splits: Vec<Split>,
    pub leaf_values: Vec<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum Bias {
    Scalar(f64),
    Single([f64; 1]),
}

#[derive(Debug, Deserialize)]
pub(crate) struct CatBoost {
    pub schema: String,
    pub scale_and_bias: (f64, Bias),
    pub oblivious_trees: Vec<Tree>,
}

impl CatBoost {
    pub fn validate(&self) -> std::io::Result<()> {
        if self.schema != "neucast.catboost_oblivious.v1"
            || self.oblivious_trees.is_empty()
            || self.oblivious_trees.iter().any(|tree| {
                1usize.checked_shl(tree.splits.len() as u32) != Some(tree.leaf_values.len())
                    || tree
                        .splits
                        .iter()
                        .any(|s| s.float_feature_index >= 40 || !s.border.is_finite())
            })
        {
            return Err(invalid_model("invalid CatBoost trees"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Prediction {
    pub prob_up: f64,
    pub pred_bps: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct BarEnrichment {
    pub feature_schema: u8,
    pub feature_ns: u64,
    pub features: BTreeMap<&'static str, Vec<f64>>,
    pub toxicity: SymbolToxicity,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predictions: Option<BTreeMap<&'static str, Prediction>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_ns: Option<u64>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutputEvent {
    ModelsReady { loaded: usize },
    ModelsError { error: String },
    CompactReady,
    #[serde(rename = "emit_1s_ready")]
    Emit1sReady { enabled: bool },
    Ready { bars_1m: usize, bars_5m: usize, bars_15m: usize },
    SecondBar {
        venue: &'static str,
        symbol: &'static str,
        ts_sec: i64,
        ofi: f64,
        microprice: f64,
        depth_imb: f64,
        spread_bps: f64,
        trade_imb: f64,
        vpin: f64,
        n_updates: i64,
        #[serde(skip_serializing_if = "Option::is_none")]
        mark_price: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        funding_rate: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        next_funding_ms: Option<i64>,
    },
    UsdmQuote {
        symbol: &'static str,
        ts_sec: i64,
        microprice: f64,
        spread_bps: f64,
        mark_price: Option<f64>,
        funding_rate: Option<f64>,
        next_funding_ms: Option<i64>,
        n_updates: i64,
    },
    BarClosed {
        horizon: &'static str,
        bar_minutes: i64,
        bucket_sec: i64,
        close_sec: i64,
        #[serde(skip_serializing_if = "Option::is_none")]
        bars: Option<SymbolBars>,
        #[serde(flatten)]
        enrichment: Option<BarEnrichment>,
    },
}

pub fn parse_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| {
            let f = n.as_f64()?;
            (f.is_finite() && f.fract() == 0.0 && f >= i64::MIN as f64 && f < 9_223_372_036_854_775_808.0)
                .then_some(f as i64)
        }),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

pub fn parse_num(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64().filter(|x| x.is_finite()),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|x| x.is_finite()),
        _ => None,
    }
}
