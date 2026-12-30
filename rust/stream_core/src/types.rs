use std::collections::BTreeMap;

use serde::Serialize;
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

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct BarEnrichment {
    pub feature_schema: u8,
    pub feature_ns: u64,
    pub features: BTreeMap<&'static str, Vec<f64>>,
    pub toxicity: SymbolToxicity,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutputEvent {
    CompactReady,
    Ready { bars_1m: usize, bars_5m: usize, bars_15m: usize },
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
