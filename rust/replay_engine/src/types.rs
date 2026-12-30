use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum Variant {
    Books,
    Gated,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(default)]
pub struct Balances {
    pub gross_pnl_usd: f64,
    pub funding_usd: f64,
    pub spread_usd: f64,
    pub slippage_usd: f64,
    pub fees_usd: BTreeMap<String, f64>,
    pub n_blocked: u64,
}

#[derive(Debug, Default, Deserialize)]
pub struct Quote {
    pub symbol: String,
    pub horizon: Option<String>,
    pub ts_sec: i64,
    pub microprice: f64,
    pub spread_bps: f64,
    pub weight: f64,
    #[serde(default)]
    pub seed: bool,
    #[serde(default)]
    pub accounting: bool,
    pub variant: Option<Variant>,
    pub units: Option<f64>,
    pub mid: Option<f64>,
    pub due_ms: Option<i64>,
    pub rate: Option<f64>,
    pub next_funding_ms: Option<i64>,
    pub funding_rate: Option<f64>,
    pub mark_price: Option<f64>,
    pub pred_bps: Option<f64>,
    #[serde(flatten)]
    pub balances: Balances,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct Fill {
    pub variant: Variant,
    pub units: f64,
    pub fill_price: f64,
    pub delta_units: f64,
    pub equity_usd: BTreeMap<&'static str, f64>,
    #[serde(flatten)]
    pub balances: Balances,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct ReplayEvent {
    pub symbol: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub horizon: Option<String>,
    pub ts_sec: i64,
    pub old_weight: f64,
    pub new_weight: f64,
    pub turnover_usd: f64,
    pub engine: &'static str,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub fill: Option<Fill>,
}
