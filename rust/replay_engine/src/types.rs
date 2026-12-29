use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
pub struct Quote {
    pub symbol: String,
    pub ts_sec: i64,
    pub microprice: f64,
    pub spread_bps: f64,
    pub weight: f64,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct ReplayEvent {
    pub symbol: String,
    pub ts_sec: i64,
    pub old_weight: f64,
    pub new_weight: f64,
    pub turnover_usd: f64,
    pub engine: &'static str,
}
