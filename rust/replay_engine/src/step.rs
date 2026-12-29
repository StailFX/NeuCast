use std::collections::BTreeMap;

use crate::types::{Quote, ReplayEvent};

pub const CAPITAL_USD: f64 = 10_000.0;
const MAX_SPREAD_BPS: f64 = 10_000.0;
const SYMBOLS: [&str; 3] = ["BTCUSDT", "ETHUSDT", "BNBUSDT"];

#[derive(Debug, Default)]
struct Book {
    last_ts_sec: Option<i64>,
    weight: f64,
}

#[derive(Debug, Default)]
pub struct ReplayEngine {
    books: BTreeMap<(Option<String>, String), Book>,
}

impl ReplayEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply one closed quote. Invalid input is rejected without changing state.
    pub fn step(&mut self, quote: Quote) -> Option<ReplayEvent> {
        if !valid_quote(&quote) {
            return None;
        }

        let key = (quote.horizon.clone(), quote.symbol.clone());
        let book = self.books.entry(key).or_default();
        if book.last_ts_sec.is_some_and(|last| quote.ts_sec <= last) {
            return None;
        }

        let old_weight = book.weight;
        let turnover_usd = (quote.weight - old_weight).abs() * CAPITAL_USD;
        if !turnover_usd.is_finite() {
            return None;
        }
        book.last_ts_sec = Some(quote.ts_sec);
        book.weight = quote.weight;
        if quote.seed || old_weight == quote.weight {
            return None;
        }

        Some(ReplayEvent {
            symbol: quote.symbol,
            horizon: quote.horizon,
            ts_sec: quote.ts_sec,
            old_weight,
            new_weight: book.weight,
            turnover_usd,
            engine: "rust",
        })
    }
}

fn valid_quote(quote: &Quote) -> bool {
    SYMBOLS.contains(&quote.symbol.as_str())
        && matches!(quote.horizon.as_deref(), None | Some("1m" | "5m" | "15m"))
        && quote.ts_sec >= 0
        && (!quote.seed || quote.ts_sec == 0)
        && quote.microprice.is_finite()
        && quote.microprice > 0.0
        && quote.spread_bps.is_finite()
        && (0.0..MAX_SPREAD_BPS).contains(&quote.spread_bps)
        && quote.weight.is_finite()
}
