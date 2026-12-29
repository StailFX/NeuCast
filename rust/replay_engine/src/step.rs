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
    books: BTreeMap<String, Book>,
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

        let book = self.books.entry(quote.symbol.clone()).or_default();
        if book.last_ts_sec.is_some_and(|last| quote.ts_sec <= last) {
            return None;
        }

        let old_weight = book.weight;
        let turnover_usd = (quote.weight - old_weight).abs() * CAPITAL_USD;
        if !turnover_usd.is_finite() {
            return None;
        }
        book.last_ts_sec = Some(quote.ts_sec);
        if old_weight == quote.weight {
            return None;
        }
        book.weight = quote.weight;

        Some(ReplayEvent {
            symbol: quote.symbol,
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
        && quote.ts_sec >= 0
        && quote.microprice.is_finite()
        && quote.microprice > 0.0
        && quote.spread_bps.is_finite()
        && (0.0..MAX_SPREAD_BPS).contains(&quote.spread_bps)
        && quote.weight.is_finite()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Quote;

    fn quote(ts_sec: i64, weight: f64) -> Quote {
        Quote {
            symbol: "BTCUSDT".to_owned(),
            ts_sec,
            microprice: 100.0,
            spread_bps: 1.0,
            weight,
        }
    }

    #[test]
    fn emits_only_target_changes_with_fixed_capital_turnover() {
        let mut engine = ReplayEngine::new();
        assert_eq!(engine.step(quote(1, 0.25)).unwrap().turnover_usd, 2_500.0);
        assert!(engine.step(quote(2, 0.25)).is_none());
        assert_eq!(engine.step(quote(3, -0.10)).unwrap().turnover_usd, 3_500.0);
    }

    #[test]
    fn rejects_invalid_and_out_of_order_quotes_without_state_change() {
        let mut engine = ReplayEngine::new();
        assert!(engine.step(quote(2, 0.1)).is_some());
        assert!(engine.step(quote(1, 0.2)).is_none());
        let mut bad = quote(3, 0.3);
        bad.microprice = 0.0;
        assert!(engine.step(bad).is_none());
        assert_eq!(engine.step(quote(4, 0.2)).unwrap().old_weight, 0.1);
    }

    #[test]
    fn rejects_weight_that_would_make_turnover_non_finite() {
        let mut engine = ReplayEngine::new();
        assert!(engine.step(quote(1, f64::MAX)).is_none());
        assert!(engine.step(quote(1, 0.1)).is_some());
    }
}
