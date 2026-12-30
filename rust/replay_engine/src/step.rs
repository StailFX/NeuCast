use std::collections::BTreeMap;

use crate::accounting::Position;
use crate::types::{Balances, Quote, ReplayEvent, Variant};

pub const CAPITAL_USD: f64 = 10_000.0;
const MAX_SPREAD_BPS: f64 = 10_000.0;
const SYMBOLS: [&str; 3] = ["BTCUSDT", "ETHUSDT", "BNBUSDT"];

#[derive(Debug, Default)]
struct Book {
    positions: BTreeMap<String, Position>,
    balances: Balances,
}

#[derive(Debug, Default)]
pub struct ReplayEngine {
    books: BTreeMap<(Option<Variant>, Option<String>), Book>,
}

impl ReplayEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Extended streams send one row per symbol tick per book, including holds.
    /// Only changes of target emit events. Legacy rows have an independent book.
    pub fn step(&mut self, quote: Quote) -> Option<ReplayEvent> {
        if !valid_quote(&quote) {
            return None;
        }
        let variant = quote.variant.or(quote.accounting.then_some(Variant::Books));
        let book = self
            .books
            .entry((variant, quote.horizon.clone()))
            .or_default();
        let mut position = book
            .positions
            .get(&quote.symbol)
            .copied()
            .unwrap_or_default();
        if position.last_ts.is_some_and(|last| quote.ts_sec <= last) {
            return None;
        }

        // Stage changes so an invalid prediction or overflow cannot consume a tick.
        let mut balances = book.balances.clone();
        let old_weight = position.weight;
        position.last_ts = Some(quote.ts_sec);
        let mut fill = None;
        let mut turnover_usd = 0.0;
        if let Some(variant) = variant {
            if quote.seed {
                position.seed(&quote);
                if book.positions.is_empty() {
                    balances = quote.balances.clone();
                }
            } else {
                position.advance(&quote, &mut balances);
                position.weight = position.target(&quote, variant, &mut balances)?;
                if old_weight != position.weight {
                    let (turnover, details) = position.fill(&quote, variant, &mut balances);
                    if !details.equity_usd.values().all(|v| v.is_finite()) {
                        return None;
                    }
                    turnover_usd = turnover;
                    fill = Some(details);
                }
            }
        } else {
            position.weight = quote.weight;
            turnover_usd = (quote.weight - old_weight).abs() * CAPITAL_USD;
        }
        if !turnover_usd.is_finite() || !position.valid(&balances) {
            return None;
        }
        book.balances = balances;
        book.positions.insert(quote.symbol.clone(), position);
        if quote.seed || old_weight == position.weight {
            return None;
        }

        Some(ReplayEvent {
            symbol: quote.symbol,
            horizon: quote.horizon,
            ts_sec: quote.ts_sec,
            old_weight,
            new_weight: position.weight,
            turnover_usd,
            engine: "rust",
            fill,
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
