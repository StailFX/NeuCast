use crate::step::CAPITAL_USD;
use crate::types::{Balances, Fill, Quote, Variant};

const SLIP_BPS: f64 = 1.0;
const MAKER: f64 = 2.0;
const FEES: [(&str, f64); 4] = [
    ("rebate", -0.5),
    ("zero", 0.0),
    ("maker", MAKER),
    ("retail", 5.0),
];

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Position {
    pub last_ts: Option<i64>,
    pub weight: f64,
    units: f64,
    mid: Option<f64>,
    settlement: Option<(i64, f64)>,
}

impl Position {
    pub fn seed(&mut self, q: &Quote) {
        self.weight = q.weight;
        self.units = q.units.unwrap_or(q.weight * CAPITAL_USD / q.microprice);
        self.mid = Some(q.mid.unwrap_or(q.microprice));
        self.settlement = q.due_ms.zip(q.rate);
    }

    pub fn advance(&mut self, q: &Quote, book: &mut Balances) {
        let now = q.ts_sec.saturating_mul(1000);
        if let Some((_, rate)) = self.settlement.filter(|(due, _)| *due <= now) {
            let mark = q.mark_price.filter(|m| m.is_finite() && *m > 0.0);
            book.funding_usd -= mark.unwrap_or(q.microprice) * rate * self.units;
            self.settlement = None;
        }
        if let (Some(due), Some(rate)) = (q.next_funding_ms, q.funding_rate) {
            if due > now && rate.is_finite() {
                self.settlement = Some((due, rate));
            }
        }
        let prev = self.mid.replace(q.microprice).unwrap_or(q.microprice);
        book.gross_pnl_usd += (q.microprice - prev) * self.units;
    }

    pub fn target(&self, q: &Quote, variant: Variant, book: &mut Balances) -> Option<f64> {
        let flip = self.weight * q.weight < 0.0;
        if variant == Variant::Gated && (flip || q.weight.abs() > self.weight.abs()) {
            let prediction = q.pred_bps.filter(|p| p.is_finite())?;
            if prediction * q.weight.signum() <= q.spread_bps + 2.0 * (SLIP_BPS + MAKER) {
                book.n_blocked = book.n_blocked.checked_add(1)?;
                return Some(if flip { 0.0 } else { self.weight });
            }
        }
        Some(q.weight)
    }

    pub fn fill(&mut self, q: &Quote, variant: Variant, book: &mut Balances) -> (f64, Fill) {
        let units = self.weight * CAPITAL_USD / q.microprice;
        let delta = units - self.units;
        self.units = units;
        let price = q.microprice * (1.0 + ((q.spread_bps / 2.0 + SLIP_BPS) / 1e4).copysign(delta));
        let turnover = delta.abs() * price;
        let notional = delta.abs() * q.microprice;
        book.spread_usd += notional * q.spread_bps / 2e4;
        book.slippage_usd += notional * SLIP_BPS / 1e4;
        let base = CAPITAL_USD + book.gross_pnl_usd + book.funding_usd
            - book.spread_usd
            - book.slippage_usd;
        let mut equity_usd = std::collections::BTreeMap::new();
        for (tier, fee) in FEES {
            let paid = book.fees_usd.entry(tier.to_owned()).or_default();
            *paid += turnover * fee / 1e4;
            equity_usd.insert(tier, base - *paid);
        }
        (
            turnover,
            Fill {
                variant,
                units,
                fill_price: price,
                delta_units: delta,
                equity_usd,
                balances: book.clone(),
            },
        )
    }

    pub fn valid(&self, book: &Balances) -> bool {
        self.units.is_finite() && book.gross_pnl_usd.is_finite() && book.funding_usd.is_finite()
    }
}
