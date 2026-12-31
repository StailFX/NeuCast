//! Native SIM-only pre-trade risk guard with exact behavioral parity to
//! `app/highfreq/stream/risk_guard.py`.
//!
//! Single-writer SIM guard: approval commits the target immediately as a
//! dry-run fill. Live order routing is strictly prohibited.

use std::collections::VecDeque;

use serde::Serialize;
use serde_json::{json, Value};

use crate::types::Symbol;

const MS_PER_DAY: i64 = 86_400_000;
const RATE_WINDOW_10S_MS: i128 = 10_000;
const RATE_WINDOW_60S_MS: i128 = 60_000;
const MAX_CLIENT_ORDER_ID_LEN: usize = 36;

/// Canonical rejection reasons in alphabetical order (matches Python `_REJECTION_REASONS`).
pub const REJECTION_REASONS: [&str; 9] = [
    "daily_turnover_cap",
    "duplicate_intent",
    "gross_notional_cap",
    "kill_switch",
    "no_change",
    "rate_limit",
    "spread_circuit_breaker",
    "stale_quote",
    "symbol_notional_cap",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum RejectionReason {
    DailyTurnoverCap = 0,
    DuplicateIntent = 1,
    GrossNotionalCap = 2,
    KillSwitch = 3,
    NoChange = 4,
    RateLimit = 5,
    SpreadCircuitBreaker = 6,
    StaleQuote = 7,
    SymbolNotionalCap = 8,
}

impl RejectionReason {
    const fn as_str(self) -> &'static str {
        REJECTION_REASONS[self as usize]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Horizon {
    M1 = 0,
    M5 = 1,
    M15 = 2,
}

impl Horizon {
    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Horizon::M1 => "1m",
            Horizon::M5 => "5m",
            Horizon::M15 => "15m",
        }
    }

    pub fn from_exact(s: &str) -> Option<Self> {
        match s {
            "1m" => Some(Horizon::M1),
            "5m" => Some(Horizon::M5),
            "15m" => Some(Horizon::M15),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BookKey {
    pub symbol: Symbol,
    pub horizon: Horizon,
}

impl BookKey {
    pub const fn new(symbol: Symbol, horizon: Horizon) -> Self {
        Self { symbol, horizon }
    }

    pub fn from_strs(symbol: &str, horizon: &str) -> Option<Self> {
        Some(Self {
            symbol: Symbol::from_exact(symbol)?,
            horizon: Horizon::from_exact(horizon)?,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RiskLimits {
    pub max_symbol_notional_usd: f64,
    pub max_total_symbol_notional_usd: f64,
    pub max_gross_notional_usd: f64,
    pub max_daily_drawdown_usd: f64,
    pub max_orders_per_10s: usize,
    pub max_orders_per_60s: usize,
    pub max_quote_age_ms: i64,
    pub max_spread_bps: f64,
    pub max_daily_turnover_usd: Option<f64>,
}

impl Default for RiskLimits {
    fn default() -> Self {
        Self {
            max_symbol_notional_usd: 3_500.0,
            max_total_symbol_notional_usd: 6_000.0,
            max_gross_notional_usd: 10_000.0,
            max_daily_drawdown_usd: 300.0,
            max_orders_per_10s: 12,
            max_orders_per_60s: 45,
            max_quote_age_ms: 500,
            max_spread_bps: 25.0,
            max_daily_turnover_usd: None,
        }
    }
}

impl RiskLimits {
    pub fn validate(&self) -> Result<(), String> {
        let check_pos_f64 = |name: &str, val: f64| -> Result<(), String> {
            if !val.is_finite() || val <= 0.0 {
                return Err(format!("Invalid {name}"));
            }
            Ok(())
        };
        check_pos_f64("max_symbol_notional_usd", self.max_symbol_notional_usd)?;
        check_pos_f64(
            "max_total_symbol_notional_usd",
            self.max_total_symbol_notional_usd,
        )?;
        check_pos_f64("max_gross_notional_usd", self.max_gross_notional_usd)?;
        check_pos_f64("max_daily_drawdown_usd", self.max_daily_drawdown_usd)?;
        if self.max_orders_per_10s == 0 {
            return Err("Invalid max_orders_per_10s".to_string());
        }
        if self.max_orders_per_60s == 0 {
            return Err("Invalid max_orders_per_60s".to_string());
        }
        if self.max_quote_age_ms <= 0 {
            return Err("Invalid max_quote_age_ms".to_string());
        }
        check_pos_f64("max_spread_bps", self.max_spread_bps)?;
        if let Some(cap) = self.max_daily_turnover_usd {
            check_pos_f64("max_daily_turnover_usd", cap)?;
        }
        Ok(())
    }

    pub fn from_json(value: &Value) -> Result<Self, String> {
        let Some(obj) = value.as_object() else {
            return Err("Invalid limits: expected JSON object".to_string());
        };
        let mut limits = Self::default();
        for (key, val) in obj {
            match key.as_str() {
                "max_symbol_notional_usd" => {
                    limits.max_symbol_notional_usd =
                        json_finite_f64(val).ok_or_else(|| format!("Invalid {key}"))?;
                }
                "max_total_symbol_notional_usd" => {
                    limits.max_total_symbol_notional_usd =
                        json_finite_f64(val).ok_or_else(|| format!("Invalid {key}"))?;
                }
                "max_gross_notional_usd" => {
                    limits.max_gross_notional_usd =
                        json_finite_f64(val).ok_or_else(|| format!("Invalid {key}"))?;
                }
                "max_daily_drawdown_usd" => {
                    limits.max_daily_drawdown_usd =
                        json_finite_f64(val).ok_or_else(|| format!("Invalid {key}"))?;
                }
                "max_orders_per_10s" => {
                    let v = json_strict_i64(val).ok_or_else(|| format!("Invalid {key}"))?;
                    if v <= 0 {
                        return Err(format!("Invalid {key}"));
                    }
                    limits.max_orders_per_10s =
                        usize::try_from(v).map_err(|_| format!("Invalid {key}"))?;
                }
                "max_orders_per_60s" => {
                    let v = json_strict_i64(val).ok_or_else(|| format!("Invalid {key}"))?;
                    if v <= 0 {
                        return Err(format!("Invalid {key}"));
                    }
                    limits.max_orders_per_60s =
                        usize::try_from(v).map_err(|_| format!("Invalid {key}"))?;
                }
                "max_quote_age_ms" => {
                    limits.max_quote_age_ms =
                        json_strict_i64(val).ok_or_else(|| format!("Invalid {key}"))?;
                }
                "max_spread_bps" => {
                    limits.max_spread_bps =
                        json_finite_f64(val).ok_or_else(|| format!("Invalid {key}"))?;
                }
                "max_daily_turnover_usd" => {
                    if val.is_null() {
                        limits.max_daily_turnover_usd = None;
                    } else {
                        limits.max_daily_turnover_usd =
                            Some(json_finite_f64(val).ok_or_else(|| format!("Invalid {key}"))?);
                    }
                }
                _ => return Err(format!("Unknown risk limit field: {key}")),
            }
        }
        limits.validate()?;
        Ok(limits)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RiskDecision {
    pub allowed: bool,
    pub reason: &'static str,
    pub approved_units: Option<f64>,
    pub client_order_id: Option<String>,
    pub clamped_to_flatten: bool,
}

impl RiskDecision {
    pub const fn rejected(reason: &'static str) -> Self {
        Self {
            allowed: false,
            reason,
            approved_units: None,
            client_order_id: None,
            clamped_to_flatten: false,
        }
    }

    pub fn approved(units: f64, client_order_id: String, clamped_to_flatten: bool) -> Self {
        Self {
            allowed: true,
            reason: "approved",
            approved_units: Some(units),
            client_order_id: Some(client_order_id),
            clamped_to_flatten,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EvaluateRequest<'a> {
    pub symbol: &'a str,
    pub horizon: &'a str,
    pub close_sec: i64,
    pub target_units: f64,
    pub mid_price: f64,
    pub quote_age_ms: i64,
    pub spread_bps: f64,
    pub now_ms: i64,
    pub equity_usd: f64,
    pub attempt: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReconcileDiscrepancy {
    pub symbol: Symbol,
    pub horizon: Horizon,
    pub delta: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReconcileReport {
    pub discrepancies: Vec<ReconcileDiscrepancy>,
    pub reason: &'static str,
    pub kill_switch_active: bool,
}

impl ReconcileReport {
    pub fn to_json(&self) -> Value {
        let discrepancies: Vec<Value> = self
            .discrepancies
            .iter()
            .map(|d| {
                json!({
                    "symbol": d.symbol.as_str(),
                    "horizon": d.horizon.as_str(),
                    "delta": d.delta,
                })
            })
            .collect();
        json!({
            "type": "risk_reconcile_result",
            "reason": self.reason,
            "kill_switch_active": self.kill_switch_active,
            "discrepancies": discrepancies,
        })
    }
}

pub struct PreTradeRiskGuard {
    is_dry_run_only: bool,
    limits: RiskLimits,
    /// Insertion-ordered positions (max 9 entries) to preserve exact Python dict
    /// iteration order in exposure gating and floating-point summation.
    positions: Vec<(BookKey, f64)>,
    /// Per-symbol `(mid_price, expiry_ms)` using `i128` expiry to avoid overflow.
    marks: [Option<(f64, i128)>; 3],
    /// Last committed/reserved `close_sec` per `(symbol, horizon)`, `-1` if none.
    last_close: [[i64; 3]; 3],
    orders: VecDeque<i64>,
    rejected: [u64; 9],
    approved: u64,
    now: i64,
    equity: f64,
    high: f64,
    daily_turnover_usd: f64,
    drawdown: bool,
    mismatch: bool,
    pending: bool,
}

impl PreTradeRiskGuard {
    pub fn new(limits: RiskLimits, is_dry_run_only: bool) -> Result<Self, String> {
        if !is_dry_run_only {
            return Err("Live order routing is prohibited outside Gate G6".to_string());
        }
        limits.validate()?;
        Ok(Self {
            is_dry_run_only: true,
            limits,
            positions: Vec::with_capacity(9),
            marks: [None; 3],
            last_close: [[-1; 3]; 3],
            orders: VecDeque::new(),
            rejected: [0; 9],
            approved: 0,
            now: -1,
            equity: 0.0,
            high: 0.0,
            daily_turnover_usd: 0.0,
            drawdown: false,
            mismatch: false,
            pending: false,
        })
    }

    pub fn dry_run(limits: RiskLimits) -> Result<Self, String> {
        Self::new(limits, true)
    }

    pub const fn is_dry_run_only(&self) -> bool {
        self.is_dry_run_only
    }

    pub const fn limits(&self) -> &RiskLimits {
        &self.limits
    }

    pub const fn kill_switch_active(&self) -> bool {
        self.drawdown || self.mismatch || self.pending
    }

    pub const fn daily_turnover_usd(&self) -> f64 {
        self.daily_turnover_usd
    }

    pub const fn approved_total(&self) -> u64 {
        self.approved
    }

    pub fn position(&self, symbol: Symbol, horizon: Horizon) -> f64 {
        self.get_position(BookKey::new(symbol, horizon))
    }

    pub fn reset_kill_switch(&mut self, operator_reason: &str) -> Result<(), String> {
        if operator_reason.trim().is_empty() {
            return Err("Operator reason required".to_string());
        }
        self.drawdown = false;
        self.mismatch = false;
        if self.now >= 0 {
            self.high = self.equity;
        }
        Ok(())
    }

    fn get_position(&self, key: BookKey) -> f64 {
        self.positions
            .iter()
            .find(|(k, _)| *k == key)
            .map_or(0.0, |(_, u)| *u)
    }

    fn set_position(&mut self, key: BookKey, units: f64) {
        if let Some((_, existing)) = self.positions.iter_mut().find(|(k, _)| *k == key) {
            *existing = units;
        } else {
            self.positions.push((key, units));
        }
    }

    fn observe(&mut self, now_ms: i64, equity_usd: f64) -> Result<(), String> {
        if now_ms < self.now.max(0) || !equity_usd.is_finite() {
            return Err("Invalid clock or equity".to_string());
        }
        // Use Euclidean division to match Python floor division:
        // (-1).div_euclid(86_400_000) == -1 != 0.div_euclid(86_400_000) == 0.
        if now_ms.div_euclid(MS_PER_DAY) != self.now.div_euclid(MS_PER_DAY) {
            self.daily_turnover_usd = 0.0;
            if !self.kill_switch_active() {
                self.high = equity_usd;
            }
        }
        self.now = now_ms;
        self.equity = equity_usd;
        self.high = self.high.max(equity_usd);
        if equity_usd <= 0.0 || equity_usd <= self.high - self.limits.max_daily_drawdown_usd {
            self.drawdown = true;
        }
        Ok(())
    }

    fn reject(&mut self, reason: RejectionReason) -> RiskDecision {
        self.rejected[reason as usize] += 1;
        RiskDecision::rejected(reason.as_str())
    }

    fn exposure_gate(
        &self,
        book: BookKey,
        target: f64,
        spread_bps: f64,
    ) -> Option<RejectionReason> {
        if spread_bps > self.limits.max_spread_bps {
            return Some(RejectionReason::SpreadCircuitBreaker);
        }
        // Mirror Python `{**self._positions, book: target}` insertion order.
        let mut totals: Vec<(Symbol, f64)> = Vec::with_capacity(3);
        let mut seen_book = false;
        let now_i128 = i128::from(self.now);

        let mut check_entry = |key: BookKey, units: f64| -> Option<RejectionReason> {
            if units == 0.0 {
                return None;
            }
            let (price, expiry) = match self.marks[key.symbol.index()] {
                Some(mark) if now_i128 <= mark.1 => mark,
                _ => return Some(RejectionReason::StaleQuote),
            };
            let _ = expiry;
            let usd = units.abs() * price;
            if usd.is_nan() {
                return Some(RejectionReason::StaleQuote);
            }
            let sym_total = if let Some((_, total)) =
                totals.iter_mut().find(|(sym, _)| *sym == key.symbol)
            {
                *total += usd;
                *total
            } else {
                totals.push((key.symbol, usd));
                usd
            };
            if usd > self.limits.max_symbol_notional_usd
                || sym_total > self.limits.max_total_symbol_notional_usd
            {
                return Some(RejectionReason::SymbolNotionalCap);
            }
            None
        };

        for &(k, u) in &self.positions {
            let units = if k == book {
                seen_book = true;
                target
            } else {
                u
            };
            if let Some(reason) = check_entry(k, units) {
                return Some(reason);
            }
        }
        if !seen_book {
            if let Some(reason) = check_entry(book, target) {
                return Some(reason);
            }
        }

        let gross: f64 = totals.iter().map(|(_, v)| *v).sum();
        if gross > self.limits.max_gross_notional_usd {
            return Some(RejectionReason::GrossNotionalCap);
        }
        None
    }

    pub fn update_mark(
        &mut self,
        symbol: &str,
        mid_price: f64,
        quote_age_ms: i64,
        now_ms: i64,
    ) -> bool {
        let Some(sym) = Symbol::from_exact(symbol) else {
            return false;
        };
        if !mid_price.is_finite()
            || mid_price <= 0.0
            || quote_age_ms < 0
            || now_ms < self.now.max(0)
            || quote_age_ms > self.limits.max_quote_age_ms
        {
            return false;
        }
        let expiry = i128::from(now_ms) - i128::from(quote_age_ms)
            + i128::from(self.limits.max_quote_age_ms);
        self.marks[sym.index()] = Some((mid_price, expiry));
        true
    }

    pub fn update_mark_json(&mut self, cmd: &Value) -> bool {
        let Some(symbol) = cmd.get("symbol").and_then(Value::as_str) else {
            return false;
        };
        let Some(mid_price) = cmd.get("mid_price").and_then(json_finite_f64) else {
            return false;
        };
        let Some(quote_age_ms) = cmd.get("quote_age_ms").and_then(json_strict_i64) else {
            return false;
        };
        let Some(now_ms) = cmd.get("now_ms").and_then(json_strict_i64) else {
            return false;
        };
        self.update_mark(symbol, mid_price, quote_age_ms, now_ms)
    }

    pub fn evaluate(&mut self, req: EvaluateRequest<'_>) -> RiskDecision {
        // Step 1: validate book, target_units, close_sec, attempt, client_order_id.
        // Malformed requests must not mutate clock, state, or counters.
        let Some(key) = BookKey::from_strs(req.symbol, req.horizon) else {
            return RiskDecision::rejected("invalid_input");
        };
        if !req.target_units.is_finite() || req.close_sec < 0 || req.attempt < 0 {
            return RiskDecision::rejected("invalid_input");
        }
        let Some(order_id) = format_client_order_id(key, req.close_sec, req.attempt) else {
            return RiskDecision::rejected("invalid_input");
        };

        // Step 2: validate quote fields.
        if !req.mid_price.is_finite()
            || req.mid_price <= 0.0
            || !req.spread_bps.is_finite()
            || req.spread_bps < 0.0
            || req.quote_age_ms < 0
        {
            return RiskDecision::rejected("invalid_quote");
        }

        // Step 3: observe clock & equity (monotonic, UTC day rollover, drawdown).
        if self.observe(req.now_ms, req.equity_usd).is_err() {
            return RiskDecision::rejected("invalid_input");
        }

        // Step 4: quote freshness.
        if req.quote_age_ms > self.limits.max_quote_age_ms {
            return self.reject(RejectionReason::StaleQuote);
        }

        // Step 5: refresh symbol mark price & expiry.
        let expiry = i128::from(req.now_ms) - i128::from(req.quote_age_ms)
            + i128::from(self.limits.max_quote_age_ms);
        self.marks[key.symbol.index()] = Some((req.mid_price, expiry));

        // Step 6: duplicate / regressive close_sec check.
        if req.close_sec <= self.last_close[key.symbol.index()][key.horizon.index()] {
            return self.reject(RejectionReason::DuplicateIntent);
        }

        // Step 7: no-op check.
        let old = self.get_position(key);
        let mut target_units = req.target_units;
        if target_units == old {
            return self.reject(RejectionReason::NoChange);
        }

        // Step 8: flip / risk-increase checks (exact priority order).
        let flip = (old < 0.0 && target_units > 0.0) || (target_units < 0.0 && old > 0.0);
        let clamp = flip && self.kill_switch_active();
        if clamp {
            target_units = 0.0;
        } else if flip || target_units.abs() > old.abs() {
            if self.kill_switch_active() {
                return self.reject(RejectionReason::KillSwitch);
            }
            if let Some(cap) = self.limits.max_daily_turnover_usd {
                if self.daily_turnover_usd + (target_units - old).abs() * req.mid_price > cap {
                    return self.reject(RejectionReason::DailyTurnoverCap);
                }
            }
            if let Some(reason) = self.exposure_gate(key, target_units, req.spread_bps) {
                return self.reject(reason);
            }
        }

        // Step 9: sliding-window rate limits (60s and 10s).
        let now_i128 = i128::from(req.now_ms);
        while self
            .orders
            .front()
            .is_some_and(|&ts| i128::from(ts) <= now_i128 - RATE_WINDOW_60S_MS)
        {
            self.orders.pop_front();
        }
        let n10 = self.limits.max_orders_per_10s;
        let len = self.orders.len();
        if len >= self.limits.max_orders_per_60s
            || (len >= n10 && i128::from(self.orders[len - n10]) > now_i128 - RATE_WINDOW_10S_MS)
        {
            return self.reject(RejectionReason::RateLimit);
        }

        // Step 10: commit approval.
        self.orders.push_back(req.now_ms);
        self.approved += 1;
        self.daily_turnover_usd += (target_units - old).abs() * req.mid_price;
        self.last_close[key.symbol.index()][key.horizon.index()] = req.close_sec;
        self.set_position(key, target_units);

        RiskDecision::approved(target_units, order_id, clamp)
    }

    /// Evaluate a `risk_evaluate` JSON command with exact Python validation order
    /// (`invalid_input` before `invalid_quote`, before clock/equity `invalid_input`).
    pub fn evaluate_json(&mut self, cmd: &Value) -> RiskDecision {
        // Step A: book, target_units, close_sec, attempt, order_id.
        let Some(symbol) = cmd.get("symbol").and_then(Value::as_str) else {
            return RiskDecision::rejected("invalid_input");
        };
        let Some(horizon) = cmd.get("horizon").and_then(Value::as_str) else {
            return RiskDecision::rejected("invalid_input");
        };
        let Some(key) = BookKey::from_strs(symbol, horizon) else {
            return RiskDecision::rejected("invalid_input");
        };
        let Some(target_units) = cmd.get("target_units").and_then(json_finite_f64) else {
            return RiskDecision::rejected("invalid_input");
        };
        let Some(close_sec) = cmd
            .get("close_sec")
            .and_then(json_strict_i64)
            .filter(|&v| v >= 0)
        else {
            return RiskDecision::rejected("invalid_input");
        };
        let attempt = match cmd.get("attempt") {
            None => 0,
            Some(v) => match json_strict_i64(v).filter(|&a| a >= 0) {
                Some(a) => a,
                None => return RiskDecision::rejected("invalid_input"),
            },
        };
        if format_client_order_id(key, close_sec, attempt).is_none() {
            return RiskDecision::rejected("invalid_input");
        }

        // Step B: quote validation.
        let Some(mid_price) = cmd
            .get("mid_price")
            .and_then(json_finite_f64)
            .filter(|&p| p > 0.0)
        else {
            return RiskDecision::rejected("invalid_quote");
        };
        let Some(spread_bps) = cmd
            .get("spread_bps")
            .and_then(json_finite_f64)
            .filter(|&s| s >= 0.0)
        else {
            return RiskDecision::rejected("invalid_quote");
        };
        let Some(quote_age_ms) = cmd
            .get("quote_age_ms")
            .and_then(json_strict_i64)
            .filter(|&a| a >= 0)
        else {
            return RiskDecision::rejected("invalid_quote");
        };

        // Step C: clock and equity.
        let Some(now_ms) = cmd.get("now_ms").and_then(json_strict_i64) else {
            return RiskDecision::rejected("invalid_input");
        };
        let Some(equity_usd) = cmd.get("equity_usd").and_then(json_finite_f64) else {
            return RiskDecision::rejected("invalid_input");
        };

        self.evaluate(EvaluateRequest {
            symbol,
            horizon,
            close_sec,
            target_units,
            mid_price,
            quote_age_ms,
            spread_bps,
            now_ms,
            equity_usd,
            attempt,
        })
    }

    /// Evaluate an inline `"risk"` object attached to a `sim_target` command.
    pub fn evaluate_sim_target_json(&mut self, cmd: &Value, risk: &Value) -> RiskDecision {
        if !risk.is_object() {
            return RiskDecision::rejected("invalid_input");
        }
        let Some(symbol) = cmd.get("symbol").and_then(Value::as_str) else {
            return RiskDecision::rejected("invalid_input");
        };
        let Some(horizon) = cmd.get("horizon").and_then(Value::as_str) else {
            return RiskDecision::rejected("invalid_input");
        };
        let Some(key) = BookKey::from_strs(symbol, horizon) else {
            return RiskDecision::rejected("invalid_input");
        };
        let explicit_units = match risk.get("target_units") {
            Some(v) => match json_finite_f64(v) {
                Some(u) => Some(u),
                None => return RiskDecision::rejected("invalid_input"),
            },
            None => None,
        };
        let weight = if explicit_units.is_none() {
            match cmd.get("weight").and_then(json_finite_f64) {
                Some(w) => Some(w),
                None => return RiskDecision::rejected("invalid_input"),
            }
        } else {
            None
        };
        let Some(close_sec) = cmd
            .get("close_sec")
            .and_then(json_strict_i64)
            .filter(|&v| v >= 0)
        else {
            return RiskDecision::rejected("invalid_input");
        };
        let attempt = match risk.get("attempt") {
            None => 0,
            Some(v) => match json_strict_i64(v).filter(|&a| a >= 0) {
                Some(a) => a,
                None => return RiskDecision::rejected("invalid_input"),
            },
        };
        if format_client_order_id(key, close_sec, attempt).is_none() {
            return RiskDecision::rejected("invalid_input");
        }

        // Step B: quote validation.
        let Some(mid_price) = risk
            .get("mid_price")
            .and_then(json_finite_f64)
            .filter(|&p| p > 0.0)
        else {
            return RiskDecision::rejected("invalid_quote");
        };
        let Some(spread_bps) = risk
            .get("spread_bps")
            .and_then(json_finite_f64)
            .filter(|&s| s >= 0.0)
        else {
            return RiskDecision::rejected("invalid_quote");
        };
        let Some(quote_age_ms) = risk
            .get("quote_age_ms")
            .and_then(json_strict_i64)
            .filter(|&a| a >= 0)
        else {
            return RiskDecision::rejected("invalid_quote");
        };

        let target_units = match explicit_units {
            Some(u) => u,
            None => {
                let u = weight.unwrap_or(0.0) * 10_000.0 / mid_price;
                if !u.is_finite() {
                    return RiskDecision::rejected("invalid_input");
                }
                u
            }
        };

        // Step C: clock and equity.
        let now_val = risk.get("now_ms").or_else(|| cmd.get("decision_ms"));
        let Some(now_ms) = now_val.and_then(json_strict_i64) else {
            return RiskDecision::rejected("invalid_input");
        };
        let Some(equity_usd) = risk.get("equity_usd").and_then(json_finite_f64) else {
            return RiskDecision::rejected("invalid_input");
        };

        self.evaluate(EvaluateRequest {
            symbol,
            horizon,
            close_sec,
            target_units,
            mid_price,
            quote_age_ms,
            spread_bps,
            now_ms,
            equity_usd,
            attempt,
        })
    }

    pub fn reconcile_positions(
        &mut self,
        venue_positions: &[(&str, &str, f64)],
        equity_usd: f64,
        now_ms: i64,
        tolerance: f64,
        accept_authoritative: bool,
        open_orders: &[(&str, &str, i64)],
    ) -> Result<ReconcileReport, String> {
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err("Invalid reconciliation".to_string());
        }
        let mut parsed_venue: Vec<(BookKey, f64)> = Vec::with_capacity(venue_positions.len());
        for &(sym, hz, units) in venue_positions {
            let Some(key) = BookKey::from_strs(sym, hz) else {
                return Err("Invalid reconciliation".to_string());
            };
            if !units.is_finite() {
                return Err("Invalid reconciliation".to_string());
            }
            if let Some((_, existing)) = parsed_venue.iter_mut().find(|(k, _)| *k == key) {
                *existing = units;
            } else {
                parsed_venue.push((key, units));
            }
        }

        let mut closes = self.last_close;
        for &(sym, hz, close_sec) in open_orders {
            let Some(key) = BookKey::from_strs(sym, hz) else {
                return Err("Invalid open order".to_string());
            };
            if close_sec < 0 {
                return Err("Invalid open order".to_string());
            }
            let slot = &mut closes[key.symbol.index()][key.horizon.index()];
            *slot = (*slot).max(close_sec);
        }

        self.observe(now_ms, equity_usd)?;

        let mut union_keys: Vec<BookKey> = Vec::with_capacity(9);
        for &(k, _) in &self.positions {
            if !union_keys.contains(&k) {
                union_keys.push(k);
            }
        }
        for &(k, _) in &parsed_venue {
            if !union_keys.contains(&k) {
                union_keys.push(k);
            }
        }

        let mut discrepancies = Vec::new();
        for key in union_keys {
            let venue_u = parsed_venue
                .iter()
                .find(|(k, _)| *k == key)
                .map_or(0.0, |(_, u)| *u);
            let old_u = self.get_position(key);
            let delta = venue_u - old_u;
            if delta.abs() > tolerance {
                discrepancies.push(ReconcileDiscrepancy {
                    symbol: key.symbol,
                    horizon: key.horizon,
                    delta,
                });
            }
        }

        self.positions = parsed_venue;
        self.last_close = closes;
        self.pending = !open_orders.is_empty();
        let mismatch = !discrepancies.is_empty() && !accept_authoritative;
        self.mismatch |= mismatch;

        Ok(ReconcileReport {
            discrepancies,
            reason: if mismatch {
                "reconciliation_mismatch"
            } else {
                "reconciled"
            },
            kill_switch_active: self.kill_switch_active(),
        })
    }

    pub fn reconcile_json(&mut self, cmd: &Value) -> Result<ReconcileReport, String> {
        let tolerance = match cmd.get("tolerance") {
            None => 1e-9,
            Some(v) => json_finite_f64(v).ok_or_else(|| "Invalid reconciliation".to_string())?,
        };
        let accept_authoritative = match cmd.get("accept_authoritative") {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| "Invalid reconciliation".to_string())?,
        };
        let equity_usd = cmd
            .get("equity_usd")
            .and_then(json_finite_f64)
            .ok_or_else(|| "Invalid clock or equity".to_string())?;
        let now_ms = cmd
            .get("now_ms")
            .and_then(json_strict_i64)
            .ok_or_else(|| "Invalid clock or equity".to_string())?;

        // Parse venue_positions: accepts array of {"symbol","horizon","units"},
        // array of [symbol, horizon, units], or object {"BTCUSDT:1m": units}.
        let mut owned_venue: Vec<(String, String, f64)> = Vec::new();
        match cmd.get("venue_positions") {
            Some(Value::Array(items)) => {
                for item in items {
                    if let Some(obj) = item.as_object() {
                        let s = obj
                            .get("symbol")
                            .and_then(Value::as_str)
                            .ok_or_else(|| "Invalid reconciliation".to_string())?;
                        let h = obj
                            .get("horizon")
                            .and_then(Value::as_str)
                            .ok_or_else(|| "Invalid reconciliation".to_string())?;
                        let u = obj
                            .get("units")
                            .and_then(json_finite_f64)
                            .ok_or_else(|| "Invalid reconciliation".to_string())?;
                        owned_venue.push((s.to_owned(), h.to_owned(), u));
                    } else if let Some(arr) = item.as_array() {
                        if arr.len() != 3 {
                            return Err("Invalid reconciliation".to_string());
                        }
                        let s = arr[0]
                            .as_str()
                            .ok_or_else(|| "Invalid reconciliation".to_string())?;
                        let h = arr[1]
                            .as_str()
                            .ok_or_else(|| "Invalid reconciliation".to_string())?;
                        let u = json_finite_f64(&arr[2])
                            .ok_or_else(|| "Invalid reconciliation".to_string())?;
                        owned_venue.push((s.to_owned(), h.to_owned(), u));
                    } else {
                        return Err("Invalid reconciliation".to_string());
                    }
                }
            }
            Some(Value::Object(map)) => {
                for (k, v) in map {
                    let Some((s, h)) = k.split_once(':').or_else(|| k.split_once('/')) else {
                        return Err("Invalid reconciliation".to_string());
                    };
                    let u =
                        json_finite_f64(v).ok_or_else(|| "Invalid reconciliation".to_string())?;
                    owned_venue.push((s.to_owned(), h.to_owned(), u));
                }
            }
            _ => return Err("Invalid reconciliation".to_string()),
        }

        // Parse open_orders: optional array of {"symbol","horizon","close_sec"} or [s, h, close_sec].
        let mut owned_orders: Vec<(String, String, i64)> = Vec::new();
        if let Some(raw_orders) = cmd.get("open_orders") {
            let Some(items) = raw_orders.as_array() else {
                return Err("Invalid open order".to_string());
            };
            for item in items {
                if let Some(obj) = item.as_object() {
                    let s = obj
                        .get("symbol")
                        .and_then(Value::as_str)
                        .ok_or_else(|| "Invalid open order".to_string())?;
                    let h = obj
                        .get("horizon")
                        .and_then(Value::as_str)
                        .ok_or_else(|| "Invalid open order".to_string())?;
                    let c = obj
                        .get("close_sec")
                        .and_then(json_strict_i64)
                        .ok_or_else(|| "Invalid open order".to_string())?;
                    owned_orders.push((s.to_owned(), h.to_owned(), c));
                } else if let Some(arr) = item.as_array() {
                    if arr.len() != 3 {
                        return Err("Invalid open order".to_string());
                    }
                    let s = arr[0]
                        .as_str()
                        .ok_or_else(|| "Invalid open order".to_string())?;
                    let h = arr[1]
                        .as_str()
                        .ok_or_else(|| "Invalid open order".to_string())?;
                    let c = json_strict_i64(&arr[2])
                        .ok_or_else(|| "Invalid open order".to_string())?;
                    owned_orders.push((s.to_owned(), h.to_owned(), c));
                } else {
                    return Err("Invalid open order".to_string());
                }
            }
        }

        let venue_refs: Vec<(&str, &str, f64)> = owned_venue
            .iter()
            .map(|(s, h, u)| (s.as_str(), h.as_str(), *u))
            .collect();
        let order_refs: Vec<(&str, &str, i64)> = owned_orders
            .iter()
            .map(|(s, h, c)| (s.as_str(), h.as_str(), *c))
            .collect();

        self.reconcile_positions(
            &venue_refs,
            equity_usd,
            now_ms,
            tolerance,
            accept_authoritative,
            &order_refs,
        )
    }

    pub fn format_risk_metrics(&self) -> String {
        let prefix = "neucast_stream_risk_";
        let gross: f64 = self
            .positions
            .iter()
            .filter_map(|&(k, u)| self.marks[k.symbol.index()].map(|(price, _)| u.abs() * price))
            .sum();
        let gross_display = format_prom_f64(gross.min(f64::MAX));
        let ks = if self.kill_switch_active() { 1 } else { 0 };

        let mut lines = Vec::with_capacity(24);
        lines.push(format!(
            "# HELP {prefix}kill_switch_active Whether the risk kill switch is active."
        ));
        lines.push(format!("# TYPE {prefix}kill_switch_active gauge"));
        lines.push(format!("{prefix}kill_switch_active {ks}"));

        lines.push(format!(
            "# HELP {prefix}approved_total Approved simulated orders."
        ));
        lines.push(format!("# TYPE {prefix}approved_total counter"));
        lines.push(format!("{prefix}approved_total {}", self.approved));

        lines.push(format!(
            "# HELP {prefix}gross_notional_usd Gross exposure at last known prices, excluding unpriced positions."
        ));
        lines.push(format!("# TYPE {prefix}gross_notional_usd gauge"));
        lines.push(format!("{prefix}gross_notional_usd {gross_display}"));

        lines.push(format!(
            "# HELP {prefix}rejected_total Simulated orders rejected by risk checks, by reason."
        ));
        lines.push(format!("# TYPE {prefix}rejected_total counter"));
        for (i, reason) in REJECTION_REASONS.iter().enumerate() {
            lines.push(format!(
                "{prefix}rejected_total{{reason=\"{reason}\"}} {}",
                self.rejected[i]
            ));
        }
        let mut out = lines.join("\n");
        out.push('\n');
        out
    }

    pub fn decision_event(&self, decision: &RiskDecision) -> Value {
        json!({
            "type": "risk_decision",
            "allowed": decision.allowed,
            "reason": decision.reason,
            "approved_units": decision.approved_units,
            "client_order_id": decision.client_order_id,
            "clamped_to_flatten": decision.clamped_to_flatten,
            "kill_switch_active": self.kill_switch_active(),
        })
    }
}

fn symbol_base_lower(symbol: Symbol) -> &'static str {
    match symbol {
        Symbol::Btc => "btc",
        Symbol::Eth => "eth",
        Symbol::Bnb => "bnb",
    }
}

fn format_client_order_id(key: BookKey, close_sec: i64, attempt: i64) -> Option<String> {
    let order_id = format!(
        "ncv3_{}_{}_{}_{}",
        symbol_base_lower(key.symbol),
        key.horizon.as_str(),
        close_sec,
        attempt
    );
    if order_id.is_empty() || order_id.len() > MAX_CLIENT_ORDER_ID_LEN {
        return None;
    }
    if !order_id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return None;
    }
    Some(order_id)
}

fn json_finite_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64().filter(|x| x.is_finite()),
        _ => None,
    }
}

fn json_strict_i64(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64(),
        _ => None,
    }
}

fn format_prom_f64(v: f64) -> String {
    let v = if v == 0.0 { 0.0 } else { v.min(f64::MAX) };
    if v == 0.0 {
        return "0.0".to_string();
    }
    if (1e-4..1e16).contains(&v) {
        let s = format!("{v}");
        if s.contains('.') {
            s
        } else {
            format!("{s}.0")
        }
    } else {
        let s = format!("{v:e}");
        if let Some((mantissa, exp_str)) = s.split_once('e') {
            let exp: i32 = exp_str.parse().unwrap_or(0);
            if exp < 0 {
                format!("{mantissa}e-{:02}", exp.unsigned_abs())
            } else {
                format!("{mantissa}e+{exp:02}")
            }
        } else {
            s
        }
    }
}
