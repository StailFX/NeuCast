//! Native SIM-only pre-trade risk guard with exact behavioral parity to
//! `app/highfreq/stream/risk_guard.py`.
//!
//! Single-writer SIM guard: approval commits the target immediately as a
//! dry-run fill. Live order routing is strictly prohibited.
//!
//! Includes a zero-dependency RFC-8259 raw JSON parser (`RawJson`) that keeps
//! exact numeric lexemes so floating-point values are parsed with Rust stdlib
//! `str::parse::<f64>()` (exact IEEE-754 rounding matching CPython `json.loads`
//! bit-for-bit) and large integer IDs (`0..10^36`) are parsed losslessly as `u128`.

use std::collections::VecDeque;

use serde::Serialize;
use serde_json::{json, Value};

use crate::execution::Execution;
use crate::types::Symbol;

const MS_PER_DAY: i64 = 86_400_000;
const RATE_WINDOW_10S_MS: i128 = 10_000;
const RATE_WINDOW_60S_MS: i128 = 60_000;
const MAX_CLIENT_ORDER_ID_LEN: usize = 36;
const MAX_ID_INT: u128 = 1_000_000_000_000_000_000_000_000_000_000_000_000;
const MAX_JSON_DEPTH: usize = 64;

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

    pub const fn duration_ms(self) -> i64 {
        match self {
            Horizon::M1 => 60_000,
            Horizon::M5 => 300_000,
            Horizon::M15 => 900_000,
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

/// Zero-dependency RFC-8259 JSON representation preserving exact numeric lexemes.
#[derive(Debug, Clone, PartialEq)]
pub enum RawJson<'a> {
    Null,
    Bool(bool),
    Num(&'a str),
    Str(String),
    Array(Vec<RawJson<'a>>),
    Object(Vec<(String, RawJson<'a>)>),
}

impl<'a> RawJson<'a> {
    pub fn parse(input: &'a str) -> Result<Self, String> {
        let mut p = JsonParser::new(input);
        let val = p.parse_value(0)?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err("trailing characters after JSON value".to_string());
        }
        Ok(val)
    }

    pub fn as_object(&self) -> Option<&[(String, RawJson<'a>)]> {
        match self {
            RawJson::Object(entries) => Some(entries),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[RawJson<'a>]> {
        match self {
            RawJson::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            RawJson::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            RawJson::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, RawJson::Null)
    }

    /// Last-key-wins lookup matching Python `json.loads` dict semantics.
    pub fn get(&self, key: &str) -> Option<&RawJson<'a>> {
        let entries = self.as_object()?;
        entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<RawJson<'a>, String> {
        if depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(RawJson::Str),
            Some(b't') => self.expect_lit(b"true").map(|_| RawJson::Bool(true)),
            Some(b'f') => self.expect_lit(b"false").map(|_| RawJson::Bool(false)),
            Some(b'n') => self.expect_lit(b"null").map(|_| RawJson::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(RawJson::Num),
            _ => Err("invalid JSON value".to_string()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err("invalid JSON literal".to_string())
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<RawJson<'a>, String> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(RawJson::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err("expected JSON object key".to_string());
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("expected ':' after object key".to_string());
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(RawJson::Object(entries));
                }
                _ => return Err("expected ',' or '}' in JSON object".to_string()),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<RawJson<'a>, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(RawJson::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(RawJson::Array(items));
                }
                _ => return Err("expected ',' or ']' in JSON array".to_string()),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let Some(slice) = self.bytes.get(self.pos..self.pos + 4) else {
            return Err("truncated unicode escape".to_string());
        };
        if !slice.iter().all(u8::is_ascii_hexdigit) {
            return Err("invalid unicode escape".to_string());
        }
        let hex = std::str::from_utf8(slice).map_err(|_| "invalid unicode escape".to_string())?;
        self.pos += 4;
        u16::from_str_radix(hex, 16).map_err(|_| "invalid unicode escape".to_string())
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err("unterminated escape".to_string());
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err("lone high surrogate".to_string());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("invalid low surrogate".to_string());
                            }
                            let combined =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(combined)
                                .ok_or_else(|| "invalid unicode scalar".to_string())?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err("lone low surrogate".to_string());
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| "invalid unicode scalar".to_string())?;
                            out.push(ch);
                        }
                    }
                    _ => return Err("invalid escape sequence".to_string()),
                }
                chunk_start = self.pos;
                continue;
            }
            if b < 0x20 {
                return Err("unescaped control char in JSON string".to_string());
            }
            self.pos += 1;
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<&'a str, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid JSON number".to_string()),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("invalid JSON number fraction".to_string());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("invalid JSON number exponent".to_string());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(&self.src[start..self.pos])
    }
}

#[derive(Debug, Clone, Copy)]
enum QuoteAge {
    Exact(i64),
    /// Non-negative finite integer larger than `i64::MAX` (e.g. `10^40`),
    /// which Python accepts as a valid integer quote age and treats as stale.
    OversizedFinite,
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

    pub fn from_raw_json(value: &RawJson<'_>) -> Result<Self, String> {
        let Some(entries) = value.as_object() else {
            return Err("Invalid limits: expected JSON object".to_string());
        };
        let mut limits = Self::default();
        for (key, val) in entries {
            match key.as_str() {
                "max_symbol_notional_usd" => {
                    limits.max_symbol_notional_usd =
                        raw_finite_f64(val).ok_or_else(|| format!("Invalid {key}"))?;
                }
                "max_total_symbol_notional_usd" => {
                    limits.max_total_symbol_notional_usd =
                        raw_finite_f64(val).ok_or_else(|| format!("Invalid {key}"))?;
                }
                "max_gross_notional_usd" => {
                    limits.max_gross_notional_usd =
                        raw_finite_f64(val).ok_or_else(|| format!("Invalid {key}"))?;
                }
                "max_daily_drawdown_usd" => {
                    limits.max_daily_drawdown_usd =
                        raw_finite_f64(val).ok_or_else(|| format!("Invalid {key}"))?;
                }
                "max_orders_per_10s" => {
                    let v = raw_strict_i64(val).ok_or_else(|| format!("Invalid {key}"))?;
                    if v <= 0 {
                        return Err(format!("Invalid {key}"));
                    }
                    limits.max_orders_per_10s =
                        usize::try_from(v).map_err(|_| format!("Invalid {key}"))?;
                }
                "max_orders_per_60s" => {
                    let v = raw_strict_i64(val).ok_or_else(|| format!("Invalid {key}"))?;
                    if v <= 0 {
                        return Err(format!("Invalid {key}"));
                    }
                    limits.max_orders_per_60s =
                        usize::try_from(v).map_err(|_| format!("Invalid {key}"))?;
                }
                "max_quote_age_ms" => {
                    limits.max_quote_age_ms =
                        raw_strict_i64(val).ok_or_else(|| format!("Invalid {key}"))?;
                }
                "max_spread_bps" => {
                    limits.max_spread_bps =
                        raw_finite_f64(val).ok_or_else(|| format!("Invalid {key}"))?;
                }
                "max_daily_turnover_usd" => {
                    if val.is_null() {
                        limits.max_daily_turnover_usd = None;
                    } else {
                        limits.max_daily_turnover_usd =
                            Some(raw_finite_f64(val).ok_or_else(|| format!("Invalid {key}"))?);
                    }
                }
                _ => return Err(format!("Unknown risk limit field: {key}")),
            }
        }
        limits.validate()?;
        Ok(limits)
    }

    pub fn from_json(value: &Value) -> Result<Self, String> {
        let text = serde_json::to_string(value).map_err(|e| e.to_string())?;
        let raw = RawJson::parse(&text)?;
        Self::from_raw_json(&raw)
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

/// Correlated wire event emitted by `Runtime` for every `risk_evaluate` and
/// risk-gated `sim_target` decision.
#[derive(Debug, Clone, Serialize)]
pub struct RiskDecisionEvent {
    #[serde(rename = "type")]
    pub event_type: &'static str,
    pub symbol: Option<String>,
    pub horizon: Option<String>,
    pub close_sec: Option<u128>,
    pub allowed: bool,
    pub reason: &'static str,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub diverged: bool,
    pub approved_units: Option<f64>,
    pub client_order_id: Option<String>,
    pub clamped_to_flatten: bool,
    pub kill_switch_active: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct EvaluateRequest<'a> {
    pub symbol: &'a str,
    pub horizon: &'a str,
    pub close_sec: u128,
    pub target_units: f64,
    pub mid_price: f64,
    pub quote_age_ms: i64,
    pub spread_bps: f64,
    pub now_ms: i64,
    pub equity_usd: f64,
    pub attempt: u128,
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
                // Clamp non-finite f64 overflow (e.g. +1e308 - -1e308) to finite JSON bounds
                // so wire output is always a valid JSON number (never null).
                let finite_delta = d.delta.clamp(-f64::MAX, f64::MAX);
                json!({
                    "symbol": d.symbol.as_str(),
                    "horizon": d.horizon.as_str(),
                    "delta": finite_delta,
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

#[derive(Clone)]
pub struct PreTradeRiskGuard {
    is_dry_run_only: bool,
    limits: RiskLimits,
    /// Insertion-ordered positions (max 9 entries) to preserve exact Python dict
    /// iteration order in exposure gating and floating-point summation.
    positions: Vec<(BookKey, f64)>,
    /// Per-symbol `(mid_price, expiry_ms)` using `i128` expiry to avoid overflow.
    marks: [Option<(f64, i128)>; 3],
    /// Last committed/reserved `close_sec` per `(symbol, horizon)`, `None` if none.
    last_close: [[Option<u128>; 3]; 3],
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
            last_close: [[None; 3]; 3],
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
        if operator_reason.chars().all(is_python_whitespace) {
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
            let (price, _expiry) = match self.marks[key.symbol.index()] {
                Some(mark) if now_i128 <= mark.1 => mark,
                _ => return Some(RejectionReason::StaleQuote),
            };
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

    pub fn update_mark_raw(&mut self, cmd: &RawJson<'_>) -> bool {
        let Some(symbol) = cmd.get("symbol").and_then(RawJson::as_str) else {
            return false;
        };
        let Some(mid_price) = cmd.get("mid_price").and_then(raw_finite_f64) else {
            return false;
        };
        let Some(age) = cmd.get("quote_age_ms").and_then(raw_quote_age) else {
            return false;
        };
        let QuoteAge::Exact(quote_age_ms) = age else {
            return false;
        };
        let Some(now_ms) = cmd.get("now_ms").and_then(raw_strict_i64) else {
            return false;
        };
        self.update_mark(symbol, mid_price, quote_age_ms, now_ms)
    }

    pub fn evaluate(&mut self, req: EvaluateRequest<'_>) -> RiskDecision {
        // Step 1: validate book, target_units, close_sec, attempt, client_order_id.
        let Some(key) = BookKey::from_strs(req.symbol, req.horizon) else {
            return RiskDecision::rejected("invalid_input");
        };
        if !req.target_units.is_finite() || req.close_sec >= MAX_ID_INT || req.attempt >= MAX_ID_INT
        {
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

        self.evaluate_validated(
            key,
            order_id,
            req.close_sec,
            req.target_units,
            req.mid_price,
            QuoteAge::Exact(req.quote_age_ms),
            req.spread_bps,
            req.now_ms,
            req.equity_usd,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_validated(
        &mut self,
        key: BookKey,
        order_id: String,
        close_sec: u128,
        mut target_units: f64,
        mid_price: f64,
        quote_age: QuoteAge,
        spread_bps: f64,
        now_ms: i64,
        equity_usd: f64,
    ) -> RiskDecision {
        // Step 3: observe clock & equity (monotonic, UTC day rollover, drawdown).
        if self.observe(now_ms, equity_usd).is_err() {
            return RiskDecision::rejected("invalid_input");
        }

        // Step 4: quote freshness.
        let quote_age_ms = match quote_age {
            QuoteAge::Exact(age) if age <= self.limits.max_quote_age_ms => age,
            _ => return self.reject(RejectionReason::StaleQuote),
        };

        // Step 5: refresh symbol mark price & expiry.
        let expiry = i128::from(now_ms) - i128::from(quote_age_ms)
            + i128::from(self.limits.max_quote_age_ms);
        self.marks[key.symbol.index()] = Some((mid_price, expiry));

        // Step 6: duplicate / regressive close_sec check.
        if self.last_close[key.symbol.index()][key.horizon.index()]
            .is_some_and(|last| close_sec <= last)
        {
            return self.reject(RejectionReason::DuplicateIntent);
        }

        // Step 7: no-op check.
        let old = self.get_position(key);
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
                if self.daily_turnover_usd + (target_units - old).abs() * mid_price > cap {
                    return self.reject(RejectionReason::DailyTurnoverCap);
                }
            }
            if let Some(reason) = self.exposure_gate(key, target_units, spread_bps) {
                return self.reject(reason);
            }
        }

        // Step 9: sliding-window rate limits (60s and 10s).
        let now_i128 = i128::from(now_ms);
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
        self.orders.push_back(now_ms);
        self.approved += 1;
        self.daily_turnover_usd += (target_units - old).abs() * mid_price;
        self.last_close[key.symbol.index()][key.horizon.index()] = Some(close_sec);
        self.set_position(key, target_units);

        RiskDecision::approved(target_units, order_id, clamp)
    }

    /// Evaluate a `risk_evaluate` raw JSON command with exact IEEE-754 float parsing,
    /// `u128` ID support (`0..10^36`), and exact Python validation order.
    pub fn evaluate_raw(&mut self, cmd: &RawJson<'_>) -> RiskDecision {
        // Step A: book, target_units, close_sec, attempt, order_id.
        let Some(symbol) = cmd.get("symbol").and_then(RawJson::as_str) else {
            return RiskDecision::rejected("invalid_input");
        };
        let Some(horizon) = cmd.get("horizon").and_then(RawJson::as_str) else {
            return RiskDecision::rejected("invalid_input");
        };
        let Some(key) = BookKey::from_strs(symbol, horizon) else {
            return RiskDecision::rejected("invalid_input");
        };
        let Some(target_units) = cmd.get("target_units").and_then(raw_finite_f64) else {
            return RiskDecision::rejected("invalid_input");
        };
        let Some(close_sec) = cmd
            .get("close_sec")
            .and_then(raw_strict_u128)
            .filter(|&v| v < MAX_ID_INT)
        else {
            return RiskDecision::rejected("invalid_input");
        };
        let attempt = match cmd.get("attempt") {
            None => 0_u128,
            Some(v) => match raw_strict_u128(v).filter(|&a| a < MAX_ID_INT) {
                Some(a) => a,
                None => return RiskDecision::rejected("invalid_input"),
            },
        };
        let Some(order_id) = format_client_order_id(key, close_sec, attempt) else {
            return RiskDecision::rejected("invalid_input");
        };

        // Step B: quote validation.
        let Some(mid_price) = cmd
            .get("mid_price")
            .and_then(raw_finite_f64)
            .filter(|&p| p > 0.0)
        else {
            return RiskDecision::rejected("invalid_quote");
        };
        let Some(spread_bps) = cmd
            .get("spread_bps")
            .and_then(raw_finite_f64)
            .filter(|&s| s >= 0.0)
        else {
            return RiskDecision::rejected("invalid_quote");
        };
        let Some(quote_age) = cmd.get("quote_age_ms").and_then(raw_quote_age) else {
            return RiskDecision::rejected("invalid_quote");
        };

        // Step C: clock and equity.
        let Some(now_ms) = cmd.get("now_ms").and_then(raw_strict_i64) else {
            return RiskDecision::rejected("invalid_input");
        };
        let Some(equity_usd) = cmd.get("equity_usd").and_then(raw_finite_f64) else {
            return RiskDecision::rejected("invalid_input");
        };

        self.evaluate_validated(
            key,
            order_id,
            close_sec,
            target_units,
            mid_price,
            quote_age,
            spread_bps,
            now_ms,
            equity_usd,
        )
    }

    /// Pre-validate the complete `sim_target` envelope and canonical target quantity
    /// BEFORE mutating any risk state, returning `(decision, Some((exec_cmd, approved_units)))`
    /// only when approved.
    pub fn evaluate_sim_target_raw(
        &mut self,
        cmd: &RawJson<'_>,
        risk: &RawJson<'_>,
    ) -> (RiskDecision, Option<(Value, f64)>) {
        // Step A: verify complete 7-field sim_target envelope (excluding "risk") before any mutation.
        let Some(entries) = cmd.as_object() else {
            return (RiskDecision::rejected("invalid_input"), None);
        };
        if risk.as_object().is_none() {
            return (RiskDecision::rejected("invalid_input"), None);
        }
        let mut unique_non_risk_keys: Vec<&str> = Vec::with_capacity(8);
        for (k, _) in entries {
            let ks = k.as_str();
            if ks == "risk" {
                continue;
            }
            if !unique_non_risk_keys.contains(&ks) {
                unique_non_risk_keys.push(ks);
            }
        }
        if unique_non_risk_keys.len() != 7 {
            return (RiskDecision::rejected("invalid_input"), None);
        }
        if cmd.get("op").and_then(RawJson::as_str) != Some("sim_target") {
            return (RiskDecision::rejected("invalid_input"), None);
        }
        let Some(symbol) = cmd.get("symbol").and_then(RawJson::as_str) else {
            return (RiskDecision::rejected("invalid_input"), None);
        };
        let Some(horizon) = cmd.get("horizon").and_then(RawJson::as_str) else {
            return (RiskDecision::rejected("invalid_input"), None);
        };
        let Some(key) = BookKey::from_strs(symbol, horizon) else {
            return (RiskDecision::rejected("invalid_input"), None);
        };
        let Some(close_sec_i64) = cmd
            .get("close_sec")
            .and_then(raw_strict_i64)
            .filter(|&v| v >= 0)
        else {
            return (RiskDecision::rejected("invalid_input"), None);
        };
        let Some(decision_ms) = cmd
            .get("decision_ms")
            .and_then(raw_strict_i64)
            .filter(|&v| v >= 0)
        else {
            return (RiskDecision::rejected("invalid_input"), None);
        };
        let Some(close_ms) = close_sec_i64.checked_mul(1000) else {
            return (RiskDecision::rejected("invalid_input"), None);
        };
        if !(0..key.horizon.duration_ms()).contains(&(decision_ms - close_ms)) {
            return (RiskDecision::rejected("invalid_input"), None);
        }
        let Some(weight) = cmd
            .get("weight")
            .and_then(raw_finite_f64)
            .filter(|w| w.abs() <= 0.3334)
        else {
            return (RiskDecision::rejected("invalid_input"), None);
        };
        let Some(old_units) = cmd.get("old_units").and_then(raw_finite_f64) else {
            return (RiskDecision::rejected("invalid_input"), None);
        };
        let mut exec_cmd = json!({
            "op": "sim_target",
            "symbol": symbol,
            "horizon": horizon,
            "close_sec": close_sec_i64,
            "decision_ms": decision_ms,
            "weight": weight,
            "old_units": old_units,
        });
        if !Execution::validate_target(&exec_cmd) {
            return (RiskDecision::rejected("invalid_input"), None);
        }
        let close_sec = close_sec_i64 as u128;
        let attempt = match risk.get("attempt") {
            None => 0_u128,
            Some(v) => match raw_strict_u128(v).filter(|&a| a < MAX_ID_INT) {
                Some(a) => a,
                None => return (RiskDecision::rejected("invalid_input"), None),
            },
        };
        let Some(order_id) = format_client_order_id(key, close_sec, attempt) else {
            return (RiskDecision::rejected("invalid_input"), None);
        };
        let explicit_units = match risk.get("target_units") {
            None => None,
            Some(v) => match raw_finite_f64(v) {
                Some(u) => Some(u),
                None => return (RiskDecision::rejected("invalid_input"), None),
            },
        };

        // Step B: quote validation.
        let Some(mid_price) = risk
            .get("mid_price")
            .and_then(raw_finite_f64)
            .filter(|&p| p > 0.0)
        else {
            return (RiskDecision::rejected("invalid_quote"), None);
        };
        let Some(spread_bps) = risk
            .get("spread_bps")
            .and_then(raw_finite_f64)
            .filter(|&s| s >= 0.0)
        else {
            return (RiskDecision::rejected("invalid_quote"), None);
        };
        let Some(quote_age) = risk.get("quote_age_ms").and_then(raw_quote_age) else {
            return (RiskDecision::rejected("invalid_quote"), None);
        };

        // Canonical quantity: derive once from weight and mid_price; reject conflicting explicit target_units.
        let canonical_units = weight * 10_000.0 / mid_price;
        if !canonical_units.is_finite() {
            return (RiskDecision::rejected("invalid_input"), None);
        }
        if let Some(explicit) = explicit_units {
            let tol = 1e-9 * canonical_units.abs().max(1.0);
            let same_sign = (explicit == 0.0 && weight == 0.0) || explicit * weight > 0.0;
            if !same_sign || (explicit - canonical_units).abs() > tol {
                return (RiskDecision::rejected("invalid_input"), None);
            }
        }

        // Step C: clock and equity.
        let now_val = risk.get("now_ms").or_else(|| cmd.get("decision_ms"));
        let Some(now_ms) = now_val.and_then(raw_strict_i64) else {
            return (RiskDecision::rejected("invalid_input"), None);
        };
        let Some(equity_usd) = risk.get("equity_usd").and_then(raw_finite_f64) else {
            return (RiskDecision::rejected("invalid_input"), None);
        };

        let decision = self.evaluate_validated(
            key,
            order_id,
            close_sec,
            canonical_units,
            mid_price,
            quote_age,
            spread_bps,
            now_ms,
            equity_usd,
        );
        if decision.allowed {
            let approved_units = decision.approved_units.unwrap_or(0.0);
            if decision.clamped_to_flatten {
                exec_cmd["weight"] = json!(0.0);
            }
            (decision, Some((exec_cmd, approved_units)))
        } else {
            (decision, None)
        }
    }

    pub fn reconcile_positions(
        &mut self,
        venue_positions: &[(&str, &str, f64)],
        equity_usd: f64,
        now_ms: i64,
        tolerance: f64,
        accept_authoritative: bool,
        open_orders: &[(&str, &str, u128)],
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
            let slot = &mut closes[key.symbol.index()][key.horizon.index()];
            *slot = Some(slot.map_or(close_sec, |prev| prev.max(close_sec)));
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

    pub fn reconcile_raw(&mut self, cmd: &RawJson<'_>) -> Result<ReconcileReport, String> {
        let tolerance = match cmd.get("tolerance") {
            None => 1e-9,
            Some(v) => raw_finite_f64(v).ok_or_else(|| "Invalid reconciliation".to_string())?,
        };
        let accept_authoritative = match cmd.get("accept_authoritative") {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| "Invalid reconciliation".to_string())?,
        };
        let equity_usd = cmd
            .get("equity_usd")
            .and_then(raw_finite_f64)
            .ok_or_else(|| "Invalid clock or equity".to_string())?;
        let now_ms = cmd
            .get("now_ms")
            .and_then(raw_strict_i64)
            .ok_or_else(|| "Invalid clock or equity".to_string())?;

        // Parse venue_positions: accepts array of {"symbol","horizon","units"},
        // array of [symbol, horizon, units], or object {"BTCUSDT:1m": units}.
        let mut owned_venue: Vec<(String, String, f64)> = Vec::new();
        match cmd.get("venue_positions") {
            Some(RawJson::Array(items)) => {
                for item in items {
                    if item.as_object().is_some() {
                        let s = item
                            .get("symbol")
                            .and_then(RawJson::as_str)
                            .ok_or_else(|| "Invalid reconciliation".to_string())?;
                        let h = item
                            .get("horizon")
                            .and_then(RawJson::as_str)
                            .ok_or_else(|| "Invalid reconciliation".to_string())?;
                        let u = item
                            .get("units")
                            .and_then(raw_finite_f64)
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
                        let u = raw_finite_f64(&arr[2])
                            .ok_or_else(|| "Invalid reconciliation".to_string())?;
                        owned_venue.push((s.to_owned(), h.to_owned(), u));
                    } else {
                        return Err("Invalid reconciliation".to_string());
                    }
                }
            }
            Some(RawJson::Object(entries)) => {
                for (k, v) in entries {
                    let Some((s, h)) = k.split_once(':').or_else(|| k.split_once('/')) else {
                        return Err("Invalid reconciliation".to_string());
                    };
                    let u =
                        raw_finite_f64(v).ok_or_else(|| "Invalid reconciliation".to_string())?;
                    owned_venue.push((s.to_owned(), h.to_owned(), u));
                }
            }
            _ => return Err("Invalid reconciliation".to_string()),
        }

        // Parse open_orders: optional array of {"symbol","horizon","close_sec"} or [s, h, close_sec].
        let mut owned_orders: Vec<(String, String, u128)> = Vec::new();
        if let Some(raw_orders) = cmd.get("open_orders") {
            let Some(items) = raw_orders.as_array() else {
                return Err("Invalid open order".to_string());
            };
            for item in items {
                if item.as_object().is_some() {
                    let s = item
                        .get("symbol")
                        .and_then(RawJson::as_str)
                        .ok_or_else(|| "Invalid open order".to_string())?;
                    let h = item
                        .get("horizon")
                        .and_then(RawJson::as_str)
                        .ok_or_else(|| "Invalid open order".to_string())?;
                    let c = item
                        .get("close_sec")
                        .and_then(raw_strict_u128)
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
                    let c = raw_strict_u128(&arr[2])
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
        let order_refs: Vec<(&str, &str, u128)> = owned_orders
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

    pub fn decision_event_for_cmd(
        &self,
        cmd: &RawJson<'_>,
        decision: &RiskDecision,
    ) -> RiskDecisionEvent {
        self.decision_event_with_flag(cmd, decision, false)
    }

    pub fn diverged_decision_event_for_cmd(&self, cmd: &RawJson<'_>) -> RiskDecisionEvent {
        self.decision_event_with_flag(
            cmd,
            &RiskDecision::rejected("unexpected_approval_divergence"),
            true,
        )
    }

    fn decision_event_with_flag(
        &self,
        cmd: &RawJson<'_>,
        decision: &RiskDecision,
        diverged: bool,
    ) -> RiskDecisionEvent {
        let symbol = cmd.get("symbol").and_then(RawJson::as_str).map(str::to_owned);
        let horizon = cmd
            .get("horizon")
            .and_then(RawJson::as_str)
            .map(str::to_owned);
        let close_sec = cmd.get("close_sec").and_then(raw_strict_u128);
        RiskDecisionEvent {
            event_type: "risk_decision",
            symbol,
            horizon,
            close_sec,
            allowed: decision.allowed,
            reason: decision.reason,
            diverged,
            approved_units: decision.approved_units,
            client_order_id: decision.client_order_id.clone(),
            clamped_to_flatten: decision.clamped_to_flatten,
            kill_switch_active: self.kill_switch_active(),
        }
    }
}

fn is_python_whitespace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{001c}'..='\u{001f}')
}

fn symbol_base_lower(symbol: Symbol) -> &'static str {
    match symbol {
        Symbol::Btc => "btc",
        Symbol::Eth => "eth",
        Symbol::Bnb => "bnb",
    }
}

fn format_client_order_id(key: BookKey, close_sec: u128, attempt: u128) -> Option<String> {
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

fn is_json_integer_lexeme(s: &str) -> bool {
    !s.contains('.') && !s.contains('e') && !s.contains('E')
}

fn raw_finite_f64(v: &RawJson<'_>) -> Option<f64> {
    match v {
        RawJson::Num(s) => s.parse::<f64>().ok().filter(|x| x.is_finite()),
        _ => None,
    }
}

fn raw_strict_i64(v: &RawJson<'_>) -> Option<i64> {
    match v {
        RawJson::Num(s) if is_json_integer_lexeme(s) => s.parse::<i64>().ok(),
        _ => None,
    }
}

fn raw_strict_u128(v: &RawJson<'_>) -> Option<u128> {
    match v {
        RawJson::Num(s) if is_json_integer_lexeme(s) && !s.starts_with('-') => {
            s.parse::<u128>().ok()
        }
        _ => None,
    }
}

fn raw_quote_age(v: &RawJson<'_>) -> Option<QuoteAge> {
    match v {
        RawJson::Num(s) if is_json_integer_lexeme(s) && !s.starts_with('-') => {
            if let Ok(exact) = s.parse::<i64>() {
                Some(QuoteAge::Exact(exact))
            } else if s.parse::<f64>().is_ok_and(|x| x.is_finite()) {
                Some(QuoteAge::OversizedFinite)
            } else {
                None
            }
        }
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
