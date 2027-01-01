//! SIM-only, independent hypothetical taker sweeps. Each horizon observes
//! the same public depth, with no synthetic price improvement or queue model.
use crate::ofi::L2Snapshot;
use crate::orderbook::BookSnapshot;
use crate::types::{parse_num, CompSum, Symbol};
use serde_json::{json, Value};

const TTL_MS: i64 = 1500;
const MAX_AGE_MS: i64 = 500;

#[derive(Default)]
pub struct Execution {
    lanes: [[Lane; 3]; 3],
    // Per symbol, even while flat. A reconnect must not replay old depth.
    last: [(i64, i64); 3],
}

#[derive(Default)]
struct Lane {
    close: Option<i64>,
    pending: Option<Target>,
}

struct Target {
    decision: i64,
    weight: f64,
    old_units: f64,
    approved_units: Option<f64>,
    result: Value,
}

impl Target {
    fn parse(v: &Value) -> Option<(Symbol, usize, i64, Self)> {
        if v.as_object()?.len() != 7 || v["op"] != "sim_target" {
            return None;
        }
        let symbol = Symbol::from_exact(v["symbol"].as_str()?)?;
        let (index, horizon_ms) = match v["horizon"].as_str()? {
            "1m" => (0, 60_000),
            "5m" => (1, 300_000),
            "15m" => (2, 900_000),
            _ => return None,
        };
        let close = v["close_sec"].as_i64().filter(|x| *x >= 0)?;
        let decision = v["decision_ms"].as_i64().filter(|x| *x >= 0)?;
        if !(0..horizon_ms).contains(&(decision - close.checked_mul(1000)?)) {
            return None;
        }
        let weight = v["weight"].as_f64().filter(|w| w.abs() <= 0.3334)?;
        let old_units = v["old_units"].as_f64().filter(|n| n.is_finite())?;
        let mut result = v.clone();
        result.as_object_mut()?.remove("op");
        result["type"] = json!("sim_execution");
        Some((
            symbol,
            index,
            close,
            Self {
                decision,
                weight,
                old_units,
                approved_units: None,
                result,
            },
        ))
    }

    fn elapsed(&self, now: i64) -> bool {
        now < self.decision || now - self.decision >= TTL_MS
    }

    fn finish(mut self, status: &str) -> Value {
        self.result["status"] = json!(status);
        self.result
    }

    fn sweep(mut self, depth: &BookSnapshot, recv_ms: i64) -> Value {
        let book = &depth.snapshot;
        self.result["recv_ms"] = json!(recv_ms);
        self.result["event_ms"] = json!(book.event_time_ms);
        self.result["update_id"] = json!(depth.id);
        let units = self.approved_units.unwrap_or_else(|| {
            let mid = book.bids[0].0 * 0.5 + book.asks[0].0 * 0.5;
            self.weight * 10_000.0 / mid
        });
        let delta = units - self.old_units;
        if delta == 0.0 {
            return self.finish("noop");
        }
        let side = if delta > 0.0 { &book.asks } else { &book.bids };
        // Compare cumulative depth with the target. Repeated subtraction
        // can leave a positive residual even when the last level suffices.
        let mut available = CompSum::default();
        let mut cost = CompSum::default();
        for &(price, qty) in side {
            let taken = (delta.abs() - available.value()).min(qty);
            cost.add(taken * price);
            available.add(qty);
            // Decimal quantities such as 0.7 + 0.1 may sum one ULP below
            // 0.8 even with compensation. Bound the allowance by target size.
            if delta.abs() - available.value() <= delta.abs() * (2.0 * f64::EPSILON) {
                let turnover = cost.value();
                let vwap = turnover / delta.abs();
                if !vwap.is_finite() || vwap <= 0.0 {
                    break;
                }
                self.result["new_units"] = json!(units);
                self.result["delta_units"] = json!(delta);
                self.result["turnover_usd"] = json!(turnover);
                self.result["fill_price"] = json!(vwap);
                return self.finish("filled");
            }
        }
        self.finish("insufficient_depth")
    }
}

pub enum DepthInput<'a> {
    Partial(&'a Value),
    Reconstructed(&'a BookSnapshot),
}

impl<'a> From<&'a Value> for DepthInput<'a> {
    fn from(msg: &'a Value) -> Self {
        Self::Partial(msg)
    }
}

impl<'a> From<&'a BookSnapshot> for DepthInput<'a> {
    fn from(book: &'a BookSnapshot) -> Self {
        Self::Reconstructed(book)
    }
}

fn levels(v: &Value, ascending: bool) -> Option<Vec<(f64, f64)>> {
    let rows = v.as_array().filter(|rows| (1..=20).contains(&rows.len()))?;
    let mut result = Vec::with_capacity(rows.len());
    let mut prev = if ascending { 0.0 } else { f64::INFINITY };
    for row in rows {
        let [p, q] = row.as_array()?.as_slice() else {
            return None;
        };
        let price = parse_num(p).filter(|x| *x > 0.0)?;
        let qty = parse_num(q).filter(|x| *x > 0.0)?;
        if (ascending && price <= prev) || (!ascending && price >= prev) {
            return None;
        }
        prev = price;
        result.push((price, qty));
    }
    Some(result)
}

fn partial_book(msg: &Value) -> Option<BookSnapshot> {
    let data = &msg["data"];
    if data["e"] != "depthUpdate" {
        return None;
    }
    let symbol = Symbol::from_exact(data["s"].as_str()?)?;
    let stream = match symbol {
        Symbol::Btc => "btcusdt@depth20@100ms",
        Symbol::Eth => "ethusdt@depth20@100ms",
        Symbol::Bnb => "bnbusdt@depth20@100ms",
    };
    let event = data["E"].as_i64().filter(|x| *x >= 0)?;
    let id = data["u"].as_i64().filter(|x| *x > 0)?;
    if msg["stream"] != stream {
        return None;
    }
    let bids = levels(&data["b"], false)?;
    let asks = levels(&data["a"], true)?;
    if bids[0].0 >= asks[0].0 {
        return None;
    }
    Some(BookSnapshot {
        symbol,
        id,
        executable: true,
        snapshot: L2Snapshot {
            event_time_ms: event,
            bids,
            asks,
        },
    })
}

impl Execution {
    /// Non-mutating envelope validation for dry-run `sim_target` commands.
    pub fn validate_target(intent: &Value) -> bool {
        Target::parse(intent).is_some()
    }

    /// Stateful preflight verifying that `submit_with_approved_units` will
    /// accept `intent` with `approved_units` without silently discarding it.
    /// Checks envelope syntax, exact sign/magnitude compatibility (matching
    /// Python `ExecutionJournal._validate` so tiny underflowing products like
    /// `1e-200 * 1e-199 == 0.0` are rejected before mutation), and lane `close_sec`.
    pub fn can_accept(&self, intent: &Value, approved_units: f64) -> bool {
        if !approved_units.is_finite() {
            return false;
        }
        let Some((symbol, hz, close, target)) = Target::parse(intent) else {
            return false;
        };
        if !((approved_units == 0.0 && target.weight == 0.0)
            || approved_units * target.weight > 0.0)
        {
            return false;
        }
        !self.lanes[symbol.index()][hz]
            .close
            .is_some_and(|last| last >= close)
    }

    pub fn submit(&mut self, intent: &Value, now_ms: i64) -> Vec<Value> {
        self.submit_inner(intent, None, now_ms)
    }

    /// Submit a risk-gated target that must sweep to the exact `approved_units`
    /// rather than recomputing quantity from the next depth midpoint.
    pub fn submit_with_approved_units(
        &mut self,
        intent: &Value,
        approved_units: f64,
        now_ms: i64,
    ) -> Vec<Value> {
        if !approved_units.is_finite() {
            return self.expire(now_ms);
        }
        self.submit_inner(intent, Some(approved_units), now_ms)
    }

    fn submit_inner(
        &mut self,
        intent: &Value,
        approved_units: Option<f64>,
        now_ms: i64,
    ) -> Vec<Value> {
        let mut out = self.expire(now_ms);
        let Some((symbol, hz, close, mut target)) = Target::parse(intent) else {
            return out;
        };
        if let Some(units) = approved_units {
            if !((units == 0.0 && target.weight == 0.0) || units * target.weight > 0.0) {
                return out;
            }
            target.approved_units = Some(units);
        }
        let lane = &mut self.lanes[symbol.index()][hz];
        if lane.close.is_some_and(|last| last >= close) {
            return out;
        }
        if let Some(previous) = lane.pending.take() {
            out.push(previous.finish("expired"));
        }
        lane.close = Some(close);
        if target.elapsed(now_ms) {
            out.push(target.finish("expired"));
        } else {
            lane.pending = Some(target);
        }
        out
    }

    pub fn expire(&mut self, now_ms: i64) -> Vec<Value> {
        let mut out = Vec::new();
        for lane in self.lanes.iter_mut().flatten() {
            if lane.pending.as_ref().is_some_and(|t| t.elapsed(now_ms)) {
                out.push(lane.pending.take().unwrap().finish("expired"));
            }
        }
        out
    }

    /// Legacy partial frames and reconstructed books share every causality gate.
    pub fn depth<'a>(
        &mut self,
        input: impl Into<DepthInput<'a>>,
        recv_ms: i64,
        now_ms: i64,
    ) -> Vec<Value> {
        let mut out = self.expire(now_ms);
        let partial;
        let book = match input.into() {
            DepthInput::Partial(msg) => {
                let Some(parsed) = partial_book(msg) else {
                    return out;
                };
                partial = parsed;
                &partial
            }
            DepthInput::Reconstructed(book) => book,
        };
        let s = book.symbol.index();
        let event_ms = book.snapshot.event_time_ms;
        if !book.executable
            || event_ms > recv_ms
            || recv_ms > now_ms
            || now_ms - event_ms > MAX_AGE_MS
        {
            return out;
        }
        let (id, event) = self.last[s];
        if book.id <= id || event_ms < event {
            return out;
        }
        self.last[s] = (book.id, event_ms);
        for lane in &mut self.lanes[s] {
            if lane
                .pending
                .as_ref()
                .is_some_and(|t| event_ms > t.decision && recv_ms > t.decision)
            {
                out.push(lane.pending.take().unwrap().sweep(book, recv_ms));
            }
        }
        out
    }
}
