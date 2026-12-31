use serde_json::{Map, Value};

use crate::bar_ring::SpotBarRings;
use crate::model::ModelRegistry;
use crate::ofi::L2Snapshot;
use crate::orderbook::{reconstruct, BookSnapshot, BookUpdate, LocalBook};
use crate::second_bucket::VenueBucketer;
use crate::types::{
    parse_int, parse_num, MarkInfo, OutputEvent, SecondRow, Symbol, Venue, MAX_SPREAD_BPS,
};

#[derive(Debug, Default)]
pub struct StreamEngine {
    live: bool,
    emit_1s_rows: bool,
    spot: VenueBucketer,
    usdm: VenueBucketer,
    bars: SpotBarRings,
    spot_books: [LocalBook; 3],
    usdm_books: [LocalBook; 3],
    pub book_ticker_standalone: bool,
}

impl StreamEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn handle_line(&mut self, line: &str) -> Vec<OutputEvent> {
        let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(line) else {
            return Vec::new();
        };
        self.command(&obj)
    }

    pub fn command(&mut self, obj: &Map<String, Value>) -> Vec<OutputEvent> {
        match obj.get("op").and_then(Value::as_str) {
            Some("load_models") => {
                let Some(root) = obj.get("root").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                    return vec![OutputEvent::ModelsError { error: "missing model root".into() }];
                };
                let require_gate_passed = match obj.get("require_gate_passed") {
                    None => false,
                    Some(Value::Bool(value)) => *value,
                    _ => {
                        return vec![OutputEvent::ModelsError {
                            error: "require_gate_passed must be boolean".into(),
                        }]
                    }
                };
                match ModelRegistry::load_with_options(root.as_ref(), require_gate_passed) {
                    Ok(models) => {
                        let loaded = models.count();
                        self.bars.models = models;
                        vec![OutputEvent::ModelsReady { loaded }]
                    }
                    Err(err) => vec![OutputEvent::ModelsError { error: err.to_string() }],
                }
            }
            Some("seed_book") => {
                self.seed_book(obj);
                Vec::new()
            }
            Some("compact_bars") => {
                self.bars.enable_compact_bars();
                vec![OutputEvent::CompactReady]
            }
            Some("emit_1s_rows") => {
                if let Some(enabled) = obj.get("enabled").and_then(Value::as_bool) {
                    self.emit_1s_rows = enabled;
                    vec![OutputEvent::Emit1sReady { enabled }]
                } else {
                    Vec::new()
                }
            }
            Some("seed_spot_1s") => {
                self.handle_seed(obj);
                Vec::new()
            }
            Some("go_live") => vec![self.handle_go_live()],
            Some("mark") => {
                self.handle_mark(obj);
                Vec::new()
            }
            Some("ws") => self.handle_ws(obj),
            Some("watermark") => self.handle_watermark(obj),
            _ => Vec::new(),
        }
    }

    fn books(&mut self, venue: Venue) -> &mut [LocalBook; 3] {
        match venue {
            Venue::Spot => &mut self.spot_books,
            Venue::Usdm => &mut self.usdm_books,
        }
    }

    pub fn seed_book(&mut self, obj: &Map<String, Value>) -> Option<(Symbol, bool, bool)> {
        let venue = Venue::from_exact(obj.get("venue")?.as_str()?)?;
        let symbol = Symbol::from_exact(obj.get("symbol")?.as_str()?)?;
        let book = &mut self.books(venue)[symbol.index()];
        let resets = book.gap_resets;
        let synced = book.seed(obj);
        Some((symbol, synced, book.gap_resets != resets))
    }

    fn handle_seed(&mut self, obj: &Map<String, Value>) -> Option<()> {
        if self.live {
            return None;
        }
        let sym = Symbol::from_exact(obj.get("symbol")?.as_str()?)?;
        let ts_sec = obj.get("ts_sec")?.as_i64().filter(|&t| t >= 0)?;
        let ts_ms = ts_sec.checked_mul(1000)?;
        if self.spot.watermark_ms(sym).is_some_and(|wm| ts_ms <= wm) {
            return None;
        }
        let ofi = obj.get("ofi")?.as_f64().filter(|x| x.is_finite())?;
        let microprice = obj.get("microprice")?.as_f64().filter(|&x| x.is_finite() && x > 0.0)?;
        let depth_imb = obj.get("depth_imb")?.as_f64().filter(|x| x.is_finite())?;
        let spread_bps = obj
            .get("spread_bps")?
            .as_f64()
            .filter(|x| x.is_finite() && (0.0..MAX_SPREAD_BPS).contains(x))?;
        let trade_imb = obj.get("trade_imb")?.as_f64().filter(|x| x.is_finite())?;
        let n_updates = obj.get("n_updates")?.as_i64().filter(|&n| n > 0)?;

        let vpin = obj
            .get("vpin")
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite())
            .map_or(0.0, |x| x.clamp(0.0, 1.0));

        self.spot.advance_watermark_ms(sym, ts_ms);
        self.bars.ingest_second(
            sym,
            SecondRow {
                symbol: sym,
                ts_sec,
                ofi,
                microprice,
                depth_imb,
                spread_bps,
                trade_imb,
                vpin,
                n_updates,
                mark: None,
            },
        );
        self.bars.advance_closed_sec(sym, ts_sec);
        Some(())
    }

    fn handle_go_live(&mut self) -> OutputEvent {
        if !self.live {
            let max_spot_sec = self
                .spot
                .watermarks_ms()
                .into_iter()
                .flatten()
                .map(|ms| ms.div_euclid(1000))
                .max();
            if let Some(max_sec) = max_spot_sec {
                let min_bar_wm = (((max_sec + 1).div_euclid(60)) * 60 - 1) * 1000;
                for sym in Symbol::ALL {
                    self.bars.advance_closed_sec(sym, max_sec);
                    if min_bar_wm >= 0 {
                        self.spot.advance_watermark_ms(sym, min_bar_wm);
                    }
                }
            }
            self.bars.mark_live_handoff(max_spot_sec);
            self.live = true;
        }
        let (bars_1m, bars_5m, bars_15m) = self.bars.ready_counts();
        OutputEvent::Ready { bars_1m, bars_5m, bars_15m }
    }

    fn handle_mark(&mut self, obj: &Map<String, Value>) -> Option<()> {
        let sym = Symbol::from_exact(obj.get("symbol")?.as_str()?)?;
        let _recv_ms = obj.get("recv_ms")?.as_i64().filter(|&t| t >= 0)?;
        let mark_price = parse_num(obj.get("mark_price")?).filter(|&x| x > 0.0)?;
        let funding_rate = parse_num(obj.get("funding_rate")?)?;
        let next_funding_ms = obj.get("next_funding_ms")?.as_i64().filter(|&t| t >= 0)?;
        self.usdm.set_mark(
            sym,
            MarkInfo { mark_price, funding_rate, next_funding_ms },
        );
        Some(())
    }

    fn handle_ws(&mut self, obj: &Map<String, Value>) -> Vec<OutputEvent> {
        let Some(venue) = obj.get("venue").and_then(Value::as_str).and_then(Venue::from_exact) else {
            return Vec::new();
        };
        let Some(recv_ms) = obj.get("recv_ms").and_then(Value::as_i64).filter(|&t| t >= 0) else {
            return Vec::new();
        };
        let Some(msg) = obj.get("msg").and_then(Value::as_object) else {
            return Vec::new();
        };
        self.frame(venue, recv_ms, msg)
    }

    pub fn frame(&mut self, venue: Venue, recv_ms: i64, msg: &Map<String, Value>) -> Vec<OutputEvent> {
        match self.fast_frame(venue, recv_ms, msg) {
            Some(BookUpdate::Snapshot(book)) => self.apply_book(venue, book),
            Some(_) => Vec::new(),
            None => self.legacy_frame(venue, recv_ms, msg),
        }
    }

    pub fn fast_frame(&mut self, venue: Venue, recv_ms: i64, msg: &Map<String, Value>) -> Option<BookUpdate> {
        let standalone = self.book_ticker_standalone;
        reconstruct(self.books(venue), venue, msg, recv_ms, standalone)
    }

    pub fn apply_book(&mut self, venue: Venue, book: BookSnapshot) -> Vec<OutputEvent> {
        self.apply_snapshot(venue, book.symbol, book.snapshot)
    }

    // Legacy-only feeds need no seed, but a partial snapshot cannot repair a gap.
    pub fn legacy_depth_allowed(&self, venue: Venue, sym: Symbol) -> bool {
        let books = match venue {
            Venue::Spot => &self.spot_books,
            Venue::Usdm => &self.usdm_books,
        };
        !books[sym.index()].desynced()
    }

    pub fn legacy_frame(&mut self, venue: Venue, recv_ms: i64, msg: &Map<String, Value>) -> Vec<OutputEvent> {
        let stream = msg.get("stream").and_then(Value::as_str).unwrap_or("");
        let data = match msg.get("data") {
            Some(Value::Object(d)) => d,
            None | Some(Value::Null) => msg,
            _ => return Vec::new(),
        };

        if venue == Venue::Usdm
            && (stream.contains("@markPrice")
                || data.get("e").and_then(Value::as_str) == Some("markPriceUpdate"))
        {
            if let Some((sym, mark)) = parse_ws_mark(data) {
                self.usdm.set_mark(sym, mark);
            }
            return Vec::new();
        }
        if stream.contains("@depth")
            || (data.contains_key("bids") && data.contains_key("asks"))
            || (data.contains_key("b") && data.contains_key("a"))
        {
            let Some((sym, snap)) = parse_ws_depth(data, stream, recv_ms) else {
                return Vec::new();
            };
            if !self.legacy_depth_allowed(venue, sym) {
                return Vec::new();
            }
            return self.apply_snapshot(venue, sym, snap);
        }
        if stream.contains("@trade") || data.get("e").and_then(Value::as_str) == Some("trade") {
            if let Some((sym, ev_ms, qty, price, maker)) = parse_ws_trade(data) {
                match venue {
                    Venue::Spot => self.spot.on_trade(sym, ev_ms, qty, price, maker),
                    Venue::Usdm => self.usdm.on_trade(sym, ev_ms, qty, price, maker),
                }
            }
        }
        Vec::new()
    }

    fn apply_snapshot(&mut self, venue: Venue, sym: Symbol, snap: L2Snapshot) -> Vec<OutputEvent> {
        match venue {
            Venue::Spot => {
                let rows = self.spot.on_snapshot(sym, snap);
                let mut out = Vec::new();
                for row in rows {
                    self.bars.ingest_second(sym, row);
                    if self.live && self.emit_1s_rows {
                        out.push(to_second_bar("spot", row));
                    }
                }
                if let Some(wm_ms) = self.spot.watermark_ms(sym) {
                    self.bars.advance_closed_sec(sym, wm_ms.div_euclid(1000));
                }
                if self.live {
                    out.extend(self.bars.collect_ready_events(&self.spot.watermarks_ms()));
                }
                out
            }
            Venue::Usdm => {
                let rows = self.usdm.on_snapshot(sym, snap);
                if !self.live {
                    return Vec::new();
                }
                let cap = if self.emit_1s_rows {
                    rows.len() * 2
                } else {
                    rows.len()
                };
                let mut out = Vec::with_capacity(cap);
                for row in rows {
                    out.push(to_usdm_quote(row));
                    if self.emit_1s_rows {
                        out.push(to_second_bar("usdm", row));
                    }
                }
                out
            }
        }
    }

    fn handle_watermark(&mut self, obj: &Map<String, Value>) -> Vec<OutputEvent> {
        let Some(now_ms) = obj.get("now_ms").and_then(Value::as_i64).filter(|&t| t >= 0) else {
            return Vec::new();
        };
        self.watermark(now_ms)
    }

    pub fn watermark(&mut self, now_ms: i64) -> Vec<OutputEvent> {
        let spot_rows = self.spot.flush_watermark(now_ms);
        for row in &spot_rows {
            self.bars.ingest_second(row.symbol, *row);
        }
        let wms = self.spot.watermarks_ms();
        for sym in Symbol::ALL {
            if let Some(wm_ms) = wms[sym.index()] {
                self.bars.advance_closed_sec(sym, wm_ms.div_euclid(1000));
            }
        }
        let usdm_rows = self.usdm.flush_watermark(now_ms);
        if !self.live {
            return Vec::new();
        }
        let mut out: Vec<OutputEvent> = Vec::new();
        if self.emit_1s_rows {
            for row in spot_rows {
                if !self.spot_books[row.symbol.index()].desynced() {
                    out.push(to_second_bar("spot", row));
                }
            }
        }
        // A valid update can still be queued when the next packet breaks
        // continuity. Never publish that open second while awaiting reseed.
        for row in usdm_rows {
            if !self.usdm_books[row.symbol.index()].desynced() {
                out.push(to_usdm_quote(row));
                if self.emit_1s_rows {
                    out.push(to_second_bar("usdm", row));
                }
            }
        }
        out.extend(self.bars.collect_ready_events(&wms));
        out
    }
}

fn to_second_bar(venue: &'static str, r: SecondRow) -> OutputEvent {
    OutputEvent::SecondBar {
        venue,
        symbol: r.symbol.as_str(),
        ts_sec: r.ts_sec,
        ofi: r.ofi,
        microprice: r.microprice,
        depth_imb: r.depth_imb,
        spread_bps: r.spread_bps,
        trade_imb: r.trade_imb,
        vpin: r.vpin,
        n_updates: r.n_updates,
        mark_price: r.mark.map(|m| m.mark_price),
        funding_rate: r.mark.map(|m| m.funding_rate),
        next_funding_ms: r.mark.map(|m| m.next_funding_ms),
    }
}

fn to_usdm_quote(r: SecondRow) -> OutputEvent {
    OutputEvent::UsdmQuote {
        symbol: r.symbol.as_str(),
        ts_sec: r.ts_sec,
        microprice: r.microprice,
        spread_bps: r.spread_bps,
        mark_price: r.mark.map(|m| m.mark_price),
        funding_rate: r.mark.map(|m| m.funding_rate),
        next_funding_ms: r.mark.map(|m| m.next_funding_ms),
        n_updates: r.n_updates,
    }
}

fn parse_ws_mark(data: &Map<String, Value>) -> Option<(Symbol, MarkInfo)> {
    if data.get("e").is_some_and(|e| e.as_str() != Some("markPriceUpdate")) {
        return None;
    }
    let _ev_ms = parse_int(data.get("E")?).filter(|&t| t >= 0)?;
    let sym = Symbol::from_ci(data.get("s")?.as_str()?)?;
    let mark_price = parse_num(data.get("p")?).filter(|&p| p > 0.0)?;
    if let Some(v) = data.get("i").filter(|v| !v.is_null()) {
        parse_num(v).filter(|&i| i >= 0.0)?;
    }
    let funding_rate = match data.get("r").filter(|v| !v.is_null()) {
        Some(v) => parse_num(v)?,
        None => 0.0,
    };
    let next_funding_ms = match data.get("T").filter(|v| !v.is_null()) {
        Some(v) => parse_int(v).filter(|&t| t >= 0)?,
        None => 0,
    };
    Some((sym, MarkInfo { mark_price, funding_rate, next_funding_ms }))
}

fn parse_ws_depth(data: &Map<String, Value>, stream: &str, recv_ms: i64) -> Option<(Symbol, L2Snapshot)> {
    let event_time_ms = match data.get("E").filter(|v| !v.is_null()) {
        Some(v) => parse_int(v).filter(|&t| t >= 0)?,
        None => recv_ms,
    };
    let sym_raw = match stream.split_once('@') {
        Some((prefix, _)) => prefix,
        None => data.get("s")?.as_str()?,
    };
    let sym = Symbol::from_ci(sym_raw)?;
    let bids_val = if let Some(v) = data.get("bids") { v } else { data.get("b")? };
    let asks_val = if let Some(v) = data.get("asks") { v } else { data.get("a")? };
    let bids = parse_levels(bids_val)?;
    let asks = parse_levels(asks_val)?;
    Some((sym, L2Snapshot { event_time_ms, bids, asks }))
}

fn parse_levels(v: &Value) -> Option<Vec<(f64, f64)>> {
    let arr = v.as_array().filter(|a| !a.is_empty())?;
    let mut out = Vec::with_capacity(arr.len().min(20));
    for item in arr {
        let pair = item.as_array().filter(|p| p.len() == 2)?;
        let p = parse_num(&pair[0]).filter(|&x| x > 0.0)?;
        let q = parse_num(&pair[1]).filter(|&x| x >= 0.0)?;
        if out.len() < 20 {
            out.push((p, q));
        }
    }
    Some(out)
}

fn parse_ws_trade(data: &Map<String, Value>) -> Option<(Symbol, i64, f64, Option<f64>, bool)> {
    let ev_ms = parse_int(data.get("E")?).filter(|&t| t >= 0)?;
    let sym = Symbol::from_ci(data.get("s")?.as_str()?)?;
    let price = match data.get("p") {
        Some(v) => Some(parse_num(v).filter(|&p| p > 0.0)?),
        None => None,
    };
    let qty = parse_num(data.get("q")?).filter(|&q| q >= 0.0)?;
    let maker = match data.get("m") {
        Some(v) => v.as_bool()?,
        None => false,
    };
    Some((sym, ev_ms, qty, price, maker))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn spot_gap_blocks_spot_partial_depth_but_preserves_usdm() {
        let mut engine = StreamEngine::new();
        let seed = json!({"op":"seed_book","venue":"spot","symbol":"ETHUSDT",
                          "last_update_id":10,"bids":[[99,1]],"asks":[[101,1]]});
        engine.command(seed.as_object().unwrap());
        let gap = json!({"stream":"ethusdt@depth@100ms",
                         "data":{"s":"ETHUSDT","U":15,"u":16,"b":[],"a":[]}});
        assert!(matches!(
            engine.fast_frame(Venue::Spot, 1000, gap.as_object().unwrap()),
            Some(BookUpdate::Desync(Symbol::Eth))
        ));
        let partial = json!({"stream":"ethusdt@depth20@100ms",
                             "data":{"bids":[[99,1]],"asks":[[101,1]]}});
        let msg = partial.as_object().unwrap();
        engine.frame(Venue::Spot, 2000, msg);
        engine.frame(Venue::Usdm, 2000, msg);
        assert_eq!(engine.spot.watermark_ms(Symbol::Eth), None);
        assert_eq!(engine.usdm.watermark_ms(Symbol::Eth), Some(1000));
    }
}
