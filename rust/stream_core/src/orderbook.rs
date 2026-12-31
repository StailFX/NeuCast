//! Bounded, single-owner public L2 reconstruction. A ticker can advance the
//! visible best prices, but only a diff can advance the continuity cursor.
use crate::ofi::L2Snapshot;
use crate::types::{parse_num, Symbol, Venue};
use serde_json::{Map, Value};
use std::collections::VecDeque;

type Level = (f64, f64);
const DEPTH: usize = 200;
const SPOT_BUFFER: usize = 64;
// At 10ms per batch, cover the 2s reseed throttle and a 400ms REST round trip.
const USDM_BUFFER: usize = 256;
// Never truncate a delta: discarding even one deletion can invent liquidity.
const MAX_CHANGES: usize = 4096;

#[derive(Debug, PartialEq, Eq)]
pub enum DiffOutcome {
    Unsynced,
    Stale,
    Applied,
    GapReset,
}

#[derive(Debug)]
struct Diff {
    venue: Venue,
    first: i64,
    last: i64,
    prev: Option<i64>,
    bids: Vec<Level>,
    asks: Vec<Level>,
}

#[derive(Clone, Debug, Default)]
struct Levels {
    bids: Vec<Level>,
    asks: Vec<Level>,
}

impl Levels {
    fn apply(&mut self, diff: &Diff) {
        for &level in &diff.bids {
            update(&mut self.bids, level, false);
        }
        for &level in &diff.asks {
            update(&mut self.asks, level, true);
        }
    }

    fn valid_spread(&self) -> bool {
        !self.bids.is_empty() && !self.asks.is_empty() && self.bids[0].0 < self.asks[0].0
    }

    fn set_top(&mut self, bid: Level, ask: Level) {
        let bids = self.bids.partition_point(|l| l.0 > bid.0);
        let asks = self.asks.partition_point(|l| l.0 < ask.0);
        self.bids.drain(..bids);
        self.asks.drain(..asks);
        update(&mut self.bids, bid, false);
        update(&mut self.asks, ask, true);
    }
}

#[derive(Debug, Default)]
pub struct LocalBook {
    depth: Levels,
    // Preserve the diff-time spread while a faster ticker leads the diff stream.
    ticker: Option<Levels>,
    synced_id: Option<i64>,
    bridged: bool,
    buffered: VecDeque<Diff>,
    last_ticker_id: i64,
    pub gap_resets: u64,
}

fn valid((price, qty): Level) -> bool {
    price.is_finite() && price > 0. && qty.is_finite() && qty >= 0.
}

fn ordered(levels: &[Level], ascending: bool) -> bool {
    !levels.is_empty()
        && levels.iter().all(|&l| valid(l) && l.1 > 0.)
        && levels.windows(2).all(|p| {
            if ascending {
                p[0].0 < p[1].0
            } else {
                p[0].0 > p[1].0
            }
        })
}

fn update(side: &mut Vec<Level>, level: Level, ascending: bool) {
    let pos = side.binary_search_by(|l| {
        if ascending {
            l.0.total_cmp(&level.0)
        } else {
            level.0.total_cmp(&l.0)
        }
    });
    match pos {
        Ok(i) if level.1 == 0. => {
            side.remove(i);
        }
        Ok(i) => side[i] = level,
        Err(i) if level.1 > 0. && i < DEPTH => {
            side.insert(i, level);
            side.truncate(DEPTH);
        }
        _ => {}
    }
}

impl LocalBook {
    // A USDM replay must start with a batch spanning the snapshot. If a
    // wider retransmission arrives later, it must also cover every skipped
    // endpoint. A snapshot ahead of the whole window waits for a live bridge.
    fn replay_start(&self, id: i64) -> Option<usize> {
        let mut through = id;
        for (index, diff) in self.buffered.iter().enumerate() {
            if diff.venue == Venue::Spot {
                return Some(0);
            }
            through = through.max(diff.last);
            if diff.first <= id && diff.last == through {
                return Some(index);
            }
        }
        (through == id).then_some(self.buffered.len())
    }

    pub fn seed_snapshot(
        &mut self,
        last_update_id: i64,
        bids: Vec<Level>,
        asks: Vec<Level>,
    ) -> bool {
        if last_update_id < 0
            || !ordered(&bids, false)
            || !ordered(&asks, true)
            || bids[0].0 >= asks[0].0
        {
            if self.synced_id.is_some() {
                self.reset();
            }
            return false;
        }
        let Some(start) = self.replay_start(last_update_id) else {
            if !self.desynced() {
                self.reset();
            }
            return false;
        };
        self.depth.bids = bids[..bids.len().min(DEPTH)].to_vec();
        self.depth.asks = asks[..asks.len().min(DEPTH)].to_vec();
        self.synced_id = Some(last_update_id);
        self.bridged = false;
        self.ticker = None;
        // A newer REST snapshot may bridge this same window. Never lose the
        // failed replay or publish partially replayed levels.
        let buffered = std::mem::take(&mut self.buffered);
        for diff in buffered.iter().skip(start) {
            if self.apply(diff) == DiffOutcome::GapReset {
                self.buffered = buffered;
                return false;
            }
        }
        true
    }

    pub(crate) fn desynced(&self) -> bool {
        self.synced_id.is_none() && self.gap_resets > 0
    }

    fn reset(&mut self) -> DiffOutcome {
        self.synced_id = None;
        self.ticker = None;
        self.depth.bids.clear();
        self.depth.asks.clear();
        self.gap_resets = self.gap_resets.saturating_add(1);
        DiffOutcome::GapReset
    }

    fn stale(&self, venue: Venue, last: i64) -> bool {
        self.synced_id
            .is_some_and(|id| last < id || (last == id && (venue == Venue::Spot || self.bridged)))
    }

    pub fn apply_diff(
        &mut self,
        venue: Venue,
        first: i64,
        last: i64,
        prev: Option<i64>,
        bids: Vec<Level>,
        asks: Vec<Level>,
    ) -> DiffOutcome {
        if self.stale(venue, last) {
            return DiffOutcome::Stale;
        }
        if first < 0
            || first > last
            || last <= 0
            || prev.is_some_and(|p| p < 0)
            || bids.len() > MAX_CHANGES
            || asks.len() > MAX_CHANGES
            || !bids.iter().chain(&asks).copied().all(valid)
        {
            return self.reset();
        }
        let diff = Diff {
            venue,
            first,
            last,
            prev,
            bids,
            asks,
        };
        if self.synced_id.is_none() {
            let capacity = match venue {
                Venue::Spot => SPOT_BUFFER,
                Venue::Usdm => USDM_BUFFER,
            };
            if self.buffered.len() == capacity {
                self.buffered.pop_front();
            }
            self.buffered.push_back(diff);
            return DiffOutcome::Unsynced;
        }
        let outcome = self.apply(&diff);
        if venue == Venue::Usdm && outcome == DiffOutcome::GapReset {
            // The first batch after a gap may span the replacement snapshot.
            self.buffered.push_back(diff);
        }
        outcome
    }

    fn apply(&mut self, diff: &Diff) -> DiffOutcome {
        let id = self.synced_id.expect("seeded before applying a diff");
        if diff.last <= id {
            // U <= snapshot == u is a valid USDM bridge. Its levels are
            // already in REST, but the next batch must link via pu == u.
            if diff.venue == Venue::Usdm && diff.last == id {
                self.bridged = true;
            }
            return DiffOutcome::Stale;
        }
        // Spot requires consecutive update IDs (U <= id + 1). USDM's initial bridge
        // requires U <= id <= u, while subsequent USDM diffs link strictly via pu == id
        // (Binance USDM non-depth engine events routinely make U > id + 1).
        let gap = match diff.venue {
            Venue::Spot => diff.first > id + 1,
            Venue::Usdm if !self.bridged => diff.first > id,
            Venue::Usdm => diff.prev != Some(id),
        };
        if gap {
            return self.reset();
        }
        if diff.last > self.last_ticker_id {
            if let Some(visible) = self.ticker.take() {
                self.depth = visible;
            }
        }
        self.depth.apply(diff);
        if !self.depth.valid_spread() {
            return self.reset();
        }
        if let Some(visible) = &mut self.ticker {
            // A lagging batch can change deeper prices, but cannot undo the
            // latest best bid/ask or make an older quote executable again.
            let (bid, ask) = (visible.bids[0], visible.asks[0]);
            visible.apply(diff);
            visible.set_top(bid, ask);
        }
        self.synced_id = Some(diff.last);
        self.bridged = true;
        DiffOutcome::Applied
    }

    pub fn apply_ticker(&mut self, id: i64, bid: Level, ask: Level) -> bool {
        if !self.synced_id.is_some_and(|current| id >= current) || !self.valid_ticker(id, bid, ask)
        {
            return false;
        }
        self.last_ticker_id = id;
        let visible = self.ticker.get_or_insert_with(|| self.depth.clone());
        visible.set_top(bid, ask);
        true
    }

    fn valid_ticker(&self, id: i64, bid: Level, ask: Level) -> bool {
        id > self.last_ticker_id
            && valid(bid)
            && valid(ask)
            && bid.0 < ask.0
            && bid.1 > 0.
            && ask.1 > 0.
    }

    pub fn top_snapshot(&self, event_time_ms: i64, limit: usize) -> Option<L2Snapshot> {
        self.synced_id?;
        let visible = self.ticker.as_ref().unwrap_or(&self.depth);
        (limit > 0 && event_time_ms >= 0).then(|| L2Snapshot {
            event_time_ms,
            bids: visible.bids[..limit.min(visible.bids.len())].to_vec(),
            asks: visible.asks[..limit.min(visible.asks.len())].to_vec(),
        })
    }
}

/// Only this module can construct a fast-path snapshot. Execution borrows the
/// same validated USDM depth that the engine subsequently sends to the bucketer.
#[derive(Debug)]
pub struct BookSnapshot {
    pub(crate) symbol: Symbol,
    pub(crate) id: i64,
    pub(crate) snapshot: L2Snapshot,
    pub(crate) executable: bool,
}

#[derive(Debug)]
pub enum BookUpdate {
    Snapshot(BookSnapshot),
    Desync(Symbol),
    Ignored,
}

fn levels(value: &Value) -> Option<Vec<Level>> {
    let rows = value.as_array().filter(|v| v.len() <= MAX_CHANGES)?;
    rows.iter()
        .map(|row| {
            let [p, q] = row.as_array()?.as_slice() else {
                return None;
            };
            Some((parse_num(p)?, parse_num(q)?))
        })
        .collect()
}

impl LocalBook {
    pub(crate) fn seed(&mut self, cmd: &Map<String, Value>) -> bool {
        let id = cmd
            .get("last_update_id")
            .and_then(Value::as_i64)
            .unwrap_or(-1);
        let side = |key| cmd.get(key).and_then(levels).unwrap_or_default();
        self.seed_snapshot(id, side("bids"), side("asks"))
    }

    fn diff(&mut self, venue: Venue, data: &Value, id: i64) -> DiffOutcome {
        if self.stale(venue, id) {
            return DiffOutcome::Stale;
        }
        let (Some(first), Some(bids), Some(asks)) =
            (data["U"].as_i64(), levels(&data["b"]), levels(&data["a"]))
        else {
            return self.reset();
        };
        let prev = match data.get("pu") {
            None => None,
            Some(v) => match v.as_i64() {
                Some(p) => Some(p),
                None => return self.reset(),
            },
        };
        self.apply_diff(venue, first, id, prev, bids, asks)
    }
}

/// None means legacy traffic. Invalid, stale and pre-seed fast frames must
/// never fall through to the partial-depth parser, even with two nonempty sides.
pub(crate) fn reconstruct(
    books: &mut [LocalBook; 3],
    venue: Venue,
    msg: &Map<String, Value>,
    recv: i64,
    standalone: bool,
) -> Option<BookUpdate> {
    if recv < 0 {
        return Some(BookUpdate::Ignored);
    }
    let stream = msg.get("stream")?.as_str()?;
    let (prefix, suffix) = stream.split_once('@')?;
    if !matches!(suffix, "bookTicker" | "depth" | "depth@100ms" | "depth@0ms") {
        return None;
    }
    let ignored = Some(BookUpdate::Ignored);
    let Some(data) = msg.get("data") else {
        return ignored;
    };
    let Some(symbol) = data["s"].as_str().and_then(Symbol::from_exact) else {
        return ignored;
    };
    if !prefix.eq_ignore_ascii_case(symbol.as_str()) {
        return ignored;
    }
    let Some(id) = data["u"].as_i64().filter(|id| *id > 0) else {
        return ignored;
    };
    let event = match data.get("E") {
        Some(v) => match v.as_i64().filter(|ms| *ms >= 0) {
            Some(ms) => ms,
            None => return ignored,
        },
        None => recv,
    };
    let book = &mut books[symbol.index()];
    if suffix == "bookTicker" {
        if data.get("e").is_some_and(|v| v != "bookTicker") {
            return ignored;
        }
        let (Some(b), Some(bq), Some(a), Some(aq)) = (
            parse_num(&data["b"]),
            parse_num(&data["B"]),
            parse_num(&data["a"]),
            parse_num(&data["A"]),
        ) else {
            return ignored;
        };
        let (bid, ask) = ((b, bq), (a, aq));
        if standalone
            && book.synced_id.is_none()
            && book.gap_resets == 0
            && book.valid_ticker(id, bid, ask)
        {
            book.last_ticker_id = id;
            return Some(BookUpdate::Snapshot(BookSnapshot {
                symbol,
                id,
                executable: false,
                snapshot: L2Snapshot {
                    event_time_ms: event,
                    bids: vec![bid],
                    asks: vec![ask],
                },
            }));
        }
        if !book.apply_ticker(id, bid, ask) {
            return ignored;
        }
    } else {
        if data.get("e").is_some_and(|v| v != "depthUpdate") {
            return ignored;
        }
        match book.diff(venue, data, id) {
            DiffOutcome::GapReset => return Some(BookUpdate::Desync(symbol)),
            DiffOutcome::Applied if id > book.last_ticker_id => {}
            _ => return ignored,
        }
    }
    Some(BookUpdate::Snapshot(BookSnapshot {
        symbol,
        id,
        executable: venue == Venue::Usdm,
        snapshot: book.top_snapshot(event, 20).expect("synced book"),
    }))
}
