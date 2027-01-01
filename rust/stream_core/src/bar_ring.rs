use std::collections::VecDeque;
use std::time::Instant;

use crate::model::ModelRegistry;
use crate::types::{BarEnrichment, ClosedBar, CompSum, OutputEvent, SecondRow, Symbol, SymbolBars};
use crate::{hybrid_features, toxicity};

#[derive(Debug)]
struct InFlightBar {
    bucket_sec: i64,
    n_sec: i64,
    microprice_open: f64,
    microprice_high: f64,
    microprice_low: f64,
    microprice_close: f64,
    ofi_sum: CompSum,
    depth_imb_last: f64,
    depth_imb_sum: CompSum,
    trade_imb_sum: CompSum,
    trade_imb_abs_sum: CompSum,
    spread_bps_sum: CompSum,
    n_updates_sum: i64,
    tail_5s: bool,
}

impl InFlightBar {
    fn new(bucket_sec: i64, step_sec: i64, row: &SecondRow) -> Self {
        let mut bar = Self {
            bucket_sec,
            n_sec: 0,
            microprice_open: row.microprice,
            microprice_high: row.microprice,
            microprice_low: row.microprice,
            microprice_close: row.microprice,
            ofi_sum: CompSum::default(),
            depth_imb_last: row.depth_imb,
            depth_imb_sum: CompSum::default(),
            trade_imb_sum: CompSum::default(),
            trade_imb_abs_sum: CompSum::default(),
            spread_bps_sum: CompSum::default(),
            n_updates_sum: 0,
            tail_5s: false,
        };
        bar.add(step_sec, row);
        bar
    }

    fn add(&mut self, step_sec: i64, row: &SecondRow) {
        self.n_sec += 1;
        self.microprice_high = self.microprice_high.max(row.microprice);
        self.microprice_low = self.microprice_low.min(row.microprice);
        self.microprice_close = row.microprice;
        self.ofi_sum.add(row.ofi);
        self.depth_imb_last = row.depth_imb;
        self.depth_imb_sum.add(row.depth_imb);
        self.trade_imb_sum.add(row.trade_imb);
        self.trade_imb_abs_sum.add(row.trade_imb.abs());
        self.spread_bps_sum.add(row.spread_bps);
        self.n_updates_sum += row.n_updates;
        if row.ts_sec >= self.bucket_sec + step_sec - 5 {
            self.tail_5s = true;
        }
    }

    fn finalize(self) -> (ClosedBar, bool) {
        let n = self.n_sec as f64;
        let ofi_s = self.ofi_sum.value();
        let depth_s = self.depth_imb_sum.value();
        (
            ClosedBar {
                bucket_sec: self.bucket_sec,
                n_sec: self.n_sec,
                microprice_open: self.microprice_open,
                microprice_high: self.microprice_high,
                microprice_low: self.microprice_low,
                microprice_close: self.microprice_close,
                ofi_sum: ofi_s,
                ofi_mean: ofi_s / n,
                depth_imb_last: self.depth_imb_last,
                depth_imb_mean: depth_s / n,
                trade_imb_sum: self.trade_imb_sum.value(),
                trade_imb_abs_sum: self.trade_imb_abs_sum.value(),
                spread_bps_mean: self.spread_bps_sum.value() / n,
                n_updates_sum: self.n_updates_sum,
            },
            self.tail_5s,
        )
    }
}

#[derive(Debug)]
struct HorizonRing {
    horizon: &'static str,
    bar_minutes: i64,
    step_sec: i64,
    capacity: usize,
    min_secs_keep: i64,
    min_secs_ready: i64,
    rings: [VecDeque<(ClosedBar, bool)>; 3],
    inflight: [Option<InFlightBar>; 3],
    last_emitted_close_sec: Option<i64>,
}

impl HorizonRing {
    fn new(horizon: &'static str, bar_minutes: i64, capacity: usize) -> Self {
        let step_sec = bar_minutes * 60;
        Self {
            horizon,
            bar_minutes,
            step_sec,
            capacity,
            min_secs_keep: 10_i64.max(step_sec / 4),
            min_secs_ready: (step_sec * 4) / 5,
            rings: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            inflight: [None, None, None],
            last_emitted_close_sec: None,
        }
    }

    fn push_finalized(&mut self, idx: usize, cur: InFlightBar) {
        if cur.n_sec >= self.min_secs_keep {
            if self.rings[idx].len() == self.capacity {
                self.rings[idx].pop_front();
            }
            self.rings[idx].push_back(cur.finalize());
        }
    }

    fn ingest_second(&mut self, sym: Symbol, row: &SecondRow) {
        let idx = sym.index();
        let bucket_sec = row.ts_sec.div_euclid(self.step_sec) * self.step_sec;
        if let Some(cur) = self.inflight[idx].as_ref() {
            if cur.bucket_sec > bucket_sec {
                return;
            }
            if cur.bucket_sec < bucket_sec {
                let prev = self.inflight[idx].take().unwrap();
                self.push_finalized(idx, prev);
            }
        }
        if self.rings[idx].back().is_some_and(|(b, _)| b.bucket_sec >= bucket_sec) {
            return;
        }
        match &mut self.inflight[idx] {
            Some(cur) => cur.add(self.step_sec, row),
            None => self.inflight[idx] = Some(InFlightBar::new(bucket_sec, self.step_sec, row)),
        }
    }

    fn advance_closed_sec(&mut self, sym: Symbol, closed_sec: i64) {
        let idx = sym.index();
        if self.inflight[idx]
            .as_ref()
            .is_some_and(|cur| cur.bucket_sec + self.step_sec <= closed_sec + 1)
        {
            let cur = self.inflight[idx].take().unwrap();
            self.push_finalized(idx, cur);
        }
    }

    fn min_len(&self) -> usize {
        self.rings.iter().map(VecDeque::len).min().unwrap_or(0)
    }

    fn mark_live_handoff(&mut self, max_spot_sec: Option<i64>) {
        let mut bound = max_spot_sec.map(|s| ((s + 1).div_euclid(self.step_sec)) * self.step_sec);
        for ring in &self.rings {
            if let Some((b, _)) = ring.back() {
                let cs = b.bucket_sec + self.step_sec;
                bound = Some(bound.map_or(cs, |prev| prev.max(cs)));
            }
        }
        if let Some(b_sec) = bound {
            self.last_emitted_close_sec =
                Some(self.last_emitted_close_sec.map_or(b_sec, |p| p.max(b_sec)));
        }
    }

    fn try_emit(
        &mut self,
        watermarks_ms: &[Option<i64>; 3],
        compact: bool,
        models: &ModelRegistry,
    ) -> Option<OutputEvent> {
        let min_wm_ms = watermarks_ms
            .iter()
            .copied()
            .try_fold(i64::MAX, |acc, w| w.map(|v| acc.min(v)))?;
        let last_bucket = self.rings[0].back()?.0.bucket_sec;
        let close_sec = last_bucket + self.step_sec;
        if self.last_emitted_close_sec.is_some_and(|prev| close_sec <= prev)
            || min_wm_ms < (close_sec - 1) * 1000
        {
            return None;
        }
        for ring in &self.rings {
            if ring.len() < 61 {
                return None;
            }
            let &(ref last_bar, tail_ok) = ring.back()?;
            if last_bar.bucket_sec != last_bucket || !tail_ok {
                return None;
            }
            let start = ring.len() - 61;
            if ring[start].0.n_sec < self.min_secs_ready {
                return None;
            }
            for i in (start + 1)..ring.len() {
                if ring[i].0.n_sec < self.min_secs_ready
                    || ring[i].0.bucket_sec - ring[i - 1].0.bucket_sec != self.step_sec
                {
                    return None;
                }
            }
        }
        self.last_emitted_close_sec = Some(close_sec);
        let clone_bars = |idx: usize| self.rings[idx].iter().map(|(b, _)| b.clone()).collect();
        let bars = SymbolBars {
            btcusdt: clone_bars(0),
            ethusdt: clone_bars(1),
            bnbusdt: clone_bars(2),
        };
        let started = Instant::now();
        let enrichment = toxicity::latest(&bars, last_bucket, self.step_sec).map(|toxicity| {
            let features = hybrid_features::latest(&bars);
            let feature_ns = started.elapsed().as_nanos() as u64;
            let mut enrichment = BarEnrichment {
                feature_schema: hybrid_features::SCHEMA,
                feature_ns,
                model_ns: None,
                predictions: None,
                features,
                toxicity,
            };
            if models.complete(self.bar_minutes) {
                let started = Instant::now();
                enrichment.predictions = Symbol::ALL.into_iter().map(|symbol| {
                    let name = symbol.as_str();
                    let row = enrichment.features.get(name)?.as_slice().try_into().ok()?;
                    Some((name, models.score(symbol, self.bar_minutes, row)?))
                }).collect::<Option<_>>();
                enrichment.model_ns = enrichment.predictions.as_ref().map(|_| started.elapsed().as_nanos() as u64);
            }
            enrichment
        });
        Some(OutputEvent::BarClosed {
            horizon: self.horizon,
            bar_minutes: self.bar_minutes,
            bucket_sec: last_bucket,
            close_sec,
            bars: (!compact || self.bar_minutes == 15).then_some(bars),
            enrichment,
        })
    }
}

#[derive(Debug)]
pub struct SpotBarRings {
    horizons: [HorizonRing; 3],
    compact: bool,
    pub(crate) models: ModelRegistry,
}

impl Default for SpotBarRings {
    fn default() -> Self {
        Self::new()
    }
}

impl SpotBarRings {
    pub fn new() -> Self {
        Self {
            compact: false,
            models: ModelRegistry::default(),
            horizons: [
                HorizonRing::new("1m", 1, 120),
                HorizonRing::new("5m", 5, 96),
                HorizonRing::new("15m", 15, 96),
            ],
        }
    }

    pub(crate) fn enable_compact_bars(&mut self) {
        self.compact = true;
    }

    pub fn ingest_second(&mut self, sym: Symbol, row: SecondRow) {
        for h in &mut self.horizons {
            h.ingest_second(sym, &row);
        }
    }

    pub fn advance_closed_sec(&mut self, sym: Symbol, closed_sec: i64) {
        for h in &mut self.horizons {
            h.advance_closed_sec(sym, closed_sec);
        }
    }

    pub fn mark_live_handoff(&mut self, max_spot_sec: Option<i64>) {
        for h in &mut self.horizons {
            h.mark_live_handoff(max_spot_sec);
        }
    }

    pub fn ready_counts(&self) -> (usize, usize, usize) {
        (
            self.horizons[0].min_len(),
            self.horizons[1].min_len(),
            self.horizons[2].min_len(),
        )
    }

    pub fn collect_ready_events(&mut self, watermarks_ms: &[Option<i64>; 3]) -> Vec<OutputEvent> {
        self.horizons
            .iter_mut()
            .filter_map(|h| h.try_emit(watermarks_ms, self.compact, &self.models))
            .collect()
    }
}
