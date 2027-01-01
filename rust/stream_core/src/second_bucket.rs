use std::collections::BTreeMap;

use crate::ofi::{features_from_snapshot, FrameFeatures, L2Snapshot};
use crate::types::{CompSum, MarkInfo, SecondRow, Symbol, MAX_SPREAD_BPS};
use crate::vpin::{signed_notional, RollingVPIN};

const MAX_SNAPSHOT_GAP_MS: i64 = 5_000;
const DEPTH_LEVELS: usize = 10;

#[derive(Debug, Default)]
struct SecondAccum {
    ofi: CompSum,
    microprice: CompSum,
    depth_imb: CompSum,
    spread_bps: CompSum,
    trade_imb: CompSum,
    n_updates: i64,
    pending_vpin: Vec<f64>,
}

impl SecondAccum {
    fn add_frame(&mut self, feat: FrameFeatures) {
        self.ofi.add(feat.ofi);
        self.microprice.add(feat.microprice);
        self.depth_imb.add(feat.depth_imb);
        self.spread_bps.add(feat.spread_bps);
        self.n_updates += 1;
    }
}

#[derive(Debug, Default)]
struct SymbolState {
    prev_snap: Option<L2Snapshot>,
    watermark_ms: Option<i64>,
    buckets: BTreeMap<i64, SecondAccum>,
    latest_mark: Option<MarkInfo>,
    vpin: RollingVPIN,
}

impl SymbolState {
    fn advance_wm(&mut self, wm_ms: i64) {
        self.watermark_ms = Some(self.watermark_ms.map_or(wm_ms, |prev| prev.max(wm_ms)));
    }

    fn drain_before(&mut self, sym: Symbol, bound_ms: i64, out: &mut Vec<SecondRow>) {
        let keep = self.buckets.split_off(&bound_ms);
        let completed = std::mem::replace(&mut self.buckets, keep);
        for (sec_ms, mut acc) in completed {
            self.advance_wm(sec_ms);
            if !acc.pending_vpin.is_empty() {
                self.vpin.drain(&mut acc.pending_vpin, sec_ms);
            }
            if acc.n_updates <= 0 {
                continue;
            }
            let n = acc.n_updates as f64;
            let microprice = acc.microprice.value() / n;
            let spread_bps = acc.spread_bps.value() / n;
            if !microprice.is_finite()
                || microprice <= 0.0
                || !spread_bps.is_finite()
                || !(0.0..MAX_SPREAD_BPS).contains(&spread_bps)
            {
                continue;
            }
            out.push(SecondRow {
                symbol: sym,
                ts_sec: sec_ms.div_euclid(1000),
                ofi: safe_f64(acc.ofi.value()),
                microprice,
                depth_imb: safe_f64(acc.depth_imb.value() / n),
                spread_bps,
                trade_imb: safe_f64(acc.trade_imb.value()),
                vpin: safe_unit_f64(self.vpin.value()),
                n_updates: acc.n_updates,
                mark: self.latest_mark,
            });
        }
    }
}

#[derive(Debug, Default)]
pub struct VenueBucketer {
    states: [SymbolState; 3],
}

impl VenueBucketer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn watermark_ms(&self, sym: Symbol) -> Option<i64> {
        self.states[sym.index()].watermark_ms
    }

    pub fn watermarks_ms(&self) -> [Option<i64>; 3] {
        [
            self.states[0].watermark_ms,
            self.states[1].watermark_ms,
            self.states[2].watermark_ms,
        ]
    }

    pub fn advance_watermark_ms(&mut self, sym: Symbol, wm_ms: i64) {
        self.states[sym.index()].advance_wm(wm_ms);
    }

    pub fn set_mark(&mut self, sym: Symbol, mark: MarkInfo) {
        self.states[sym.index()].latest_mark = Some(mark);
    }

    pub fn on_snapshot(&mut self, sym: Symbol, snap: L2Snapshot) -> Vec<SecondRow> {
        if snap.event_time_ms < 0 {
            return Vec::new();
        }
        let second_ms = snap.event_time_ms.div_euclid(1000) * 1000;
        let st = &mut self.states[sym.index()];
        if st.watermark_ms.is_some_and(|wm| second_ms <= wm) {
            return Vec::new();
        }
        if st.prev_snap.as_ref().is_some_and(|prev| {
            snap.event_time_ms < prev.event_time_ms
                || snap.event_time_ms - prev.event_time_ms > MAX_SNAPSHOT_GAP_MS
        }) {
            st.prev_snap = None;
        }
        let feat = features_from_snapshot(&snap, st.prev_snap.as_ref(), DEPTH_LEVELS);
        st.prev_snap = Some(snap);
        st.buckets.entry(second_ms).or_default().add_frame(feat);
        st.advance_wm(second_ms - 1000);
        let mut out = Vec::new();
        st.drain_before(sym, second_ms, &mut out);
        out
    }

    pub fn on_trade(
        &mut self,
        sym: Symbol,
        event_time_ms: i64,
        qty: f64,
        price: Option<f64>,
        is_buyer_maker: bool,
    ) {
        if event_time_ms < 0 || !qty.is_finite() || qty < 0.0 {
            return;
        }
        let second_ms = event_time_ms.div_euclid(1000) * 1000;
        let st = &mut self.states[sym.index()];
        if st.watermark_ms.is_some_and(|wm| second_ms <= wm) {
            return;
        }
        let acc = st.buckets.entry(second_ms).or_default();
        let signed = if is_buyer_maker { -qty } else { qty };
        acc.trade_imb.add(signed);
        if let Some(p) = price {
            let signed_vol = signed_notional(qty, p, !is_buyer_maker);
            if signed_vol != 0.0 {
                let ready = acc.n_updates > 0;
                st.vpin
                    .record(signed_vol, second_ms, &mut acc.pending_vpin, ready);
            }
        }
    }

    pub fn flush_watermark(&mut self, now_ms: i64) -> Vec<SecondRow> {
        if now_ms < 1250 {
            return Vec::new();
        }
        let cutoff_ms = ((now_ms - 250).div_euclid(1000) - 1) * 1000;
        let mut out = Vec::new();
        for sym in Symbol::ALL {
            let st = &mut self.states[sym.index()];
            st.drain_before(sym, cutoff_ms + 1000, &mut out);
            st.advance_wm(cutoff_ms);
        }
        out
    }
}

fn safe_f64(x: f64) -> f64 {
    if x.is_finite() { x } else { 0.0 }
}

fn safe_unit_f64(x: f64) -> f64 {
    if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        0.0
    }
}
