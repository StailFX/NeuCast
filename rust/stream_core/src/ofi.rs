#[derive(Debug, Clone, PartialEq)]
pub struct L2Snapshot {
    pub event_time_ms: i64,
    pub bids: Vec<(f64, f64)>,
    pub asks: Vec<(f64, f64)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameFeatures {
    pub ofi: f64,
    pub microprice: f64,
    pub depth_imb: f64,
    pub spread_bps: f64,
}

pub fn compute_ofi(prev: Option<&L2Snapshot>, curr: &L2Snapshot) -> f64 {
    let Some(prev) = prev else {
        return 0.0;
    };
    let (Some(&(pb_n, qb_n)), Some(&(pa_n, qa_n))) = (curr.bids.first(), curr.asks.first()) else {
        return 0.0;
    };
    let (Some(&(pb_p, qb_p)), Some(&(pa_p, qa_p))) = (prev.bids.first(), prev.asks.first()) else {
        return 0.0;
    };

    let bid_term = (if pb_n >= pb_p { qb_n } else { 0.0 })
        - (if pb_n <= pb_p { qb_p } else { 0.0 });
    let ask_term = (if pa_n >= pa_p { qa_p } else { 0.0 })
        - (if pa_n <= pa_p { qa_n } else { 0.0 });
    bid_term + ask_term
}

pub fn compute_microprice(snap: &L2Snapshot) -> f64 {
    let (Some(&(pb, qb)), Some(&(pa, qa))) = (snap.bids.first(), snap.asks.first()) else {
        return 0.0;
    };
    let denom = qa + qb;
    if denom <= 0.0 {
        return (pa + pb) * 0.5;
    }
    (pb * qa + pa * qb) / denom
}

pub fn compute_depth_imbalance(snap: &L2Snapshot, levels: usize) -> f64 {
    let sum_b: f64 = snap.bids.iter().take(levels).map(|&(_, q)| q).sum();
    let sum_a: f64 = snap.asks.iter().take(levels).map(|&(_, q)| q).sum();
    let denom = sum_b + sum_a;
    if denom <= 0.0 {
        return 0.0;
    }
    (sum_b - sum_a) / denom
}

pub fn compute_spread_bps(snap: &L2Snapshot) -> (f64, f64) {
    let (Some(&(pb, _)), Some(&(pa, _))) = (snap.bids.first(), snap.asks.first()) else {
        return (0.0, 0.0);
    };
    let mid = (pa + pb) * 0.5;
    if mid <= 0.0 {
        return (0.0, 0.0);
    }
    ((pa - pb) / mid * 10_000.0, mid)
}

pub fn features_from_snapshot(
    snap: &L2Snapshot,
    prev: Option<&L2Snapshot>,
    depth_levels: usize,
) -> FrameFeatures {
    let (spread_bps, _) = compute_spread_bps(snap);
    FrameFeatures {
        ofi: compute_ofi(prev, snap),
        microprice: compute_microprice(snap),
        depth_imb: compute_depth_imbalance(snap, depth_levels),
        spread_bps,
    }
}
