//! Last-row equivalent of app/highfreq/feature_pipeline_hybrid.py.
use std::collections::BTreeMap;
use std::f64::consts::TAU;

use crate::types::{ClosedBar, CompSum, SymbolBars};

pub const SCHEMA: u8 = 1;

fn sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut total = CompSum::default();
    for x in values {
        total.add(x);
    }
    total.value()
}

// Follow pandas' rolling Welford updates, including separate roundoff
// corrections on eviction and insertion. Recomputing just the final window
// can change bb_z20 by >1e-9 for tick-sized moves at high price levels.
fn rolling_std<const W: usize>(values: impl Iterator<Item = f64>) -> f64 {
    let mut window = [0.0; W];
    let (mut mean, mut ss) = (0.0, 0.0);
    let (mut remove_error, mut add_error) = (0.0, 0.0);
    let mut update = |x: f64, count: usize, sign: f64, error: &mut f64| {
        let prior = mean - *error;
        let y = x - *error;
        let delta = y - mean;
        *error = (delta + mean) - y;
        mean += sign * delta / count as f64;
        ss += sign * (x - prior) * (x - mean);
    };
    for (i, x) in values.enumerate() {
        let slot = &mut window[i % W];
        if i >= W {
            update(*slot, W - 1, -1.0, &mut remove_error);
        }
        *slot = x;
        update(x, W.min(i + 1), 1.0, &mut add_error);
    }
    if window.iter().all(|&x| x == window[0]) {
        return 0.0;
    }
    (ss.max(0.0) / (W - 1) as f64).sqrt()
}

// A one-ULP shift in the mean is amplified by narrow Bollinger bands.
// Mirror the reference rolling mean's two independent Kahan corrections.
fn rolling_close_mean<const W: usize>(rows: &[ClosedBar]) -> f64 {
    let (mut total, mut added, mut removed) = (0.0, 0.0, 0.0);
    let mut accumulate = |value: f64, correction: &mut f64| {
        let y = value - *correction;
        let next = total + y;
        *correction = (next - total) - y;
        total = next;
    };
    for (i, row) in rows.iter().enumerate() {
        if i >= W {
            accumulate(-rows[i - W].microprice_close, &mut removed);
        }
        accumulate(row.microprice_close, &mut added);
    }
    total / W as f64
}

fn bps(price: f64, anchor: f64) -> f64 {
    (price / anchor - 1.0) * 1e4
}

fn lag_return(rows: &[ClosedBar], lag: usize) -> f64 {
    let i = rows.len() - 1;
    bps(rows[i].microprice_close, rows[i - lag].microprice_close)
}

fn trade_ratio(row: &ClosedBar) -> f64 {
    (row.trade_imb_sum / row.trade_imb_abs_sum.max(1e-9)).clamp(-1.0, 1.0)
}

fn ema(rows: &[ClosedBar], span: f64) -> f64 {
    // adjust=False starts at the first retained close, including bars before RV60.
    let alpha = 2.0 / (span + 1.0);
    rows[1..]
        .iter()
        .fold(rows[0].microprice_close, |prev, row| {
            let c = row.microprice_close;
            if prev == c {
                prev
            } else {
                (1.0 - alpha) * prev + alpha * c
            }
        })
}

fn vector(rows: &[ClosedBar], peers: [&[ClosedBar]; 2]) -> Vec<f64> {
    let n = rows.len();
    let last = &rows[n - 1];
    let prev = &rows[n - 2];
    let tail = |k| &rows[n - k..];
    let updates = sum(tail(30).iter().map(|b| b.n_updates_sum as f64)) / 30.0;
    let c = last.microprice_close;
    let o = last.microprice_open;
    let range = last.microprice_high - last.microprice_low;
    let returns = rows
        .windows(2)
        .map(|p| bps(p[1].microprice_close, p[0].microprice_close));
    let r1 = lag_return(rows, 1);
    let rv10 = rolling_std::<10>(returns.clone());
    let rv60 = rolling_std::<60>(returns);
    let std = rolling_std::<20>(rows.iter().map(|b| b.microprice_close));
    let mean = if std == 0.0 && tail(20).iter().all(|b| b.microprice_close == c) {
        c
    } else {
        rolling_close_mean::<20>(rows)
    };
    let minute = last.bucket_sec.rem_euclid(86400) / 60;
    let hour = (minute / 60) as f64 + (minute % 60) as f64 / 60.0;
    let (sin, cos) = (TAU * hour / 24.0).sin_cos();

    // HYBRID_BASE_COLUMNS, followed by two blocks of five peer features.
    let mut values = [0.0; 40];
    values[..30].copy_from_slice(&[
        last.ofi_sum,
        last.ofi_mean,
        sum(tail(3).iter().map(|b| b.ofi_sum)),
        sum(tail(10).iter().map(|b| b.ofi_sum)),
        last.depth_imb_last,
        last.depth_imb_mean,
        sum(tail(3).iter().map(|b| b.depth_imb_mean)) / 3.0,
        last.depth_imb_last - prev.depth_imb_last,
        last.trade_imb_sum,
        trade_ratio(last),
        sum(tail(3).iter().map(trade_ratio)) / 3.0,
        last.trade_imb_sum - prev.trade_imb_sum,
        last.spread_bps_mean,
        last.n_updates_sum as f64 / updates.max(1.0),
        bps(c, o),
        range / o.max(1e-9) * 1e4,
        (c - o).abs() / range.max(1e-9),
        (c - last.microprice_low) / range.max(1e-9),
        r1,
        lag_return(rows, 3),
        lag_return(rows, 10),
        lag_return(rows, 30),
        bps(c, ema(rows, 5.0)),
        bps(c, ema(rows, 20.0)),
        rv10,
        rv60,
        rv10 / rv60.max(1e-6),
        (c - mean) / std.max(1e-9),
        sin,
        cos,
    ]);
    for (out, peer) in values[30..].chunks_exact_mut(5).zip(peers) {
        let p = &peer[peer.len() - 1];
        let pr1 = lag_return(peer, 1);
        out.copy_from_slice(&[
            pr1,
            lag_return(peer, 3),
            r1 - pr1,
            p.depth_imb_last,
            p.ofi_sum,
        ]);
    }
    for x in &mut values {
        if !x.is_finite() {
            *x = 0.0;
        }
    }
    values.into()
}

/// Compute vectors for a ready event. The ring requires 61 contiguous bars per
/// symbol ending at the same bucket, so all peer lags align by timestamp.
/// Each row uses lexicographic peer order, distinct from the ring index order.
pub fn latest(bars: &SymbolBars) -> BTreeMap<&'static str, Vec<f64>> {
    let (bnb, btc, eth) = (&bars.bnbusdt, &bars.btcusdt, &bars.ethusdt);
    BTreeMap::from([
        ("BNBUSDT", vector(bnb, [btc, eth])),
        ("BTCUSDT", vector(btc, [bnb, eth])),
        ("ETHUSDT", vector(eth, [bnb, btc])),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ClosedBar, SymbolBars};

    fn history(base: f64) -> Vec<ClosedBar> {
        (0..80)
            .map(|i| {
                let x = i as f64;
                ClosedBar {
                    bucket_sec: i * 60,
                    n_sec: 60,
                    microprice_open: base + x,
                    microprice_close: base + x + 0.5,
                    microprice_high: base + x + 1.0,
                    microprice_low: base + x - 1.0,
                    depth_imb_last: x / 100.0,
                    depth_imb_mean: x / 200.0,
                    ofi_sum: x,
                    ofi_mean: x / 60.0,
                    trade_imb_sum: x - 35.0,
                    trade_imb_abs_sum: 50.0,
                    spread_bps_mean: 0.1,
                    n_updates_sum: i + 1,
                }
            })
            .collect()
    }

    #[test]
    fn matches_pandas_rolling_variance_at_tick_scale() {
        let mut rows = history(50_000.0);
        rows.extend(history(50_000.0).into_iter().take(40));
        for (i, row) in rows.iter_mut().enumerate() {
            row.bucket_sec = i as i64 * 60;
            row.microprice_close = 50_000.0 + i as f64 * 0.01;
        }
        let values = vector(&rows, [&rows, &rows]);
        assert!((values[27] - 1.6057930728640428).abs() <= 1e-9);
    }

    #[test]
    fn matches_hybrid_pipeline_with_full_ring_ewms_and_sorted_peers() {
        let bars = SymbolBars {
            btcusdt: history(100.0),
            ethusdt: history(50.0),
            bnbusdt: history(10.0),
        };
        // Reference last row from build_hybrid_microstructure_features.
        let expected = [
            79.0,
            1.3166666666666667,
            234.0,
            745.0,
            0.79,
            0.395,
            0.39,
            0.01,
            44.0,
            0.88,
            0.86,
            1.0,
            0.1,
            1.2213740458015268,
            27.932960893854997,
            111.73184357541899,
            0.25,
            0.75,
            56.022408963585235,
            169.97167138810278,
            589.9705014749256,
            2006.6889632107032,
            112.6760563380258,
            558.6062135290604,
            1.0006065994688405,
            8.108165965665469,
            0.12340726666251912,
            1.6057930839841814,
            0.337916718003327,
            0.9411760152563706,
            112.99435028248483,
            346.82080924855586,
            -56.971941318899596,
            0.79,
            79.0,
            77.82101167315147,
            237.15415019762932,
            -21.79860270956624,
            0.79,
            79.0,
        ];
        let features = latest(&bars);
        assert_eq!(features["BTCUSDT"].len(), expected.len());
        for (i, (&x, y)) in features["BTCUSDT"].iter().zip(expected).enumerate() {
            assert!((x - y).abs() <= 1e-9, "index {i}: {x} vs {y}");
        }
    }

    #[test]
    fn clips_trade_ratio_and_clears_non_finite_features() {
        let mut bars = SymbolBars {
            btcusdt: history(100.0),
            ethusdt: history(50.0),
            bnbusdt: history(10.0),
        };
        let row = bars.btcusdt.last_mut().unwrap();
        row.trade_imb_abs_sum = 0.0;
        row.spread_bps_mean = f64::INFINITY;
        row.ofi_sum = f64::NAN;
        let features = latest(&bars);
        assert!(features.values().flatten().all(|x| x.is_finite()));
        assert_eq!(features["BTCUSDT"][9], 1.0);
        assert_eq!(features["BTCUSDT"][12], 0.0);
        assert_eq!(features["ETHUSDT"][39], 0.0);
    }
}
