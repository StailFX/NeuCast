//! Causal prior-quantile gate matching app/highfreq/stream/toxicity.py.
use crate::types::{ClosedBar, SymbolBars, SymbolToxicity};

#[derive(Default)]
struct Rolling {
    total: f64,
    mean: f64,
    ss: f64,
    sum_error: [f64; 2],
    mean_error: [f64; 2],
}

impl Rolling {
    // Keep insertion and eviction compensation separate. Rounding can flip
    // the strict comparison when the current score nearly ties the cutoff.
    fn update(&mut self, x: f64, n: usize, removing: bool) {
        let k = usize::from(removing);
        let sign = if removing { -1.0 } else { 1.0 };
        let y = sign * x - self.sum_error[k];
        let total = self.total + y;
        self.sum_error[k] = (total - self.total) - y;
        self.total = total;

        let previous = self.mean - self.mean_error[k];
        let y = x - self.mean_error[k];
        let delta = y - self.mean;
        self.mean_error[k] = (delta + self.mean) - y;
        self.mean += sign * delta / n as f64;
        self.ss += sign * (x - previous) * (x - self.mean);
    }
}

fn add_scores(series: &[f64], scores: &mut [f64]) {
    let mut rolling = Rolling::default();
    let mut run = 0;
    for (i, &x) in series.iter().enumerate() {
        let n = (i + 1).min(60);
        if i >= 60 {
            rolling.update(series[i - 60], 59, true);
        }
        rolling.update(x, n, false);
        run = if i > 0 && x == series[i - 1] {
            run + 1
        } else {
            1
        };
        // A constant window has mean x, zero variance and contributes zero.
        if i >= 9 && run < n {
            let mean = rolling.total / n as f64;
            let variance = rolling.ss / (n - 1) as f64;
            scores[i - 9] += (x - mean) / variance.max(1e-12).sqrt();
        }
    }
}

pub fn live_toxicity(rows: &[ClosedBar], last: i64, step: i64) -> Option<bool> {
    if rows.len() < 61
        || rows.iter().rev().take(61).enumerate().any(|(i, row)| {
            row.bucket_sec != last - i as i64 * step || (row.n_sec as f64) < step as f64 * 0.8
        })
    {
        return None;
    }
    let mut series = Vec::with_capacity(rows.len());
    for row in rows {
        if ![
            row.ofi_sum,
            row.spread_bps_mean,
            row.microprice_high,
            row.microprice_low,
            row.microprice_close,
        ]
        .into_iter()
        .all(f64::is_finite)
        {
            return None;
        }
        series.push(row.ofi_sum.abs());
    }
    let mut scores = vec![0.0; rows.len() - 9];
    add_scores(&series, &mut scores);
    series.clear();
    series.extend(rows.iter().map(|r| r.spread_bps_mean.max(0.1)));
    add_scores(&series, &mut scores);
    series.clear();
    series.extend(
        rows.iter()
            .map(|r| (r.microprice_high - r.microprice_low) / r.microprice_close.max(1e-8) * 1e4),
    );
    add_scores(&series, &mut scores);

    let current = scores.pop()?;
    let prior = &mut scores;
    prior.sort_unstable_by(f64::total_cmp);
    let pos = (prior.len() - 1) as f64 * 0.82;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let q = prior[lo] + (prior[hi] - prior[lo]) * (pos - lo as f64);
    Some(current > q)
}

pub(crate) fn latest(bars: &SymbolBars, last: i64, step: i64) -> Option<SymbolToxicity> {
    Some(SymbolToxicity {
        btcusdt: live_toxicity(&bars.btcusdt, last, step)?,
        ethusdt: live_toxicity(&bars.ethusdt, last, step)?,
        bnbusdt: live_toxicity(&bars.bnbusdt, last, step)?,
    })
}
