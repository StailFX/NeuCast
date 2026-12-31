use std::collections::VecDeque;

pub const MIN_TARGET: f64 = 10_000.0;
pub const MAX_TARGET: f64 = 5_000_000.0;
pub const MAX_SECOND_VOLUME: f64 = MAX_TARGET / 15.0;
pub const DEFAULT_INITIAL_TARGET: f64 = 250_000.0;
pub const DEFAULT_WINDOW_BUCKETS: usize = 50;
pub const DEFAULT_MIN_BUCKETS: usize = 5;

#[inline]
fn is_positive_finite(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

#[inline]
fn is_close_rel(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
}

#[inline]
fn float_divmod(a: f64, b: f64) -> (f64, f64) {
    // Matches CPython float_divmod for finite a >= 0.0, b > 0.0.
    let mut rem = a % b;
    let div = (a - rem) / b;
    if rem == 0.0 {
        rem = 0.0;
    } else if rem < 0.0 {
        rem += b;
    }
    let q = if div != 0.0 {
        let fl = div.floor();
        if div - fl > 0.5 {
            fl + 1.0
        } else {
            fl
        }
    } else {
        0.0
    };
    (q, rem)
}

/// Return signed taker quote volume, or `0.0` for an invalid trade.
#[inline]
pub fn signed_notional(qty: f64, price: f64, is_buy: bool) -> f64 {
    if !is_positive_finite(qty) || !is_positive_finite(price) {
        return 0.0;
    }
    let volume = qty * price;
    if !volume.is_finite() || volume <= 0.0 {
        return 0.0;
    }
    if is_buy {
        volume
    } else {
        -volume
    }
}

/// Mean absolute taker imbalance of the last completed quote-volume buckets.
///
/// Exact MSRV 1.75 port of `app.highfreq.aggregator.RollingVPIN`.
/// With no completed buckets, returns `0.0`. Until `min_buckets` are available,
/// missing buckets count as neutral. Partial buckets never affect the score.
#[derive(Debug, Clone)]
pub struct RollingVPIN {
    window: usize,
    minimum: usize,
    completed: VecDeque<f64>,
    total: f64,
    adaptive: bool,
    target: f64,
    second_ms: Option<i64>,
    second_volume: f64,
    capacity: f64,
    filled: f64,
    net: f64,
}

impl Default for RollingVPIN {
    fn default() -> Self {
        Self::new()
    }
}

impl RollingVPIN {
    pub fn new() -> Self {
        Self {
            window: DEFAULT_WINDOW_BUCKETS,
            minimum: DEFAULT_MIN_BUCKETS,
            completed: VecDeque::with_capacity(DEFAULT_WINDOW_BUCKETS),
            total: 0.0,
            adaptive: true,
            target: DEFAULT_INITIAL_TARGET,
            second_ms: None,
            second_volume: 0.0,
            capacity: DEFAULT_INITIAL_TARGET,
            filled: 0.0,
            net: 0.0,
        }
    }

    pub fn with_config(
        bucket_volume: Option<f64>,
        window_buckets: usize,
        min_buckets: usize,
    ) -> Result<Self, &'static str> {
        if let Some(bv) = bucket_volume {
            if !is_positive_finite(bv) {
                return Err("bucket_volume must be positive and finite");
            }
        }
        if window_buckets < 1 || min_buckets < 1 {
            return Err("window_buckets and min_buckets must be positive integers");
        }
        let target = bucket_volume.unwrap_or(DEFAULT_INITIAL_TARGET);
        Ok(Self {
            window: window_buckets,
            minimum: min_buckets.min(window_buckets),
            completed: VecDeque::with_capacity(window_buckets),
            total: 0.0,
            adaptive: bucket_volume.is_none(),
            target,
            second_ms: None,
            second_volume: 0.0,
            capacity: target,
            filled: 0.0,
            net: 0.0,
        })
    }

    pub fn value(&self) -> f64 {
        let denom = self.minimum.max(self.completed.len()) as f64;
        let mean = self.total / denom;
        if mean.is_finite() {
            mean.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    pub fn target(&self) -> f64 {
        self.target
    }

    pub fn second_ms(&self) -> Option<i64> {
        self.second_ms
    }

    pub fn second_volume(&self) -> f64 {
        self.second_volume
    }

    pub fn completed_len(&self) -> usize {
        self.completed.len()
    }

    fn complete(&mut self, imbalance: f64) {
        if self.completed.len() == self.window {
            if let Some(oldest) = self.completed.pop_front() {
                self.total -= oldest;
            }
        }
        self.completed.push_back(imbalance);
        self.total += imbalance;
    }

    /// Accept only valid, non-regressing event seconds for adaptive flow.
    fn adapt(&mut self, second_ms: i64, volume: f64) -> bool {
        let Some(sec_ms) = second_ms.div_euclid(1000).checked_mul(1000) else {
            return false;
        };
        if let Some(prev_ms) = self.second_ms {
            if sec_ms < prev_ms {
                return false;
            }
            if sec_ms > prev_ms {
                let elapsed = (sec_ms as i128 - prev_ms as i128) / 1000;
                if elapsed > 1000 {
                    // Even the ceiling decays below the floor after this gap.
                    self.target = MIN_TARGET;
                } else {
                    // 15 * EMA(USD/s, alpha=1/60), followed by empty seconds.
                    let decay = 59.0_f64 / 60.0_f64;
                    let target = (self.target * decay + self.second_volume / 4.0)
                        .clamp(MIN_TARGET, MAX_TARGET);
                    // Match CPython `decay ** (elapsed - 1)` which calls libm pow(double, double).
                    self.target = (target * decay.powf((elapsed - 1) as f64)).max(MIN_TARGET);
                }
                self.second_volume = 0.0;
            }
        }
        self.second_ms = Some(sec_ms);
        // Bound only the sizing signal. The imbalance uses the full trade.
        let cap = MAX_SECOND_VOLUME;
        self.second_volume = cap.min(self.second_volume + volume.min(cap));
        true
    }

    pub fn add_trade(&mut self, qty: f64, is_buy: bool, price: f64, second_ms: i64) {
        let signed = signed_notional(qty, price, is_buy);
        if signed != 0.0 {
            self.add_volume(signed, second_ms);
        }
    }

    pub fn add_volume(&mut self, signed: f64, second_ms: i64) {
        if !signed.is_finite() || signed == 0.0 {
            return;
        }
        let mut volume = signed.abs();
        if self.adaptive && !self.adapt(second_ms, volume) {
            return;
        }
        // Finish the open bucket at its original size, even if the EMA moved.
        let room = if self.filled != 0.0 {
            self.capacity - self.filled
        } else {
            0.0
        };
        if volume < room {
            let filled = self.filled + volume;
            if !is_close_rel(filled, self.capacity) {
                self.filled = filled;
                self.net += signed;
                return;
            }
            volume = room; // Decimal trade sizes can leave a rounding gap.
        }
        if room != 0.0 {
            let net = self.net + room.copysign(signed);
            self.complete((net.abs() / self.capacity).min(1.0));
        }

        // Split before subtracting room: 1e18 - 5 can round back to 1e18.
        // Every interior bucket is one-sided. At most one window can survive.
        self.capacity = self.target;
        let (mut full, mut tail) = float_divmod(volume, self.capacity);
        if room != 0.0 {
            let (used, offset) = float_divmod(room, self.capacity);
            full -= used;
            tail -= offset;
            if tail < 0.0 {
                tail += self.capacity;
                full -= 1.0;
            }
        }
        if is_close_rel(tail, self.capacity) {
            full += 1.0;
            tail = 0.0;
        }
        if full >= self.window as f64 {
            self.completed.clear();
            for _ in 0..self.window {
                self.completed.push_back(1.0);
            }
            self.total = self.window as f64;
        } else {
            let count = full.max(0.0) as usize;
            for _ in 0..count {
                self.complete(1.0);
            }
        }
        self.filled = tail;
        self.net = tail.copysign(signed);
    }

    /// Only advance immediately once older seconds have closed.
    pub fn record(&mut self, signed: f64, second_ms: i64, pending: &mut Vec<f64>, ready: bool) {
        if !ready {
            pending.push(signed);
            return;
        }
        if !pending.is_empty() {
            self.drain(pending, second_ms);
        }
        self.add_volume(signed, second_ms);
    }

    /// Apply trades that preceded the first snapshot of this second.
    pub fn drain(&mut self, pending: &mut Vec<f64>, second_ms: i64) {
        for signed in pending.drain(..) {
            self.add_volume(signed, second_ms);
        }
    }
}
